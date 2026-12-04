"""radix 测试：token 级 radix tree 前缀缓存（对标 SGLang RadixAttention）。

论文锚点：arXiv:2312.07104（SGLang，RadixAttention）。radix tree 与块级 hash 缓存的
本质差别只有一句：**块级只能在块边界命中，radix 能在任意 token 前缀命中**，
代价是插入时必须支持「部分匹配后分裂节点」。

设计合同：docs/superpowers/specs/2026-11-01-expansion-design.md §3
    「对『模板前缀 + 用户后缀』这类 prefix 不对齐的负载，
      radix 的复用 token 数必须**严格大于** block 级（块大小 16 时）」

本文件的分层（每层的阈值都能从实现推出来，注释里写清推导）：
  1. 构造与参数校验
  2. 插入 / 最长前缀匹配
  3. 节点分裂（radix tree 的核心，块级缓存结构上做不到的事）
  4. 引用计数：受保护的节点不可逐出
  5. LRU 逐出：只逐出叶子、父链不合并、逐出后前缀退化但可命中
  6. 不变量审计（token 守恒、父子双向一致、注册表无孤儿）
  7. 与暴力参考实现对拍（oracle，防止「只测我写过的那几条」）
  8. 与 blockpool 的真实对照 —— 基线数字由 BlockPool 现场算，不许手写
"""

import hashlib
import random

import pytest

from kv_serve_lab.blockpool import BlockPool
from kv_serve_lab.radix import (
    MatchResult,
    RadixCacheError,
    RadixPrefixCache,
)

# --------------------------------------------------------------------------
# 工具函数（第 8 组用）：把「累计 token 前缀」哈希成块键，口径对齐 vLLM
# 的 block hash —— 同一个块的内容哈希里蕴含了它的祖先链，所以两个请求
# 的第 k 块相等 ⇔ 它们的前 (k+1)*block_size 个 token 完全相等。
# --------------------------------------------------------------------------


def block_key(tokens):
    """块键 = 该块（含全部祖先 token）内容的 sha1。用真哈希，不用自增 id。"""
    return hashlib.sha1(repr(tuple(tokens)).encode("utf-8")).hexdigest()


def block_prefix_hit(pool, tokens, block_size):
    """块级前缀命中长度：从第 0 块开始逐块查 hash，遇到未命中就停。

    这是**真实的 BlockPool 查询**（lookup_prefix），不是造出来的数字。
    返回值只可能是 block_size 的整数倍——这正是块级缓存的粒度缺陷。
    """
    hit = 0
    for start in range(0, len(tokens) - block_size + 1, block_size):
        end = start + block_size
        if pool.lookup_prefix(block_key(tokens[:end])) is None:
            break
        hit += block_size
    return hit


def block_cache_fill(pool, tokens, block_size):
    """把请求写满的整块登记进块级前缀缓存（末块不满则不登记）。

    `register_prefix` 只接受完整块（blockpool 的 full-prefix-only 约束），
    所以这里必须真的 allocate → write_payload → register_prefix → free，
    走的是 BlockPool 的正常路径，而不是绕过接口直接改内部字典。
    """
    held = []
    for start in range(0, len(tokens) - block_size + 1, block_size):
        end = start + block_size
        key = block_key(tokens[:end])
        if pool.lookup_prefix(key) is not None:
            continue
        block_id = pool.allocate(1)[0]
        pool.write_payload(block_id, list(tokens[start:end]))
        pool.register_prefix(key, block_id, num_tokens=block_size)
        held.append(block_id)
    pool.free(held)  # 交回空闲队列；块上的 hash 仍可被后续请求命中


def common_prefix_len(a, b):
    """暴力参考实现：两个 token 序列的公共前缀长度。"""
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


# --------------------------------------------------------------------------
# 1. 构造与参数校验
# --------------------------------------------------------------------------


class TestConstruction:
    def test_empty_cache_matches_nothing(self):
        cache = RadixPrefixCache(max_tokens=16)
        result = cache.match([1, 2, 3])
        assert isinstance(result, MatchResult)
        assert result.longest_prefix_len == 0
        assert result.hit_tokens == 0
        assert result.matched_node_ids == ()

    def test_rejects_zero_max_tokens(self):
        with pytest.raises(ValueError, match="max_tokens"):
            RadixPrefixCache(max_tokens=0)

    def test_rejects_negative_max_tokens(self):
        with pytest.raises(ValueError, match="max_tokens"):
            RadixPrefixCache(max_tokens=-5)

    def test_root_only_tree_has_one_node(self):
        cache = RadixPrefixCache(max_tokens=16)
        # 只有根节点（tokens 为空），根不算缓存内容
        assert cache.num_nodes == 1
        assert cache.num_cached_tokens == 0

    def test_empty_sequence_is_noop(self):
        cache = RadixPrefixCache(max_tokens=16)
        result = cache.insert([])
        assert result.matched_len == 0
        assert result.new_tokens == 0
        assert result.split_at is None
        assert cache.num_nodes == 1
        assert cache.match([]).hit_tokens == 0


# --------------------------------------------------------------------------
# 2. 插入 / 最长前缀匹配
# --------------------------------------------------------------------------


class TestMatch:
    def test_exact_full_sequence_matches(self):
        """整段命中：插入 10 个 token，查同一段必须返回 10（不是 9）。

        这条断言是 RED 证据 A 的靶子：让 match 少算最后一个 token 就变红。
        """
        cache = RadixPrefixCache(max_tokens=64)
        tokens = list(range(1, 11))
        cache.insert(tokens)
        assert cache.match(tokens).hit_tokens == 10

    def test_longer_query_matches_cached_prefix(self):
        cache = RadixPrefixCache(max_tokens=64)
        cache.insert([1, 2, 3, 4])
        result = cache.match([1, 2, 3, 4, 5, 6])
        assert result.longest_prefix_len == 4
        assert result.ends_inside_node is False  # 命中停在节点边界上

    def test_diverging_query_returns_shared_prefix_only(self):
        cache = RadixPrefixCache(max_tokens=64)
        cache.insert([1, 2, 3, 4])
        assert cache.match([1, 2, 99]).hit_tokens == 2

    def test_hit_tokens_equals_prefix_len_by_construction(self):
        """口径说明：radix 树里每个 token 都持有 KV，「可复用 token 数」恒等于
        最长公共前缀长度。两个字段并存是为了与块级缓存的计数口径对齐
        （块级命中数 = 命中块数 × block_size），不是两套不同语义。
        """
        cache = RadixPrefixCache(max_tokens=64)
        cache.insert([4, 5, 6, 7, 8])
        for query in ([4, 5], [4, 5, 6, 7, 8], [4, 5, 6, 0], [9]):
            result = cache.match(query)
            assert result.hit_tokens == result.longest_prefix_len

    def test_ends_inside_node_reports_pending_split(self):
        """命中停在节点内部时必须报 True —— 下一次 insert 会在这里分裂。"""
        cache = RadixPrefixCache(max_tokens=64)
        cache.insert([1, 2, 3, 4, 5])
        inside = cache.match([1, 2])
        assert inside.longest_prefix_len == 2
        assert inside.ends_inside_node is True
        at_boundary = cache.match([1, 2, 3, 4, 5])
        assert at_boundary.ends_inside_node is False

    def test_matched_node_ids_track_traversal(self):
        cache = RadixPrefixCache(max_tokens=64)
        cache.insert([1, 2])
        cache.insert([1, 2, 3, 4])  # 变成 root -> [1,2] -> [3,4]
        result = cache.match([1, 2, 3, 4, 5])
        assert result.longest_prefix_len == 4
        # 两个节点被遍历：分裂后的 [1,2] 与它的子节点 [3,4]
        # 推导：插入 [1,2] 得 1 个节点；再插入 [1,2,3,4] 时已完整匹配 [1,2]，
        # 新增的 [3,4] 成为它的子节点，所以路径上有 2 个节点。
        assert len(result.matched_node_ids) == 2

    def test_match_does_not_mutate_cache_size(self):
        cache = RadixPrefixCache(max_tokens=64)
        cache.insert([1, 2, 3])
        before = (cache.num_nodes, cache.num_cached_tokens)
        cache.match([1, 2, 3, 4])
        cache.match([1, 9])
        assert (cache.num_nodes, cache.num_cached_tokens) == before


# --------------------------------------------------------------------------
# 3. 节点分裂
# --------------------------------------------------------------------------


class TestNodeSplit:
    def test_split_splits_one_node_into_two(self):
        """块级缓存没有「节点」概念，分裂是 radix tree 独有的结构调整。

        推导：初始 root + [1,2,3,4,5] = 2 个节点。
        插入 [1,2,9] 时公共前缀 2 落在 [1,2,3,4,5] 内部，该节点裂成
        [1,2] + 子节点 [3,4,5]，再加上新的 [9]，共 root + 3 = 4 个节点。
        缓存 token 数 = 2 + 3 + 1 = 6。
        """
        cache = RadixPrefixCache(max_tokens=64)
        first = cache.insert([1, 2, 3, 4, 5])
        assert first.split_at is None  # 空树插入不需要分裂
        assert cache.num_nodes == 2

        second = cache.insert([1, 2, 9])
        assert second.matched_len == 2
        assert second.new_tokens == 1
        assert second.split_at == 2  # 在第 2 个 token 处裂开
        # 新建 2 个节点：分裂出的尾段 [3,4,5] + 新尾部 [9]
        assert second.new_nodes == 2
        assert cache.num_nodes == 4
        assert cache.num_cached_tokens == 6

        # 分裂后两条分支都必须还能完整命中
        assert cache.match([1, 2, 3, 4, 5]).hit_tokens == 5
        assert cache.match([1, 2, 9]).hit_tokens == 3

    def test_split_preserves_existing_children(self):
        """分裂时若漏掉「把原有子节点搬到新尾段节点下」，已有分支会整支丢失。

        这条断言是 RED 证据 B 的靶子——注意它必须**在已经有兄弟子节点的节点上**分裂，
        否则漏拷 children 也能碰巧通过（新节点本来就没有子节点）。
        树形推导：
          1) insert [1,2,3,4]        → root -> [1,2,3,4]
          2) insert [1,2,5,6]        → 在 2 处裂开：root -> [1,2] -> {[3,4], [5,6]}
          3) insert [1,7]            → 在 1 处裂开：root -> [1] -> {[2], [7]}
             ！此时 [1,2] 节点（步 2 的父节点）带着两个子节点 [3,4]/[5,6]，
               分裂出的尾段节点 [2] 必须把它们全带过去，否则两整支消失。
        """
        cache = RadixPrefixCache(max_tokens=64)
        cache.insert([1, 2, 3, 4])
        second = cache.insert([1, 2, 5, 6])
        assert second.split_at == 2
        cache.insert([1, 2, 3, 4])          # 兄弟分支各自存在
        cache.insert([1, 2, 5, 6])

        # 关键一步：在**已有两个子节点**的节点 [1,2] 上分裂
        third = cache.insert([1, 7])
        assert third.split_at == 1

        # 两条已有分支都没被分裂吃掉
        assert cache.match([1, 2, 3, 4]).hit_tokens == 4
        assert cache.match([1, 2, 5, 6]).hit_tokens == 4
        assert cache.match([1, 7]).hit_tokens == 2

        # 结构：root -> [1] -> {[2], [7]}；[2] 仍带 {[3,4], [5,6]}
        first_level = cache._root.children[1]
        assert first_level.tokens == (1,)
        assert sorted(first_level.children) == [2, 7]
        node_two = first_level.children[2]
        assert node_two.tokens == (2,)
        assert sorted(node_two.children) == [3, 5]
        assert node_two.children[3].tokens == (3, 4)
        assert node_two.children[5].tokens == (5, 6)
        cache._check_invariants()

    def test_split_at_interior_of_deeper_path(self):
        """深层路径中部裂开：3 层结构，分裂点在第 3 个 token。

        推导：root->[1,2,3,4,5,6]（2 节点）；插入 [1,2,3,7] 时公共前缀 3，
        裂成 root->[1,2,3]->{[4,5,6],[7]}，共 root + 3 = 4 节点，
        缓存 token 数 = 3 + 3 + 1 = 7。
        """
        cache = RadixPrefixCache(max_tokens=64)
        cache.insert([1, 2, 3, 4, 5, 6])
        result = cache.insert([1, 2, 3, 7])
        assert result.split_at == 3
        assert result.new_tokens == 1
        assert cache.num_nodes == 4
        assert cache.num_cached_tokens == 7
        assert cache.match([1, 2, 3, 4, 5, 6]).hit_tokens == 6
        assert cache.match([1, 2, 3, 7, 8]).hit_tokens == 4

    def test_repeated_split_of_same_node(self):
        """同一个前缀节点被连续裂两次，结构仍然扁平（不会退化成一串单链）。

        推导：insert [1,2,90] / [1,2,91] / [1,2,92]。
        第一次 insert 得 root->[1,2,90]（2 节点 3 token）；
        第二次在 2 处裂开 → root->[1,2]->{[90],[91]}；
        第三次 [1,2] 完整命中、只挂新子节点 → root->[1,2]->{[90],[91],[92]}。
        节点数 = root + [1,2] + 3 个单 token 叶子 = 5；token 数 = 2+1+1+1 = 5。
        如果分裂实现退化成「每次裂都套一层父节点」，节点数会 > 5。
        """
        cache = RadixPrefixCache(max_tokens=64)
        for suffix in (90, 91, 92):
            cache.insert([1, 2, suffix])
        assert cache.num_nodes == 5
        assert cache.num_cached_tokens == 5
        parent = cache._root.children[1]
        assert sorted(parent.children) == [90, 91, 92]


# --------------------------------------------------------------------------
# 4. 引用计数
# --------------------------------------------------------------------------


class TestRefCount:
    def test_insert_increments_ref_count(self):
        cache = RadixPrefixCache(max_tokens=64)
        cache.insert([1, 2, 3])
        assert cache.audit().protected_tokens == 3  # 整个序列都被引用保护
        cache.insert([1, 2, 3])
        assert cache.audit().protected_tokens == 3  # 同一路径，仍是一个节点
        cache.release([1, 2, 3])
        assert cache.audit().protected_tokens == 3  # 引用数 2 -> 1，仍然受保护
        cache.release([1, 2, 3])
        assert cache.audit().protected_tokens == 0  # 引用数 0，变成可逐出
        assert cache.audit().evictable_tokens == 3

    def test_release_below_zero_raises(self):
        cache = RadixPrefixCache(max_tokens=64)
        cache.insert([1, 2, 3])
        cache.release([1, 2, 3])
        with pytest.raises(RadixCacheError, match="ref"):
            cache.release([1, 2, 3])

    def test_release_unknown_prefix_raises(self):
        cache = RadixPrefixCache(max_tokens=64)
        cache.insert([1, 2, 3])
        with pytest.raises(RadixCacheError, match="unknown prefix"):
            cache.release([1, 9])

    def test_inc_ref_false_inserts_unprotected(self):
        """inc_ref=False 的语义：把序列写进缓存但不占引用，随时可被逐出。"""
        cache = RadixPrefixCache(max_tokens=64)
        cache.insert([1, 2, 3], inc_ref=False)
        audit = cache.audit()
        assert audit.protected_tokens == 0
        assert audit.evictable_tokens == 3
        assert cache.match([1, 2, 3]).hit_tokens == 3


# --------------------------------------------------------------------------
# 5. LRU 逐出
# --------------------------------------------------------------------------


class TestEviction:
    def test_insert_auto_evicts_least_recently_used(self):
        """超预算时按 LRU 逐出，且逐出的是**最久未用**的那一支。

        推导：max_tokens=6。
        [1,2,3] 插入后 release（可逐出，先访问）；[4,5,6] 插入后 release
        （更晚访问）→ 已满 6 个 token。再插入 [7,8,9] 需要 3 个新 token，
        只能腾出 3 个 → 逐出 [1,2,3]（last_access 更早）。
        """
        cache = RadixPrefixCache(max_tokens=6)
        cache.insert([1, 2, 3])
        cache.release([1, 2, 3])
        cache.insert([4, 5, 6])
        cache.release([4, 5, 6])
        assert cache.num_cached_tokens == 6

        result = cache.insert([7, 8, 9])
        assert result.new_tokens == 3
        assert cache.num_cached_tokens == 6  # 始终没超预算
        assert cache.match([1, 2, 3]).hit_tokens == 0  # 最久未用的被逐出
        assert cache.match([4, 5, 6]).hit_tokens == 3
        assert cache.match([7, 8, 9]).hit_tokens == 3

    def test_recently_matched_branch_survives(self):
        """match 会刷新 LRU 时间戳：被查过的分支不是最久未用的那个。

        推导：同 max_tokens=6 的布局，但在插入 [7,8,9] 之前先 match 一次
        [1,2,3]，于是 [4,5,6] 变成最久未用 → 被逐出的是 [4,5,6]。
        """
        cache = RadixPrefixCache(max_tokens=6)
        cache.insert([1, 2, 3])
        cache.release([1, 2, 3])
        cache.insert([4, 5, 6])
        cache.release([4, 5, 6])
        cache.match([1, 2, 3])  # 刷新时间戳

        cache.insert([7, 8, 9])
        assert cache.match([1, 2, 3]).hit_tokens == 3
        assert cache.match([4, 5, 6]).hit_tokens == 0

    def test_never_evicts_protected_nodes(self):
        """引用中的节点一个都不能被逐出：逐出只能发生在 release 之后。"""
        cache = RadixPrefixCache(max_tokens=6)
        cache.insert([1, 2, 3])            # 受保护
        cache.insert([4, 5, 6], inc_ref=False)  # 可逐出
        evicted = cache.evict_lru(need_tokens=3)
        assert evicted == 3
        assert cache.match([1, 2, 3]).hit_tokens == 3
        assert cache.match([4, 5, 6]).hit_tokens == 0
        assert cache.num_cached_tokens == 3

    def test_evict_lru_raises_when_everything_protected(self):
        cache = RadixPrefixCache(max_tokens=3)
        cache.insert([1, 2, 3])
        with pytest.raises(RadixCacheError, match="cannot evict"):
            cache.evict_lru(need_tokens=1)

    def test_insert_raises_instead_of_writing_half(self):
        """容量不足时整个 insert 不生效（不能写一半留个半截状态）。"""
        cache = RadixPrefixCache(max_tokens=4)
        cache.insert([1, 2, 3, 4])  # 受保护，占满
        with pytest.raises(RadixCacheError, match="out of cache tokens"):
            cache.insert([5, 6, 7, 8])
        # 失败后缓存原样：仍是 4 个 token、1 个节点内容不变
        assert cache.num_cached_tokens == 4
        assert cache.match([1, 2, 3, 4]).hit_tokens == 4
        assert cache.match([5, 6, 7, 8]).hit_tokens == 0

    def test_evict_lru_budget_is_exact(self):
        """evict_lru(need_tokens=k) 的目标是 num_cached <= max_tokens - k。

        推导：max_tokens=8，逐个插入并 release 三段：[1,2,3] [4,5,6] [7,8]，
        共 8 个 token。need_tokens=4 → 目标 4。
        逐出 [1,2,3] 后剩 5 > 4，还要再逐出一个叶子；下一个 LRU 是 [4,5,6]，
        逐出后剩 2 <= 4，停。所以一共逐出 6 个 token。
        """
        cache = RadixPrefixCache(max_tokens=8)
        for seq in ([1, 2, 3], [4, 5, 6], [7, 8]):
            cache.insert(seq)
            cache.release(seq)
        assert cache.num_cached_tokens == 8

        evicted = cache.evict_lru(need_tokens=4)
        assert evicted == 6
        assert cache.num_cached_tokens == 2
        assert cache.match([7, 8]).hit_tokens == 2

    def test_eviction_only_takes_leaves(self):
        """只逐出叶子：父节点虽然有引用计数 0，但它的 token 仍是有效前缀，
        砍掉会让子分支的前缀凭空消失。

        推导：max_tokens=4。[1,2,3,4] → release；插入 [1,2,5,6] 需要 2 个新
        token，可逐出只有兄弟叶子 [3,4]（2 个 token），于是 [3,4] 被逐出，
        父节点 [1,2] 保留 → [1,2,3,4] 的命中从 4 退化成 2（前缀仍可用）。
        """
        cache = RadixPrefixCache(max_tokens=4)
        cache.insert([1, 2, 3, 4])
        cache.release([1, 2, 3, 4])
        cache.insert([1, 2, 5, 6])

        assert cache.num_cached_tokens == 4
        assert cache.match([1, 2, 5, 6]).hit_tokens == 4
        # [3,4] 整支被逐出，但父前缀 [1,2] 还在
        assert cache.match([1, 2, 3, 4]).hit_tokens == 2

    def test_evict_lru_rejects_negative_need(self):
        cache = RadixPrefixCache(max_tokens=4)
        with pytest.raises(ValueError, match="need_tokens"):
            cache.evict_lru(need_tokens=-1)


# --------------------------------------------------------------------------
# 6. 不变量审计
# --------------------------------------------------------------------------


class TestInvariants:
    def test_audit_tokens_add_up(self):
        cache = RadixPrefixCache(max_tokens=64)
        cache.insert([1, 2, 3])
        cache.insert([4, 5])
        audit = cache.audit()
        assert audit.total_tokens == cache.num_cached_tokens
        # 受保护 + 可逐出（叶子且引用 0）不可能超过总量
        assert audit.protected_tokens + audit.evictable_tokens <= audit.total_tokens

    def test_invariants_hold_through_mixed_operations(self):
        cache = RadixPrefixCache(max_tokens=12)
        cache.insert([1, 2, 3, 4])
        cache.insert([1, 2, 9])
        cache.match([1, 2, 3])
        cache.release([1, 2, 3, 4])
        cache.insert([7, 8], inc_ref=False)
        cache.evict_lru(need_tokens=2)
        cache._check_invariants()  # 不抛异常即通过
        assert cache.num_cached_tokens <= cache.max_tokens

    def test_invariant_detects_unlinked_node(self):
        """注入：把子节点从父节点的 children 里摘掉但不销号 → 必须报错。"""
        cache = RadixPrefixCache(max_tokens=16)
        cache.insert([1, 2])
        cache.insert([1, 3])  # root -> [1] -> {[2], [3]}
        parent = cache._root.children[1]
        del parent.children[2]
        with pytest.raises(RadixCacheError, match="invariant"):
            cache._check_invariants()

    def test_invariant_detects_wrong_child_key(self):
        """注入：children 的键与子节点首 token 不符 → 必须报错。"""
        cache = RadixPrefixCache(max_tokens=16)
        cache.insert([1, 2])
        cache.insert([1, 3])
        parent = cache._root.children[1]
        child = parent.children[2]
        del parent.children[2]
        parent.children[9] = child  # 键 9 != 子节点首 token 2
        with pytest.raises(RadixCacheError, match="invariant"):
            cache._check_invariants()

    def test_invariant_detects_refcount_underflow(self):
        """注入：节点引用计数被改成负数 → 必须报错（否则逐出判定会全乱）。"""
        cache = RadixPrefixCache(max_tokens=16)
        cache.insert([1, 2, 3])
        node = cache._root.children[1]
        node.ref_count = -1
        with pytest.raises(RadixCacheError, match="invariant"):
            cache._check_invariants()


# --------------------------------------------------------------------------
# 7. 与暴力参考实现对拍
# --------------------------------------------------------------------------


class TestAgainstBruteForceOracle:
    """radix 树的正确性判据只有一个：match(q) 必须等于
    「所有已插入序列里，与 q 的公共前缀的最大值」。用暴力实现当 oracle，
    避免「只测我自己想到的那几条路径」。
    """

    def test_match_matches_bruteforce(self):
        rng = random.Random(20261101)
        cache = RadixPrefixCache(max_tokens=10**6)  # 够大：本测试不触发逐出
        inserted = []
        for _ in range(40):
            seq = tuple(rng.randrange(6) for _ in range(rng.randrange(1, 13)))
            cache.insert(seq)
            inserted.append(seq)
            cache._check_invariants()

        for _ in range(60):
            query = tuple(rng.randrange(6) for _ in range(rng.randrange(1, 15)))
            expected = max(common_prefix_len(query, seq) for seq in inserted)
            assert cache.match(query).hit_tokens == expected

    def test_all_paths_are_prefixes_of_inserted_sequences(self):
        """树展开后的每条路径都必须是某个已插入序列的前缀；反过来每个已插入
        序列也必须被某条路径覆盖（否则插入丢 token）。"""
        rng = random.Random(7)
        cache = RadixPrefixCache(max_tokens=10**6)
        inserted = []
        for _ in range(30):
            seq = tuple(rng.randrange(4) for _ in range(rng.randrange(1, 9)))
            cache.insert(seq)
            inserted.append(seq)

        paths = cache.snapshot_paths()
        for path in paths:
            assert any(common_prefix_len(path, seq) == len(path) for seq in inserted)

        covered = set()
        for seq in inserted:
            full = [p for p in paths if common_prefix_len(seq, p) == len(seq)]
            assert full, f"插入的序列无人覆盖: {seq}"
            covered.update(full)
        # 路径数不会超过插入序列数（叶子一一对应或更少）
        assert 1 <= len(paths) <= len(inserted)


# --------------------------------------------------------------------------
# 8. 与 blockpool 的真实对照（spec §3 的判据）
# --------------------------------------------------------------------------

BLOCK_SIZE = 16


def build_requests(template_len, num_users=8, suffix_len=6):
    """构造「模板前缀 + 用户后缀」workload。

    - 模板：template_len 个固定 token（模拟 system prompt / few-shot 示例）
    - 后缀：每个用户独有的 suffix_len 个 token（模拟真正的用户问题）
    这种负载正是块级缓存吃亏的地方：模板长度通常**不是** block_size 的倍数。
    """
    template = tuple(range(1000, 1000 + template_len))
    return [template + (5000 + user,) * suffix_len for user in range(num_users)]


class TestBlockPoolComparison:
    """spec §3 判据：不对齐负载上 radix 的复用 token 数必须严格大于块级。

    两边的命中数都是**现场跑出来的**：
      - radix 侧调 RadixPrefixCache.match
      - 块级侧调 BlockPool.lookup_prefix（经 block_prefix_hit 逐块查）
    没有任何手写基线数字。
    """

    @pytest.mark.parametrize(
        "template_len, expected_block_hits",
        [
            # 块级命中只可能是 16 的整数倍，且只有「写满的整块」才能登记：
            # floor(template_len / 16) * 16
            (8, 0),    # 8 // 16 = 0 → 块级颗粒无收
            (24, 16),  # 24 // 16 = 1 → 16
            (40, 32),  # 40 // 16 = 2 → 32
            (56, 48),  # 56 // 16 = 3 → 48
        ],
    )
    def test_radix_strictly_beats_block_on_unaligned_template(
        self, template_len, expected_block_hits
    ):
        requests = build_requests(template_len)
        radix = RadixPrefixCache(max_tokens=4096)
        pool = BlockPool(num_blocks=256, block_size=BLOCK_SIZE)

        radix_hits, block_hits = [], []
        for request in requests:
            radix_hits.append(radix.match(request).hit_tokens)
            block_hits.append(block_prefix_hit(pool, request, BLOCK_SIZE))
            # 两个缓存都「吃下」这个请求，下一轮才谈命中
            radix.insert(request)
            block_cache_fill(pool, request, BLOCK_SIZE)

        # 第一个请求是冷启动：两边都必须为 0（证明基线没被喂答案）
        assert radix_hits[0] == 0
        assert block_hits[0] == 0

        # 之后的请求：radix 命中整个模板，块级只命中块对齐的部分
        assert radix_hits[1:] == [template_len] * (len(requests) - 1)
        assert block_hits[1:] == [expected_block_hits] * (len(requests) - 1)

        # 严格大于：模板非零且不对齐时，radix 一定多出 template_len % 16 个 token
        for r, b in zip(radix_hits[1:], block_hits[1:]):
            assert r > b, f"radix={r} 未严格大于 block={b}（模板 {template_len}）"
            assert r - b == template_len % BLOCK_SIZE

    def test_block_and_radix_tie_when_prefix_is_block_aligned(self):
        """反向对照：前缀长度正好是 16 的倍数时，块级缓存同样能全命中。

        这条断言防的是「为了让 radix 赢而把块级基线写弱」——对齐负载上两者必须打平。
        """
        requests = build_requests(32)
        radix = RadixPrefixCache(max_tokens=4096)
        pool = BlockPool(num_blocks=256, block_size=BLOCK_SIZE)

        radix_hits, block_hits = [], []
        for request in requests:
            radix_hits.append(radix.match(request).hit_tokens)
            block_hits.append(block_prefix_hit(pool, request, BLOCK_SIZE))
            radix.insert(request)
            block_cache_fill(pool, request, BLOCK_SIZE)

        assert radix_hits[1:] == [32] * (len(requests) - 1)
        assert block_hits[1:] == [32] * (len(requests) - 1)
        assert radix_hits[1:] == block_hits[1:]

    def test_block_cache_recovers_only_after_full_block_of_shared_suffix(self):
        """诚实记录块级的另一个短板：共享前缀差 1 个 token 就整块作废。

        构造：请求 A = 模板(24) + 后缀；请求 B = 模板(24) + 只改第 25 个 token 之后。
        第 2 块（token 16..32）内容不同 → 块级从 16 就断了；
        radix 仍能命中前 24 个 token。
        """
        template = tuple(range(1000, 1024))
        a = template + (7001,) * 4
        b = template + (7002,) * 4

        radix = RadixPrefixCache(max_tokens=4096)
        pool = BlockPool(num_blocks=64, block_size=BLOCK_SIZE)

        radix.insert(a)
        block_cache_fill(pool, a, BLOCK_SIZE)

        assert radix.match(b).hit_tokens == 24
        assert block_prefix_hit(pool, b, BLOCK_SIZE) == 16
