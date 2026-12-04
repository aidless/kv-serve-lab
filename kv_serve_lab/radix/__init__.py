"""token 级 radix tree 前缀缓存（对标 SGLang 的 RadixAttention）。

论文锚点：arXiv:2312.07104（SGLang）。参考实现结构见 SGLang
``python/sglang/srt/mem_cache/radix_cache.py``（``RadixKey`` / ``TreeNode`` /
``RadixCache``，节点分裂在 ``_split_node``）。

**为什么需要它**：``kv_serve_lab.blockpool`` 是块级 hash 缓存（对齐 vLLM 的
BlockPool），只能在**块对齐**处命中；RadixAttention 把 KV 按 **token 前缀树**
管理，任意 token 位置都能命中。代价是插入时必须支持「部分匹配后分裂节点」
（``_split_node``），结构比哈希表复杂，逐出也必须按树形（只逐出叶子）。

本模块与 SGLang 的差异（刻意简化，写在明处）：
- SGLang 的每个节点带 ``lock_ref`` 做读写锁与线程安全；本库只有整数引用计数，
  单线程教学实现，不做并发保护。
- SGLang 支持可插拔 evict policy（LRU/LFU/FIFO）；本库只实现 LRU。
- SGLang 在释放引用后会把父链与子节点**合并**（``_merge_node`` 类似的压缩）；
  本库**不做合并**：引用归零只是「变成可逐出」，树形保持原状。原因是
  教学场景下「逐出一个分支后父前缀仍然可命中」比「结构最优」更重要，而且
  避免合并会改变 ``node_id``、让调试更难。代价是单链结构可能长期存在（见
  ``release`` 的 docstring）。
- 容量语义比 SGLang 更保守：``insert`` 先做**可行性预检**，预检不过就抛
  ``RadixCacheError`` 且**一个字节都不改**（对齐 blockpool「先整批校验再变更」
  的风格），而不是写进去再补救。

数字纪律：本模块不宣称任何性能提升数字；radix 与块级缓存的命中长度对比
全部由 ``tests/test_radix.py`` 现场调用两边实现算出来。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

__all__ = [
    "InsertResult",
    "MatchResult",
    "RadixAudit",
    "RadixCacheError",
    "RadixNode",
    "RadixPrefixCache",
]


class RadixCacheError(RuntimeError):
    """不变量被破坏、或容量不足以完成操作时抛这个，而不是静默继续。"""


@dataclass
class RadixNode:
    """radix tree 的一个节点，持有一段**连续的** token 片段。

    片段是 radix 压缩的载体：把「单链」压成一个节点，因此树的节点数远小于
    token 数。节点一旦创建，``tokens`` 只会因为分裂而变短，内容前缀永不改变。
    """

    node_id: int
    tokens: tuple[int, ...]
    parent: RadixNode | None = None
    # 键 = 子节点 tokens[0]（radix tree 的标准索引方式：按首 token 分支）
    children: dict[int, RadixNode] = field(default_factory=dict)
    # 被多少个活跃请求引用。> 0 的节点不可被逐出。
    ref_count: int = 0
    # 单调递增的访问时间戳，逐出时用来选 LRU 受害者
    last_access: int = 0

    def __repr__(self) -> str:  # pragma: no cover - 仅调试用
        return (
            f"RadixNode(id={self.node_id}, tokens={self.tokens[:4]}"
            f"{'...' if len(self.tokens) > 4 else ''}, "
            f"ref={self.ref_count}, children={sorted(self.children)})"
        )


@dataclass(frozen=True)
class MatchResult:
    """一次最长前缀匹配的结果。

    ``hit_tokens`` 与 ``longest_prefix_len`` 在 radix 树里恒等（树上每个 token
    都持有 KV），保留两个字段是为了与块级缓存的口径对齐：块级的「命中 token 数」
    = 命中块数 × block_size，是一个**离散**量；radix 的是连续量。
    """

    longest_prefix_len: int
    hit_tokens: int
    matched_node_ids: tuple[int, ...]
    # 匹配是否停在某个节点内部（下一次 insert 会在 pending_split_at 处分裂）
    ends_inside_node: bool
    # 若停在节点内部：该节点被切开后「尾段」还有多少 token（0 = 不分裂）
    pending_split_tail_tokens: int = 0


@dataclass(frozen=True)
class InsertResult:
    """insert 的结构变更报告，测试与调试用。"""

    matched_len: int          # 插入前就已存在的公共前缀长度（分裂点）
    new_tokens: int           # 本次真正新增进树的 token 数
    split_at: int | None      # 在哪一位置发生了节点分裂；None = 未分裂
    new_nodes: int            # 新建节点数（含分裂产生的节点）


@dataclass(frozen=True)
class RadixAudit:
    """缓存快照。``protected + evictable <= total`` 恒成立（中间部分是内部节点）。"""

    total_tokens: int
    max_tokens: int
    num_nodes: int
    protected_tokens: int   # 被引用保护的 token 数
    evictable_tokens: int   # 现在就能逐出的 token 数（叶子且引用 0）


class RadixPrefixCache:
    """token 级前缀缓存：插入 / 最长前缀匹配 / 引用计数 / LRU 逐出。

    LRU 语义：``last_access`` 是单调时间戳，``match`` 与 ``insert`` 都会刷新。
    逐出只在**叶子且引用计数 0** 的节点里挑时间戳最小的那个——内部节点被砍掉
    会让它的子分支前缀凭空消失，所以永远不动内部节点。
    """

    def __init__(self, max_tokens: int) -> None:
        if max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
        self.max_tokens = max_tokens
        self._root = RadixNode(node_id=0, tokens=())
        self._nodes: dict[int, RadixNode] = {0: self._root}
        self._next_id = 1
        self._tick = 0
        # 缓存 token 总数。独立计数而不是每次求和，才能在 _check_invariants 里
        # 发现「增删计数漂移」这种最隐蔽的错误。
        self._tokens = 0

    # ---- 只读属性 ----

    @property
    def num_cached_tokens(self) -> int:
        return self._tokens

    @property
    def num_nodes(self) -> int:
        """含根节点的节点数。"""
        return len(self._nodes)

    def audit(self) -> RadixAudit:
        protected = sum(
            len(node.tokens)
            for node in self._nodes.values()
            if node is not self._root and node.ref_count > 0
        )
        return RadixAudit(
            total_tokens=self._tokens,
            max_tokens=self.max_tokens,
            num_nodes=len(self._nodes),
            protected_tokens=protected,
            evictable_tokens=self._evictable_tokens(),
        )

    def snapshot_paths(self) -> list[tuple[int, ...]]:
        """把所有从根到叶的路径展开成完整 token 序列（调试 / 对拍用）。"""
        out: list[tuple[int, ...]] = []

        def walk(node: RadixNode, acc: tuple[int, ...]) -> None:
            if not node.children:
                if acc:
                    out.append(acc)
                return
            for child in node.children.values():
                walk(child, acc + child.tokens)

        walk(self._root, ())
        return out

    # ---- 匹配 ----

    def match(self, tokens: Sequence[int]) -> MatchResult:
        """返回与树中最长公共前缀的长度。

        逐节点下潜：子节点按首 token 索引，命中后逐 token 比对片段，
        片段比完就继续下潜，片段没比完说明停在节点内部（需要分裂）。
        """
        seq = tuple(tokens)
        matched = 0
        idx = 0
        node = self._root
        visited: list[int] = []
        ends_inside = False
        pending_tail = 0

        while idx < len(seq):
            child = node.children.get(seq[idx])
            if child is None:
                break
            seg = child.tokens
            # limit 是「本节点片段」与「剩余查询」的较短者：比到这里为止都没分歧
            limit = min(len(seg), len(seq) - idx)
            common = 0
            while common < limit and seg[common] == seq[idx + common]:
                common += 1
            matched += common
            idx += common
            visited.append(child.node_id)
            self._touch(child)
            if common < len(seg):
                # 停在节点内部：下次 insert 会在此处分裂
                ends_inside = True
                pending_tail = len(seg) - common
                break
            node = child

        return MatchResult(
            longest_prefix_len=matched,
            hit_tokens=matched,
            matched_node_ids=tuple(visited),
            ends_inside_node=ends_inside,
            pending_split_tail_tokens=pending_tail,
        )

    # ---- 插入 ----

    def insert(self, tokens: Sequence[int], *, inc_ref: bool = True) -> InsertResult:
        """把 token 序列写进树；部分匹配时分裂节点。

        ``inc_ref=True``（默认）表示「这个序列正被一个请求持有」，路径上的节点
        引用计数 +1，因而不会被逐出；``inc_ref=False`` 表示只预热缓存，随时可逐出。

        容量不够时先按 LRU 逐出**不在本次匹配路径上**的可逐出叶子；如果腾空之后
        仍放不下，抛 ``RadixCacheError`` 并且**不改动树**（预检在写入之前）。
        """
        seq = tuple(tokens)
        if not seq:
            return InsertResult(matched_len=0, new_tokens=0, split_at=None, new_nodes=0)

        probe = self.match(seq)
        matched = probe.longest_prefix_len
        new_tokens = len(seq) - matched
        path_ids = set(probe.matched_node_ids)

        # 分裂会产生一个「尾段」兄弟分支；它此刻还没创建，但预检必须算上它，
        # 否则「刚好够用」的插入会被误判为容量不足。
        sibling_freeable = 0
        if probe.pending_split_tail_tokens and probe.matched_node_ids:
            split_node = self._nodes[probe.matched_node_ids[-1]]
            # 尾段继承原节点的引用计数；只有原节点无引用且无子节点时，
            # 尾段才会是「引用 0 的叶子」，即真的可逐出。
            if split_node.ref_count == 0 and not split_node.children:
                sibling_freeable = probe.pending_split_tail_tokens

        evictable = self._evictable_tokens(exclude=path_ids) + sibling_freeable
        if self._tokens + new_tokens - evictable > self.max_tokens:
            raise RadixCacheError(
                f"out of cache tokens: need {new_tokens} new tokens, "
                f"{self._tokens} cached, only {evictable} evictable, "
                f"max_tokens={self.max_tokens}"
            )

        # 腾空间（不动本次要复用的路径）
        if self._tokens + new_tokens > self.max_tokens:
            try:
                self._evict_until(self.max_tokens - new_tokens, exclude=path_ids)
            except RadixCacheError:
                # 路径外已榨干；剩下的空间由分裂出的可逐出兄弟分支提供（已预检）
                pass

        split_at, new_nodes = self._write(seq, matched, inc_ref)

        # 收尾：分裂出的兄弟分支可能才腾出空间
        if self._tokens > self.max_tokens:
            self._evict_until(self.max_tokens)

        self._check_invariants()
        return InsertResult(
            matched_len=matched,
            new_tokens=new_tokens,
            split_at=split_at,
            new_nodes=new_nodes,
        )

    def _write(self, seq: tuple[int, ...], matched: int, inc_ref: bool) -> tuple[int | None, int]:
        """沿已匹配部分加深引用，再对剩下部分建节点（必要时分裂）。"""
        node = self._root
        idx = 0
        new_nodes = 0

        # 阶段 A：沿已匹配部分走。若最后一个命中节点是**部分匹配**（匹配终点
        # 落在该节点内部），停在它身上，由阶段 B 负责分裂——不能按整段长度
        # 推进 idx，否则会跳过分裂逻辑、丢 token（见 _write 的调用方注释）。
        # 注意：部分匹配节点**先不递增 ref**——它的递增推迟到分裂之后，
        # 否则分裂出的尾段会继承到「已递增」的引用计数（本应保持原值），
        # 导致旧尾段变成不可逐出、缓存无法腾空。
        partial_node: RadixNode | None = None
        partial_at = 0
        while idx < matched:
            child = node.children[seq[idx]]
            node = child
            # 若这个节点未被完整消费（匹配终点落在这节点内部）：
            # 记录部分匹配位置，停在它身上，让阶段 B 分裂。
            if idx + len(child.tokens) > matched:
                partial_node = node
                partial_at = matched - idx
                idx = matched
                self._touch(child)
                break
            idx += len(child.tokens)
            if inc_ref:
                child.ref_count += 1
            self._touch(child)

        if idx >= len(seq):
            return None, 0

        # 阶段 B 的前置：部分匹配节点必须自己先分裂（node 变前缀，
        # 尾段搬到 continuation），再把 seq 剩余部分挂上去。
        if partial_node is not None:
            split_at = idx  # = matched
            # 先分裂：continuation 继承 partial_node 分裂前的 ref_count（未递增）
            self._split_node(partial_node, partial_at)
            new_nodes += 1
            # 再递增前缀（partial_node 现已是前缀 [..partial_at]）——它在本次请求路径上
            if inc_ref:
                partial_node.ref_count += 1
            self._touch(partial_node)
            if idx < len(seq):
                self._attach(partial_node, seq[idx:], inc_ref)
                new_nodes += 1
            return split_at, new_nodes

        split_at: int | None = None
        child = node.children.get(seq[idx])
        if child is None:
            self._attach(node, seq[idx:], inc_ref)
            return None, 1

        # 阶段 B：部分匹配 → 分裂
        seg = child.tokens
        common = 0
        limit = min(len(seg), len(seq) - idx)
        while common < limit and seg[common] == seq[idx + common]:
            common += 1
        if common == 0:  # 不可能：child 的键就是 seq[idx]
            raise RadixCacheError(
                f"invariant violated: child {child.node_id} keyed by "
                f"{seq[idx]} but its first token differs"
            )
        split_at = idx + common
        self._split_node(child, common)
        new_nodes += 1
        if inc_ref:
            child.ref_count += 1
        self._touch(child)
        idx += common

        if idx < len(seq):
            self._attach(child, seq[idx:], inc_ref)
            new_nodes += 1
        return split_at, new_nodes

    def _split_node(self, node: RadixNode, common: int) -> RadixNode:
        """把 node 在第 common 个 token 处切开：node 变前缀，尾段搬到新节点。

        **关键**：尾段节点必须继承 node 的**全部子节点**并把它们的 parent 改过来。
        漏掉这一步，之前分裂出来的兄弟分支会整支从树上脱落（在还持有 registry、
        也就是 ``_nodes`` 的情况下会立刻被 ``_check_invariants`` 抓到）。
        """
        tail_tokens = node.tokens[common:]
        continuation = RadixNode(
            node_id=self._next_id,
            tokens=tail_tokens,
            parent=node,
            children=dict(node.children),  # ← 必须拷贝，否则兄弟分支丢失
            ref_count=node.ref_count,
            last_access=node.last_access,
        )
        self._next_id += 1
        for grandchild in continuation.children.values():
            grandchild.parent = continuation
        node.tokens = node.tokens[:common]
        node.children = {tail_tokens[0]: continuation}
        self._nodes[continuation.node_id] = continuation
        # token 总数不变：只是把同一段 token 切成两半
        return continuation

    def _attach(self, parent: RadixNode, tokens: tuple[int, ...], inc_ref: bool) -> RadixNode:
        """在 parent 下挂一个持有 tokens 的新叶子节点。"""
        node = RadixNode(
            node_id=self._next_id,
            tokens=tokens,
            parent=parent,
            ref_count=1 if inc_ref else 0,
            last_access=0,
        )
        self._next_id += 1
        parent.children[tokens[0]] = node
        self._nodes[node.node_id] = node
        self._tokens += len(tokens)
        self._touch(node)
        return node

    # ---- 释放 ----

    def release(self, tokens: Sequence[int]) -> int:
        """引用计数递减，返回被递减的节点数。

        要求序列在树中**完整存在**（按节点边界走通的路径），否则抛错——这样
        「释放一个从没插入过的前缀」不会被静默吞掉。归零的节点不删除、不合并，
        只是变成可逐出的叶子（见模块 docstring 的差异说明）。
        """
        seq = tuple(tokens)
        if not seq:
            return 0
        path: list[RadixNode] = []
        node = self._root
        idx = 0
        while idx < len(seq):
            child = node.children.get(seq[idx])
            if child is None:
                raise RadixCacheError(f"unknown prefix: no node for token {seq[idx]}")
            seg = child.tokens
            if seq[idx : idx + len(seg)] != seg:
                raise RadixCacheError(
                    f"unknown prefix: token mismatch at position {idx} "
                    f"(tree has {seg}, request has "
                    f"{seq[idx : idx + len(seg)]})"
                )
            path.append(child)
            node = child
            idx += len(seg)

        # 先整体校验再统一扣减，避免「前几个已扣、后几个报错」的半截状态
        for each in path:
            if each.ref_count <= 0:
                raise RadixCacheError(
                    f"ref count underflow on node {each.node_id} "
                    f"(tokens={each.tokens[:4]}, ref_count={each.ref_count})"
                )
        for each in path:
            each.ref_count -= 1
            self._touch(each)
        self._check_invariants()
        return len(path)

    # ---- 逐出 ----

    def evict_lru(self, need_tokens: int = 0) -> int:
        """按 LRU 逐出，直到 ``num_cached_tokens <= max_tokens - need_tokens``。

        返回被逐出的 token 数。一个可逐出的节点都没有时抛 ``RadixCacheError``
        （「缓存满了但全被引用」是调用方的错误，不该静默超预算）。
        """
        if need_tokens < 0:
            raise ValueError(f"need_tokens must be >= 0, got {need_tokens}")
        return self._evict_until(self.max_tokens - need_tokens)

    def _evict_until(self, budget: int, exclude: set[int] | frozenset[int] = frozenset()) -> int:
        evicted = 0
        while self._tokens > budget:
            victim = self._lru_evictable_leaf(exclude)
            if victim is None:
                raise RadixCacheError(
                    f"cannot evict: {self._tokens} tokens cached, need <= {budget}, "
                    f"but no unreferenced leaf node is left"
                )
            self._remove_node(victim)
            evicted += len(victim.tokens)
        return evicted

    def _evictable_tokens(self, exclude: set[int] | frozenset[int] = frozenset()) -> int:
        return sum(
            len(node.tokens)
            for node in self._nodes.values()
            if self._is_evictable(node) and node.node_id not in exclude
        )

    def _is_evictable(self, node: RadixNode) -> bool:
        # 内部节点永不可逐出：砍掉它等于让子分支的前缀凭空消失
        return node is not self._root and node.ref_count == 0 and not node.children

    def _lru_evictable_leaf(self, exclude: set[int] | frozenset[int]) -> RadixNode | None:
        victim: RadixNode | None = None
        for node in self._nodes.values():
            if node.node_id in exclude or not self._is_evictable(node):
                continue
            if victim is None or node.last_access < victim.last_access:
                victim = node
        return victim

    def _remove_node(self, node: RadixNode) -> None:
        parent = node.parent
        if parent is None:
            raise RadixCacheError("invariant violated: trying to remove the root")
        key = node.tokens[0]
        if parent.children.get(key) is not node:
            raise RadixCacheError(
                f"invariant violated: node {node.node_id} is not linked from its "
                f"parent under key {key}"
            )
        del parent.children[key]
        del self._nodes[node.node_id]
        self._tokens -= len(node.tokens)
        node.parent = None

    # ---- 内部工具 ----

    def _touch(self, node: RadixNode) -> None:
        self._tick += 1
        node.last_access = self._tick

    def _check_invariants(self) -> None:
        """逐条核对结构不变量；任何一条不成立就抛错，不静默继续。

        1) 根节点没有 parent、tokens 为空、引用计数恒为 0；
        2) 非根节点 tokens 非空，且 children 的键 == 子节点 tokens[0]；
        3) 子节点的 parent 必须指回自己；
        4) 引用计数不为负；
        5) 从根可达的节点集合 == 注册表 ``_nodes``（抓「分裂时丢子节点」这类错误）；
        6) 计数 ``_tokens`` == 所有节点 token 长度之和；节点数 == len(_nodes)。
        """
        root = self._root
        if root.parent is not None or root.tokens or root.ref_count != 0:
            raise RadixCacheError("invariant violated: root node is not a clean root")

        reachable: set[int] = set()
        total = 0
        stack = [root]
        while stack:
            node = stack.pop()
            if node.node_id in reachable:
                raise RadixCacheError(
                    f"invariant violated: node {node.node_id} reachable twice"
                )
            reachable.add(node.node_id)
            if node is not root:
                if not node.tokens:
                    raise RadixCacheError(
                        f"invariant violated: non-root node {node.node_id} has empty tokens"
                    )
                if node.ref_count < 0:
                    raise RadixCacheError(
                        f"invariant violated: node {node.node_id} has "
                        f"ref_count={node.ref_count}"
                    )
            total += len(node.tokens)
            for key, child in node.children.items():
                if child.parent is not node:
                    raise RadixCacheError(
                        f"invariant violated: node {child.node_id} has parent "
                        f"{child.parent.node_id if child.parent else None}, "
                        f"expected {node.node_id}"
                    )
                if not child.tokens or key != child.tokens[0]:
                    raise RadixCacheError(
                        f"invariant violated: child keyed by {key} but its first "
                        f"token is {child.tokens[:1]} (node {child.node_id})"
                    )
                stack.append(child)

        if reachable != set(self._nodes):
            orphans = set(self._nodes) - reachable
            raise RadixCacheError(
                f"invariant violated: {len(orphans)} node(s) unreachable from root: "
                f"{sorted(orphans)}"
            )
        if total != self._tokens:
            raise RadixCacheError(
                f"invariant violated: token counter {self._tokens} != sum of node "
                f"tokens {total}"
            )
        if total > self.max_tokens:
            raise RadixCacheError(
                f"invariant violated: {total} tokens cached exceeds "
                f"max_tokens={self.max_tokens}"
            )
