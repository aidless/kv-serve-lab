"""PD 分离（prefill / decode disaggregation）调度模拟器。

## 为什么要这个模块

`kv-serve-lab` 原有的 `schedsim` 模拟的是 vLLM v1 那种「统一 token 预算、
不分 prefill/decode 阶段」的调度器——prefill 的 chunk 和 decode 的 token
抢同一个预算池，所以新请求一进来就会**拖慢正在 decode 的请求**。

工业界近两年的主线恰好是把这两件事拆开，本模块把这条主线做成可跑的模型：

| 论文 | 编号 | 本模块对应什么 |
|---|---|---|
| DistServe (OSDI'24) | arXiv:2401.09670 | 两个 pool 分开配卡；以 goodput 而非吞吐作目标 |
| Sarathi-Serve | arXiv:2403.02310 | chunked prefill 把长 prompt 切成块，stall-free |
| TaiChi | arXiv:2508.01989 | 聚合/分离各有最优 SLO 区间；本模块 `hybrid` 做路由 |
| PPD (ICML'26) | arXiv:2603.13358 | 按 prompt 长度路由到不同节点 |

**分工**：论文给结论与机制，本模块给**解析成本模型下的可复算实现**。本模块
输出的任何数字都是**合成参数下的模拟结果**，不是真实 GPU 性能。

## 时间模型（四个常数都是输入，不是拟合值）

    prefill 步耗时 = step_overhead + chunk_tokens × t_prefill_token
    decode  步耗时 = step_overhead + active_seqs × t_decode_token
    KV 传输耗时   = latency_us × 1e-6 + kv_bytes / (bandwidth_gb_s × 1e9)
    kv_bytes      = prompt_len × kv_bytes_per_token

一个「步」内各 worker **同步推进**（lockstep）：本步墙钟 = 各 worker 本步耗时的
最大值，跑得快的 worker 在该步内空转。真实系统里 TP 组内也是同步的，故这一
假设与 vLLM / sglang 的 TP 同步语义一致；但它**不是**异步流水线模型。

## 首 token 的归属

- **聚合模式**：prefill 的**最后一步**同时采样出首个输出 token（承接 `schedsim`
  的约定，这也是 vLLM `serve.py:656` 里 TPOT 分母为 `output_len - 1` 的物理来源）。
- **分离模式**：prefill worker 只算 prompt；首 token 由 decode worker 接手后的
  **第一步**产出。

同一步内一个请求**至多推进一个 token**，跨 worker 也不会重复计数（用 `step_id`
显式去重）。

## 五条不变量（测试逐条钉死）

1. **守恒**：每个请求要么完成、要么被记为未完成；完成者
   `computed_prompt == prompt_len` 且 `produced == output_len`。
2. **单请求解析解**：1 prefill + 1 decode worker 时 TTFT 可由公式手算（见测试）。
3. **零成本退化**：prefill 免费（`t_prefill_token_sec == 0`）且链路零延迟时，
   聚合与分离的 goodput 相等——分离的代价全部来自这两项。
4. **带宽单调**：链路带宽上升，goodput 不得下降。
5. **链路记账**：所有请求的 `transfer_sec` 之和 == 链路上串行传输的总占用。

## 非目标

不做 GPU kernel、不改 vLLM/sglang、不建模 KV 量化、**不声称任何真实硬件性能**。
`LINKS` 里的带宽全部是厂商标称值（nominal），未经本机实测。
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

_EPS = 1e-12

MODE_AGGREGATED = "aggregated"
MODE_DISAGGREGATED = "disaggregated"
MODE_HYBRID = "hybrid"
_VALID_MODES = (MODE_AGGREGATED, MODE_DISAGGREGATED, MODE_HYBRID)

ROUTE_AGGREGATED = "aggregated"
ROUTE_DISAGGREGATED = "disaggregated"


@dataclass(frozen=True)
class LinkProfile:
    """prefill → decode 的 KV 传输链路。

    `bandwidth_gb_s` 用**十进制 GB/s**（1e9 B/s），与厂商标注口径一致。
    预设值全是**标称值**：数据手册理论峰值，未经本机实测。
    """

    name: str
    bandwidth_gb_s: float
    latency_us: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("link name must be a non-empty string")
        if not math.isfinite(self.bandwidth_gb_s) or self.bandwidth_gb_s <= 0:
            raise ValueError("bandwidth_gb_s must be finite and > 0")
        if not math.isfinite(self.latency_us) or self.latency_us < 0:
            raise ValueError("latency_us must be finite and >= 0")

    def transfer_sec(self, nbytes: int) -> float:
        """传 `nbytes` 字节的墙钟耗时 = 固定延迟 + 串行传输时间。"""
        if not isinstance(nbytes, int) or isinstance(nbytes, bool):
            raise TypeError("nbytes must be an integer")
        if nbytes < 0:
            raise ValueError("nbytes must be >= 0")
        return self.latency_us * 1e-6 + nbytes / (self.bandwidth_gb_s * 1e9)


# 标称链路预设。数字是厂商标称值，**不是**本机实测；测试只能断言相对关系。
LINKS: dict[str, LinkProfile] = {
    # NVLink 4（H100 SXM）：单卡 900 GB/s 双向，此处按单向可用取保守值。
    "nvlink4": LinkProfile("nvlink4", bandwidth_gb_s=450.0, latency_us=2.0),
    # PCIe 4.0 x16：理论 64 GB/s 双向，实用单向约 25 GB/s。
    "pcie4_x16": LinkProfile("pcie4_x16", bandwidth_gb_s=25.0, latency_us=8.0),
    # RDMA 400 Gb/s = 50 GB/s 线速，扣协议开销按 40 GB/s 估。
    "rdma_400g": LinkProfile("rdma_400g", bandwidth_gb_s=40.0, latency_us=12.0),
}


@dataclass(frozen=True)
class PhaseProfile:
    """单 worker（一张卡）上的相成本。时间常数是**输入**，不是拟合结果。"""

    step_overhead_sec: float = 0.004
    t_prefill_token_sec: float = 0.00008
    t_decode_token_sec: float = 0.00035
    kv_bytes_per_token: int = 147_456

    def __post_init__(self) -> None:
        for name in ("step_overhead_sec", "t_prefill_token_sec", "t_decode_token_sec"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and >= 0")
        if self.step_overhead_sec <= 0:
            raise ValueError("step_overhead_sec must be > 0 (every step costs something)")
        if not isinstance(self.kv_bytes_per_token, int) or isinstance(self.kv_bytes_per_token, bool):
            raise TypeError("kv_bytes_per_token must be an integer")
        if self.kv_bytes_per_token < 0:
            raise ValueError("kv_bytes_per_token must be >= 0")


@dataclass(frozen=True)
class Slo:
    """服务等级目标：goodput 按 TTFT 与 TPOT **同时满足**计。"""

    ttft_sec: float
    tpot_sec: float

    def __post_init__(self) -> None:
        for name in ("ttft_sec", "tpot_sec"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and > 0")


@dataclass(frozen=True)
class PdRequest:
    req_id: str
    prompt_len: int
    output_len: int
    arrival_sec: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.req_id, str) or not self.req_id:
            raise ValueError("req_id must be a non-empty string")
        for name in ("prompt_len", "output_len"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{self.req_id}: {name} must be an integer")
            if value < 1:
                raise ValueError(f"{self.req_id}: {name} must be >= 1")
        if not math.isfinite(self.arrival_sec) or self.arrival_sec < 0:
            raise ValueError(f"{self.req_id}: arrival_sec must be finite and >= 0")


@dataclass(frozen=True)
class PdConfig:
    """部署形态配置。

    `hybrid_threshold_tokens` 只在 `mode="hybrid"` 时使用：prompt 长度 **>=** 阈值的
    请求走分离路径，其余走聚合 worker。阈值必须由调用方显式给——写成魔法常数
    会让「为什么这么分」不可复现（TaiChi 的 latency shifting 就是这个阈值）。
    """

    mode: str
    prefill_workers: int = 1
    decode_workers: int = 1
    aggregated_workers: int = 1
    max_seqs_per_worker: int = 8
    max_batched_tokens: int = 512
    hybrid_threshold_tokens: int | None = None

    def __post_init__(self) -> None:
        if self.mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {_VALID_MODES}, got {self.mode!r}")
        for name in (
            "prefill_workers",
            "decode_workers",
            "aggregated_workers",
            "max_seqs_per_worker",
            "max_batched_tokens",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer")
            if value < 1:
                raise ValueError(f"{name} must be >= 1")
        if self.mode == MODE_HYBRID:
            if self.hybrid_threshold_tokens is None:
                raise ValueError(
                    "hybrid mode requires hybrid_threshold_tokens (no magic length)"
                )
            if not isinstance(self.hybrid_threshold_tokens, int) or isinstance(
                self.hybrid_threshold_tokens, bool
            ):
                raise ValueError("hybrid_threshold_tokens must be an integer")
            if self.hybrid_threshold_tokens < 1:
                raise ValueError("hybrid_threshold_tokens must be >= 1")
        elif self.hybrid_threshold_tokens is not None:
            raise ValueError("hybrid_threshold_tokens is only meaningful for mode='hybrid'")


@dataclass(frozen=True)
class RequestTiming:
    """单个请求的结果。时刻是绝对秒；未完成的请求时间字段为 None。"""

    req_id: str
    arrival_sec: float
    ttft_sec: float | None
    tpot_sec: float | None
    finish_sec: float | None
    transfer_sec: float
    route: str
    met_ttft: bool
    met_tpot: bool

    @property
    def completed(self) -> bool:
        return self.finish_sec is not None

    @property
    def met_slo(self) -> bool:
        """goodput 口径：TTFT 与 TPOT **同时**满足。"""
        return self.completed and self.met_ttft and self.met_tpot


@dataclass(frozen=True)
class PdMetrics:
    """整体读数。`goodput_ratio` 的分母是**提交的请求数**（含未完成者）。"""

    wall_sec: float
    submitted: int
    completed: int
    goodput: int
    goodput_ratio: float
    throughput_req_per_sec: float
    p50_ttft_sec: float | None
    p95_ttft_sec: float | None
    p50_tpot_sec: float | None
    p95_tpot_sec: float | None
    prefill_util: float
    decode_util: float
    transfer_busy_sec: float
    steps: int

    def as_row(self) -> dict[str, float | int | None]:
        """便于打印成一行的字典（键名与 README 表格一致）。"""
        return {
            "wall_sec": self.wall_sec,
            "submitted": self.submitted,
            "completed": self.completed,
            "goodput": self.goodput,
            "goodput_ratio": self.goodput_ratio,
            "throughput_req_per_sec": self.throughput_req_per_sec,
            "p50_ttft_sec": self.p50_ttft_sec,
            "p95_ttft_sec": self.p95_ttft_sec,
            "p50_tpot_sec": self.p50_tpot_sec,
            "p95_tpot_sec": self.p95_tpot_sec,
            "transfer_busy_sec": self.transfer_busy_sec,
            "steps": self.steps,
        }


@dataclass(frozen=True)
class PdResult:
    timings: dict[str, RequestTiming]
    metrics: PdMetrics

    def goodput_ids(self) -> list[str]:
        return [k for k, v in self.timings.items() if v.met_slo]


@dataclass
class _Seq:
    """模拟内部的请求状态机。字段全部显式，不用动态属性（便于断言与调试）。"""

    req: PdRequest
    route: str = ROUTE_AGGREGATED
    computed: int = 0
    produced: int = 0
    admitted_at: float = 0.0
    first_token_at: float | None = None
    ready_at: float = 0.0          # 分离模式：KV 传完、可被 decode worker 接手的时刻
    transfer_sec: float = 0.0
    transferred: bool = False
    prefill_done_at: float | None = None   # 分离模式：prefill 池算完 prompt 的时刻
    done_at: float | None = None
    planned_take: int = 0
    last_step: int = -1            # 本请求最后一次推进 token 的步号（防同一步重复计数）

    @property
    def prefilled(self) -> bool:
        return self.computed >= self.req.prompt_len

    @property
    def finished(self) -> bool:
        return self.done_at is not None


class _Worker:
    """一个 worker（一张卡）的运行态。"""

    __slots__ = ("active", "busy_sec", "kind", "steps")

    def __init__(self, kind: str) -> None:
        self.kind = kind            # "mixed" | "prefill" | "decode"
        self.active: list[_Seq] = []
        self.busy_sec = 0.0
        self.steps = 0


def _percentile(values: Sequence[float], q: float) -> float | None:
    """线性插值分位数（numpy 默认口径）；空序列返回 None。"""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def _plan(
    worker: _Worker,
    now: float,
    cfg: PdConfig,
    queue: list[_Seq],
) -> tuple[int, int, list[_Seq]]:
    """规划本步：`(prefill_tokens, decode_tokens, 新接纳)`。

    纯规划、不改状态——这样各 worker 的耗时都能在状态推进前算出来，取最大值
    作为本步墙钟（lockstep）。预算口径对齐 vLLM 的 `max_num_batched_tokens`：
    decode 每个请求吃 1，剩下的才给 prefill chunk。
    """
    decode_seqs = [s for s in worker.active if s.prefilled and not s.finished]
    decode_tokens = len(decode_seqs)
    budget = cfg.max_batched_tokens - decode_tokens

    admitted: list[_Seq] = []
    while budget > 0 and len(worker.active) + len(admitted) < cfg.max_seqs_per_worker:
        candidate = next(
            (
                s
                for s in queue
                if s.req.arrival_sec <= now + _EPS
                and (worker.kind != "decode" or s.ready_at <= now + _EPS)
            ),
            None,
        )
        if candidate is None:
            break
        queue.remove(candidate)
        admitted.append(candidate)
        if candidate.prefilled:
            # 分离模式：decode worker 接手的请求 prompt 已算完，本步即产 1 token
            decode_tokens += 1
            budget -= 1

    prefill_budget = max(0, budget)
    prefill_tokens = 0
    for s in list(worker.active) + admitted:
        if prefill_budget <= 0:
            break
        need = s.req.prompt_len - s.computed
        if need <= 0:
            continue
        take = min(need, prefill_budget)
        s.planned_take = take
        prefill_tokens += take
        prefill_budget -= take

    return prefill_tokens, decode_tokens, admitted


def _step_seconds(prefill_tokens: int, decode_tokens: int, phase: PhaseProfile) -> float:
    if prefill_tokens == 0 and decode_tokens == 0:
        return 0.0
    return (
        phase.step_overhead_sec
        + prefill_tokens * phase.t_prefill_token_sec
        + decode_tokens * phase.t_decode_token_sec
    )




def _run_pool(
    workers: list[_Worker],
    jobs: list[tuple[_Seq, float]],
    phase: PhaseProfile,
    config: PdConfig,
    kind: str,
    max_steps: int,
) -> float:
    """跑一个「池子」，返回该池的收尾时刻。

    `kind`：
    - `mixed`   prefill 与 decode 同卡（聚合形态）
    - `prefill` 只算 prompt，算完就离开池子
    - `decode`  只产输出 token，进来时 prompt 已经算完

    **池内各 worker 共享一个时钟**（同一 TP 组本来就是同步的）；**不同池子之间
    互不等待**。这一条是这个模块的核心：PD 分离的全部收益来自「decode 池不再
    被 prefill 的长步拖住」，如果让两个池子一起取最大步长，收益会被直接抹掉。
    """
    queue = list(jobs)
    now = 0.0
    steps = 0

    while any(not _pool_done(s, kind) for s, _ in jobs):
        steps += 1
        if steps > max_steps:
            unfinished = sum(1 for s, _ in jobs if not _pool_done(s, kind))
            raise RuntimeError(
                f"no progress after {max_steps} steps (deadlock guard); "
                f"{unfinished} request(s) unfinished in {kind} pool"
            )

        plans: list[tuple[_Worker, int, int, list[_Seq]]] = []
        for w in workers:
            pre_tok, dec_tok, admitted = _plan_jobs(w, now, config, queue, kind)
            plans.append((w, pre_tok, dec_tok, admitted))

        per_worker = [(w, _step_seconds(p, d, phase)) for w, p, d, _a in plans]
        duration = max((sec for _w, sec in per_worker), default=0.0)
        if duration <= 0:
            # 池内没人有活干：把时钟推到下一个可接纳时刻（不能用 now+小步长取 min，
            # 否则一次 0.1 ms 的等待会被拆成上百个空步）
            future = [rt for s, rt in queue if rt > now + _EPS and not _pool_done(s, kind)]
            if not future:
                raise RuntimeError("deadlock: no worker work and no future arrival in pool")
            now = min(future) + _EPS
            continue

        end = now + duration
        for worker, sec in per_worker:
            if sec > 0:
                worker.busy_sec += sec
                worker.steps += 1

        for worker, _pre, _dec, admitted in plans:
            for s in admitted:
                worker.active.append(s)
                s.admitted_at = end
            for s in list(worker.active):
                if s.planned_take <= 0:
                    continue
                s.computed += s.planned_take
                s.planned_take = 0
                if s.prefilled:
                    s.prefill_done_at = end
                    if kind == "mixed":
                        _emit_token(s, end, steps)
            if kind == "prefill":
                for s in list(worker.active):
                    if s.prefilled:
                        worker.active.remove(s)
                continue
            for s in list(worker.active):
                if not s.prefilled or s.last_step == steps:
                    continue
                _emit_token(s, end, steps)
                if s.produced >= s.req.output_len:
                    s.done_at = end
                    worker.active.remove(s)

        now = end

    return now


def _pool_done(s: _Seq, kind: str) -> bool:
    """某个请求在某个池子里是否已经不用再管了。"""
    if kind == "prefill":
        return s.prefilled
    return s.finished


def _plan_jobs(
    worker: _Worker,
    now: float,
    cfg: PdConfig,
    queue: list[tuple[_Seq, float]],
    kind: str,
) -> tuple[int, int, list[_Seq]]:
    """规划本 worker 本步：`(prefill_tokens, decode_tokens, 新接纳)`。"""
    decode_seqs = (
        [s for s in worker.active if s.prefilled and not s.finished]
        if kind != "prefill"
        else []
    )
    decode_tokens = len(decode_seqs)
    budget = cfg.max_batched_tokens - decode_tokens

    admitted: list[_Seq] = []
    while budget > 0 and len(worker.active) + len(admitted) < cfg.max_seqs_per_worker:
        candidate = next(
            (
                (s, ready)
                for s, ready in queue
                if ready <= now + _EPS and not _pool_done(s, kind)
            ),
            None,
        )
        if candidate is None:
            break
        seq, ready = candidate
        queue.remove((seq, ready))
        admitted.append(seq)
        if seq.prefilled:
            # decode 池：prompt 已算完，本步直接产 1 个 token
            decode_tokens += 1
            budget -= 1

    prefill_budget = max(0, budget)
    prefill_tokens = 0
    for s in list(worker.active) + admitted:
        if prefill_budget <= 0:
            break
        need = s.req.prompt_len - s.computed
        if need <= 0:
            continue
        take = min(need, prefill_budget)
        s.planned_take = take
        prefill_tokens += take
        prefill_budget -= take

    return prefill_tokens, decode_tokens, admitted


def simulate(
    requests: Iterable[PdRequest],
    config: PdConfig,
    link: LinkProfile,
    phase: PhaseProfile,
    slo: Slo,
    max_steps: int = 200_000,
) -> PdResult:
    """跑一次 PD 分离模拟。

    `PdResult.timings` 覆盖**全部提交的请求**（未完成者时间字段为 None，
    其 `met_slo` 为 False），所以 `goodput_ratio` 的分母不会悄悄变小。
    """
    reqs = list(requests)
    if not reqs:
        raise ValueError("need at least one request")
    seen: set[str] = set()
    for r in reqs:
        if r.req_id in seen:
            raise ValueError(f"duplicate req_id: {r.req_id}")
        seen.add(r.req_id)

    seqs: dict[str, _Seq] = {}
    agg_seqs: list[_Seq] = []
    split_seqs: list[_Seq] = []

    threshold = config.hybrid_threshold_tokens
    for r in sorted(reqs, key=lambda x: (x.arrival_sec, x.req_id)):
        s = _Seq(req=r)
        seqs[r.req_id] = s
        if config.mode == MODE_AGGREGATED:
            s.route = ROUTE_AGGREGATED
            agg_seqs.append(s)
        elif config.mode == MODE_DISAGGREGATED or threshold is not None and r.prompt_len >= threshold:
            s.route = ROUTE_DISAGGREGATED
            split_seqs.append(s)
        else:
            s.route = ROUTE_AGGREGATED
            agg_seqs.append(s)

    agg_workers = [
        _Worker("mixed")
        for _ in range(config.aggregated_workers if config.mode != MODE_DISAGGREGATED else 0)
    ]
    prefill_workers = [
        _Worker("prefill")
        for _ in range(config.prefill_workers if config.mode != MODE_AGGREGATED else 0)
    ]
    decode_workers = [
        _Worker("decode")
        for _ in range(config.decode_workers if config.mode != MODE_AGGREGATED else 0)
    ]
    if not (agg_workers or (prefill_workers and decode_workers)):
        raise ValueError("configuration leaves no usable worker pool")

    wall = 0.0

    # 聚合池：prefill 与 decode 抢同一批卡
    if agg_workers and agg_seqs:
        wall = max(
            wall,
            _run_pool(
                agg_workers,
                [(s, s.req.arrival_sec) for s in agg_seqs],
                phase,
                config,
                "mixed",
                max_steps,
            ),
        )

    # 分离路径：prefill 池 → 链路 → decode 池，两个池各跑各的时钟
    if split_seqs and prefill_workers and decode_workers:
        wall = max(
            wall,
            _run_pool(
                prefill_workers,
                [(s, s.req.arrival_sec) for s in split_seqs],
                phase,
                config,
                "prefill",
                max_steps,
            ),
        )
        # KV 传输串行：按 prefill 完成时刻排队，链路一次只服务一个
        link_free = 0.0
        for s in sorted(split_seqs, key=lambda x: (x.prefill_done_at or 0.0, x.req.req_id)):
            s.transfer_sec = link.transfer_sec(s.req.prompt_len * phase.kv_bytes_per_token)
            start = max(s.prefill_done_at or 0.0, link_free)
            link_free = start + s.transfer_sec
            s.ready_at = link_free
            s.transferred = True
        wall = max(
            wall,
            _run_pool(
                decode_workers,
                [(s, s.ready_at) for s in split_seqs],
                phase,
                config,
                "decode",
                max_steps,
            ),
        )

    timings: dict[str, RequestTiming] = {}
    for rid, s in seqs.items():
        ttft = s.first_token_at
        tpot: float | None = None
        if ttft is not None and s.done_at is not None and s.req.output_len > 1:
            tpot = (s.done_at - ttft) / (s.req.output_len - 1)
        timings[rid] = RequestTiming(
            req_id=rid,
            arrival_sec=s.req.arrival_sec,
            ttft_sec=ttft,
            tpot_sec=tpot,
            finish_sec=s.done_at,
            transfer_sec=s.transfer_sec,
            route=s.route,
            met_ttft=ttft is not None and ttft <= slo.ttft_sec + _EPS,
            met_tpot=tpot is not None and tpot <= slo.tpot_sec + _EPS,
        )

    ttfts = [t.ttft_sec for t in timings.values() if t.ttft_sec is not None]
    tpots = [t.tpot_sec for t in timings.values() if t.tpot_sec is not None]
    submitted = len(timings)
    completed = sum(1 for t in timings.values() if t.completed)
    goodput = sum(1 for t in timings.values() if t.met_slo)

    def _util(busy: float, n: int) -> float:
        if n == 0 or wall <= 0:
            return 0.0
        return min(1.0, busy / (wall * n))

    agg_busy = sum(w.busy_sec for w in agg_workers)
    prefill_busy = sum(w.busy_sec for w in prefill_workers)
    decode_busy = sum(w.busy_sec for w in decode_workers)

    metrics = PdMetrics(
        wall_sec=wall,
        submitted=submitted,
        completed=completed,
        goodput=goodput,
        goodput_ratio=goodput / submitted,
        throughput_req_per_sec=completed / wall if wall > 0 else 0.0,
        p50_ttft_sec=_percentile(ttfts, 0.50),
        p95_ttft_sec=_percentile(ttfts, 0.95),
        p50_tpot_sec=_percentile(tpots, 0.50),
        p95_tpot_sec=_percentile(tpots, 0.95),
        prefill_util=_util(prefill_busy if prefill_workers else agg_busy,
                           len(prefill_workers) or len(agg_workers)),
        decode_util=_util(decode_busy if decode_workers else agg_busy,
                          len(decode_workers) or len(agg_workers)),
        transfer_busy_sec=sum(t.transfer_sec for t in timings.values()),
        steps=sum(w.steps for w in agg_workers + prefill_workers + decode_workers),
    )
    return PdResult(timings=timings, metrics=metrics)


def _emit_token(s: _Seq, end: float, step_count: int) -> None:
    """给请求产出一个 token，并在首次产出时记下 TTFT。"""
    s.produced += 1
    s.last_step = step_count
    if s.first_token_at is None:
        s.first_token_at = end


def compare_modes(
    requests: Iterable[PdRequest],
    configs: dict[str, PdConfig],
    link: LinkProfile,
    phase: PhaseProfile,
    slo: Slo,
) -> dict[str, PdMetrics]:
    """同一批请求跑多种部署形态，返回各形态 metrics（goodput 对比用）。"""
    reqs = list(requests)
    return {
        name: simulate(reqs, cfg, link, phase, slo).metrics for name, cfg in configs.items()
    }
