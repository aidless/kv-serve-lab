"""TP / PP 通信成本模型（解析下界，纯 CPU，零第三方依赖）。

## 这个模块回答什么

JD 里「熟悉并行策略，如模型并行、流水线并行，了解 NVLINK、GPU 通信」这一条，
在 `kv-serve-lab` 里原本是空的：`kvcalc` 只会按 TP 切 KV 与权重，**从不计算切分
之后要付多少通信代价**。切得越细，权重越省、通信越贵——不把这一项算出来，
「TP=8 一定比 TP=1 好」这种结论就是凭空来的。

## 模型（全部是下界，不是实测）

张量并行的一次 AllReduce，用环形算法时每个 rank 的发送量：

    bytes_per_rank = 2 × (N−1)/N × M        （M 是要归约的 tensor 字节数）

推导：reduce-scatter 阶段每个 rank 发 (N−1)/N × M，all-gather 阶段再发一次，
两阶段相加即上式。N=1 时为 0（没有通信）。

每层的通信量按 Megatron-LM 的切分方式取**两次** AllReduce：

    attention 的输出投影（row-parallel → 需要 all-reduce）
    MLP 的 down_proj（同上）
    M = batch × seq_len × hidden_size × param_bytes

于是每步每卡的通信时间（下界）：

    t = Σ_layers Σ_2 [ 2×(N−1)/N × M / (bandwidth × 1e9) + latency ]

**这不是实测**：它没有建模分层（NVLink 域内 vs 跨节点 RDMA）、没有建模
通信与计算的重叠（overlap 能把这一段藏进计算里）、也没建模 NCCL 的
chunking/协议开销。所以任何用它算出来的数只能当**下界**引用。

流水线并行的气泡比例（GPipe 式 1F1B 之前的最朴素排布）：

    bubble_ratio = (P − 1) / (M + P − 1)      P=阶段数，M=micro-batch 数

## 链路预设

`LINKS` 里的带宽/延迟全部是**厂商标称值（nominal）**，未经本机实测；
测试只断言相对关系与手算值，不断言绝对性能。
"""

from __future__ import annotations

import math

from kv_serve_lab.kvcalc import ModelShape
from kv_serve_lab.pdsim import LINKS, LinkProfile

__all__ = [
    "LINKS",
    "LinkProfile",
    "allreduce_time_sec",
    "kv_transfer_bytes",
    "pipeline_bubble_ratio",
    "ring_allreduce_bytes",
    "step_allreduce_tensor_bytes",
    "step_comm_time_sec",
]


def _positive_int(value: int, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be >= 1")
    return value


def ring_allreduce_bytes(n_ranks: int, tensor_bytes: int) -> int:
    """环形 AllReduce 下每个 rank 的发送字节数：`2 × (N−1)/N × M`，向上取整。

    取整方向选 **ceil**：通信是按包发的，少算一个字节就是在低估成本；
    宁可略保守也不要给出一个「跑不到」的速度。
    """
    _positive_int(n_ranks, "n_ranks")
    _positive_int(tensor_bytes, "tensor_bytes")
    if n_ranks == 1:
        return 0
    return math.ceil(2 * (n_ranks - 1) * tensor_bytes / n_ranks)


def allreduce_time_sec(n_ranks: int, tensor_bytes: int, link: LinkProfile) -> float:
    """一次 AllReduce 的**下界**耗时 = 每 rank 字节 / 带宽 + 一次链路延迟。

    `latency` 只算一次（每 rank 各一次握手被并行掉）；真实 NCCL 的延迟随
    消息数线性增长，这里不做那个建模——所以它是下界。
    """
    nbytes = ring_allreduce_bytes(n_ranks, tensor_bytes)
    if nbytes == 0:
        return 0.0
    return nbytes / (link.bandwidth_gb_s * 1e9) + link.latency_us * 1e-6


def pipeline_bubble_ratio(num_stages: int, micro_batches: int) -> float:
    """流水线气泡占空比 `(P−1)/(M+P−1)`；M 越大越接近 0，但永远不为 0。"""
    _positive_int(num_stages, "num_stages")
    _positive_int(micro_batches, "micro_batches")
    return (num_stages - 1) / (micro_batches + num_stages - 1)


def step_allreduce_tensor_bytes(
    shape: ModelShape,
    batch: int,
    seq_len: int,
    param_bytes: int = 2,
) -> int:
    """每层每次 AllReduce 要归约的激活 tensor 字节数：`batch × seq × hidden × bytes`。

    `hidden` 必须来自 `shape.hidden_size`，**不能**用
    `num_attention_heads × head_dim` 顶替：Qwen3-4B 的 hidden 是 2560，
    而 32 头 × 128 = 4096，两者不等（差的正是 GQA 里 q_proj 的放大）。
    """
    _positive_int(batch, "batch")
    _positive_int(seq_len, "seq_len")
    _positive_int(param_bytes, "param_bytes")
    hidden = getattr(shape, "hidden_size", 0)
    if not isinstance(hidden, int) or hidden <= 0:
        raise ValueError(
            "ModelShape.hidden_size is unset (0). Pass hidden_size when constructing "
            "the shape (ModelShape.from_hf_config fills it), or comm cannot size the "
            "collective — refusing to fall back to heads × head_dim."
        )
    return batch * seq_len * hidden * param_bytes


def step_comm_time_sec(
    shape: ModelShape,
    batch: int,
    seq_len: int,
    tp_size: int,
    link: LinkProfile,
    param_bytes: int = 2,
    allreduces_per_layer: int = 2,
) -> float:
    """每步每卡的 TP 通信**下界**耗时（跨全部层）。

    `allreduces_per_layer` 默认 2（attention 输出投影 + MLP down_proj，Megatron 切法）。
    该值可改但必须显式给——不同并行切法次数不同，写死会让结论不可复现。
    """
    _positive_int(tp_size, "tp_size")
    _positive_int(allreduces_per_layer, "allreduces_per_layer")
    tensor_bytes = step_allreduce_tensor_bytes(shape, batch, seq_len, param_bytes)
    per_ar = allreduce_time_sec(tp_size, tensor_bytes, link)
    return shape.num_layers * allreduces_per_layer * per_ar


def kv_transfer_bytes(shape: ModelShape, prompt_len: int, dtype: str) -> int:
    """把一个请求的 KV cache 送到另一个 pool 需要的字节数（PD 分离的成本项）。"""
    _positive_int(prompt_len, "prompt_len")
    per_token = shape.kv_bytes_per_token(dtype)
    return per_token * prompt_len
