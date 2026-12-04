"""comm 的测试：每个公式都配一组能手算的钉死值。

约定：测试里出现的带宽/延迟只用**相对关系**或与公式同源的表达式，
不断言「这块卡真能跑到 N GB/s」——那是实测才能说的话。
"""

from __future__ import annotations

import math

import pytest

from kv_serve_lab.comm import (
    LINKS,
    allreduce_time_sec,
    kv_transfer_bytes,
    pipeline_bubble_ratio,
    ring_allreduce_bytes,
    step_allreduce_tensor_bytes,
    step_comm_time_sec,
)
from kv_serve_lab.kvcalc import ModelShape

# Qwen3-4B 的真实形状（hidden 2560 ≠ 32 头 × 128 = 4096，这个差别正是本模块的坑）
QWEN3_4B = ModelShape(
    num_layers=36,
    num_attention_heads=32,
    num_kv_heads=8,
    head_dim=128,
    max_position_embeddings=40960,
    hidden_size=2560,
)


# ------------------------------------------------------------ ring AllReduce 字节


@pytest.mark.parametrize(
    ("n_ranks", "tensor_bytes", "expected"),
    [
        # 2×(N−1)/N × M 的手算：
        (4, 1024, 1536),    # 2×3/4×1024 = 1536
        (2, 1024, 1024),    # 2×1/2×1024 = 1024
        (8, 1024, 1792),    # 2×7/8×1024 = 1792
        (1, 1024, 0),       # 单卡没有通信
        (3, 10, 14),        # 2×2/3×10 = 13.33 → ceil = 14
    ],
)
def test_ring_allreduce_bytes_hand_values(n_ranks, tensor_bytes, expected):
    assert ring_allreduce_bytes(n_ranks, tensor_bytes) == expected


def test_ring_allreduce_is_monotone_in_ranks_and_tensor():
    """卡越多、tensor 越大，单卡发送量都不得减少（换个方向的物理直觉检查）。"""
    sizes = [ring_allreduce_bytes(n, 4096) for n in (1, 2, 4, 8, 16)]
    assert sizes == sorted(sizes)
    assert ring_allreduce_bytes(8, 8192) > ring_allreduce_bytes(8, 4096)


def test_ring_allreduce_never_exceeds_two_copies():
    """环形算法的上界是 2×M（N→∞ 时 2×(N−1)/N×M 趋近 2M，但永远小于它）。"""
    m = 10_000
    for n in (2, 4, 8, 64):
        assert ring_allreduce_bytes(n, m) < 2 * m


def test_ring_allreduce_rejects_bad_inputs():
    with pytest.raises(ValueError, match="n_ranks must be >= 1"):
        ring_allreduce_bytes(0, 1024)
    with pytest.raises(ValueError, match="tensor_bytes must be >= 1"):
        ring_allreduce_bytes(4, 0)
    with pytest.raises(TypeError, match="must be an integer"):
        ring_allreduce_bytes(4, 1024.0)  # type: ignore[arg-type]


# ------------------------------------------------------------------ 通信时间下界


def test_allreduce_time_is_bytes_over_bandwidth_plus_one_latency():
    link = LINKS["rdma_400g"]  # 40 GB/s 标称、12 us 标称
    per_rank = ring_allreduce_bytes(8, 100_000_000)  # 2×7/8×1e8 = 175,000,000
    expected = per_rank / (40.0 * 1e9) + 12.0 * 1e-6
    assert allreduce_time_sec(8, 100_000_000, link) == pytest.approx(expected, rel=1e-12)


def test_single_rank_allreduce_costs_nothing():
    assert allreduce_time_sec(1, 10_000_000, LINKS["pcie4_x16"]) == 0.0


def test_faster_link_is_faster():
    m = 50_000_000
    slow = allreduce_time_sec(8, m, LINKS["pcie4_x16"])
    fast = allreduce_time_sec(8, m, LINKS["nvlink4"])
    assert fast < slow


# ------------------------------------------------------------ 每步激活 tensor 字节


def test_step_tensor_bytes_uses_hidden_size_not_heads_times_head_dim():
    """8×2048×2560×2 = 83,886,080；若误用 32×128=4096 会得到 134,217,728。"""
    got = step_allreduce_tensor_bytes(QWEN3_4B, batch=8, seq_len=2048, param_bytes=2)
    assert got == 8 * 2048 * 2560 * 2 == 83_886_080
    wrong = 8 * 2048 * 32 * 128 * 2
    assert got != wrong  # 钉住「hidden ≠ heads×head_dim」这个坑


def test_step_tensor_bytes_requires_hidden_size():
    """没给 hidden_size 时必须显式报错，不许静默退化成 heads×head_dim。"""
    bare = ModelShape(36, 32, 8, 128, 40960)
    with pytest.raises(ValueError, match="hidden_size is unset"):
        step_allreduce_tensor_bytes(bare, batch=1, seq_len=1)


# --------------------------------------------------------------- 每步通信耗时


def test_step_comm_time_hand_calculation():
    """Qwen3-4B、batch=8、seq=2048、fp16，TP=8 over NVLink4：

        每 rank 字节 = ceil(2×7/8 × 83,886,080) = 146,800,640
        单次 AllReduce = 146,800,640/(450×1e9) + 2e-6
        每步 = 36 层 × 2 次 × 上式 = 72 × 上式
    """
    per_rank = math.ceil(2 * 7 * 83_886_080 / 8)
    assert per_rank == 146_800_640
    single = per_rank / (450.0 * 1e9) + 2.0 * 1e-6
    expected = 72 * single
    got = step_comm_time_sec(QWEN3_4B, 8, 2048, tp_size=8, link=LINKS["nvlink4"])
    assert got == pytest.approx(expected, rel=1e-12)


def test_more_tp_means_more_communication_cost():
    """切得越细，通信越贵——这正是「TP 越大越好」不成立的那一半原因。"""
    costs = [
        step_comm_time_sec(QWEN3_4B, 4, 1024, tp_size=n, link=LINKS["nvlink4"])
        for n in (1, 2, 4, 8)
    ]
    assert costs[0] == 0.0
    assert costs == sorted(costs)


def test_step_comm_time_sums_per_layer_allreduces():
    """layers × allreduces 是线性的：单层单次的 72 倍应等于整模型每步。"""
    one = step_comm_time_sec(
        QWEN3_4B, 2, 512, tp_size=4, link=LINKS["rdma_400g"], allreduces_per_layer=1
    )
    total = step_comm_time_sec(
        QWEN3_4B, 2, 512, tp_size=4, link=LINKS["rdma_400g"], allreduces_per_layer=2
    )
    assert total == pytest.approx(one * 2, rel=1e-12)


# ------------------------------------------------------------------- 流水线气泡


@pytest.mark.parametrize(
    ("stages", "micro", "expected"),
    [
        (4, 8, 3 / 11),   # (4−1)/(8+4−1) = 3/11 ≈ 0.2727
        (4, 1, 3 / 4),    # 每阶段只喂一个 micro-batch：气泡 75%
        (1, 5, 0.0),      # 单阶段没有流水线气泡
        (2, 2, 1 / 3),    # 1/(2+2−1)
    ],
)
def test_pipeline_bubble_ratio_hand_values(stages, micro, expected):
    assert pipeline_bubble_ratio(stages, micro) == pytest.approx(expected, rel=1e-12)


def test_pipeline_bubble_shrinks_with_more_micro_batches():
    ratios = [pipeline_bubble_ratio(8, m) for m in (1, 2, 4, 16, 64)]
    assert ratios == sorted(ratios, reverse=True)  # 单调递减
    assert all(r > 0 for r in ratios)              # 但永远不为 0


# --------------------------------------------------------------------- KV 传输


def test_kv_transfer_bytes_matches_kvcalc_per_token_figure():
    """Qwen3-4B bf16 每 token 147,456 字节（36 层 × 2 × 8 头 × 128 × 2）
    → 1024 token 的 KV 是 150,994,944 字节。"""
    assert QWEN3_4B.kv_bytes_per_token("bfloat16") == 147_456
    assert kv_transfer_bytes(QWEN3_4B, 1024, "bfloat16") == 147_456 * 1024 == 150_994_944


def test_kv_transfer_scales_with_prompt_length():
    assert kv_transfer_bytes(QWEN3_4B, 4096, "bfloat16") == 4 * kv_transfer_bytes(
        QWEN3_4B, 1024, "bfloat16"
    )
