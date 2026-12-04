"""同一批请求，三种部署形态，两档 SLO：看 goodput 谁赢。

这个例子回答一个具体问题：**PD 分离是不是无条件更好？**
答案是否定的——TaiChi（arXiv:2508.01989）的结论是两者各有最优区间，
本脚本用合成参数把这条定性结论跑出来。

跑法：

    python3 examples/pd_vs_agg.py

注意：所有数字都来自 `kv_serve_lab.pdsim` 的**解析成本模型**（三个时间常数是
脚本里写死的输入），不是任何真实 GPU 的实测性能。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kv_serve_lab.pdsim import (
    LINKS,
    MODE_AGGREGATED,
    MODE_DISAGGREGATED,
    MODE_HYBRID,
    PdConfig,
    PdRequest,
    PhaseProfile,
    Slo,
    simulate,
)

# 成本模型输入（不是拟合值，也不是实测值）
PHASE = PhaseProfile(
    step_overhead_sec=0.004,
    t_prefill_token_sec=0.00008,
    t_decode_token_sec=0.00035,
    kv_bytes_per_token=147_456,
)
LINK = LINKS["rdma_400g"]

REQUESTS = [
    PdRequest(f"r{i}", prompt_len=1024 if i % 2 else 2048, output_len=32)
    for i in range(16)
]

CONFIGS = {
    "aggregated   2 卡 pref+dec": PdConfig(
        MODE_AGGREGATED, aggregated_workers=2, max_seqs_per_worker=8, max_batched_tokens=2048
    ),
    "disaggregated 1+1 卡": PdConfig(
        MODE_DISAGGREGATED, prefill_workers=1, decode_workers=1,
        max_seqs_per_worker=8, max_batched_tokens=2048,
    ),
    "hybrid 1+1+1 卡": PdConfig(
        MODE_HYBRID, prefill_workers=1, decode_workers=1, aggregated_workers=1,
        max_seqs_per_worker=8, max_batched_tokens=2048, hybrid_threshold_tokens=2048,
    ),
}

REGIMES = {
    "A 紧 TTFT / 松 TPOT": Slo(ttft_sec=0.9, tpot_sec=0.05),
    "B 松 TTFT / 紧 TPOT": Slo(ttft_sec=5.0, tpot_sec=0.008),
}


def main() -> None:
    print("=" * 78)
    print("PD 分离 vs 聚合：同一批 16 个请求（prompt 1024/2048，output 32）")
    print("=" * 78)
    print(f"请求数 {len(REQUESTS)}   链路 {LINK.name} "
          f"({LINK.bandwidth_gb_s:.0f} GB/s 标称, {LINK.latency_us:.0f} us 标称)")
    print()

    for regime_name, slo in REGIMES.items():
        print(f"[{regime_name}]  SLO: TTFT <= {slo.ttft_sec}s, TPOT <= {slo.tpot_sec}s")
        header = f"{'形态':<26}{'goodput':>9}{'p50 TTFT':>11}{'p50 TPOT':>11}{'墙钟':>9}"
        print(header)
        print("-" * 66)
        rows = {}
        for name, cfg in CONFIGS.items():
            m = simulate(REQUESTS, cfg, LINK, PHASE, slo).metrics
            rows[name] = m
            p50_ttft = f"{m.p50_ttft_sec:.3f}" if m.p50_ttft_sec is not None else "n/a"
            p50_tpot = f"{m.p50_tpot_sec:.5f}" if m.p50_tpot_sec is not None else "n/a"
            print(
                f"{name:<26}{f'{m.goodput}/{m.submitted}':>9}"
                f"{p50_ttft:>11}{p50_tpot:>11}{m.wall_sec:>9.2f}"
            )
        print()

    print("=" * 78)
    print("读法")
    print("=" * 78)
    print("A 档：TTFT 卡得紧，分离模式要为一次跨节点 KV 传输多等一段——聚合胜。")
    print("B 档：TPOT 卡得紧，聚合模式里 prefill 的块会挤进 decode 步、把 TPOT 顶上去——")
    print("      分离后 decode 侧的步长变稳，分离胜。")
    print("两档都紧时两者都吃亏（TaiChi 的结论），此时该做的是像 hybrid 那样按长度分流，")
    print("而不是在两种形态里二选一。")
    print()
    print("⚠️ 公平性提醒：aggregated 2 张卡、disaggregated 2 张卡（1+1）、hybrid 3 张卡。")
    print("   这不是等卡对比。hybrid 在 A 档拿满 16/16 有「卡更多」的成分，不能直接读成")
    print("   「分流策略一定更强」。要等卡对比，把三者的 worker 数都设成 2 再跑一次。")
    print()
    print("以上全部是解析成本模型下的模拟结果，三个时间常数是脚本里的输入；")
    print("不构成对任何真实 GPU / 链路的性能声明。")


if __name__ == "__main__":
    main()
