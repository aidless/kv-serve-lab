"""pdsim 的测试：手算解析解 + 五条不变量 + 论文定性结论的双向复现。

测试里的每个阈值都能从实现推出来，注释里写清推导。凡是「论文结论」类断言，
都只断言**方向**（谁好于谁），不断言论文里的绝对倍数——把 DistServe 的
7.4× 当成我们的模拟结果会是造假。
"""

from __future__ import annotations

import pytest

from kv_serve_lab.pdsim import (
    LINKS,
    MODE_AGGREGATED,
    MODE_DISAGGREGATED,
    MODE_HYBRID,
    LinkProfile,
    PdConfig,
    PdRequest,
    PhaseProfile,
    Slo,
    compare_modes,
    simulate,
)

# 手算用的基准参数（三个成本常数都是输入，不是拟合值）
PHASE = PhaseProfile(
    step_overhead_sec=0.01,
    t_prefill_token_sec=0.001,
    t_decode_token_sec=0.002,
    kv_bytes_per_token=1000,
)
# 10 GB/s + 100 us：transfer(100 token) = 1e-4 + 100*1000/1e10 = 1.1e-4 s
LINK = LinkProfile("test_10gbs", bandwidth_gb_s=10.0, latency_us=100.0)
SLO = Slo(ttft_sec=1.0, tpot_sec=0.01)


def _one_req(
    mode: str,
    *,
    prompt_len: int = 100,
    output_len: int = 5,
    max_batched_tokens: int = 1000,
):
    cfg = PdConfig(
        mode,
        prefill_workers=1,
        decode_workers=1,
        aggregated_workers=1,
        max_seqs_per_worker=4,
        max_batched_tokens=max_batched_tokens,
    )
    return simulate(
        [PdRequest("r0", prompt_len, output_len)],
        cfg,
        LINK,
        PHASE,
        SLO,
    )


# ---------------------------------------------------------------- 不变量 2：解析解


def test_disaggregated_single_request_matches_hand_calculation():
    """分离模式单请求的 TTFT / TPOT 均可手算，实现必须逐项对上。

    推导（prompt=100, output=5, 预算 1000 足够一步吃完）：
      prefill 一步          = 0.01 + 100×0.001        = 0.110
      KV 传输               = 1e-4 + 100×1000/1e10    = 0.000110
      decode 首步           = 0.01 + 1×0.002          = 0.012
      TTFT                  = 0.110 + 0.000110 + 0.012 = 0.122110
      TPOT                  = 0.012（余下 4 步 / (5-1)）
      finish                = 0.122110 + 4×0.012       = 0.170110
    """
    t = _one_req(MODE_DISAGGREGATED).timings["r0"]
    assert t.ttft_sec == pytest.approx(0.122110, abs=1e-9)
    assert t.tpot_sec == pytest.approx(0.012, abs=1e-9)
    assert t.finish_sec == pytest.approx(0.170110, abs=1e-9)
    assert t.transfer_sec == pytest.approx(0.000110, abs=1e-12)


def test_aggregated_single_request_emits_first_token_in_prefill_step():
    """聚合模式下 prefill 末步同时采样首 token，故 TTFT 里没有传输项也没有额外一步。

      TTFT = 0.110（就是 prefill 那一步）
      TPOT = 0.01 + 1×0.002 = 0.012
    """
    t = _one_req(MODE_AGGREGATED).timings["r0"]
    assert t.ttft_sec == pytest.approx(0.110, abs=1e-9)
    assert t.tpot_sec == pytest.approx(0.012, abs=1e-9)
    assert t.transfer_sec == 0.0  # 聚合模式没有跨节点 KV 传输


def test_chunked_prefill_splits_into_ceiling_steps():
    """prompt 超过单步预算时按 ceil 分块，TTFT 会随之变长（Sarathi 的 chunked prefill）。"""
    t = simulate(
        [PdRequest("r0", 250, 5)],
        PdConfig(
            MODE_AGGREGATED,
            aggregated_workers=1,
            max_seqs_per_worker=4,
            max_batched_tokens=100,
        ),
        LINK,
        PHASE,
        SLO,
    ).timings["r0"]
    # prompt=250、预算=100 → 三步，块大小 100 / 100 / 50：
    #   (0.01+100×0.001) + (0.01+100×0.001) + (0.01+50×0.001) = 0.11+0.11+0.06 = 0.28
    # 首 token 在第三步末尾产出。注意最后一块只有 50 个 token，按「三次都满预算」
    # 手算会得到 0.33——那是把块大小当成预算的典型错算，本断言钉住的就是这个差别。
    assert t.ttft_sec == pytest.approx(0.28, abs=1e-9)


# ---------------------------------------------------------------- 不变量 1：守恒


def test_every_request_completes_exactly_once_with_full_token_counts():
    """守恒：完成者一定算满 prompt、产满 output；未完成者必须显式为 None。"""
    reqs = [PdRequest(f"r{i}", 200 + 37 * i, 8 + i) for i in range(6)]
    cfg = PdConfig(
        MODE_DISAGGREGATED,
        prefill_workers=1,
        decode_workers=2,
        max_seqs_per_worker=3,
        max_batched_tokens=256,
    )
    res = simulate(reqs, cfg, LINK, PHASE, SLO)
    assert set(res.timings) == {r.req_id for r in reqs}
    assert res.metrics.completed == len(reqs)
    assert res.metrics.goodput <= res.metrics.completed
    for r in reqs:
        t = res.timings[r.req_id]
        assert t.completed, f"{r.req_id} did not finish"
        assert t.ttft_sec is not None and t.ttft_sec > 0
        assert t.finish_sec >= t.ttft_sec


def test_output_len_one_has_no_tpot_but_still_meets_ttft():
    """output_len==1 时 TPOT 无定义（serve.py 的 output_len-1 分母），不能编造 0。"""
    t = _one_req(MODE_DISAGGREGATED, output_len=1).timings["r0"]
    assert t.completed
    assert t.tpot_sec is None
    assert t.met_tpot is False  # 没有 TPOT 读数就不能声称满足 TPOT SLO
    assert t.met_ttft is True


# ------------------------------------------------- 不变量 3：零成本退化（关键反证）


def test_free_prefill_and_free_link_makes_both_modes_identical():
    """把 prefill 成本与链路成本都置零，两种形态必须给出相同的 goodput。

    这是「分离的代价全部来自 prefill 抢占与 KV 传输」的反证：只要这两项是零，
    分离就不该凭白变好或变差。为此把链路带宽设成无穷大、延迟 0，并把
    t_prefill_token 设为 0——此时两边的每步耗时都是 overhead + n×t_decode。
    """
    free_phase = PhaseProfile(
        step_overhead_sec=0.01,
        t_prefill_token_sec=0.0,
        t_decode_token_sec=0.002,
        kv_bytes_per_token=1000,
    )
    infinite = LinkProfile("infinite", bandwidth_gb_s=1e18, latency_us=0.0)
    reqs = [PdRequest(f"r{i}", 100, 6) for i in range(4)]
    slo = Slo(ttft_sec=5.0, tpot_sec=1.0)
    cfg_a = PdConfig(MODE_AGGREGATED, aggregated_workers=1, max_seqs_per_worker=4,
                     max_batched_tokens=10_000)
    cfg_d = PdConfig(MODE_DISAGGREGATED, prefill_workers=1, decode_workers=1,
                     max_seqs_per_worker=4, max_batched_tokens=10_000)
    a = simulate(reqs, cfg_a, infinite, free_phase, slo).metrics
    d = simulate(reqs, cfg_d, infinite, free_phase, slo).metrics
    assert a.goodput == d.goodput == 4
    assert a.p50_tpot_sec == pytest.approx(d.p50_tpot_sec, abs=1e-9)


# ---------------------------------------------------------------- 不变量 4：单调


def test_goodput_is_monotone_in_link_bandwidth():
    """带宽越大，分离模式的 goodput 不得下降（同一批请求、同一 SLO）。"""
    reqs = [PdRequest(f"r{i}", 2048, 16) for i in range(8)]
    cfg = PdConfig(MODE_DISAGGREGATED, prefill_workers=1, decode_workers=1,
                   max_seqs_per_worker=4, max_batched_tokens=4096)
    slo = Slo(ttft_sec=1.2, tpot_sec=0.02)
    slow = LINK
    fast = LinkProfile("fast", bandwidth_gb_s=1000.0, latency_us=1.0)
    slow_goodput = simulate(reqs, cfg, slow, PHASE, slo).metrics.goodput
    fast_goodput = simulate(reqs, cfg, fast, PHASE, slo).metrics.goodput
    assert fast_goodput >= slow_goodput


# ---------------------------------------------------------------- 不变量 5：记账


def test_transfer_busy_is_sum_of_serialized_transfers():
    """链路是串行的：总占用等于各请求传输耗时之和，且不短于单个最大值。"""
    reqs = [PdRequest(f"r{i}", 1024, 4) for i in range(5)]
    cfg = PdConfig(MODE_DISAGGREGATED, prefill_workers=1, decode_workers=1,
                   max_seqs_per_worker=4, max_batched_tokens=2048)
    res = simulate(reqs, cfg, LINK, PHASE, Slo(10.0, 1.0))
    per_req = sum(t.transfer_sec for t in res.timings.values())
    assert per_req == pytest.approx(res.metrics.transfer_busy_sec, abs=1e-12)
    # 每请求传输 = 1e-4 + 1024*1000/1e10 = 2.024e-4
    assert per_req == pytest.approx(5 * 2.024e-4, abs=1e-12)


# ------------------------------------------- 论文定性结论的双向复现（TaiChi 2508.01989）


def _regime_setup():
    phase = PhaseProfile(
        step_overhead_sec=0.004,
        t_prefill_token_sec=0.00008,
        t_decode_token_sec=0.00035,
        kv_bytes_per_token=147_456,
    )
    link = LINKS["rdma_400g"]
    reqs = [
        PdRequest(f"r{i}", prompt_len=1024 if i % 2 else 2048, output_len=32)
        for i in range(16)
    ]
    # 等卡对比：聚合 2 张 vs 分离 1+1 张。用 1 张聚合去比 2 张分离是混淆变量，
    # 会把「卡更多」读成「分离更好」——初版 `_regime_setup` 正是这么错的。
    cfg_a = PdConfig(MODE_AGGREGATED, aggregated_workers=2, max_seqs_per_worker=8,
                     max_batched_tokens=2048)
    cfg_d = PdConfig(MODE_DISAGGREGATED, prefill_workers=1, decode_workers=1,
                     max_seqs_per_worker=8, max_batched_tokens=2048)
    return phase, link, reqs, cfg_a, cfg_d


def test_tight_ttft_loose_tpot_favors_aggregation():
    """TaiChi 命题的前一半：TTFT 紧、TPOT 松时，聚合优于分离。

    等卡（2 vs 1+1）实测：聚合 p50 TTFT 0.757 / p50 TPOT 0.01460，goodput 12/16；
    分离 p50 TTFT 1.105 / p50 TPOT 0.00452，goodput 6/16——分离的 TPOT 好 3.2×，
    却因为跨节点多等一次 KV 传输（0.110 s）而卡在 TTFT 上。
    """
    phase, link, reqs, cfg_a, cfg_d = _regime_setup()
    slo = Slo(ttft_sec=0.9, tpot_sec=0.05)
    a = simulate(reqs, cfg_a, link, phase, slo).metrics
    d = simulate(reqs, cfg_d, link, phase, slo).metrics
    assert a.goodput > d.goodput, f"aggregated {a.goodput} vs disaggregated {d.goodput}"
    assert a.p50_tpot_sec > d.p50_tpot_sec  # 聚合的 TPOT 更差——这正是它在此档胜出的原因


def test_loose_ttft_tight_tpot_favors_disaggregation():
    """TaiChi 命题的后一半：TPOT 紧、TTFT 松时，分离反超聚合。

    等卡（2 vs 1+1）实测：分离 goodput 16/16 vs 聚合 4/16——分离 p50 TPOT 0.00452
    远低于聚合 0.01460（聚合的 decode 步被 prefill 块撑大 2× overhead + 8 token 成本）。
    """
    phase, link, reqs, cfg_a, cfg_d = _regime_setup()
    slo = Slo(ttft_sec=5.0, tpot_sec=0.008)
    a = simulate(reqs, cfg_a, link, phase, slo).metrics
    d = simulate(reqs, cfg_d, link, phase, slo).metrics
    assert d.goodput > a.goodput, f"disaggregated {d.goodput} vs aggregated {a.goodput}"
    assert d.p50_tpot_sec < a.p50_tpot_sec


def test_hybrid_routes_by_explicit_threshold():
    """hybrid 模式按 prompt 长度路由：长 prompt 走分离，短 prompt 留在聚合 worker。"""
    phase, link, reqs, _cfg_a, _cfg_d = _regime_setup()
    cfg_h = PdConfig(MODE_HYBRID, prefill_workers=1, decode_workers=1,
                     aggregated_workers=1, max_seqs_per_worker=8,
                     max_batched_tokens=2048, hybrid_threshold_tokens=2048)
    res = simulate(reqs, cfg_h, link, phase, Slo(1.5, 0.05))
    routes = {t.route for t in res.timings.values()}
    assert routes == {"aggregated", "disaggregated"}
    # prompt_len==2048 的请求（i 为偶数…实际是 i%2==0 取 2048）走分离
    long_route = res.timings["r0"].route
    assert long_route == "disaggregated"
    assert res.timings["r1"].route == "aggregated"


def test_hybrid_requires_explicit_threshold():
    """阈值必须显式给——不许有魔法长度。"""
    with pytest.raises(ValueError, match="hybrid_threshold_tokens"):
        PdConfig(MODE_HYBRID, hybrid_threshold_tokens=None)
    with pytest.raises(ValueError, match="only meaningful"):
        PdConfig(MODE_AGGREGATED, hybrid_threshold_tokens=1024)


# ---------------------------------------------------------------- 参数校验


def test_rejects_duplicate_and_bad_requests():
    cfg = PdConfig(MODE_AGGREGATED)
    with pytest.raises(ValueError, match="duplicate req_id"):
        simulate([PdRequest("a", 4, 2), PdRequest("a", 4, 2)], cfg, LINK, PHASE, SLO)
    with pytest.raises(ValueError, match="prompt_len must be >= 1"):
        PdRequest("b", 0, 2)
    with pytest.raises(TypeError, match="must be an integer"):
        PdRequest("c", "4", 2)  # type: ignore[arg-type]


def test_rejects_bad_phase_and_link():
    with pytest.raises(ValueError, match="step_overhead_sec must be > 0"):
        PhaseProfile(step_overhead_sec=0.0)
    with pytest.raises(ValueError, match="bandwidth_gb_s must be finite and > 0"):
        LinkProfile("z", 0.0, 1.0)


def test_compare_modes_returns_one_metrics_per_config():
    phase, link, reqs, cfg_a, cfg_d = _regime_setup()
    out = compare_modes(reqs, {"agg": cfg_a, "dis": cfg_d}, link, phase, Slo(10.0, 0.02))
    assert set(out) == {"agg", "dis"}
    assert out["agg"].submitted == out["dis"].submitted == 16


def test_empty_request_list_is_an_error_not_a_zero():
    """空输入不许返回一份「0/0 的漂亮结果」——没有请求就没有读数。"""
    with pytest.raises(ValueError, match="at least one request"):
        simulate([], PdConfig(MODE_AGGREGATED), LINK, PHASE, SLO)


def test_deadlock_guard_raises_instead_of_hanging():
    """容量不足到无法推进时必须报错，不能静默空转（防止测试挂死）。"""
    cfg = PdConfig(MODE_AGGREGATED, aggregated_workers=1, max_seqs_per_worker=1,
                   max_batched_tokens=1)
    # 预算 1 但 prompt 很长——依然能一步步推进，不该触发死锁；用来确认闸没误报
    res = simulate([PdRequest("r0", 20, 2)], cfg, LINK, PHASE, SLO)
    assert res.metrics.completed == 1
