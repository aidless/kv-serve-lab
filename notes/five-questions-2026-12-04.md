# kv-serve-lab 五问（2026-12-04）

层级：full。基线（实测）：
- 8,761 行 py（`git ls-files '*.py' | xargs wc -l`）
- `python3 -m pytest` → **363 passed, 3 skipped in 12.10s**（366 collected；3 条 skip 是缺 `g++/make` 的 C++ 对拍降级）
- 单次 `pdsim.simulate`（1 请求，取自 `tests/test_pdsim.py` 的解析解用例）0.15 s（含 import/启动）
- README 原本写「362 项：359 passed + 3 skipped」——**实测已 366/363**，本轮已改（4 处）

## 1. 性能 ×100

**不采用 ×100**。这是一个解析成本模型的模拟器：单次 simulate 0.15 s 里 Python 启动占大头，
`max_steps=200000` 是显式上限；把内层循环提快 100 倍不会改变任何实验结论的**正确性**，只会让跑批量参数扫描更快。
若真要做，方向是向量化 per-step 计算，但必须先量「参数扫描的总墙钟」才知道值不值——本轮未测量，不虚报倍数。

裁决：不采纳 ×100；单次 0.15 s、全套测试 12.10 s 是当前基线。

## 2. 删一半代码保留功能

**不采纳删半**。8,761 行覆盖 pdsim / schedsim / blockpool / radix / comm / kvcalc / bench 七个模块，
每个都有对应测试（366 项）。没有成块死代码的证据；强删 4,300 行只能删模块或测试，按题面第 2 条作废。
潜在重复：`pdsim` 与 `schedsim` 各有自己的「step 推进」循环，但语义不同（PD 两池 vs 统一预算），
合并会毁掉对照——保留，写进待办仅作记录。

## 3. 边界与逻辑漏洞

枚举方法：输入域（0/负/NaN/布尔冒充整数）、失败注入（缺 C++ 工具链）、资源上限（`max_steps`）。

- 已有守卫（读 `kv_serve_lab/pdsim/__init__.py`，40+ 处）：`math.isfinite` + `> 0`（带宽、延迟、
  `step_overhead_sec`、每 token 时间）、`isinstance(..., int)` 拒绝布尔冒充（实测
  `PdConfig("disaggregated", prefill_workers=True)` → `TypeError: prefill_workers must be an integer`）、
  `arrival_sec >= 0`、`mode` 枚举、`hybrid_threshold_tokens` 仅在 hybrid 模式有意义。
- 缺 `g++/make` 时 3 条对拍 skip，不是失败（pytest 汇总已核）。
- 本轮**未发现新漏洞**；边界声明：抽读的是 `pdsim` 与 `blockpool/cli.py`，`comm/radix/kvcalc`
  只看了测试存在性，未逐行审——写进待办。

## 4. 假设无限时间，重审方案

最贵的设计决定是「解析成本模型 + 合成参数」，而不是接真实 GPU。这是对的：它让每个数字可手算复验
（tests 里有解析解对照），代价是无法回答「真实 vLLM 上快多少」。若重来，会把
`vllm-calibration-excerpt.log` 的实测点做成一组「模型 vs 实测」偏差表，而不是只留日志摘录；
这需要真实 GPU 跑一轮，当前通道不保证，故不做。

## 5. 顶级工程师打磨一遍

- README 计数漂移修正（362→366、359→363，4 处；`grep -n "366\|363" README.md` 可验）。
- 未跑 ruff 全仓：`ruff check .` 报 61 条，但本仓无 ruff 配置、历史风格未统一，属治理类改动，
  不在五问范围（写进待办，避免顺手改邻近文件）。
- 未动他人未提交的 `.github/workflows/pr-checks.yml`、`tests/test_repo_hygiene.py` 与两个 `.bak`；
  提交只含 README + 本文件。

## 待办 / 未做

- [x] ~~comm/radix/kvcalc 逐行边界审~~ → 2026-12-04 补审：`comm/_positive_int` 拦非整数与 <1；
  `radix.RadixCache(max_tokens<=0)` 抛 ValueError、`insert` 越界抛 `RadixCacheError`；
  `kvcalc.ModelShape` 对缺失字段/非正维度/未知 dtype 全部显式 ValueError。**未发现新洞**，
  关闭该项（仍以 366 项测试为回归网）。
- [ ] ruff 61 条：先加配置再统一，或明确「不引入 ruff」。
- [ ] 校准表：把 `vllm-calibration-excerpt.log` 的实测点与解析模型偏差落成可复算表（需真实 GPU）。
