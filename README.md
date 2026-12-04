# LLM Roofline Analyzer

解析式 LLM 推理建模 · 移植自 [GenZ/ECHELON](https://github.com/astra-sim/GenZ-LLM-Analyzer)

纯 Rust(WASM + Leptos)实现的网页版 LLM 推理性能分析器:给定模型架构、硬件规格、
并行策略与 serving 参数,解析估算 **TTFT / TPOT / 吞吐 / 显存占用**,并给出
Roofline 可视化、KV 增长曲线与逐算子耗时分解。无后端、无第三方 CSS/JS 框架,
静态部署即可运行。除 vendored 的 ECharts 外,全部逻辑在 Rust;JS 胶水约 150 行
(ECharts option 在 Rust 侧序列化为 JSON,tooltip / 坐标轴 formatter 必须驻留 JS 侧)。

<!-- 截图占位(Task 16 发布时补充) -->
<!-- ![screenshot](docs/screenshot.png) -->

## 功能

- **指标卡**:TTFT、TPOT(每 token 生成延迟)、解码吞吐、显存(权重/KV 拆分 + OOM 判定)
- **Roofline 图**(log-log):算子强度 vs 可达吞吐,算子散点按 Prefill/Decode 分色,
  气泡大小 ∝ 耗时;屋顶线按当前系统/精度实时计算
- **KV 增长曲线**:每卡需求(权重 + KV)随上下文长度增长,容量虚线与超限区域标红
- **逐算子分解**:Prefill/Decode 两相按类别(Embedding / QKVO / Attention / FFN / 通信)
  堆叠;可折叠明细表列出每个算子的 MACs、字节数、耗时与受限类型
- **自定义模型/系统**:下拉切到「自定义…」即可改任意架构或硬件参数,不污染内置表
- 内置常见模型(Llama 3 / Qwen 2.5 / Mistral …)与硬件(H100 / A100 /
  MI300X / B200 / TPUv5p / 昇腾 910B·910C·950PR·950DT …),bf16 / fp8 / int4 精度切换,TP 1–8
- 昇腾规格为多源核对口径(华为路线图 / HC'25 发布 / 芯片数据库),950 系列为
  官方公布规格(2026 年上市);子版本间存在差异,精确选型建议用「自定义系统」
- 参数即信号:所有输入改动微秒级全量重算,无按钮/请求/loading

## 快速开始

```bash
# 最快速验证:建模核心测试(纯 Rust,不需要 wasm 工具链)
cargo test --workspace

# 本地跑 Web UI(需 wasm32 target 与 trunk)
rustup target add wasm32-unknown-unknown
cargo install trunk --locked
cd crates/web && trunk serve
```

> 若 `trunk` / `rustup` 不在 PATH(例如由 GUI 启动的终端),把
> `$HOME/.cargo/bin` 与 stable 工具链的 bin 目录加进 PATH 即可。

发布构建:`trunk build --release`(产物在 `crates/web/dist/`)。

## 公式说明

完整推导见 `docs/plans/2026-12-03-llm-roofline-analyzer-design.md`,要点:

- **屋顶线计时**:每个算子 `T = max(C / (FLOPS × eff_compute), M / (BW × eff_mem))`,
  prefill 为 GEMM(计算主导)、decode 为 GEMV(访存主导),两套形状分别展开。
- **环形 AllReduce**(每层 2 次,TP 下):
  `t = 5µs + 2(N−1)·latency + 2(N−1)·(M/N)/icn_bw`。
- **精度乘数**(GenZ 口径):compute_multiplier bf16=1 / fp8=0.5 / int4=0.25,
  mem_multiplier 2B / 1B / 0.5B——低精度同时抬高峰值与压低流量。
- **单位制的坑**:GenZ 的 MB 实为 2^20 字节(二进制),显存带宽按 GiB/s 换算,
  所有换算集中在 `units.rs` 一处,杜绝 SI/二进制混算错位。

## 与 GenZ 的关系

建模公式、效率系数与精度乘数表移植自 GenZ-LLM-Analyzer(Georgia Tech,
ICCAD'26,现名 ECHELON)。**Parity 验证**:从 GenZ notebook 提取 22 组
输入→输出对固化为 fixture,`cargo test -p analyzer --test parity` 断言
TTFT / TPOT / 权重 / KV 与 GenZ 的最大相对偏差 ≤ 1%(实测最大约 0.01%)。

复现 fixture 生成:

```bash
python3 tools/gen_parity.py   # 需网络安装 GenZ,详见脚本头部注释
```

## 免责声明

本工具是**解析式近似估算**(roofline + 静态算子表),不是模拟器:不含调度、
kernel 融合、CUDA graph、真实 attention kernel 的非线性等效应,目标误差
±5–10%。用于架构探索与量级判断,不用于精确性能承诺。

## Roadmap

- [ ] MoE 算子与 EP 并行
- [ ] PP 及并行策略自动搜索
- [ ] Chunked prefill / 投机解码建模
- [ ] Pareto 前沿可视化(延迟 vs 吞吐,扫 batch/TP)

## 许可与致谢

本项目以 [MIT License](LICENSE) 发布。建模公式、效率系数与精度乘数表移植自
[GenZ-LLM-Analyzer](https://github.com/astra-sim/GenZ-LLM-Analyzer)(MIT,
ICCAD'26 论文工具,现名 ECHELON)。`crates/web/assets/js/echarts.min.js` 为
vendored 的 [ECharts](https://echarts.apache.org/)(Apache-2.0,未修改)。
