<div align="center">

# LLM Roofline Analyzer

**LLM 推理性能建模 —— 全部计算在浏览器本地完成。**

<p>
  <a href="https://atomgit.com/luanjianhai/Analyzer">AtomGit</a>&nbsp;·&nbsp;
  <a href="README.md">English</a>
</p>

[![License: MIT](https://img.shields.io/badge/License-MIT-4f8ef7.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-stable-dea584.svg?logo=rust)](https://www.rust-lang.org)
[![WebAssembly](https://img.shields.io/badge/WASM-no%20backend-654ff0.svg)](https://webassembly.org)
[![Leptos](https://img.shields.io/badge/UI-Leptos%200.8-ff8f17.svg)](https://leptos.dev)
[![GenZ parity](https://img.shields.io/badge/GenZ%20parity-max%200.01%25-3aa89b.svg)](README.md#accuracy--genz-parity)

<img src="docs/images/screenshot.png" alt="LLM Roofline Analyzer 截图" width="880">

*选定模型、芯片与并行策略——即刻得到 TTFT、TPOT、吞吐、显存,以及时间花在哪里的
屋顶线视角。每次按键微秒级全量重算,零服务器。*

</div>

---

## 为什么做这个

回答"Llama-3.1-70B 在 8 卡 Ascend 910C 上能跑多快"不该需要一台集群、一套 profiler
或一周时间。[GenZ/ECHELON](https://github.com/astra-sim/GenZ-LLM-Analyzer)(Georgia Tech,
ICCAD'26)证明了**解析式**屋顶线模型——不模拟、不跑 kernel——就能把批量推理延迟预测
到与真实硬件相差百分之几。本项目把该建模核心移植为**纯 Rust**,并以纯静态 Web 应用
交付:所有参数都是信号,任何改动微秒级重算整个模型,任何数据都不出浏览器。

## 功能

- **指标卡**:TTFT、TPOT(单 token 生成延迟)、解码吞吐、每卡显存(权重/KV 拆分 +
  OOM 判定)
- **Roofline 图**(log-log):算子强度 vs 可达吞吐;算子按耗时定气泡大小、按
  Prefill/Decode 相位着色,屋顶线随当前芯片/精度实时重算
- **逐算子分解**:双面板独立量程堆叠柱(prefill 与 decode 量级可差数十倍)+
  可折叠明细表(每个算子的 MACs / 字节 / 耗时 / 受限类型)
- **KV 增长曲线**:每卡需求(权重 + KV)随上下文增长,容量线与超限红区一目了然
- **完全 what-if**:任意模型架构、任意硬件规格、fp32→int2 精度、TP 1–8;
  自定义编辑不污染内置表
- **即时一切**:无按钮、无请求、无 loading;每次按键微秒级重建模型

## 精度 —— GenZ parity

建模核心(屋顶线计时、环形 AllReduce/AllGather、精度乘数、TP 分片算子图)为 GenZ
的忠实移植。每次 `cargo test` 都会核对 **22 组**由真实 GenZ 工具链生成的金标准:

```text
parity: 22 cases, max rel err  ttft=0.0000  tpot=0.0001  weights=0.0000  kv=0.0000
```

自行复现 fixture 生成(需网络安装 GenZ):

```bash
python3 tools/gen_parity.py
```

## 内置目录

**10 个 dense/GQA 模型** —— 编辑器另支持完全自定义架构:

| 模型 | 参数量¹ | 层数 | 隐维 | 注意力 H/KV | FFN | KV² |
|---|---:|---:|---:|---:|---:|---:|
| **Meta · Llama** | | | | | | |
| Llama 3.1 8B | 8.0 B | 32 | 4096 | 32 / 8 | 14336 | 64 KiB |
| Llama 3.1 70B | 70.6 B | 80 | 8192 | 64 / 8 | 28672 | 160 KiB |
| Llama 3.1 405B | 405.9 B | 126 | 16384 | 128 / 8 | 53248 | 252 KiB |
| Llama 3.2 1B | 1.5 B | 16 | 2048 | 32 / 8 | 8192 | 16 KiB |
| Llama 3.2 3B | 3.6 B | 28 | 3072 | 24 / 8 | 8192 | 56 KiB |
| Llama 2 7B(MHA) | 6.7 B | 32 | 4096 | 32 / 32 | 11008 | 256 KiB |
| **Mistral** | | | | | | |
| Mistral 7B | 7.2 B | 32 | 4096 | 32 / 8 | 14336 | 64 KiB |
| **阿里 · Qwen 2.5** | | | | | | |
| Qwen 2.5 7B | 7.6 B | 28 | 3584 | 28 / 4 | 18944 | 28 KiB |
| Qwen 2.5 14B | 14.8 B | 48 | 5120 | 40 / 8 | 13824 | 96 KiB |
| Qwen 2.5 32B | 34.8 B | 64 | 5120 | 64 / 8 | 27648 | 128 KiB |

¹ 未共享 lm_head 口径(含 embedding + head),与 App 内显示一致。
² bf16 下每 token KV cache。

**17 款加速器**:

| 芯片 | 峰值 BF16/FP16 | 显存 | HBM 带宽 | 片间互联 |
|---|---:|---:|---:|---:|
| **NVIDIA** | | | | |
| A100 40GB | 312 TF | 40 GB | 1.6 TB/s | 150 GB/s |
| A100 80GB | 312 TF | 80 GB | 2.0 TB/s | 150 GB/s |
| H100 | 989 TF | 80 GB | 3.4 TB/s | 450 GB/s |
| GH200 | 1.98 PF | 144 GB | 4.9 TB/s | 450 GB/s |
| B100 | 3.5 PF | 192 GB | 8.0 TB/s | 900 GB/s³ |
| GB200 | 4.5 PF | 192 GB | 8.0 TB/s | 900 GB/s³ |
| **AMD** | | | | |
| MI300X | 1.31 PF | 192 GB | 5.3 TB/s | 400 GB/s |
| MI325X | 1.31 PF | 256 GB | 6.0 TB/s | 400 GB/s |
| **Google** | | | | |
| TPUv4 | 275 TF | 32 GB | 1.2 TB/s | 24 GB/s |
| TPUv5e | 197 TF | 16 GB | 0.8 TB/s | 50 GB/s |
| TPUv5p | 459 TF | 95 GB | 2.8 TB/s | 450 GB/s |
| TPUv6 | 926 TF | 32 GB | 1.6 TB/s | 100 GB/s |
| **Intel** | | | | |
| Gaudi 3 | 1.84 PF | 128 GB | 3.7 TB/s | 300 GB/s |
| **华为** | | | | |
| 昇腾 910B | 320 TF | 64 GB | 0.6 TB/s | HCCS 392 GB/s |
| 昇腾 910C | 800 TF | 128 GB | 3.2 TB/s | HCCS 784 GB/s |
| 昇腾 950PR | 500 TF | 128 GB · HiBL | 1.6 TB/s | UB 2 TB/s |
| 昇腾 950DT | 500 TF | 144 GB · HiZQ | 4.0 TB/s | UB 2 TB/s |

³ 链路延迟 0.25 µs。昇腾规格为多源核对的公开口径(华为路线图 / HC'25 发布 /
芯片数据库);子版本间存在差异,精确选型请配合「自定义系统」。

## 快速开始

```bash
# 最快速验证:建模核心测试(纯 Rust,不需要 wasm 工具链)
cargo test --workspace

# 本地跑 Web UI
rustup target add wasm32-unknown-unknown
cargo install trunk --locked
cd crates/web && trunk serve      # → http://localhost:8080

# 发布构建 → crates/web/dist/(纯静态文件,随处部署)
trunk build --release
```

## 建模原理

每层分片后的每个算子按折减屋顶线计时代价:

```text
T_op = max( C_op / (FLOPS × eff_compute) ,
            M_op / (BW      × eff_mem   ) )

AllReduce(环形)= 5µs + 2(N−1)·latency + 2(N−1)·(M/N)/icn_bw
```

- Prefill 展开为 GEMM 形状(计算受限);decode 展开为 GEMV 形状(访存受限),
  按 input + output 全上下文读 KV
- 精度从两处生效:计算乘数(bf16=1 / fp8=0.5 / int4=0.25)抬高屋顶;
  内存乘数(每元素 2B / 1B / 0.5B)压低流量
- 单位制(GenZ 带宽/容量用二进制前缀、FLOPS 用 SI)集中在一个模块换算,
  杜绝 SI/二进制混算错位

完整推导与设计记录见 [`docs/plans/`](docs/plans/)。

## 诚实的局限

本工具是**解析式近似估算**,不是模拟器:不含调度、kernel 融合、CUDA graph、
真实 attention kernel 的非线性等效应。目标误差 ±5–10%——适合架构探索与量级判断,
不适合精确性能承诺。

## Roadmap

- [ ] MoE 算子与专家并行
- [ ] 流水线并行与策略自动搜索
- [ ] Chunked prefill / 投机解码建模
- [ ] Pareto 前沿(延迟 vs 吞吐,扫 batch/TP)

## 许可与致谢

[MIT](LICENSE)。建模公式、效率系数与精度乘数表移植自
[GenZ-LLM-Analyzer](https://github.com/astra-sim/GenZ-LLM-Analyzer)(MIT,
ICCAD'26 论文工具,现名 ECHELON)。`crates/web/assets/js/echarts.min.js` 为 vendored
未修改的 [ECharts](https://echarts.apache.org/)(Apache-2.0)。
