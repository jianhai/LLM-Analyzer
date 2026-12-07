# Rust_GenZ

Rust_GenZ 用 Rust 实现 ECHELON（GenZ）的单步 LLM 推理分析。输入是模型、推理阶段、批量大小、并行方式和硬件配置，输出包括预测延迟、吞吐、逐算子时间、计算与内存利用率、权重和 KV 缓存。实现对应相邻 GenZ-LLM-Analyzer 仓库的提交 `bc2df484b9cf2d1cd9ea6c881afab3ac980a2a07`。

## 构建并运行

在本目录执行以下命令。构建需要支持 Rust 2024 edition 和 let chains 的稳定版工具链，本次测试使用 rustc 1.100.1。若通过 rustup 安装后当前 shell 找不到 cargo，先运行 `. "$HOME/.cargo/env"`。

```bash
cargo build --release --locked -p rust_genz
./target/release/genz --json '{"model":"gpt-2","stage":"prefill","input_tokens":128}'
```

该请求在默认 A100 40 GB 配置下返回约 **0.231904209 ms**。可执行文件内嵌模型与系统目录，在仅有该二进制的机器上也可运行 GenZ 解析后端。只查看主要指标时可使用下面的命令。

```bash
./target/release/genz --json '{"stage":"decode","model":"meta-llama/meta-llama-3.1-8b","batch_size":8,"input_tokens":2048,"output_tokens":256,"Bb":1,"system_name":"H100_GPU"}' |
    jq '{Latency, Throughput, is_offload, Runtime_breakdown, summary_table}'
```

批量查询使用 `genz --stream`，每行输入一个 JSON 对象，每行响应包含 `ok` 或 `error`。单次运行支持 `genz request.json` 或从标准输入读取，错误写入标准错误并返回非零退出码。

## Web 部署分析服务

在仓库根目录运行以下命令启动中文分析页，然后打开 <http://localhost:8501>。其他用户可以通过服务器的 IP 和端口访问。仅需本机访问时，将监听地址设为 `127.0.0.1`。

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install '.[website]'
python -m streamlit run Website/pages/5_Deployment.py --server.address 0.0.0.0 --server.port 8501
```

侧栏可选模型、精度、输入与输出长度、并发采样点、硬件以及并行度。每个流水段内，Attention 和路由专家共用物理卡，分别按 **Attention TP × CP** 和 **MoE TP × EP** 分组。自动模式取两种组大小的最小公倍数作为每段卡数。手动指定 Attention DP 时，每段卡数为 Attention TP × CP × DP，必须能组成完整的专家组。每池卡数为每段卡数乘以 PP。页面显示两种分组的副本数、三条性能曲线和逐点明细。

例如 Attention TP4、MoE TP1、EP16、CP1、PP1 每池用 16 张卡，Attention 形成 4 个 TP4 副本，专家形成 1 个 EP16 组。并发 16 时每个 Attention 副本处理 4 条请求。CP 改为 2 时仍用 16 张卡，此时每个副本用 8 张卡，Attention DP 为 2。选择 **PD 分离** 可独立设置两池，相同的 16 卡配置共用 32 张物理卡。

**单卡 HBM、带宽与算力** 随并发数绘制 Prefill 和 Decode 的峰值容量需求、平均 HBM 读写带宽及硬件上限。容量取最重流水段的权重与 KV 之和，Decode 包含末步上下文。超容量点保留所需 GiB，未运行阶段留空。带宽按每个流水段代表卡的片外读写字节除以该段执行时间，取各段最大值。计入段内集合通信耗时，片上访问、未激活专家和通信链路的字节不计入 HBM 流量。PD 分离还展示整池交接数据量除以首 token 后总时间的平均链路带宽。所有曲线均为模型估算。

单卡算力图可切换有效算力（TFLOP/s）与峰值利用率（%）。每段按代表卡实际参与的算子运算量除以该段执行时间，一次乘加计 2 次运算，再取各段最高值。MTP 按预计执行轮数累计运算量和耗时。分母包含段内访存、通信耗时，跨池交接单独计量。利用率使用该资源池在当前计算精度下的模型峰值，GLM-5.3 W4A8C8 使用 FP16 峰值。

**单卡 Roofline 与算子耗时对照** 在 Prefill 和 Decode 标签页内并排显示，共用算子选择和颜色。左图默认显示该阶段最大可行并发点，可以切换并发数，PP 大于 1 时还可选择流水段。每个点汇总该段代表卡上同名算子的 FLOPs、HBM 读写字节和执行时间，再计算算术强度（FLOP/B）和有效算力（TFLOP/s）。硬件上限为单卡峰值算力与「强度 × 峰值 HBM 带宽」中的较小值，带宽从 GiB/s 换算为 B/s。纯通信项在右图展示耗时。

右图按并发数展示所选算子和通信项在各流水段的累计耗时，竖线标记左图所选并发点。Prefill 按整批累计，Decode 按每个后续输出 token 均摊，MTP 使用与 TPOT 相同的期望轮数加权。各项相加分别得到 TTFT 和 TPOT，后者包含 PD 交接。JSON `deployment_sweep` 的各阶段结果通过 `operators_ms` 提供耗时，通过 `roofline_by_pp` 按流水段顺序提供各算子的 `flops`、`hbm_bytes` 和 `ms`，三项使用同一均摊口径。

每个点模拟一批同时到达、长度相同的请求，采用单束解码和单批 PP 调度。首 token 在 Prefill 完成时返回。常规解码按首、末 Decode 步的平均耗时估算，末步使用最长 KV 检查容量。PD 分离会把整批提示词的逻辑 KV 字节数除以跨池有效总带宽，将一次传输的时间均摊进 TPOT。只生成一个 token 时，TPOT 留空，跨池传输为零。

勾选 **启用 MTP 多 token 预测** 后，可设置每轮额外候选数（1–8）和每个候选在其前缀已接受条件下的接受率。预测模块串行提议候选，主模型一次验证多个位置。完整一轮的期望输出为 `1 + p + … + p^k`，其中 `p` 是条件接受率，`k` 是候选数。估算器按剩余输出长度缩短最后的验证，明细展示每条请求的预计轮数和平均每轮输出。接受率低时，提议和验证开销可以使 TPOT 增大。

MTP 估算采用一个可复用的预测块，按主模型末层的结构加上融合投影计算，复用嵌入和输出头。预测块计入最后一个流水段的显存，跨流水段复用嵌入需要在末段保留副本。启用提议时还会计入 Prefill 的预测块计算和 KV、Decode 的提议与验证，以及 PD 交接时的额外 KV 和末个隐藏状态。只需生成一至两个 token 时保留预测块权重并跳过提议。接受率初值 80% 是可调的场景假设，估算未模拟同批各请求接受长度不同产生的调度开销。

页面的 **首 token 后输出速度（tok/s）** = 并发数 × 1000 ÷ TPOT（ms/token），表示首 token 返回后整批请求的合计生成速度。只生成一个 token 时该指标留空。JSON 接口中的 `throughput_tok_s` 表示整批端到端输出吞吐，即总输出 token 数除以整批耗时（秒）。单批估算未模拟服务队列、连续批处理或跨批次的 PD 重叠。CP 使用分片 KV、Prefill 查询 AllGather 与部分注意力结果归并的解析估算。显存检查沿用 GenZ 的权重与 KV 容量模型。

同一计算也可通过 JSON 接口复用。`deployment_sweep` 的 `tp` 表示 Attention TP，`moe_tp` 默认 1。省略 `attention_dp` 时自动分组，已有部署请求也按新分组计算。省略 `decode` 使用共置部署，传入 `decode` 时还需提供 `link_gib_s`。MTP 默认关闭，在请求顶层传入 `"mtp":{"draft_tokens":1,"acceptance_rate":0.8}` 即可开启。结果中 `prefill_layout` 和独立池的 `decode_layout` 给出各池卡数及分组，`post_first_token_tok_s` 为页面显示的首 token 后输出速度。

```bash
./target/release/genz --json '{"command":"deployment_sweep","model":"meta-llama/Llama-3.1-8B","bits":"bf16","input_tokens":1024,"output_tokens":128,"concurrency":[1,8,32],"prefill":{"system":"H100_GPU","tp":1,"ep":1,"pp":1,"cp":1},"decode":{"system":"A100_80GB_GPU","tp":2,"ep":1,"pp":1,"cp":1},"link_gib_s":50}'
```

### 导入模型与设备

展开部署页侧栏的 **导入模型与设备**，下载 JSON 示例，修改后上传并点击 **导入配置**。文件可以只包含 `models` 或 `systems`，也可以在两个数组中分别放入多条配置。导入完成后，页面会选中新加入的首个模型和首个 Prefill 设备。Decode 设备可单独选择。示例内的设备参数仅用于演示。见 [可直接导入的示例](data/import-example.json)。

模型可用 `"default_precision": "w4a8c8"` 设置部署页和 JSON `model`、`deployment_sweep` 请求的默认精度。页面可手动改选，请求也可显式传入 `bits`。已导入的早期 GLM 示例会自动采用 W4A8C8。见 [GLM 结构与 910B3 配置](data/glm-5.3-w4a8c8-ascend-910b3.json)。

GLM-5.3 的 W4A8C8 配置按 FP16 峰值算力估算 Prefill、Decode 和 MTP 的计算时间。矩阵权重按每元素 0.5 字节、激活和 KV 按每元素 1 字节计算访存、通信与容量。每个算子的耗时取计算、访存和通信时间的最大值。旧版 GLM 示例自动使用这一口径，无需重新导入。其他模型可在导入 JSON 中设置 `"w4a8c8_compute_dtype": "fp16"` 或 `"int8"`，默认使用 INT8。并发点明细列出每卡 Prefill 权重和 KV。估算未计量化元数据、算子工作区和框架预留，也未对特定 910B3 内核做实测校准。

混合稠密与 MoE 的模型使用 `first_k_dense_replace` 指定开头的稠密层数，随后零起始层号能被 `moe_layer_freq` 整除的层为 MoE 层（默认频率为 1）。部署估算中，路由专家按 EP 分配，再按 MoE TP 切分 `moe_intermediate_size`。稠密 FFN 和共享专家按 Attention TP 切分。路由按均衡分派计算，布局转换的通信按专家分派与回收近似。PP 将连续模型层尽量均分，显存检查采用权重与 KV 合计最大的流水段。

| 条目 | 必填字段 | 可选字段与单位 |
|---|---|---|
| 模型 | `model`、`vocab_size`、`max_model_len`、`hidden_size`、`intermediate_size`、`num_decoder_layers`、`num_attention_heads` | GQA 可设 `num_key_value_heads`，MoE 可设 `num_experts` 和 `expert_top_k`。默认 KV 头数等于注意力头数，默认专家数为 1。 |
| 设备 | `name`、`Flops`（TFLOP/s）、`Memory_size`（GiB）、`Memory_BW` 和 `ICN`（GiB/s） | `ICN_LL` 为卡间链路延迟，单位 µs，默认 1。 |

也可以从 `genz` 的 `config` 命令复制已有模型配置，修改模型名称和维度后放入 `models` 数组。导入使用 GenZ 的模型结构字段，重新计算派生字段，并忽略质量评测元数据。新架构的算子仍需引擎支持。

命令行和网页使用同一份扩展目录。第一次使用新版 CLI 时先执行 `cargo build --release --locked -p rust_genz`，之后可直接导入 JSON 文件。

```bash
./target/release/genz --import data/import-example.json
./target/release/genz --json '{"model":"lab/Demo-Decoder","system_name":"Lab-Accelerator","stage":"prefill","input_tokens":128}' | jq .Latency
```

默认保存到服务账号的用户数据目录，在 Linux 上为 `${XDG_DATA_HOME:-$HOME/.local/share}/rust-genz/catalog.json`。可在启动 Web 服务和 CLI 前设置同一 `GENZ_CATALOG_DIR`。同一服务的用户共享导入结果，其他已打开的页面在下次交互或刷新时可见，重启后仍然有效。同名同配置的重复导入会跳过。如果与内置名称或别名冲突，或同名条目的配置不同，整批导入会失败，并指出冲突条目。

### 删除已导入配置

在部署页侧栏展开 **删除已导入配置**，选中冲突的模型或设备，核对名称后点击 **确认删除**。删除范围是共享目录中的单个条目。随后可在 **导入模型与设备** 中上传同名新配置，性能曲线会按新参数计算。内置名称及其别名为保留名称，遇到这类冲突时请修改导入文件中的名称。

命令行可列出共享目录中的自定义配置，并按类型和名称删除单项。下面的名称来自导入示例。

```bash
./target/release/genz --list-imported
./target/release/genz --delete model 'lab/Demo-Decoder'
./target/release/genz --delete system 'Lab-Accelerator'
```

JSON 接口支持 `{"command":"imported_catalog"}` 和 `{"command":"delete_catalog","kind":"system","name":"Lab-Accelerator"}`。可将查询得到的配置对象作为 `expected` 传入。服务会在删除前核对完整名称和配置内容，发现条目已变更时提示重新选择。

## 项目结构与计算口径

| 原实现 | Rust 实现 | 职责 |
|---|---|---|
| `GenZ/Models`、`Systems` | `src/config.rs`、`data/` | 88 个模型的配置、名称和别名，13 个硬件配置，支持自定义模型和 NPU |
| `attention`、`ffn`、`mamba`、`get_language_model` | `src/graph.rs` | 生成嵌入、FlashAttention、稠密/MoE FFN、DeepSeek 共享专家、Mamba、通信及嵌套重复层，读写原有模型 CSV |
| `operators`、`operator_base`、`analyse_model`、`power` | `src/analysis.rs`、`src/unit.rs` | 张量维度、字节数、运算量、roofline、量化、驻留、运行时间分解和能耗 |
| `LLM_inference` | `src/inference.rs` | Prefill、decode、chunked、投机推理、beam 合并、显存卸载、最小系统规模、并行搜索和 Pareto 前沿 |
| `collective_times`、`Astra_sim`、外部计算引擎 | `src/network.rs`、`src/backend.rs`、`adapters/` | 解析通信、拓扑映射、ASTRA-sim、SCALE-Sim 周期表、AIConfigurator SDK、PyTorch CUDA 实测 |
| Python 调用、图表和示例 | `bindings/`、`python/`、`Website/`、`notebook/` | 保留 GenZ 导入路径、pandas 表和交互界面。通信公式、组件图和单算子通过 CPython 扩展直接调用 Rust，完整推理通过常驻 Rust 进程执行 |

Rust 的常规推理路径在内存中生成并遍历模型图。每个算子的执行时间取计算、访存与通信时间的最大值。重复层保持压缩表示，在汇总时乘以对应的嵌套次数。原有的 CSV 生成和读取入口仍可用于自定义工作负载。

- `Latency` 是模拟的一步延迟，单位为毫秒。评估分析器自身性能使用墙钟耗时，两者分别记录。
- 原表头中的 MB 和 GB 带宽使用二进制前缀。TFLOPS、MHz、毫秒和 MFLOP 使用十进制前缀。系统字典中的 `Memory_size` 以 GiB 计，NPU 构造参数 `off_chip_mem_size` 以 MiB 计。
- 特征表按 MAC 计数，计时表按每个 MAC 两次浮点运算计数。Prefill 和 decode 的 `Throughput` 沿用 `1000 × batch_size / Latency`。普通 decode 的默认 beam 大小为 4，单束解码传 `"Bb":1`。
- 内置精度包括 `bf16`、`f32`、`fp8`、`fp6`、`fp4`、`int8`、`int4`、`int2`。GEAR 的 `gear_params` 可指定 KV 的压缩位宽、稀疏比例和低秩分量。
- 原项目对完整 prefill/decode 的多种周期层组合会报错。Rust 沿用这一行为。目录中的模型结构和执行方法以源码为准，例如普通注意力使用实际生成的 Logit/Attend 图。能耗函数也沿用原项目的功率系数和换算公式。

## JSON 接口

省略 `command` 等同于 `"command":"model"`。所有结果使用原始表头，表格表示为记录数组。库调用可以直接使用 `rust_genz::api::execute(&request)`。原生接口还提供 `graph::generate`、`analysis::analyze` 和 `inference::model` 等函数。

| command | 主要输入与输出 |
|---|---|
| `catalog`、`systems`、`config`、`npu` | 查询目录、解析模型或系统。模型可传名称或与 ModelConfig 同名字段组成的对象 |
| `model` | `stage` 选 `prefill`、`decode`、`chunked`。支持 `batch_size`、`input_tokens`、`output_tokens`、`Bb`、`tensor_parallel`、`pipeline_parallel`、`expert_parallel`、`bits`、`system_eff` 和 `model_offload` |
| `spec_prefill`、`spec_decode` | 增加 `draft_model`、`num_parallel_tokens`、`token_acceptance_rate`。异构草稿模型可传 `draft_system_config`，包含 `system`、`tp`、`pp`、`ub` |
| `generate`、`components` | 返回原格式的 CSV 文本。`scope` 可选 `full`、`layer`、`mamba`。可传 `sequence_parallel`。独立组件使用 `component` 指定 |
| `analyze` | 读取 `csv_path` 或内联 `csv`，支持 `batch_size`、`beam_size`、`beam_merge`、`intermediate_on_chip` 和原拼写 `model_characterstics` |
| `summary`、`simplify`、`breakdown`、`energy` | 以 `model_df` 为输入。能耗接受 `power` 和按 static、compute、memory、network 顺序排列的 `shares` |
| `parallelism`、`best`、`pareto`、`minimum` | 并行候选、吞吐最高的策略、延迟与吞吐的 Pareto 前沿、最小节点数。`best`、`pareto` 使用 `total_nodes`，`pareto` 支持 `batch_list` |
| `collective`、`divide_npus_count`、`merge_hierarchy`、`network`、`astra` | 通信计时与物理维度映射。集合通信类型编号 1–5 依次为 AllReduce、AllToAll、AllGather、ReduceScatter、MessagePass。GenZ 解析路径支持 1、2、3、5 |
| `offload`、`precision`、`factors`、`expected_tokens` | 卸载有效带宽、精度倍率、因数和投机解码期望 token 数 |

`model_profiling:true` 返回特征表和汇总表。系统容量不足时可用此方式查看所需内存，或设 `model_offload:true` 并观察 `is_offload`。自定义系统支持原来的 `{"real_values":true,"Flops":312,"Memory_size":40,"Memory_BW":1600,"ICN":150}` 形式，也支持 NPU 构造参数，例如 `{"flops":300,"offchip_mem_bw":1200,"off_chip_mem_size":40960}`。

```bash
./target/release/genz --json '{"command":"model","stage":"chunked","model":"mixtral_8x7b","system_name":"GH200_GPU","prefill_kv_sizes":[[128,64]],"decode_kv_sizes":[160,[2,96]],"expert_parallel":2}'
./target/release/genz --json '{"command":"generate","model":"gemma2_9b","scope":"layer","stage":"prefill","input_tokens":10}' | jq -r . > model.csv
./target/release/genz --json '{"command":"analyze","csv_path":"model.csv","system_name":"H100_GPU","batch_size":2}'
```

## Python、Notebook 与网页

在独立的 CPython 3.10 或更新版本环境安装，以便选择正确的 `GenZ` 包。从源码构建 wheel 需要 Cargo。生成的 wheel 同时包含目标平台的 release 可执行文件和 PyO3 扩展。

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install '.[website,notebook]'
python -c 'import GenZ; print(GenZ.__file__)'
streamlit run Website/Home.py
```

源码开发可运行 `cargo build --release --locked` 同时编译命令行和扩展，再设 `PYTHONPATH="$PWD/python"`。可以用 `python -c 'from GenZ._native_loader import native; print(native.__file__)'` 检查已加载的扩展。单独部署命令行时可用 `GENZ_BIN` 指定路径。若缺少扩展，Python 兼容层会通过命令行执行短调用，跨进程开销会影响这些调用的性能。

```python
from GenZ import decode_modeling, get_configs
from GenZ.power import get_energy

model = get_configs("meta-llama/meta-llama-3.1-8b")
out = decode_modeling(model=model, system_name="H100_GPU", batch_size=8,
                      input_tokens=2048, output_tokens=256, Bb=1)
print(out["Latency"], out["Throughput"])
print(out["Runtime_breakdown"].to_dict())
print(out["summary_table"].to_string(index=False))
print(get_energy(out["model_df"]))
```

运行命令、原项目测试基线、差分测试、性能结果和外部后端验收步骤见 [测试与验证](VALIDATION.md)。

