# 测试与验证

以下命令从 LLM-Analyzer 目录运行。标准解析后端可独立构建、测试。跨语言差分需要相邻的 GenZ-LLM-Analyzer 源码和 Python 环境。测试分别衡量模型预测值与分析器自身的墙钟耗时。

## 架构拆分后的复测（2026-12-07）

环境为 Linux x86-64、Intel Core Ultra 5 125H、rustc 1.100.1、CPython 3.10.22、Streamlit 1.65.0。目录操作使用临时的 `GENZ_CATALOG_DIR`。

| 检查 | 实际结果 |
|---|---|
| 内核与兼容接口 | 原有 26 项 Rust 测试和新增的内存双池计时后端测试通过，格式与 Clippy 通过。独立 `genz-core` 的依赖树只含 CSV 与 Serde 相关库，Cargo 源码包可独立编译。 |
| 行为快照 | 重构前后逐字段比较了 GPT-2 CLI、Python DataFrame 和 GLM TP4／EP16 扫描。PD 共置、PD 分离、MTP、超显存、输出 1 token 及无效长度的原有数值、空值与错误一致。新增 Roofline 指标按 FLOPs、HBM 字节和毫秒单独核算。 |
| 上游差分 | 两种矩阵各有 258 个数值结果一致、6 个双方拒绝的组合。Python 公开调用的 pandas 结构和数值一致，27 项短调用含网络辅助函数通过。 |
| 发布包与前端 | 从 sdist 构建 Linux cp310-abi3 wheel，独立虚拟环境加载包内 CLI 与扩展。首页及五个子页回归、15 个 Notebook 通过。从源码目录以外启动真实 Streamlit 服务，两次健康检查成功，首页图片与下载内容通过 HTTP 校验。重启后可查询并使用导入条目，同名替换改变了 TTFT，删除后目录恢复为空。 |
| 可选后端 | ASTRA-sim `4ce9ecfe746a` 四种集合通信与非均匀 AllToAll 测试生成器的逐 rank 周期匹配。SCALE-Sim 的 9 组表查询匹配。AIConfigurator `d5fb9da2e643` 的 H100 SOL 规格、算子和四种完整推理匹配。PyTorch 2.5.1+cpu 重放了 75 个 CUDA API 事件，30 个 FP16 输出校验和一致。本机无 NVIDIA GPU，真实 CUDA 内核耗时和原作者私有 Chakra 生成器均未实测。 |

## 构建和快速检查

```bash
cargo test -p genz-core --locked
cargo tree -p genz-core --locked
cargo fmt --all --check
cargo test --release --workspace --locked
cargo clippy --all-targets --workspace --locked -- -D warnings
cargo build --release --locked
./target/release/genz --json '{"model":"gpt-2","stage":"prefill","input_tokens":128}' |
    python -c 'import json,sys; r=json.load(sys.stdin); print(r["Latency"], r["Throughput"])'
```

预期延迟约为 0.231904209 毫秒。原生集成测试覆盖嵌套重复、零 token 专家、beam 合并、量化和驻留、CSV 算子、网络维度切分、周期表查询以及容量不足时的 profiling 和卸载。另有 Rust 单元测试核对 CUDA 调度的 einsum 方程、张量形状和重复次数。

## 与原项目逐项比较

验证时使用的参考提交为 `bc2df484b9cf2d1cd9ea6c881afab3ac980a2a07`。建议在单独的 Python 3.10 环境安装参考项目的依赖。若已有环境，可以直接使用该环境的解释器。

```bash
export GENZ_REFERENCE="$(cd ../GenZ-LLM-Analyzer && pwd)"
export GENZ_CATALOG_DIR="$(mktemp -d)"
python -m venv /tmp/genz-validation-venv
. /tmp/genz-validation-venv/bin/activate
python -m pip install "$GENZ_REFERENCE" pytest
python scripts/verify.py --reference "$GENZ_REFERENCE" --matrix --repeat 9
python scripts/verify.py --reference "$GENZ_REFERENCE" --parallel-matrix --repeat 5
python scripts/verify_python.py --reference "$GENZ_REFERENCE" --repeat 5
python scripts/verify_components.py --reference "$GENZ_REFERENCE" --repeat 11 --loops 1024
```

- `verify.py --catalog-only` 检查模型配置、名称和别名、硬件目录，以及 88 个模型在 prefill、decode、chunked 时生成的 CSV 图。比较算子顺序、类型、维度、驻留、重复计数和 einsum 字典，数字文本按其数值解析。
- MoE 图的历史对照显式传入原 Python 路径实际使用的专家宽度、层频率与共享专家数。部署估算由 `cargo test --test catalog_import --test deployment` 按张量维度核算，覆盖 GLM 示例的 Attention TP4、MoE TP1、EP16 共享 16 卡与 W4A8C8 显存，另测独立 MoE TP、CP、非均分 PP、PD 传输及 MTP 的接受、拒绝、权重驻留和短输出。前端检查覆盖 PD 双池卡数、MTP 接受率控件与首 token 后输出速度。
- `--matrix` 对全部模型运行三个阶段，在不同模型间轮换使用 13 个硬件预设。264 次执行中 258 次返回结果，6 次双方均拒绝。后者来自完整 prefill/decode 对多种周期层组合的限制。脚本同时比较模型表、汇总、延迟、吞吐、运行时间分解和卸载状态。
- `--parallel-matrix` 再对 88 个模型轮换 TP 1/2/4、PP 2/3、兼容的 EP 1/2、批量 1/4/13 和精度。该组另有 258 个有效结果和 6 个双方均拒绝的组合，有效结果的最低加速比为 42.96×。两组矩阵合计 516 个完整数值对照。
- 另有 21 个固定场景覆盖稠密、MoE、DeepSeek、Mamba、8 种精度、GEAR、投机推理、异构草稿模型、卸载和并行。检查能耗、并行搜索、Pareto 前沿和最小系统规模。浮点容差为相对 `1e-10`、绝对 `1e-12`，字符串、记录键和列表顺序须匹配。
- `verify_python.py` 分别启动两个解释器，检查实际导入的包路径，用 pandas 对照列、索引、数据类型和嵌套的张量形状。包括不同批量的逐行分析、自定义单位、用户提供的 NPU、模型目录与搜索。可用 `--bindings` 指向待验收的 wheel 安装目录。
- `verify_components.py` 单独验收 24 种公开短调用。对照通信公式、嵌入、注意力、FFN、Mamba、GEMM、自定义配置、并行候选、投机解码期望值和卸载带宽，检查列表、元组、枚举成员与数值。另测原地修改模型与算子、两次返回的图相互独立、pickle 往返和深拷贝。耗时以每批 1024 次调用的均值取 11 批中位数。两个解释器交替执行，在支持 CPU 亲和性的系统上使用同一逻辑核。一旦某项中位耗时超过原版，脚本以非零状态退出。装好原版 Chakra 后，加 `--network` 再检查三个拓扑辅助函数。
- 源码中的 Norm、Avg、Special_Func 依赖 CSV 路径未提供的图节点。两种实现均无法从该 CSV 格式执行这三种占位算子。

## 性能验收

同机运行 release 版本。矩阵中每个成功场景预热后各测 3 次，21 个固定场景各测 9 次，以中位数判定。每轮交换先后顺序。Python 参考端直接调用函数，Rust 使用常驻 CLI。Rust 计时包含 JSON 编解码、输入输出管道和结果读取。Python 兼容层另行计入 pandas 表构造。任一已测场景的 Rust 中位耗时超过参考值，脚本以非零状态退出。

下表记录一次本地复测。CPU 为 Intel Core Ultra 5 125H，Linux x86-64，rustc 1.100.1，Python 3.10.22，NumPy 1.26.4，pandas 2.3.3。表中的毫秒是用户等待分析器返回结果的时间。命令输出中的 `Latency` 则是目标硬件的推理延迟预测值。

| 工作负载 | Python 毫秒 | Rust 毫秒 | 加速比 |
|---|---:|---:|---:|
| GPT-2 prefill，批量 8，输入 2048 | 29.359 | 0.586 | 50.12× |
| Llama 3.1 8B decode，批量 8，beam 4 | 32.766 | 0.627 | 52.29× |
| Mixtral decode，FP8，TP/EP/PP 均为 2 | 118.095 | 1.428 | 82.72× |
| DeepSeek MoE chunked | 88.315 | 1.131 | 78.10× |
| Mixtral 仅生成特征表 | 2.496 | 0.382 | 6.53× |

该次矩阵的 258 个成功场景最低为 38.83×。21 个固定场景为 6.53×–82.72×。这些数字限定于该机器、输入和测试方法。复测时可用脚本输出获得本机数据。

同一台机器上，单独测量 CPython 3.10 兼容入口时，27 项短调用均通过性能门槛。下列单位为每次调用的微秒，使用 `verify_components.py --network --repeat 11 --loops 1024` 在同一逻辑核复测。点对点通信只有约 0.12 微秒，纳秒级波动对其比值影响较大。

| 独立 Python 调用 | 原版 µs | Rust 兼容入口 µs |
|---|---:|---:|
| 点对点通信公式 | 0.116 | 0.114 |
| 生成输入嵌入层 | 0.504 | 0.343 |
| 混合专家 FFN prefill | 1.827 | 1.185 |
| Mamba prefill | 11.828 | 4.816 |
| 已构造的 GEMM 计算 roofline | 63.172 | 25.699 |
| 将并行维度分配到物理网络 | 23.686 | 0.641 |

Linux 下可以加测每次都启动新进程的开销。下列命令需要 GNU time。本机一次 7 轮复测中，GPT-2 prefill 的中位耗时为 Python 1189.841 毫秒、Rust 5.251 毫秒，中位峰值常驻内存分别为 259472 KiB、4552 KiB。

```bash
python scripts/verify.py --cold-start --catalog-only --repeat 7
```

## 测试安装包、网页和笔记本

```bash
pkgdir="$(mktemp -d)"
python -m pip wheel --no-deps . -w "$pkgdir"
python -m pip install --no-deps --target "$pkgdir/installed" "$pkgdir"/*.whl
env -u GENZ_BIN python scripts/verify_python.py --bindings "$pkgdir/installed" --repeat 5
env -u GENZ_BIN python scripts/verify_components.py --bindings "$pkgdir/installed"
```

这一步从独立目录加载 wheel、包内 Rust 可执行文件和 CPython 原生扩展。Web 和 Notebook 需要额外的呈现依赖，建议在单独环境中安装。Notebook 验收还用到了下一节的 ASTRA 可执行文件。Jupyter 的 `python3` 内核须能导入当前版本的 GenZ 和这些依赖。

```bash
python -m pip install '.[website,notebook]'
PYTHONPATH="$PWD/python" python scripts/verify_frontends.py website
PYTHONPATH="$PWD/python" python scripts/verify_frontends.py notebooks
```

网页在临时工作目录检查首页图片和五个子页面。三个比较页须生成 Plotly 图，技术比较页保留占位标题。部署页核对样例资源、配置增删与替换、PD/MTP、容量失败、首 token 后速度、流水段与算子联动。Notebook 测试在临时目录从头执行 15 个示例。Colab 示例的安装单元在本地运行时跳过，后续计算单元正常执行。

## 可选后端

### ASTRA-sim

常规 ASTRA 仿真需要 congestion-unaware analytical 可执行文件。Rust 原生写入 Chakra ET，每次调用使用独立的临时工作目录。以下命令展示本次使用的版本和构建方式。系统需已安装 C++ 编译器、CMake、Protobuf 的 protoc 和开发库，以及该 ASTRA 版本的构建依赖。

```bash
simdir="$(mktemp -d)"
git clone https://github.com/astra-sim/astra-sim.git "$simdir/astra"
git -C "$simdir/astra" checkout 4ce9ecfe746a3ee5fe47559a11d91644d641fa7f
git -C "$simdir/astra" submodule update --init --recursive
chakra_proto="$simdir/astra/extern/graph_frontend/chakra/schema/protobuf"
protoc -I "$chakra_proto" --cpp_out="$chakra_proto" "$chakra_proto/et_def.proto"
cmake -S "$simdir/astra/build/astra_analytical" -B "$simdir/build" -DBUILDTARGET=congestion_unaware
cmake --build "$simdir/build" --parallel 6
export GENZ_ASTRA_BIN="$simdir/build/bin/AstraSim_Analytical_Congestion_Unaware"
```

原项目的对照测试还会调用 Chakra 的文本转换器。下面将 Python 包路径指向 ASTRA 子模块固定的 Chakra 版本 `0e3cd40c569f0a4cacb6d961bb56be53407abd2f`。

```bash
chakra_src="$simdir/astra/extern/graph_frontend/chakra"
mkdir -p "$simdir/python"
ln -s "$chakra_src" "$simdir/python/chakra"
protoc -I "$chakra_src/schema/protobuf" --python_out="$chakra_src/schema/protobuf" "$chakra_src/schema/protobuf/et_def.proto"
export PYTHONPATH="$simdir/python${PYTHONPATH:+:$PYTHONPATH}"
python -m pip install protobuf pyyaml
python -m chakra.src.converter.converter --help
python scripts/verify_components.py --network
python scripts/verify_backends.py astra
```

脚本把原仓库的 ASTRA 包装器和启动脚本复制到临时目录，重定位其中写死的路径。两端使用同一仿真器。新版 ASTRA 日志在 rank 前加了时间戳，原解析器会把时间戳当作 rank，故测试直接读取原包装器产出的逐 rank 仿真日志。4 个节点、524288 字节、150 GB/s 和 1000 ns 条件下，四种通信的每个 rank 都返回下列周期数。

| 集合通信 | 拓扑 | 每个 rank 的周期数 |
|---|---|---:|
| AllReduce | Ring | 29152 |
| AllToAll | FullyConnected | 4892 |
| AllGather | Switch | 18556 |
| ReduceScatter | Ring | 14596 |

上述四个案例的分析器端到端实测加速比分别为 9.31×、9.41×、10.62× 和 10.72×。

非均匀 AllToAll 的原包装器调用开发机上的扩展 Chakra 生成器，固定为 4 个 rank、64 MiB 和权重 0.1、0.2、0.3、0.4。Rust 保留相同的调用约定。仓库内提供独立的测试生成器，根据目的 rank 的权重写入点对点 ET。原包装器和 Rust 包装器分别调用它，再运行同一个真实 ASTRA-sim，两边的四个 rank 均得到 377998、336331、294665、377998 周期。

```bash
python scripts/verify_backends.py imbalance-fixture
```

该结果验证的是上述测试负载。公开 Chakra 子模块的生成器缺少 `--output` 和 `--default_load_imbalance` 接口，原作者扩展生成的 ET 与周期仍待核对。若已有对应的解释器，可直接切换到原扩展验收。

```bash
GENZ_CHAKRA_PYTHON=/path/to/extended-chakra/bin/python python scripts/verify_backends.py imbalance
```

### SCALE-Sim 和 AIConfigurator

SCALE-Sim 使用上游的预先测量周期表，字段为 `B,M,N,K,256,128`。通过 `GENZ_SCALE_SIM_CSV` 或系统配置 `scale_sim_csv` 指定实际表。原仓库未附开发机上的周期表。测试向两个实现提供相同的小型周期表，验证 GEMM、Logit、Attend 的维度映射、三种 MXU 配置和频率换算。该三算子表的一次复测中，原版耗时 2.885 毫秒，Rust 耗时 0.324 毫秒。

```bash
python scripts/verify_backends.py scale
```

AIConfigurator 使用参考仓库中的子模块及其数据库。测试查询 h100_sxm 上的硬件规格、bf16/fp8 的 GEMM、上下文与生成注意力，并对比四种完整推理调用的时间与结果。本次四个场景的分析器加速比为 26.08×–31.31×。测试模式是 SDK 的 SOL。子模块将四种枚举的 bfloat16 成员更名为 float16，对照脚本只在原版的测试进程补上旧名称。

```bash
git -C "$GENZ_REFERENCE" submodule update --init GenZ/aiconfigurator
python -m pip install "$GENZ_REFERENCE/GenZ/aiconfigurator"
export PYTHONPATH="$GENZ_REFERENCE/GenZ/aiconfigurator/src${PYTHONPATH:+:$PYTHONPATH}"
export GENZ_BACKEND_PYTHON="$(command -v python)"
python scripts/verify_backends.py profiled
```

### PyTorch CUDA 实测

`real-hw` 通过 PyTorch 在 CUDA 上执行 FP16 einsum，用同步后的计时中位数作为算子实测值。当前验证机只有 Intel Arc 核显。本机用 PyTorch 2.5.1 CPU 版重放了两端的调用。测试记录请求的设备与精度，将张量分配重定向至 CPU，执行相同的 FP16 einsum 并逐次校验输出。GEMM、Logit、Attend 和两个 beam 合并算子共 75 个事件完全匹配，包括 30 个输出校验和、预热、同步顺序及缓存清理。两端也均拒绝了同一不兼容的 GEMM 输入。

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.5.1+cpu'
python scripts/verify_cuda_contract.py
```

CPU 重放丢弃所有耗时样本。实际 GPU 内核耗时和 CUDA 后端的分析器速度，需要在有 NVIDIA 设备、装有匹配 CUDA 版 PyTorch 的环境运行以下命令。

```bash
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name())'
GENZ_BACKEND_PYTHON="$(command -v python)" python scripts/verify_backends.py cuda
```

脚本检查 GEMM、Logit、Attend 的 GPU 测量值均为正，重复采样的中位数比在 0.5–2.0 内，并检查整张算子表的分析器中位耗时。GPU 单次内核计时存在抖动，整表的分析器性能门槛为 Rust 耗时不超过原版。原版 GEMM 实测路径对输入维度有额外的相等断言，比较样例选用双方均可执行的方阵。

## 对照上游 pytest 基线

先让参考解释器能导入上面的 Chakra 模块，再在上游测试目录运行同一套用例。原套件依赖以测试目录为起点的相对路径。以下命令可在仓库外保存两份 JUnit 报告。

```bash
rust_bindings="$PWD/python"
report_dir="$(mktemp -d)"
(cd "$GENZ_REFERENCE/tests" && PYTHONPATH="$GENZ_REFERENCE${PYTHONPATH:+:$PYTHONPATH}" python -m pytest -q --junitxml="$report_dir/reference.xml")
(cd "$GENZ_REFERENCE/tests" && PYTHONPATH="$rust_bindings${PYTHONPATH:+:$PYTHONPATH}" python -m pytest -q --junitxml="$report_dir/rust.xml")
```

本次两边均为 17 项中的 9 项通过、8 项失败，失败用例名称相同。现有断言沿用旧版延迟和算子表、旧通信参数名 `num_AR_nodes` 和早期可用下标访问的运行时间分解。保留上游测试原貌，回归依据是同一参考提交的实际结果及前述独立差分检查。
