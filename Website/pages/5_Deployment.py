"""Interactive deployment analysis backed by the Rust deployment_sweep command."""
import json
import math
from pathlib import Path
import re

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from GenZ._bridge import call


st.set_page_config(page_title="推理部署分析 · Rust_GenZ", layout="wide")


def import_controls():
    with st.expander("导入模型与设备"):
        st.caption("上传 JSON 配置后，同一服务的用户均可选择新条目。")
        example = Path(__file__).resolve().parents[2] / "data" / "import-example.json"
        st.download_button("下载 JSON 示例", example.read_bytes(), file_name=example.name,
                           mime="application/json")
        st.caption("设备的 Flops 为 TFLOP/s，Memory_size 为 GiB，Memory_BW 和 ICN 为 GiB/s，ICN_LL 为 µs。")
        upload = st.file_uploader("选择配置文件", type=["json"])
        if st.button("导入配置", disabled=upload is None):
            try:
                result = call("import_catalog", bundle=json.loads(upload.getvalue()))
            except (ValueError, RuntimeError, RecursionError) as exc:
                st.error(f"导入失败 · {exc}")
            else:
                models, systems = result["models"], result["systems"]
                st.success(f"已新增 {len(models)} 个模型、{len(systems)} 个设备，跳过 {result['skipped']} 个相同条目。")
                if models:
                    st.session_state["deployment_model"] = models[0]
                if systems:
                    st.session_state["prefill_system"] = systems[0]


@st.cache_data(max_entries=128, show_spinner=False)
def evaluate(request):
    return call("deployment_sweep", **request)


def pool_controls(title, key, systems, experts):
    st.subheader(title)
    st.session_state.setdefault(f"{key}_system", "H100_GPU")
    hardware = st.selectbox("加速器型号", systems, key=f"{key}_system")
    spec = systems[hardware]
    st.caption(f"单卡 {spec['Memory_size']} GiB · 显存带宽 {spec['Memory_BW']:,} GiB/s")
    a, b = st.columns(2)
    tp = a.number_input("张量并行 TP", min_value=1, value=1, key=f"{key}_tp")
    divisors = [n for n in range(1, math.isqrt(experts) + 1) if experts % n == 0]
    ep = b.selectbox(
        "专家并行 EP", sorted(set(divisors) | {experts // n for n in divisors}),
        key=f"{key}_ep", help=f"模型共有 {experts} 个专家。"
    )
    c, d = st.columns(2)
    pp = c.number_input("流水线并行 PP", min_value=1, value=1, key=f"{key}_pp")
    cp = d.number_input("上下文并行 CP", min_value=1, value=1, key=f"{key}_cp")
    st.caption(f"{title}占用 {tp * ep * pp * cp:,} 张卡")
    return dict(system=hardware, tp=tp, ep=ep, pp=pp, cp=cp)


def curve(rows, key, title, unit, color):
    xs = [row["concurrency"] for row in rows]
    fig = go.Figure(go.Scatter(
        x=xs, y=[row.get(key) for row in rows], mode="lines+markers",
        connectgaps=False, line=dict(color=color, width=3),
        marker=dict(size=7, color=color),
        hovertemplate=f"并发 %{{x}}<br>{title} %{{y:,.2f}} {unit}<extra></extra>",
    ))
    fig.update_layout(
        height=240, margin=dict(l=8, r=12, t=8, b=8), showlegend=False,
        font=dict(family='"Inter", "Noto Sans CJK SC", sans-serif', size=13),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(title="并发请求数（对数刻度）", type="log",
                   tickmode="array" if len(xs) <= 8 else "auto",
                   tickvals=xs if len(xs) <= 8 else None,
                   ticktext=[str(x) for x in xs] if len(xs) <= 8 else None,
                   showgrid=False),
        yaxis=dict(title=unit, rangemode="tozero", gridcolor="rgba(120,135,150,.22)"),
    )
    st.plotly_chart(fig, theme="streamlit", config={"displayModeBar": False})


with st.sidebar:
    st.header("部署配置")
    import_controls()
    models, systems = call("catalog")["configs"], call("systems")
    model_names = sorted(models)
    st.session_state.setdefault("deployment_model", "meta-llama/Llama-3.1-8B")
    model = st.selectbox("模型", model_names, key="deployment_model")
    cfg = models[model]
    bits = st.selectbox("计算精度", ["bf16", "fp8", "fp6", "fp4", "f32", "int8", "int4", "int2"])
    a, b = st.columns(2)
    input_len = a.number_input("输入 tokens", min_value=1, value=1024)
    output_len = b.number_input("输出 tokens", min_value=1, value=128)
    st.caption(f"模型上下文上限 {cfg['max_model_len']:,} tokens")
    points = st.text_input("并发请求数", "1, 2, 4, 8, 16, 32, 64", help="可用逗号、空格或换行分隔。")
    mode = st.radio("部署形态", ["PD 共置", "PD 分离"], horizontal=True)
    split = mode == "PD 分离"
    prefill = pool_controls("Prefill 资源" if split else "共享资源", "prefill", systems, cfg["num_experts"])
    decode = None
    bandwidth = None
    if split:
        st.divider()
        decode = pool_controls("Decode 资源", "decode", systems, cfg["num_experts"])
        bandwidth = st.number_input("P → D 有效总带宽（GiB/s）", min_value=0.01, value=50.0,
                                    help="整个批次跨资源池传输 KV 缓存可用的聚合带宽。")

st.title("推理部署分析")
st.write("查看并发请求数如何影响首 token 延迟、逐 token 延迟和输出吞吐量。")
pools = [prefill, decode] if split else [prefill]
devices = sum(p["tp"] * p["ep"] * p["pp"] * p["cp"] for p in pools)
st.caption(f"{model}　·　{bits.upper()}　·　{mode}　·　{' / '.join(p['system'] for p in pools)}　·　共 {devices} 张卡")

try:
    tokens = re.split(r"[\s,，]+", points.strip())
    if not all(token.isascii() and token.isdecimal() and len(token) <= 5 for token in tokens):
        raise ValueError("并发请求数请输入 1 至 65536 的整数，多个值用逗号或空格分隔。")
    rows = evaluate(dict(
        model=model, bits=bits, input_tokens=input_len, output_tokens=output_len,
        concurrency=[int(token) for token in tokens], prefill=prefill, decode=decode, link_gib_s=bandwidth,
    ))
except (ValueError, RuntimeError) as exc:
    st.error(str(exc))
    st.stop()

valid = [row for row in rows if "error" not in row]
if valid:
    focus = valid[-1]
    st.subheader("并发性能曲线")
    st.caption(f"指标卡显示最大可行并发 {focus['concurrency']} 的结果，悬停可查看其他并发点。")
    metrics = [
        ("ttft_ms", "首 token 延迟 · TTFT", "ms", "#007A78"),
        ("tpot_ms", "逐 token 延迟 · TPOT", "ms/token", "#4D63BD"),
        ("throughput_tok_s", "输出吞吐量", "tok/s", "#AE6018"),
    ]
    for column, (key, title, unit, color) in zip(st.columns(3), metrics):
        with column.container(border=True):
            value = focus[key]
            st.metric(f"{title} ({unit})", f"{value:,.2f}" if value is not None else "—")
            if value is None:
                st.caption("仅输出首 token 时，TPOT 无定义。")
            else:
                curve(rows, key, title, unit, color)
else:
    st.warning("当前配置下所有并发点均无法运行，请查看明细中的原因。")

st.subheader("并发点明细")
if 0 < len(valid) < len(rows):
    st.warning(f"{len(rows) - len(valid)} 个并发点无法运行，曲线仅显示可行点。")

labels = {
    "concurrency": "并发数", "ttft_ms": "TTFT (ms)", "tpot_ms": "TPOT (ms/token)",
    "throughput_tok_s": "输出吞吐 (tok/s)", "elapsed_ms": "整批耗时 (ms)",
}
if split:
    labels["kv_transfer_ms"] = "KV 传输 (ms)"
if len(valid) != len(rows):
    labels["error"] = "失败原因"
frame = pd.DataFrame(rows).reindex(columns=labels)
st.dataframe(frame.rename(columns=labels), hide_index=True)

with st.expander("计算口径"):
    st.markdown(
        "- 每个并发点是一批同时到达、输入输出等长的请求。整批依次经过 PP 各段，"
        "估算排除排队、跨批流水重叠和连续批处理。\n"
        "- **TTFT** 为 Prefill 耗时，首 token 随 Prefill 完成返回。"
        "**TPOT** 取首、末两个 Decode 步耗时的均值，另加均摊到后续 token 的 KV 传输时间。\n"
        "- **输出吞吐量** = 并发数 × 每请求输出 token 数 ÷ 整批耗时（秒）。"
        "PD 分离按整批提示词的逻辑 KV 字节数和有效总带宽估算一次传输。\n"
        "- **CP** 按上下文切分 KV，估算各层跨卡注意力结果合并和 Prefill 查询交换。"
        "显存容量按 GenZ 的权重与 KV 估算，未计入运行框架的显存预留。"
    )
