"""Interactive deployment analysis backed by the Rust deployment_sweep command."""
import json
import math
from pathlib import Path
import re

import pandas as pd
import plotly.graph_objects as go
from plotly.colors import qualitative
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


def delete_selected(kind, name, expected):
    try:
        call("delete_catalog", kind=kind, name=name, expected=expected)
    except (ValueError, RuntimeError) as exc:
        st.session_state["delete_feedback"] = (False, str(exc))
    else:
        st.session_state["delete_feedback"] = (True, f"已删除「{name}」，现在可以重新导入同名配置。")


def delete_controls(imported):
    with st.expander("删除已导入配置"):
        feedback = st.session_state.pop("delete_feedback", None)
        if feedback:
            ok, message = feedback
            (st.success if ok else st.error)(message)
        choices = {
            f"{label} · {name}": (kind, name, spec)
            for group, kind, label in [("models", "model", "模型"), ("systems", "system", "设备")]
            for name, spec in sorted(imported[group].items())
        }
        if not choices:
            st.caption("当前没有已导入的模型或设备。")
            return
        selected = st.selectbox("待删除配置", choices, index=None, placeholder="选择模型或设备",
                                key="delete_selection")
        if selected in choices:
            kind, name, spec = choices[selected]
            st.caption("删除会对同一服务的所有用户生效。")
            st.button(f"确认删除「{name}」", key="delete_confirm", on_click=delete_selected,
                      args=(kind, name, spec))


@st.cache_data(show_spinner=False)
def builtin_presets():
    return call("catalog", builtin_only=True)["configs"], call("systems", builtin_only=True)


@st.cache_data(max_entries=128, show_spinner=False)
def evaluate_builtin(request):
    return call("deployment_sweep", **request)


def pool_controls(title, key, systems, experts):
    st.subheader(title)
    if st.session_state.get(f"{key}_system") not in systems:
        st.session_state[f"{key}_system"] = "H100_GPU"
    hardware = st.selectbox("加速器型号", systems, key=f"{key}_system")
    spec = systems[hardware]
    st.caption(f"单卡 {spec['Memory_size']} GiB · 显存带宽 {spec['Memory_BW']:,} GiB/s")
    a, b = st.columns(2)
    tp = a.number_input("Attention TP", min_value=1, value=1, key=f"{key}_tp")
    divisors = [n for n in range(1, math.isqrt(experts) + 1) if experts % n == 0]
    ep = b.selectbox(
        "专家并行 EP", sorted(set(divisors) | {experts // n for n in divisors}),
        key=f"{key}_ep", help=f"模型共有 {experts} 个专家。"
    )
    c, d = st.columns(2)
    pp = c.number_input("流水线并行 PP", min_value=1, value=1, key=f"{key}_pp")
    cp = d.number_input("上下文并行 CP", min_value=1, value=1, key=f"{key}_cp")
    e, f = st.columns(2)
    moe_tp = e.number_input("MoE TP", min_value=1, value=1, key=f"{key}_moe_tp") if experts > 1 else 1
    dp = f.number_input("Attention DP（0 为自动）", min_value=0, value=0, key=f"{key}_dp")
    pool = dict(system=hardware, tp=tp, moe_tp=moe_tp, ep=ep, pp=pp, cp=cp)
    if dp:
        pool["attention_dp"] = dp
    return pool, st.empty()


def add_limit_line(fig, xs, limit, label, *, align="left"):
    if not xs:
        return
    start, end = min(xs), max(xs)
    fig.add_shape(type="line", xref="x", x0=start, x1=end, yref="y", y0=limit, y1=limit,
                  line=dict(color="#868B95", dash="dot"))
    # Plotly annotations use log coordinates on this axis, while shapes use data coordinates.
    fig.add_annotation(xref="x", x=math.log10(start if align == "left" else end),
                       yref="y", y=limit, text=label, showarrow=False,
                       xanchor=align, yanchor="bottom")


def curve(rows, key, title, unit, color, limit=None, height=240):
    xs = [row["concurrency"] for row in rows]
    ys = [row.get(key) for row in rows]
    fig = go.Figure(go.Scatter(
        x=xs, y=ys, mode="lines+markers",
        connectgaps=False, line=dict(color=color, width=3),
        marker=dict(size=7, color=color),
        hovertemplate=f"并发 %{{x}}<br>{title} %{{y:,.2f}} {unit}<extra></extra>",
    ))
    if limit is not None:
        add_limit_line(fig, [x for x, y in zip(xs, ys) if y is not None], limit,
                       f"有效总带宽 {limit:,.1f} {unit}", align="right")
    fig.update_layout(
        height=height, margin=dict(l=8, r=12, t=25 if limit is not None else 8, b=8), showlegend=False,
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


STAGES = {"prefill": ("Prefill", "#007A78"), "decode": ("Decode", "#4D63BD")}
RESOURCE_CHART_HEIGHT = 300


def resource_curve(rows, metric, limit_key, unit):
    xs = [row["concurrency"] for row in rows]
    fig = go.Figure()
    limits = {}
    for stage, (name, color) in STAGES.items():
        samples = [row.get("stages", {}).get(stage, {}) for row in rows]
        ys = [s.get(metric) for s in samples]
        valid_xs = [x for x, y in zip(xs, ys) if y is not None]
        if not valid_xs:
            continue
        limit = next((s[limit_key] for s in samples if s.get(limit_key)), None)
        if metric == "compute_utilization_pct":
            limit = 100.0
        if limit is not None:
            limits.setdefault(limit, {})[name] = valid_xs
        custom = []
        marker = "circle" if stage == "prefill" else "diamond"
        symbols = []
        for s, y in zip(samples, ys):
            details = ""
            if y is not None:
                if metric == "compute_utilization_pct":
                    details += f"<br>有效算力 {s['compute_tflops']:.2f} / 峰值 {s[limit_key]:.2f} TFLOP/s"
                elif limit:
                    details += f"<br>占上限 {100 * y / limit:.1f}%"
                if metric == "hbm_gib":
                    details += f"<br>权重 {s['weights_gib']:.2f} GiB · KV {s['kv_gib']:.2f} GiB"
            custom.append(details)
            symbols.append("x" if limit and y is not None and y > limit else marker)
        fig.add_scatter(x=xs, y=ys, name=name, mode="lines+markers", connectgaps=False,
                        line=dict(color=color, dash="solid" if stage == "prefill" else "dash"),
                        marker=dict(size=8, symbol=symbols), customdata=custom,
                        hovertemplate=f"{name} · 并发 %{{x}}<br>%{{y:,.2f}} {unit}%{{customdata}}<extra></extra>")
    if not fig.data:
        st.caption("当前并发点没有可展示的阶段数据。")
        return
    for limit, stages in limits.items():
        limit_xs = [x for stage_xs in stages.values() for x in stage_xs]
        add_limit_line(fig, limit_xs, limit, f"{' / '.join(stages)} 上限 {limit:,.1f} {unit}")
    fig.update_layout(height=RESOURCE_CHART_HEIGHT, margin=dict(l=8, r=12, t=25, b=6),
                      legend=dict(orientation="h", y=-0.24), yaxis=dict(title=unit, rangemode="tozero"))
    concurrency_axis(fig, xs)
    st.plotly_chart(fig, config={"displayModeBar": False})


def concurrency_axis(fig, xs):
    fig.update_xaxes(type="log", title_text="并发数", tickmode="array" if len(xs) <= 8 else "auto",
                     tickvals=xs if len(xs) <= 8 else None, ticktext=list(map(str, xs)) if len(xs) <= 8 else None)


def operator_roofline(profile, pp_index, selected, styles, unit, stage):
    card = profile["roofline_by_pp"][pp_index]
    points = {op: card[op] for op in selected if op in card}
    peak = profile["peak_compute_tflops"]
    bandwidth = profile["peak_bandwidth_gib_s"]
    slope = bandwidth * 2**30 / 1e12  # TFLOP/s per FLOP/B
    ridge = peak / slope
    intensities = {op: work["flops"] / work["hbm_bytes"] for op, work in points.items()}
    x_values = [ridge, *intensities.values()]
    start, end = min(x_values) / 2, max(x_values) * 2
    fig = go.Figure()
    fig.add_scatter(x=[start, ridge, end], y=[slope * start, peak, peak], mode="lines",
                    name="硬件上限", line=dict(color="#868B95", dash="dot"), hoverinfo="skip")
    for op, work in points.items():
        intensity = intensities[op]
        rate = work["flops"] / (work["ms"] * 1e9)
        ceiling = min(peak, intensity * slope)
        fig.add_scatter(x=[intensity], y=[rate], mode="markers", name=op,
                        marker=dict(color=styles[op]["color"], size=10),
                        customdata=[[work["ms"], 100 * rate / ceiling]],
                        hovertemplate=(f"{op}<br>算术强度 %{{x:,.2f}} FLOP/B<br>有效算力 %{{y:,.2f}} TFLOP/s"
                                       f"<br>占该强度上限 %{{customdata[1]:.1f}}%<br>单卡耗时 %{{customdata[0]:,.3f}} {unit}<extra></extra>"))
    fig.update_layout(height=440, showlegend=False, hovermode="x unified",
                      xaxis=dict(type="log", title="算术强度（FLOP/B）"),
                      yaxis=dict(type="log", title="单卡有效算力（TFLOP/s）"),
                      margin=dict(l=8, r=12, t=18, b=12))
    st.plotly_chart(fig, key=f"{stage}_roofline", config={"displayModeBar": False})
    st.caption(f"虚线按单卡 HBM 带宽 {bandwidth:,.1f} GiB/s 和峰值算力 {peak:,.1f} TFLOP/s 绘制。"
               f"拐点为 {ridge:,.2f} FLOP/B，左侧受带宽上限约束，右侧受算力上限约束。")
    if not points:
        st.caption("所选项在这张代表卡上没有可绘制的算术强度。纯通信项可在耗时图中查看。")


def operator_timing(xs, samples, selected, styles, unit, concurrency, stage):
    totals = [sum(s.values()) if s else 0. for s in samples]
    fig = go.Figure()
    for op in selected:
        ys = [s.get(op, 0.0) if s is not None else None for s in samples]
        shares = [100 * y / total if total else None for y, total in zip(ys, totals)]
        fig.add_scatter(x=xs, y=ys, customdata=shares, name=op, mode="lines+markers", connectgaps=False,
                        line=styles[op],
                        hovertemplate=f"{op}　%{{y:,.3f}} {unit}（%{{customdata:.1f}}%）<extra></extra>")
    fig.add_vline(x=concurrency, line=dict(color="#868B95", width=1, dash="dot"), layer="below")
    concurrency_axis(fig, xs)
    fig.update_layout(height=440, hovermode="x unified", showlegend=True,
                      yaxis=dict(title=f"耗时（{unit}）", rangemode="tozero"),
                      legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom"),
                      margin=dict(l=8, r=12, t=18, b=12))
    st.plotly_chart(fig, key=f"{stage}_operator_timing", config={"displayModeBar": False})


def operator_comparison(rows, stage):
    name, _ = STAGES[stage]
    xs = [row["concurrency"] for row in rows]
    profiles = [row.get("stages", {}).get(stage, {}) for row in rows]
    samples = [p.get("operators_ms") for p in profiles]
    available = {x: p for x, p in zip(xs, profiles) if p.get("operators_ms")}
    if not available:
        st.caption(f"当前配置没有可展示的 {name} 算子耗时。")
        return
    peaks = {}
    for profile in available.values():
        for op, ms in profile["operators_ms"].items():
            peaks[op] = max(ms, peaks.get(op, 0.0))
    ranked = sorted(peaks, key=peaks.get, reverse=True)
    dashes = ("solid", "dash", "dot")
    styles = {op: dict(color=qualitative.T10[i % len(qualitative.T10)], dash=dashes[i % len(dashes)])
              for i, op in enumerate(ranked)}
    pp = len(next(iter(available.values()))["roofline_by_pp"])
    controls = st.columns([3, 1, 1] if pp > 1 else [3, 1])
    selected = controls[0].multiselect(f"{name} 算子与通信", ranked, default=ranked[:6], key=f"{stage}_operators",
                                       help="两图共用算子选项和颜色，默认选择耗时峰值最高的六项。")
    concurrency = controls[1].selectbox("Roofline 并发数", list(available), index=len(available) - 1,
                                        key=f"{stage}_roofline_concurrency")
    pp_stage = 1
    if pp > 1:
        pp_stage = controls[2].selectbox("Roofline 流水段", range(1, pp + 1), key=f"{stage}_roofline_pp")
    if not selected:
        return
    unit = "ms/批" if stage == "prefill" else "ms/token"
    left, right = st.columns(2)
    with left:
        st.markdown("**单卡 Roofline**")
        operator_roofline(available[concurrency], pp_stage - 1, selected, styles, unit, stage)
    with right:
        st.markdown("**算子耗时对照**")
        operator_timing(xs, samples, selected, styles, unit, concurrency, stage)
        st.caption("耗时累计各流水段的同名算子，竖虚线标记左图所选并发数。")


with st.sidebar:
    st.header("部署配置")
    import_controls()
    imported = call("imported_catalog")
    delete_controls(imported)
    models, systems = builtin_presets()
    models.update(imported["models"])
    systems.update(imported["systems"])
    model_names = sorted(models)
    if st.session_state.get("deployment_model") not in models:
        st.session_state["deployment_model"] = "meta-llama/Llama-3.1-8B"
    model = st.selectbox("模型", model_names, key="deployment_model")
    cfg = models[model]
    precisions = ["bf16", "w4a8c8", "fp8", "fp6", "fp4", "f32", "int8", "int4", "int2"]
    default_bits = cfg.get("default_precision", "bf16")
    bits = st.selectbox("计算精度", precisions, index=precisions.index(default_bits),
                        format_func=str.upper, key=f"precision_{model}_{default_bits}")
    if bits == "w4a8c8":
        compute_dtype = cfg.get("w4a8c8_compute_dtype", "int8").upper()
        st.caption(f"算子计算时间按 {compute_dtype} 算力估算。矩阵权重按 4 位打包，激活与 KV 缓存按 8 位计量。显存估算未计量化元数据和框架预留。")
    a, b = st.columns(2)
    input_len = a.number_input("输入 tokens", min_value=1, value=1024)
    output_len = b.number_input("输出 tokens", min_value=1, value=128)
    st.caption(f"模型上下文上限 {cfg['max_model_len']:,} tokens")
    points = st.text_input("并发请求数", "1, 2, 4, 8, 16, 32, 64", help="可用逗号、空格或换行分隔。")
    mode = st.radio("部署形态", ["PD 共置", "PD 分离"], horizontal=True, key="deployment_mode")
    split = mode == "PD 分离"
    mtp = None
    if st.checkbox("启用 MTP 多 token 预测", key="mtp_enabled"):
        drafts = st.number_input("每轮额外候选 token 数", min_value=1, max_value=8, value=1, key="mtp_drafts")
        acceptance = st.slider("候选 token 条件接受率（%）", 0, 100, 80, key="mtp_acceptance")
        st.caption("按一个可复用的预测模块估算。接受率为场景假设，可填入业务实测值。")
        mtp = dict(draft_tokens=drafts, acceptance_rate=acceptance / 100)
    prefill, prefill_summary = pool_controls("Prefill 资源" if split else "共享资源", "prefill", systems, cfg["num_experts"])
    decode = None
    bandwidth = None
    if split:
        st.divider()
        decode, decode_summary = pool_controls("Decode 资源", "decode", systems, cfg["num_experts"])
        bandwidth = st.number_input("P → D 有效总带宽（GiB/s）", min_value=0.01, value=50.0,
                                    help="整个批次跨资源池传输 KV 缓存可用的聚合带宽。")

st.title("推理部署分析")
st.write("查看并发请求数如何影响首 token 延迟、逐 token 延迟和首 token 后的总输出速度。")
pools = [prefill, decode] if split else [prefill]

try:
    tokens = re.split(r"[\s,，]+", points.strip())
    if not all(token.isascii() and token.isdecimal() and len(token) <= 5 for token in tokens):
        raise ValueError("并发请求数请输入 1 至 65536 的整数，多个值用逗号或空格分隔。")
    request = dict(
        model=model, bits=bits, input_tokens=input_len, output_tokens=output_len,
        concurrency=[int(token) for token in tokens], prefill=prefill, decode=decode, link_gib_s=bandwidth, mtp=mtp,
    )
    mutable = model in imported["models"] or any(p["system"] in imported["systems"] for p in pools)
    rows = call("deployment_sweep", **request) if mutable else evaluate_builtin(request)
except (ValueError, RuntimeError) as exc:
    st.error(str(exc))
    st.stop()

summaries = [(prefill_summary, prefill, rows[0]["prefill_layout"])]
if split:
    summaries.append((decode_summary, decode, rows[0]["decode_layout"]))
for placeholder, pool, layout in summaries:
    cards = layout["cards"]
    grouping = f"Attention DP {layout['attention_dp']}"
    if cfg["num_experts"] > 1:
        grouping += f"，MoE 副本 {layout['moe_dp']}"
    placeholder.caption(f"占用 {cards:,} 张卡 · 每段 {cards // pool['pp']} 张 · {grouping}")
devices = sum(layout["cards"] for _, _, layout in summaries)
st.caption(f"{model}　·　{bits.upper()}　·　{mode}　·　{' / '.join(p['system'] for p in pools)}　·　共 {devices} 张卡")

valid = [row for row in rows if "error" not in row]
if valid:
    focus = valid[-1]
    st.subheader("并发性能曲线")
    st.caption(f"指标卡显示最大可行并发 {focus['concurrency']} 的结果，悬停可查看其他并发点。")
    metrics = [
        ("ttft_ms", "首 token 延迟 · TTFT", "ms", "#007A78"),
        ("tpot_ms", "逐 token 延迟 · TPOT", "ms/token", "#4D63BD"),
        ("post_first_token_tok_s", "首 token 后输出速度", "tok/s", "#AE6018"),
    ]
    for column, (key, title, unit, color) in zip(st.columns(3), metrics):
        with column.container(border=True):
            value = focus[key]
            st.metric(f"{title} ({unit})", f"{value:,.2f}" if value is not None else "—")
            if value is not None:
                curve(rows, key, title, unit, color)
    if output_len == 1:
        st.caption("每个请求仅输出首 token，TPOT 和首 token 后输出速度均无定义。")
else:
    st.warning("当前配置下所有并发点均无法运行，请查看明细中的原因。")

st.subheader("单卡 HBM、带宽与算力")
capacity_col, bandwidth_col = st.columns(2)
with capacity_col:
    st.markdown("**峰值 HBM 需求**")
    resource_curve(rows, "hbm_gib", "capacity_gib", "GiB")
with bandwidth_col:
    st.markdown("**平均 HBM 读写带宽**")
    resource_curve(rows, "hbm_bandwidth_gib_s", "peak_bandwidth_gib_s", "GiB/s")
st.caption("容量取权重与 KV 合计最大的卡，Decode 取生成期间峰值。叉号表示超过单卡容量。带宽按各流水段执行期间的片外读写字节除以耗时，展示最高的单卡均值。悬停可查看占上限的比例。")

compute_col, transfer_col = st.columns(2)
with compute_col:
    st.markdown("**单卡算力**")
    compute_plot = st.container()
    compute_metric = st.radio("单卡算力指标", ["有效算力（TFLOP/s）", "峰值利用率（%）"],
                              horizontal=True, key="compute_metric", label_visibility="collapsed")
    with compute_plot:
        if compute_metric == "有效算力（TFLOP/s）":
            resource_curve(rows, "compute_tflops", "peak_compute_tflops", "TFLOP/s")
        else:
            resource_curve(rows, "compute_utilization_pct", "peak_compute_tflops", "%")
    st.caption("有效算力按单卡运算量除以本流水段执行时间估算，一次乘加计 2 次运算。曲线取各流水段的最高单卡均值，利用率以该池在所选计算精度下的峰值为分母。")
if split and output_len > 1 and valid:
    with transfer_col:
        st.markdown("**跨池 P → D 带宽**")
        curve(rows, "pd_average_gib_s", "P → D 平均带宽", "GiB/s", "#AE6018",
              limit=bandwidth, height=RESOURCE_CHART_HEIGHT)
        st.caption("整池平均带宽等于交接数据量除以首 token 后的整批耗时，包含链路空闲时间。虚线为传输期间采用的有效总带宽。")

st.subheader("算子 Roofline 与耗时对照")
st.caption("左图按所选流水段代表卡的算子 FLOPs、HBM 读写字节和执行时间估算。两图中同色表示同一算子。"
           "Prefill 耗时按整批计，Decode 按首 token 后每个输出 token 均摊。")
prefill_tab, decode_tab = st.tabs(["Prefill 算子", "Decode 算子"])
with prefill_tab:
    operator_comparison(rows, "prefill")
with decode_tab:
    if output_len > 1:
        operator_comparison(rows, "decode")
    else:
        st.caption("每条请求只生成首 token，没有 Decode 步。")

st.subheader("并发点明细")
if 0 < len(valid) < len(rows):
    st.warning(f"{len(rows) - len(valid)} 个并发点无法运行，曲线仅显示可行点。")

labels = {
    "concurrency": "并发数", "ttft_ms": "TTFT (ms)", "tpot_ms": "TPOT (ms/token)",
    "post_first_token_tok_s": "首 token 后输出速度 (tok/s)", "elapsed_ms": "整批耗时 (ms)",
    "prefill_weights_gib": "Prefill 单卡权重 (GiB)", "prefill_kv_gib": "Prefill 单卡 KV (GiB)",
}
if split:
    labels["kv_transfer_ms"] = "KV 传输 (ms)"
if mtp:
    labels["mtp_expected_rounds"] = "预计解码轮数"
    labels["mtp_tokens_per_round"] = "平均每轮输出 tokens"
if len(valid) != len(rows):
    labels["error"] = "失败原因"
frame = pd.DataFrame(rows).reindex(columns=labels)
frame = frame.rename(columns=labels)
for stage, (name, _) in STAGES.items():
    if any(stage in row.get("stages", {}) for row in rows):
        profiles = [row.get("stages", {}).get(stage, {}) for row in rows]
        frame[f"{name} 单卡 HBM 需求 (GiB)"] = [s.get("hbm_gib") for s in profiles]
        frame[f"{name} 单卡 HBM 带宽 (GiB/s)"] = [s.get("hbm_bandwidth_gib_s") for s in profiles]
        frame[f"{name} 单卡有效算力 (TFLOP/s)"] = [s.get("compute_tflops") for s in profiles]
        frame[f"{name} 单卡算力利用率 (%)"] = [s.get("compute_utilization_pct") for s in profiles]
st.dataframe(frame, hide_index=True)

with st.expander("计算口径"):
    st.markdown(
        "- 每个并发点是一批同时到达、输入输出等长的请求。整批依次经过 PP 各段，"
        "估算排除排队、跨批流水重叠和连续批处理。\n"
        "- **TTFT** 为 Prefill 耗时，首 token 随 Prefill 完成返回。"
        "**TPOT** 为首 token 后的预计总耗时除以后续 token 数，包含 PD 分离时的一次跨池传输。\n"
        "- **首 token 后输出速度（tok/s）** = 并发数 × 1000 ÷ TPOT（ms/token），表示这批请求合计每秒生成的后续 token 数。\n"
        "- **CP** 按上下文切分 KV，估算各层跨卡注意力结果合并和 Prefill 查询交换。"
        "显存容量按 GenZ 的权重与 KV 估算，未计入运行框架的显存预留。"
    )
    st.markdown(
        "- Attention 与 MoE 复用同一批卡。自动 DP 采用能同时容纳 Attention TP × CP 和 MoE TP × EP 分组的最小卡数，再乘以 PP。各 Attention 副本均分并发，路由专家按均衡分派估算。\n"
        "- MTP 使用一个与末层结构相同的预测块，复用嵌入和输出头。Prefill 建立额外 KV，Decode 串行提议候选，主模型一次验证多个位置。每轮至少产出一个 token，剩余输出不足时缩短验证。接受率按每条请求估算，未模拟批内各请求接受长度不同导致的额外调度开销。"
    )
