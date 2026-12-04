// ECharts 与 Leptos/WASM 的薄胶水:全局持有实例,按 id 增量更新
(function () {
// ECharts option 经 JSON 序列化,无法携带函数;"fn:NAME" 字符串在 setOption 前
// 替换为注册表中的真函数(Task 12 起用于 log 轴刻度格式化,Task 13 可复用)
const FNS = {
  // SI 前缀格式化 log 轴刻度:1e15 → "1P",3.2e8 → "320M",非整值保留 3 位
  logTick: (v) => {
    if (v <= 0 || !isFinite(v)) return String(v);
    const units = ["", "K", "M", "G", "T", "P", "E"];
    // +1e-9 防 10^15/3=4.999… 浮点误差把 1P 格式化成 1.00e+3T
    const e = Math.floor(Math.log10(v) / 3 + 1e-9);
    if (e < 0 || e >= units.length) return v.toExponential(1);
    const m = v / Math.pow(10, 3 * e);
    return (Number.isInteger(m) ? m : m.toPrecision(3)) + units[e];
  },
  // 千分位整数(Task 13:y 轴 ms / x 轴 token 数)
  commaTick: (v) => Number(v).toLocaleString("en-US"),
  // 千分位 + 2 位小数(GiB 数值)
  comma2: (v) =>
    Number(v).toLocaleString("en-US", {
      minimumFractionDigits: 2,
      maximumFractionDigits: 2,
    }),
  // 堆叠柱 tooltip(axis trigger):各类 ms 与占柱内百分比
  brkTip: (params) => {
    if (!Array.isArray(params) || params.length === 0) return "";
    const total = params.reduce((s, p) => s + (p.value || 0), 0);
    const head = params[0].axisValueLabel || params[0].name;
    const lines = params
      .filter((p) => p.value > 0)
      .map((p) => {
        const pct = total > 0 ? ((p.value / total) * 100).toFixed(1) : "0";
        const ms = p.value.toLocaleString("en-US", { maximumFractionDigits: 2 });
        return p.marker + " " + p.seriesName + ": " + ms + " ms (" + pct + "%)";
      });
    const tot = total.toLocaleString("en-US", { maximumFractionDigits: 2 });
    return "<b>" + head + "</b><br>" + lines.join("<br>") + "<br>合计: " + tot + " ms";
  },
  // KV 增长当前工作点 tooltip(params 为单点 [ctx, GiB])
  kvCurTip: (p) =>
    "<b>当前工作点</b><br>ctx = " +
    Number(p.value[0]).toLocaleString("en-US") +
    " token<br>每卡需求 " +
    Number(p.value[1]).toLocaleString("en-US", { maximumFractionDigits: 2 }) +
    " GiB",
};

// 深色主题默认值:Rust 侧 option 只写系列色,文字/轴线基色在这里统一注入。
// applyDefaults(base, o):叶子以 o 为准,o 未指定的键由 base 补齐。
// 字体与 style.css 同体系:轴刻度/数字等宽,标题等宽小字(仪器风),正文 Plex Sans。
const C_TEXT = "#e8ebf2";
const C_MUTE = "#8d97a9";
const C_FAINT = "#5c6675";
const C_LINE = "#323949";
const F_SANS = '"IBM Plex Sans", -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif';
const F_MONO = '"IBM Plex Mono", ui-monospace, "SF Mono", Menlo, monospace';
const DARK_BASE = {
  backgroundColor: "transparent",
  textStyle: { color: C_MUTE, fontFamily: F_SANS },
  title: { textStyle: { color: C_TEXT, fontFamily: F_MONO }, subtextStyle: { color: C_FAINT, fontFamily: F_MONO } },
  legend: { textStyle: { color: C_MUTE, fontFamily: F_MONO } },
  xAxis: {
    axisLabel: { color: C_MUTE, fontFamily: F_MONO },
    axisLine: { lineStyle: { color: C_LINE } },
    axisTick: { lineStyle: { color: C_LINE } },
    nameTextStyle: { color: C_FAINT, fontFamily: F_MONO },
    splitLine: { lineStyle: { color: "#222734" } },
  },
  yAxis: {
    axisLabel: { color: C_MUTE, fontFamily: F_MONO },
    axisLine: { lineStyle: { color: C_LINE } },
    axisTick: { lineStyle: { color: C_LINE } },
    nameTextStyle: { color: C_FAINT, fontFamily: F_MONO },
    splitLine: { lineStyle: { color: "#222734" } },
  },
};

function applyDefaults(base, o) {
  if (Array.isArray(o) || o === null || typeof o !== "object") return o;
  const r = {};
  for (const k in o) r[k] = k in base ? applyDefaults(base[k], o[k]) : o[k];
  for (const k in base) if (!(k in r)) r[k] = base[k];
  return r;
}

function hydrate(o) {
  if (typeof o === "string" && o.startsWith("fn:")) {
    return FNS[o.slice(3)] || o;
  }
  if (Array.isArray(o)) return o.map(hydrate);
  if (o && typeof o === "object") {
    const r = {};
    for (const k in o) r[k] = hydrate(o[k]);
    return r;
  }
  return o;
}


  function getChart(id) {
    if (typeof echarts === "undefined") {
      console.error("rfChart: echarts 未加载(echarts.min.js 应在 glue.js 之前引入)");
      return null;
    }
    const el = document.getElementById(id);
    if (!el) return null;
    return echarts.getInstanceByDom(el);
  }

  window.rfChartInit = (id, option) => {
    option = applyDefaults(DARK_BASE, hydrate(option));
    if (typeof echarts === "undefined") {
      console.error("rfChart: echarts 未加载,跳过 init(" + id + ")");
      return false;
    }
    const el = document.getElementById(id);
    if (!el) {
      console.error("rfChart: 找不到元素 #" + id);
      return false;
    }
    const chart = echarts.getInstanceByDom(el) || echarts.init(el);
    chart.setOption(option);
    return true;
  };

  window.rfChartUpdate = (id, option) => {
    option = applyDefaults(DARK_BASE, hydrate(option));
    const chart = getChart(id);
    if (chart) { chart.setOption(option, true); return true; }
    return false;
  };

  window.rfChartResize = (id) => {
    const chart = getChart(id);
    if (chart) chart.resize();
    return true;
  };

  window.rfChartClear = (id) => {
    const chart = getChart(id);
    if (chart) chart.clear();
    return true;
  };

  window.rfChartDispose = (id) => {
    const chart = getChart(id);
    if (chart) chart.dispose();
    return true;
  };
})();
