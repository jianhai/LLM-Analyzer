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
};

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
    option = hydrate(option);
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
    option = hydrate(option);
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
