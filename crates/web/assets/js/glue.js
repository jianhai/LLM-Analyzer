// ECharts 与 Leptos/WASM 的薄胶水:全局持有实例,按 id 增量更新
(function () {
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
    const chart = getChart(id);
    if (chart) { chart.setOption(option, true); return true; }
    return false;
  };

  window.rfChartResize = (id) => {
    const chart = getChart(id);
    if (chart) chart.resize();
    return true;
  };

  window.rfChartDispose = (id) => {
    const chart = getChart(id);
    if (chart) chart.dispose();
    return true;
  };
})();
