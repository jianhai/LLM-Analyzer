"""Run the original presentation entry points with Rust as the analysis engine."""

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("suite", choices=["website", "notebooks"])
p.add_argument("--only", nargs="+", help="notebook file stems")
args = p.parse_args()

if args.suite == "website":
    os.chdir(ROOT)
    catalog_dir = tempfile.TemporaryDirectory()
    os.environ["GENZ_CATALOG_DIR"] = catalog_dir.name
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "Website/Home.py"), default_timeout=60).run()
    assert not app.exception, app.exception
    for page in sorted((ROOT / "Website/pages").glob("*.py")):
        app.switch_page(str(page.relative_to(ROOT / "Website"))).run(timeout=60)
        assert not app.exception, app.exception
        if page.name.startswith("4"):
            assert any(t.value == "Coming Soon." for t in app.title)
        elif page.name == "5_Deployment.py":
            assert len(app.get("plotly_chart")) == 8
            baseline = app.dataframe[0].value
            app.radio(key="deployment_mode").set_value("PD 分离").run()
            app.selectbox(key="decode_system").select("A100_80GB_GPU").run()
            split = app.dataframe[0].value
            assert split["TTFT (ms)"].equals(baseline["TTFT (ms)"])
            assert (split["KV 传输 (ms)"] > 0).all()
            assert (split["TPOT (ms/token)"] > baseline["TPOT (ms/token)"]).all()
            speed = "首 token 后输出速度 (tok/s)"
            for frame in (baseline, split):
                expected = 1000 * frame["并发数"] / frame["TPOT (ms/token)"]
                assert frame[speed].tolist() == expected.tolist()
            assert app.metric[2].value == f"{split[speed].iloc[-1]:,.2f}"
            chart = json.loads(app.get("plotly_chart")[2].proto.spec)["data"][0]
            assert chart["y"] == split[speed].tolist()
            def chart_spec(index):
                return json.loads(app.get("plotly_chart")[index].proto.spec)

            capacity = chart_spec(3)
            assert [trace["name"] for trace in capacity["data"]] == ["Prefill", "Decode"]
            assert capacity["data"][0]["y"] == (split["Prefill 单卡权重 (GiB)"] + split["Prefill 单卡 KV (GiB)"]).tolist()
            assert capacity["layout"]["shapes"]
            assert all(trace["y"][0] > 0 for trace in chart_spec(4)["data"])
            for stage, trace in zip(("Prefill", "Decode"), chart_spec(5)["data"]):
                assert trace["name"] == stage
                assert trace["y"] == split[f"{stage} 单卡有效算力 (TFLOP/s)"].tolist()
            app.radio(key="compute_metric").set_value("峰值利用率（%）").run()
            for stage, trace in zip(("Prefill", "Decode"), chart_spec(5)["data"]):
                assert trace["y"] == split[f"{stage} 单卡算力利用率 (%)"].tolist()
            assert chart_spec(5)["layout"]["shapes"][0]["y0"] == 100
            default_operators = app.multiselect(key="decode_operators").value
            reference = {trace["name"]: trace for trace in chart_spec(8)["data"]}
            for index, unit in [(7, "ms/批"), (8, "ms/token")]:
                spec = chart_spec(index)
                axes = {k for k in spec["layout"] if k.startswith(("xaxis", "yaxis"))}
                assert axes == {"xaxis", "yaxis"}
                assert spec["layout"]["xaxis"]["title"]["text"] == "并发数"
                assert unit in spec["layout"]["yaxis"]["title"]["text"]
                assert spec["layout"]["hovermode"] == "x unified" and spec["layout"]["showlegend"]
                assert len({trace["line"]["color"] for trace in spec["data"]}) == len(spec["data"])
            for selected in [[], default_operators[:1], default_operators[1:4], default_operators]:
                app.multiselect(key="decode_operators").set_value(selected).run()
                assert len(app.get("plotly_chart")) == (9 if selected else 8)
                if selected:
                    assert chart_spec(8)["data"] == [reference[name] for name in selected]
            app.multiselect(key="decode_operators").set_value(["P→D KV transfer"]).run()
            transfer_trace = chart_spec(8)["data"][0]
            assert transfer_trace["name"] == "P→D KV transfer"
            assert all(abs(a - b / 127) < 1e-10 for a, b in zip(transfer_trace["y"], split["KV 传输 (ms)"]))
            app.multiselect(key="decode_operators").set_value(default_operators).run()
            next(w for w in app.number_input if w.label == "输出 tokens").set_value(1).run()
            assert app.metric[2].value == "—" and app.dataframe[0].value[speed].isna().all()
            assert len(app.get("plotly_chart")) == 5
            next(w for w in app.number_input if w.label == "输出 tokens").set_value(128).run()
            app.text_input[0].set_value("1，65536").run()
            mixed = app.dataframe[0].value
            assert mixed["并发数"].tolist() == [1, 65536]
            assert mixed["失败原因"].notna().tolist() == [False, True]
            assert mixed[speed].isna().tolist() == [False, True]
            assert chart_spec(3)["data"][0]["marker"]["symbol"][-1] == "x"
            assert chart_spec(4)["data"][0]["y"][-1] is None
            assert chart_spec(5)["data"][0]["y"][-1] is None
            assert all(trace["y"][-1] is None and not trace["connectgaps"] for trace in chart_spec(8)["data"])
            app.text_input[0].set_value("0").run()
            assert app.error and not app.get("plotly_chart")
            app.text_input[0].set_value("1,4").run()
            example = ROOT / "data/import-example.json"
            app.file_uploader[0].set_value((example.name, example.read_bytes(), "application/json")).run()
            app.button[0].click().run()
            assert app.selectbox(key="deployment_model").value == "lab/Demo-Decoder"
            assert app.selectbox(key="prefill_system").value == "Lab-Accelerator"
            app.selectbox(key="decode_system").select("Lab-Accelerator").run()
            assert len(app.get("plotly_chart")) == 9 and not app.error
            imported_metrics = app.dataframe[0].value
            for category, name in [("设备", "Lab-Accelerator"), ("模型", "lab/Demo-Decoder")]:
                app.selectbox(key="delete_selection").select(f"{category} · {name}").run()
                app.button(key="delete_confirm").click().run()
                assert not app.exception, app.exception
                assert any(f"已删除「{name}」" in msg.value for msg in app.success)
                if category == "设备":
                    for pool in ("prefill_system", "decode_system"):
                        assert app.selectbox(key=pool).value == "H100_GPU"
                        assert name not in app.selectbox(key=pool).options
                    assert app.selectbox(key="deployment_model").value == "lab/Demo-Decoder"
                else:
                    assert name not in app.selectbox(key="deployment_model").options
                    assert app.selectbox(key="deployment_model").value == "meta-llama/Llama-3.1-8B"
            changed = json.loads(example.read_bytes())
            changed["models"][0]["num_decoder_layers"] *= 2
            upload = ("replacement.json", json.dumps(changed).encode(), "application/json")
            app.file_uploader[0].set_value(upload).run()
            app.button[0].click().run()
            app.selectbox(key="decode_system").select("Lab-Accelerator").run()
            updated = app.dataframe[0].value
            assert (updated["TTFT (ms)"] > imported_metrics["TTFT (ms)"]).all()
            assert (updated["TPOT (ms/token)"] > imported_metrics["TPOT (ms/token)"]).all()
            assert (updated[speed] < imported_metrics[speed]).all()
            assert len(app.get("plotly_chart")) == 9 and not app.error
            app.radio(key="deployment_mode").set_value("PD 共置").run()
            glm = ROOT / "data/glm-5.3-w4a8c8-ascend-910b3.json"
            legacy = json.loads(glm.read_bytes())
            del legacy["models"][0]["default_precision"]
            del legacy["models"][0]["w4a8c8_compute_dtype"]
            app.file_uploader[0].set_value((glm.name, json.dumps(legacy).encode(), "application/json")).run()
            app.button[0].click().run()
            app.number_input(key="prefill_tp").set_value(4).run()
            app.selectbox(key="prefill_ep").select(16).run()
            precision = next(w for w in app.selectbox if w.label == "计算精度")
            assert precision.value == "w4a8c8"
            assert any("按 FP16 算力" in msg.value for msg in app.caption)
            glm_frame = app.dataframe[0].value
            assert glm_frame["Prefill 单卡权重 (GiB)"].tolist() == [24.47991943359375] * 2
            assert glm_frame["Prefill 单卡 KV (GiB)"].tolist() == [468 / 1024] * 2
            assert any("共 16 张卡" in msg.value for msg in app.caption)
            assert any("Attention DP 4" in msg.value for msg in app.caption)
            assert len(app.get("plotly_chart")) == 8 and not app.error
            precision.select("int8").run()
            assert (app.dataframe[0].value["Prefill 单卡权重 (GiB)"] == 2 * glm_frame["Prefill 单卡权重 (GiB)"]).all()
            precision.select("w4a8c8").run()
            app.radio(key="deployment_mode").set_value("PD 分离").run()
            app.selectbox(key="decode_system").select("Ascend-910B3-64GiB-HCCS").run()
            app.number_input(key="decode_tp").set_value(4).run()
            app.selectbox(key="decode_ep").select(16).run()
            next(w for w in app.number_input if "有效总带宽" in w.label).set_value(1200.).run()
            assert any("共 32 张卡" in msg.value for msg in app.caption)
            app.checkbox(key="mtp_enabled").check().run()
            mtp_frame = app.dataframe[0].value
            assert (mtp_frame["平均每轮输出 tokens"].between(1.79, 1.8)).all()
            assert any("共 32 张卡" in msg.value for msg in app.caption)
            app.slider(key="mtp_acceptance").set_value(0).run()
            rejected = app.dataframe[0].value
            assert (rejected["预计解码轮数"] == 127.).all()
            assert (rejected[speed] < mtp_frame[speed]).all()
            assert not app.exception, app.exception
        else:
            assert app.get("plotly_chart"), f"No comparison chart in {page}"
        print(page.name, "OK", flush=True)
    catalog_dir.cleanup()
else:
    import nbformat
    from nbclient import NotebookClient

    for path in sorted((ROOT / "notebook").glob("*.ipynb")):
        if args.only and path.stem not in args.only:
            continue
        with tempfile.TemporaryDirectory() as d:
            nb = nbformat.read(path, as_version=4)
            if path.stem == "GenZ_on_colab":
                # Installation is tested by the wheel smoke test; exercise the notebook
                # on the local kernel without running Colab-specific %pip commands.
                nb.cells[1].source = "import GenZ"
            shutil.copy2(ROOT / "notebook/utils.py", Path(d) / "utils.py")
            NotebookClient(
                nb,
                timeout=180,
                kernel_name="python3",
                resources={"metadata": {"path": d}},
            ).execute()
            print(path.name, "OK", flush=True)
