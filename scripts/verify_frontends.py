"""Run the original presentation entry points with Rust as the analysis engine."""

import argparse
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
            assert len(app.get("plotly_chart")) == 3
            baseline = app.dataframe[0].value
            app.radio[0].set_value("PD 分离").run()
            app.selectbox(key="decode_system").select("A100_80GB_GPU").run()
            split = app.dataframe[0].value
            assert split["TTFT (ms)"].equals(baseline["TTFT (ms)"])
            assert (split["KV 传输 (ms)"] > 0).all()
            assert (split["TPOT (ms/token)"] > baseline["TPOT (ms/token)"]).all()
            app.text_input[0].set_value("1，65536").run()
            mixed = app.dataframe[0].value
            assert mixed["并发数"].tolist() == [1, 65536]
            assert mixed["失败原因"].notna().tolist() == [False, True]
            app.text_input[0].set_value("0").run()
            assert app.error and not app.get("plotly_chart")
            app.text_input[0].set_value("1,4").run()
            example = ROOT / "data/import-example.json"
            app.file_uploader[0].set_value((example.name, example.read_bytes(), "application/json")).run()
            app.button[0].click().run()
            assert app.selectbox(key="deployment_model").value == "lab/Demo-Decoder"
            assert app.selectbox(key="prefill_system").value == "Lab-Accelerator"
            app.selectbox(key="decode_system").select("Lab-Accelerator").run()
            assert len(app.get("plotly_chart")) == 3 and not app.error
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
