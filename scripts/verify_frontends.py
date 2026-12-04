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
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "Website/Home.py"), default_timeout=60).run()
    assert not app.exception, app.exception
    for page in sorted((ROOT / "Website/pages").glob("*.py")):
        app.switch_page(str(page.relative_to(ROOT / "Website"))).run(timeout=60)
        assert not app.exception, app.exception
        if page.name.startswith("4"):
            assert any(t.value == "Coming Soon." for t in app.title)
        else:
            assert app.get("plotly_chart"), f"No comparison chart in {page}"
        print(page.name, "OK", flush=True)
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
