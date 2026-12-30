"""Build the GitHub Pages-ready interactive static site from actual analysis outputs."""

from __future__ import annotations

import html
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs"
CHARTS = ROOT / "outputs" / "charts"
REPORTS = ROOT / "outputs" / "reports"
SITE_ASSETS = ROOT / "site_assets"
NOTEBOOK = ROOT / "notebooks" / "Titanic_Exploratory_Data_Analysis.ipynb"
REPO_URL = "https://github.com/vishakan07/titanic-eda"
NOTEBOOK_HTML = "Titanic_Exploratory_Data_Analysis.html"


def render_notebook_html() -> Path:
    """Copy the executed notebook's exported HTML (images embedded) into docs/."""
    DOCS.mkdir(parents=True, exist_ok=True)
    exported = NOTEBOOK.with_suffix(".html")
    if not exported.exists():
        cmd = [
            sys.executable,
            "-m",
            "jupyter",
            "nbconvert",
            "--to",
            "html",
            "--embed-images",
            str(NOTEBOOK),
            "--output",
            NOTEBOOK_HTML,
            "--output-dir",
            str(DOCS),
        ]
        subprocess.run(cmd, cwd=ROOT, check=True)
        return DOCS / NOTEBOOK_HTML
    target = DOCS / NOTEBOOK_HTML
    shutil.copy2(exported, target)
    return target


def build_index(chart_files: list[Path]) -> Path:
    chart_cards = "\n".join(
        f"""        <figure class="card">
          <a href="charts/{html.escape(p.name)}" target="_blank" rel="noopener">
            <img src="charts/{html.escape(p.name)}" alt="{html.escape(p.stem.replace('_', ' '))}" loading="lazy">
          </a>
          <figcaption>{html.escape(p.stem.replace('_', ' ').title())}</figcaption>
        </figure>"""
        for p in chart_files
    )
    template = (SITE_ASSETS / "index_template.html").read_text(encoding="utf-8")
    page = (
        template.replace("{{NOTEBOOK_HREF}}", html.escape(NOTEBOOK_HTML))
        .replace("{{REPO_URL}}", html.escape(REPO_URL))
        .replace("{{CHART_CARDS}}", chart_cards)
    )
    index = DOCS / "index.html"
    index.write_text(page, encoding="utf-8")
    (DOCS / ".nojekyll").write_text("", encoding="utf-8")
    return index


def write_raw_dataset_csv() -> Path:
    """Export the raw Seaborn Titanic dataset for client-side load/reset."""
    sys.path.insert(0, str(ROOT))
    from src.data_loading import load_titanic_dataset

    df = load_titanic_dataset()
    data_dir = DOCS / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    target = data_dir / "titanic_raw.csv"
    df.to_csv(target, index=False)
    return target


def main() -> None:
    chart_files = sorted(CHARTS.glob("*.png"))
    if not chart_files:
        raise FileNotFoundError("No charts found in outputs/charts/")

    # Refresh copied artifacts
    for name in ("charts", "reports", "styles.css", "app.js"):
        target = DOCS / name
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()
    shutil.copytree(CHARTS, DOCS / "charts")
    shutil.copytree(REPORTS, DOCS / "reports")
    shutil.copy2(SITE_ASSETS / "styles.css", DOCS / "styles.css")
    shutil.copy2(SITE_ASSETS / "app.js", DOCS / "app.js")

    raw_csv = write_raw_dataset_csv()
    notebook_html = render_notebook_html()
    index = build_index(chart_files)
    print(f"site built: {index}")
    print(f"notebook html: {notebook_html}")
    print(f"raw dataset csv: {raw_csv}")
    print(f"charts copied: {len(chart_files)}")


if __name__ == "__main__":
    main()
