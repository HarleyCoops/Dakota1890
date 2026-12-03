"""Stage the flagship research showcase and 10-slide presentation deck into a GitHub Pages
directory (for example ../Dakota1890-pages on the gh-pages branch) while preserving cookbook/.

Usage:
    python scripts/stage_gh_pages.py --out-dir _site_preview
    python scripts/stage_gh_pages.py --out-dir ../Dakota1890-pages
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def stage(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dst = out_dir / "assets" / "trillium"
    cookbook_assets_dst = out_dir / "assets" / "cookbook"
    assets_dst.mkdir(parents=True, exist_ok=True)
    cookbook_assets_dst.mkdir(parents=True, exist_ok=True)

    for p in (ROOT / "docs" / "assets" / "trillium").glob("*"):
        if p.is_file():
            shutil.copy2(p, assets_dst / p.name)

    for name in ("run_dashboard.png", "learning_curve.png", "task_heatmap.png", "lookup_conversation.png", "demo.gif"):
        src = ROOT / "cookbook" / "assets" / name
        if src.exists():
            shutil.copy2(src, cookbook_assets_dst / name)

    # Root index.html from docs/showcase/index.html
    showcase_html = (ROOT / "docs" / "showcase" / "index.html").read_text(encoding="utf-8")
    showcase_html = (
        showcase_html
        .replace("../assets/trillium/", "assets/trillium/")
        .replace("../../cookbook/assets/", "assets/cookbook/")
        .replace("../presentation/index.html", "presentation/")
        .replace("../TRILLIUM_POST_TRAINING_BRIEF.md", "https://github.com/HarleyCoops/Dakota1890/blob/main/docs/TRILLIUM_POST_TRAINING_BRIEF.md")
    )
    (out_dir / "index.html").write_text(showcase_html, encoding="utf-8")

    # presentation/index.html from docs/presentation/index.html
    pres_dir = out_dir / "presentation"
    pres_dir.mkdir(parents=True, exist_ok=True)
    pres_html = (ROOT / "docs" / "presentation" / "index.html").read_text(encoding="utf-8")
    pres_html = (
        pres_html
        .replace("../assets/trillium/", "../assets/trillium/")
        .replace("../../cookbook/assets/", "../assets/cookbook/")
        .replace("../showcase/index.html", "../")
    )
    (pres_dir / "index.html").write_text(pres_html, encoding="utf-8")
    (out_dir / ".nojekyll").touch()
    print(f"Staged root showcase and presentation/ into {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    stage(args.out_dir.resolve())
