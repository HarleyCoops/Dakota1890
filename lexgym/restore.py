"""Restore the published graph and task bank without fabricating raw OCR."""
import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

from .tasks import generate

SOURCE = json.loads(Path(__file__).with_name("source_v1.json").read_text())
HUB = "https://huggingface.co/datasets/HarleyCooper/riggs1890-lexicon-graph/resolve"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def restore(root, cache):
    import pyarrow.parquet as pq

    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        graph = stage / "lexicon_graph"
        tasks = stage / "lexgym_tasks"
        graph.mkdir()
        tasks.mkdir()
        for name, expected in SOURCE["sha256"].items():
            folder, filename = name.split("/")
            dest = (graph if folder == "graph" else tasks) / filename
            if cache:
                shutil.copyfile(cache / name, dest)
            else:
                with urlopen(f"{HUB}/{SOURCE['revision']}/{name}", timeout=120) as response:
                    with dest.open("wb") as out:
                        shutil.copyfileobj(response, out)
            verify(dest, expected)

        pages = set()
        for path in graph.glob("*.parquet"):
            with path.with_suffix(".jsonl").open("w", encoding="utf-8", newline="\n") as out:
                for row in pq.read_table(path).to_pylist():
                    if "page" in row:
                        pages.add(row["page"])
                    print(json.dumps(row, ensure_ascii=False), file=out)
        if pages != set(range(95, 431)):
            raise ValueError("Incomplete dictionary scan coverage")
        rebuilt = stage / "replay"
        generate(graph, rebuilt)
        for path in rebuilt.iterdir():
            verify(path, SOURCE["sha256"]["tasks_jsonl/" + path.name])
        for src in (graph, tasks):
            dest = root / src.name
            if dest.exists():
                for path in src.iterdir():
                    verify(dest / path.name, digest(path))
        for src in (graph, tasks):
            if not (root / src.name).exists():
                src.rename(root / src.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, help="Local copy of the pinned Hub snapshot")
    args = parser.parse_args()
    restore(args.root, args.cache)
