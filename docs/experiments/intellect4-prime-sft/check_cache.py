"""Exercise the configured source/cache layout offline with synthetic Parquet rows."""

import tempfile
import tomllib
from pathlib import Path

import datasets
import pyarrow as pa
import pyarrow.parquet as pq


def check() -> None:
    here = Path(__file__).resolve().parent
    attempt = tomllib.loads((here / "attempt-2048.toml").read_text())
    candidate = tomllib.loads((here / "candidate-bf16.toml").read_text())
    assert attempt["model"]["reduce_dtype"] == "float32"
    assert candidate["model"]["reduce_dtype"] == "bfloat16"
    attempt["model"]["reduce_dtype"] = "bfloat16"
    attempt["name"] = candidate["name"]
    assert attempt == candidate, "The proposed experiment should change only reduction precision"
    data = candidate["data"]
    assert candidate["model"]["seq_len"] == data["seq_len"] == 2048
    assert data["batch_size"] * data["seq_len"] == 131072
    source, = data["source"]
    relative = Path(source["dataset"]).relative_to("/volume/datasets")
    assert ".." not in relative.parts and len(relative.parts) >= 2, relative

    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp) / "datasets"
        folder = cache / relative
        folder.mkdir(parents=True)
        parquet = folder / "train.parquet"
        ids = list(range(8))
        pq.write_table(pa.table({"id": ids}), parquet)
        for _ in range(4):
            rows = datasets.load_dataset(str(folder), split=source["split"], cache_dir=str(cache))
            assert list(rows["id"]) == ids
            assert rows.cache_files
            for item in rows.cache_files:
                path = Path(item["filename"]).resolve()
                assert path.is_relative_to(cache.resolve()) and not path.is_relative_to(folder.resolve())
            assert list(folder.iterdir()) == [parquet]
    print("Four loads preserved all eight rows and kept the source directory clean.")


if __name__ == "__main__":
    check()
