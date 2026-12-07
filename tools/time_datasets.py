"""Regenerate all datasets into a temporary folder, check bit-for-bit equality with data/*.npz,
record generation times in data/*.json, and refresh docs/DATASETS.md.

    python tools/time_datasets.py --workers 4
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from cellab.dataset import build_dataset, load_dataset

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    specs = sorted((ROOT / "datasets").glob("*.json"))
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for spec in specs:
            name = spec.stem
            out_npz = build_dataset(spec, tmp_dir, workers=args.workers)
            old_arr, _ = load_dataset(ROOT / "data" / f"{name}.npz")
            new_arr, new_meta = load_dataset(out_npz)
            assert set(old_arr) == set(new_arr), f"{name}: keys differ"
            for k in old_arr:
                assert np.array_equal(old_arr[k], new_arr[k]), f"{name}: array {k} differs!"
            (ROOT / "data" / f"{name}.json").write_text(json.dumps(new_meta, indent=2) + "\n", encoding="utf-8")
            print(f"{name:26s} {new_meta['seconds']:6.2f}s ({new_meta['seconds_per_sample']*1000:6.2f} ms/run) [EXACT MATCH]", flush=True)

    subprocess.run([sys.executable, str(ROOT / "tools" / "describe_datasets.py")], check=True)


if __name__ == "__main__":
    main()
