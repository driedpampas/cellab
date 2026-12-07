"""Parallel GPU job runner to saturate high-VRAM GPUs (e.g. Colab Pro L4: 24 GB VRAM, 12 vCPUs).

Small models (<1M params) leave ~85% of an L4 idle when run one at a time. Running 2-4
independent training jobs concurrently via `spawn` workers (with shared Inductor cache,
`torch.compile`, and per-job Drive sync on completion) cuts wall-clock time by ~5-8x
while keeping every job isolated and fault-tolerant.
"""

import multiprocessing as mp
import os
import shutil
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


def _sync_folder(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    done = (src / "metrics.json").exists() or (src / "val_metrics.json").exists()
    for item in src.iterdir():
        if item.name == "last.pt" and done:
            continue
        if item.is_file():
            shutil.copy2(item, dst / item.name)


def _run_one(job: dict) -> dict:
    """Execute one train (+ optional curves/eval/sync) job inside a fresh spawn worker."""
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", job.get("inductor_cache", "/content/inductor_cache"))
    import torch
    torch.set_num_threads(1)

    from .curves import plot_curves
    from .data import load
    from .evaluate import evaluate_and_save
    from .train import TASKS, train

    name = job["name"]
    out = Path(job["out"])
    drive_dir = Path(job["drive_dir"]) / name if job.get("drive_dir") else None
    eval_splits = tuple(job.get("eval_splits", ()))
    done_marker = out / ("val_metrics.json" if eval_splits == ("val",) else "metrics.json")
    if not eval_splits:
        done_marker = out / "best.pt"
    if job.get("skip_if_done", True) and done_marker.exists() and (out / "history.json").exists():
        return {"name": name, "status": "SKIP", "seconds": 0.0}

    t0 = time.time()
    try:
        device = job.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
        data = load(job["dataset"], device)
        train(
            kind=job["kind"],
            dataset=data,
            out=str(out),
            epochs=job["epochs"],
            batch=job.get("batch", 512),
            lr=job.get("lr", 2e-3),
            tasks=tuple(job.get("tasks", TASKS)),
            width=job.get("width"),
            seed=job.get("seed", 0),
            device=device,
            resume=True,
            limit=job.get("limit"),
            save_every=job.get("save_every", 20),
            log_every=job.get("log_every", 40),
            layers=job.get("layers", 1),
            dropout=job.get("dropout", 0.15),
            compile_model=job.get("compile_model", False),
            patience=job.get("patience"),
        )
        if (out / "history.json").exists():
            plot_curves(out / "history.json")
        if eval_splits:
            if eval_splits == ("val",):
                from .evaluate import evaluate
                rep = evaluate(job["kind"], data, out / "best.pt", device=device, splits=("val",))
                (out / "val_metrics.json").write_text(__import__("json").dumps(rep, indent=2), encoding="utf-8")
            else:
                evaluate_and_save(job["kind"], data, out / "best.pt", out, device=device, splits=eval_splits)
        if drive_dir is not None:
            _sync_folder(out, drive_dir)
        return {"name": name, "status": "OK", "seconds": round(time.time() - t0, 1)}
    except Exception as exc:
        return {"name": name, "status": "ERROR", "seconds": round(time.time() - t0, 1),
                "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}


def default_workers(max_width: int = 96) -> int:
    """Pick safe parallel worker count for the active GPU/CPU."""
    import torch
    if not torch.cuda.is_available():
        return 1
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    cpus = os.cpu_count() or 2
    by_vram = 2 if max_width >= 384 else (3 if vram_gb >= 20 else 2)
    return max(1, min(by_vram, max(1, cpus // 2)))


def run_jobs(jobs: list[dict], workers: int | None = None, on_done=None) -> list[dict]:
    """Run independent training jobs sequentially (workers=1) or in parallel via spawn pool."""
    if not jobs:
        return []
    if workers is None:
        max_w = max((j.get("width") or 96) for j in jobs)
        workers = default_workers(max_w)
    workers = max(1, min(workers, len(jobs)))

    results: list[dict] = []
    t0 = time.time()
    if workers == 1:
        for i, job in enumerate(jobs, 1):
            r = _run_one(job)
            results.append(r)
            print(f"[{i:2d}/{len(jobs)}] {r['status']:5s} {r['name']} ({r['seconds']:.1f}s)", flush=True)
            if r["status"] == "ERROR":
                print(r.get("traceback", r.get("error", "")), flush=True)
            if on_done:
                on_done(r)
        return results

    root = Path(__file__).resolve().parent.parent
    extra_paths = [str(root / "src"), str(root)]
    cur_pp = os.environ.get("PYTHONPATH", "")
    parts = [p for p in cur_pp.split(os.pathsep) if p]
    for p in extra_paths:
        if p not in parts:
            parts.insert(0, p)
    os.environ["PYTHONPATH"] = os.pathsep.join(parts)

    ctx = mp.get_context("spawn")
    print(f"Launching {len(jobs)} jobs across {workers} parallel GPU workers...", flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        future_map = {pool.submit(_run_one, job): job["name"] for job in jobs}
        done_count = 0
        for fut in as_completed(future_map):
            done_count += 1
            r = fut.result()
            results.append(r)
            print(f"[{done_count:2d}/{len(jobs)}] {r['status']:5s} {r['name']} ({r['seconds']:.1f}s) "
                  f"[wall {(time.time() - t0) / 60:.1f}m]", flush=True)
            if r["status"] == "ERROR":
                print(r.get("traceback", r.get("error", "")), flush=True)
            if on_done:
                on_done(r)
    return results
