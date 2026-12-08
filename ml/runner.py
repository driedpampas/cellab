"""Parallel GPU job runner to saturate high-VRAM GPUs (e.g. Colab Pro L4: 24 GB VRAM, 12 vCPUs).

Small models (<1M params) leave ~85% of an L4 idle when run one at a time. Running 2-4
independent training jobs concurrently via `spawn` workers (with shared Inductor cache,
`torch.compile`, live parent-process heartbeats, and per-job Drive sync on completion)
cuts wall-clock time while keeping every job visible, isolated, and fault-tolerant.
"""

import json
import multiprocessing as mp
import os
import shutil
import time
import traceback
import uuid
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

PROGRESS_FILE = ".progress.json"


def _now() -> str:
    return time.strftime("%H:%M:%S")


def _fmt_dur(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}m"
    h, rem = divmod(int(seconds), 3600)
    return f"{h}h {rem // 60:02d}m"


def _is_job_done(job: dict) -> bool:
    if not job.get("skip_if_done", True):
        return False
    out = Path(job["out"])
    eval_splits = tuple(job.get("eval_splits", ()))
    done_marker = out / ("val_metrics.json" if eval_splits == ("val",) else ("metrics.json" if eval_splits else "best.pt"))
    return done_marker.exists() and (out / "history.json").exists()


def _sync_folder(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    done = (src / "metrics.json").exists() or (src / "val_metrics.json").exists()
    for item in src.iterdir():
        if item.name.startswith(".") or (item.name == "last.pt" and done):
            continue
        if item.is_file():
            shutil.copy2(item, dst / item.name)


def _write_progress(out: Path, payload: dict) -> None:
    tmp = out / ".progress.tmp"
    try:
        out.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, out / PROGRESS_FILE)
    except OSError:
        pass


def _read_progress(out: Path, run_id: str) -> dict | None:
    path = out / PROGRESS_FILE
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if data.get("run_id") == run_id else None
    except (OSError, json.JSONDecodeError):
        return None


def _clear_progress(out: Path) -> None:
    for fname in (PROGRESS_FILE, ".progress.tmp"):
        try:
            (out / fname).unlink(missing_ok=True)
        except OSError:
            pass


def _run_one(job: dict) -> dict:
    """Execute one train (+ optional curves/eval/sync) job inside a fresh spawn worker."""
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", job.get("inductor_cache", "/content/inductor_cache"))
    import torch
    torch.set_num_threads(1)

    from .curves import plot_curves
    from .data import load
    from .evaluate import evaluate, evaluate_and_save
    from .train import TASKS, train

    name = job["name"]
    out = Path(job["out"])
    drive_dir = Path(job["drive_dir"]) / name if job.get("drive_dir") else None
    eval_splits = tuple(job.get("eval_splits", ()))
    run_id = job.get("_run_id")
    quiet = bool(job.get("_quiet", False))
    if _is_job_done(job):
        return {"name": name, "status": "SKIP", "seconds": 0.0}

    t0 = time.time()
    stage_t0 = t0
    last_stage = ""

    def report(info: dict) -> None:
        nonlocal stage_t0, last_stage
        if not run_id:
            return
        now = time.time()
        stage = info.get("stage", "")
        if stage != last_stage:
            last_stage, stage_t0 = stage, now
        payload = {"run_id": run_id, "name": name, "started": t0, "stage_started": stage_t0, "updated": now, **info}
        _write_progress(out, payload)

    try:
        report({"stage": "loading", "epoch": 0, "epochs": job["epochs"]})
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
            on_progress=report if run_id else None,
            log_seconds=job.get("log_seconds", 15.0),
            quiet=quiet,
        )
        if (out / "history.json").exists():
            report({"stage": "curves"})
            plot_curves(out / "history.json")
        if eval_splits:
            report({"stage": f"eval {'+'.join(eval_splits)}"})
            if eval_splits == ("val",):
                rep = evaluate(job["kind"], data, out / "best.pt", device=device, splits=("val",))
                (out / "val_metrics.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
            else:
                evaluate_and_save(job["kind"], data, out / "best.pt", out, device=device, splits=eval_splits)
        if drive_dir is not None:
            report({"stage": "syncing Drive"})
            _sync_folder(out, drive_dir)
        return {"name": name, "status": "OK", "seconds": round(time.time() - t0, 1)}
    except Exception as exc:
        return {"name": name, "status": "ERROR", "seconds": round(time.time() - t0, 1),
                "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
    finally:
        _clear_progress(out)


def default_workers(max_width: int = 96) -> int:
    """Pick safe parallel worker count for the active GPU/CPU."""
    import torch
    if not torch.cuda.is_available():
        return 1
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    cpus = os.cpu_count() or 2
    by_vram = 2 if max_width >= 384 else (3 if vram_gb >= 20 else 2)
    return max(1, min(by_vram, max(1, cpus // 2)))


def _format_active(progress: dict, now: float, stale_s: float) -> str:
    name = progress["name"]
    stage = progress.get("stage", "running")
    age = now - progress.get("updated", now)
    stale_tag = f" [STALE {int(age)}s!]" if age >= stale_s else ""
    if stage == "training" and progress.get("epoch", 0) > 0:
        ep, total = progress["epoch"], progress.get("epochs", "?")
        cells = progress.get("cells")
        ep_s = progress.get("epoch_s")
        bits = []
        if cells is not None:
            bits.append(f"cells {cells:.3f}")
        if ep_s is not None:
            bits.append(f"{ep_s:.1f}s/ep")
        detail = f" ({', '.join(bits)})" if bits else ""
        return f"{name} ep {ep}/{total}{detail}{stale_tag}"
    stage_age = int(now - progress.get("stage_started", progress.get("started", now)))
    return f"{name} {stage} {stage_age}s{stale_tag}"


def run_jobs(jobs: list[dict], workers: int | None = None, on_done=None, label: str = "",
             heartbeat_s: float = 15.0, stale_s: float = 90.0) -> list[dict]:
    """Run independent training jobs sequentially (workers=1) or in parallel via spawn pool."""
    if not jobs:
        return []
    tag = f"{label}: " if label else ""

    results: list[dict] = []
    todo: list[dict] = []
    for job in jobs:
        if _is_job_done(job):
            r = {"name": job["name"], "status": "SKIP", "seconds": 0.0}
            results.append(r)
            if on_done:
                on_done(r)
        else:
            todo.append(job)

    skipped = len(results)
    if skipped:
        print(f"[{_now()}] {tag}skipping {skipped}/{len(jobs)} already-completed jobs; {len(todo)} remaining", flush=True)
    if not todo:
        return results

    if workers is None:
        max_w = max((j.get("width") or 96) for j in todo)
        workers = default_workers(max_w)
    workers = max(1, min(workers, len(todo)))

    t0 = time.time()
    ran_ok = ran_err = 0

    def eta_suffix(done_in_batch: int) -> str:
        rem = len(todo) - done_in_batch
        if done_in_batch <= 0 or rem <= 0:
            return ""
        eta = ((time.time() - t0) / done_in_batch) * rem
        return f" | ETA ~{_fmt_dur(eta)}"

    if workers == 1:
        print(f"[{_now()}] {tag}running {len(todo)} jobs sequentially (workers=1)...", flush=True)
        for i, job in enumerate(todo, 1):
            w_str = f"w={job.get('width') or 'def'}, ep={job['epochs']}"
            if job.get("compile_model"):
                w_str += ", compile"
            print(f"[{_now()}] -> [{i:2d}/{len(todo)}] START {job['name']} ({w_str})", flush=True)
            r = _run_one(job)
            results.append(r)
            if r["status"] == "ERROR":
                ran_err += 1
            else:
                ran_ok += 1
            print(f"[{_now()}] [{i:2d}/{len(todo)}] {r['status']:5s} {r['name']} ({r['seconds']:.1f}s) "
                  f"| wall {_fmt_dur(time.time() - t0)}{eta_suffix(i)}", flush=True)
            if r["status"] == "ERROR":
                print(r.get("traceback", r.get("error", "")), flush=True)
            if on_done:
                on_done(r)
        print(f"[{_now()}] {tag}finished {len(todo)}/{len(todo)} ({ran_ok} ok, {ran_err} err, {skipped} skip) "
              f"in {_fmt_dur(time.time() - t0)}", flush=True)
        return results

    root = Path(__file__).resolve().parent.parent
    extra_paths = [str(root / "src"), str(root)]
    cur_pp = os.environ.get("PYTHONPATH", "")
    parts = [p for p in cur_pp.split(os.pathsep) if p]
    for p in extra_paths:
        if p not in parts:
            parts.insert(0, p)
    os.environ["PYTHONPATH"] = os.pathsep.join(parts)

    run_id = uuid.uuid4().hex[:8]
    ctx = mp.get_context("spawn")
    print(f"[{_now()}] {tag}launching {len(todo)} jobs across {workers} parallel GPU workers "
          f"(live heartbeat every {int(heartbeat_s)}s)...", flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        future_map = {}
        for job in todo:
            sub_job = {**job, "_run_id": run_id, "_quiet": True}
            future_map[pool.submit(_run_one, sub_job)] = job
        pending = set(future_map.keys())
        done_count = 0
        last_heartbeat = time.time()
        while pending:
            done_set, pending = wait(pending, timeout=heartbeat_s, return_when=FIRST_COMPLETED)
            for fut in done_set:
                done_count += 1
                r = fut.result()
                results.append(r)
                if r["status"] == "ERROR":
                    ran_err += 1
                else:
                    ran_ok += 1
                print(f"[{_now()}] [{done_count:2d}/{len(todo)}] {r['status']:5s} {r['name']} ({r['seconds']:.1f}s) "
                      f"| wall {_fmt_dur(time.time() - t0)}{eta_suffix(done_count)}", flush=True)
                if r["status"] == "ERROR":
                    print(r.get("traceback", r.get("error", "")), flush=True)
                if on_done:
                    on_done(r)
                last_heartbeat = time.time()
            now = time.time()
            if pending and (now - last_heartbeat) >= heartbeat_s - 0.05:
                active = []
                for fut in pending:
                    prog = _read_progress(Path(future_map[fut]["out"]), run_id)
                    if prog is not None:
                        active.append(prog)
                active.sort(key=lambda p: p.get("started", 0.0))
                queued = len(pending) - len(active)
                status_str = "; ".join(_format_active(p, now, stale_s) for p in active) if active else "workers starting up..."
                print(f"[{_now()}] {tag}{done_count}/{len(todo)} done ({len(active)} active, {queued} queued) "
                      f"| {status_str} | wall {_fmt_dur(now - t0)}{eta_suffix(done_count)}", flush=True)
                last_heartbeat = now
    print(f"[{_now()}] {tag}finished {len(todo)}/{len(todo)} ({ran_ok} ok, {ran_err} err, {skipped} skip) "
          f"in {_fmt_dur(time.time() - t0)}", flush=True)
    return results
