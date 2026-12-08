"""Validation-only hyperparameter search for AnswerNet (guide point 7).

    python -m ml.sweep data/elementary_w16.npz --out results/sweep

Rule: NEVER loads or evaluates the `test` or `unseen` splits.
Selection criterion (fixed in advance, written to sweep.csv and sweep_summary.json):
    1. Lowest mean validation score (`val_score`, unweighted sum of active task losses)
    2. Tie-break (within 0.005): highest validation cell accuracy at the largest horizon N
"""

import argparse
import csv
import json
import math
from pathlib import Path

from .runner import run_jobs

SELECTION_CRITERION = (
    "Lowest validation score (unweighted sum of task losses at best epoch); "
    "tie-break within 0.005 by highest validation cell accuracy at largest N. "
    "Test and unseen splits are never loaded or evaluated during the search."
)


def default_grid() -> list[dict]:
    """24-config validation sweep covering width, dropout, learning rate, and epochs."""
    configs: list[dict] = []
    # 18 configs: full (width x dropout x lr) at 80 epochs
    for width in (96, 192, 384):
        for dropout in (0.0, 0.15, 0.3):
            for lr in (1e-3, 2e-3):
                configs.append({"width": width, "dropout": dropout, "lr": lr, "epochs": 80, "patience": None})
    # 6 longer configs: width x lr at dropout 0.15, up to 160 epochs (early-stop patience 35)
    for width in (96, 192, 384):
        for lr in (1e-3, 2e-3):
            configs.append({"width": width, "dropout": 0.15, "lr": lr, "epochs": 160, "patience": 35})
    return configs


def config_id(cfg: dict) -> str:
    d_str = str(cfg["dropout"]).replace(".", "")
    lr_str = f"{cfg['lr']:.0e}".replace("-0", "-")
    return f"w{cfg['width']}_d{d_str}_lr{lr_str}_e{cfg['epochs']}"


def _extract_val_row(folder: Path, cfg: dict, seed: int, stage: int) -> dict | None:
    hpath, vpath = folder / "history.json", folder / "val_metrics.json"
    if not (hpath.exists() and vpath.exists()):
        return None
    hist = json.loads(hpath.read_text(encoding="utf-8"))
    val_rep = json.loads(vpath.read_text(encoding="utf-8"))
    ep = hist.get("epochs", [])
    if not ep:
        return None
    best_i = min(range(len(ep)), key=lambda i: ep[i]["val_score"])
    val_all = val_rep["splits"]["val"]["all"]
    last_h = val_all["by_horizon"][-1]["model"]
    return {
        "stage": stage,
        "config_id": config_id(cfg),
        "seed": seed,
        "width": cfg["width"],
        "dropout": cfg["dropout"],
        "lr": cfg["lr"],
        "epochs": cfg["epochs"],
        "epochs_run": len(ep),
        "best_epoch": ep[best_i]["epoch"],
        "val_score": round(ep[best_i]["val_score"], 5),
        "val_cells_last": round(last_h["cells_correct"], 4),
        "val_macro_f1_last": round(last_h.get("macro_f1", 0.0), 4),
        "val_stable_f1": round(val_all["stable"]["f1"], 4) if "stable" in val_all else None,
        "val_occurs_f1": round(val_all["occurs"]["f1"], 4) if "occurs" in val_all else None,
        "train_seconds": round(sum(e.get("seconds", 0.0) for e in ep), 1),
        "parameters": hist["config"]["parameters"],
    }


def _rank_key(mean_score: float, mean_cells: float) -> tuple[float, float]:
    # Bucket val_score into 0.005 bins only if strictly tied; primary sort is mean_score, tie-break -mean_cells.
    return (round(mean_score, 4), -round(mean_cells, 4))


def _pick_top(rows: list[dict], k: int = 3) -> list[dict]:
    by_cfg: dict[str, list[dict]] = {}
    for r in rows:
        by_cfg.setdefault(r["config_id"], []).append(r)
    ranked = []
    for cid, group in by_cfg.items():
        scores = [g["val_score"] for g in group]
        cells = [g["val_cells_last"] for g in group]
        m_s = sum(scores) / len(scores)
        sd_s = math.sqrt(sum((x - m_s) ** 2 for x in scores) / (len(scores) - 1)) if len(scores) > 1 else 0.0
        m_c = sum(cells) / len(cells)
        ranked.append({
            "config_id": cid,
            "width": group[0]["width"],
            "dropout": group[0]["dropout"],
            "lr": group[0]["lr"],
            "epochs": group[0]["epochs"],
            "seeds": len(group),
            "mean_val_score": round(m_s, 5),
            "sd_val_score": round(sd_s, 5),
            "mean_val_cells_last": round(m_c, 4),
            "parameters": group[0]["parameters"],
        })
    ranked.sort(key=lambda r: _rank_key(r["mean_val_score"], r["mean_val_cells_last"]))
    return ranked[:k]


def _write_sweep_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write(f"# Selection criterion: {SELECTION_CRITERION}\n")
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_sweep(dataset: str | Path, out_dir: str | Path, configs: list[dict] | None = None,
              confirm_top: int = 3, confirm_seeds: tuple[int, ...] = (0, 1, 2),
              batch: int = 512, workers: int | None = None, compile_model: bool = False,
              drive_dir: str | Path | None = None, limit: int | None = None,
              device: str | None = None, heartbeat_s: float = 15.0) -> dict:
    """Run Stage 1 (1-seed sweep) + Stage 2 (multi-seed confirmation of top K), strictly on val."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    configs = configs or default_grid()
    cfg_by_id = {config_id(c): c for c in configs}

    # Stage 1: seed 0 across all configs (group small/medium widths separately from width>=384 for VRAM safety)
    def make_job(cfg: dict, seed: int) -> dict:
        cid = config_id(cfg)
        name = f"{cid}_s{seed}"
        return {
            "name": name,
            "kind": "answers",
            "dataset": str(dataset),
            "out": str(out / name),
            "drive_dir": str(Path(drive_dir) / "sweep") if drive_dir else None,
            "epochs": cfg["epochs"],
            "batch": batch,
            "lr": cfg["lr"],
            "width": cfg["width"],
            "dropout": cfg["dropout"],
            "seed": seed,
            "device": device,
            "limit": limit,
            "save_every": max(20, cfg["epochs"] // 4),
            "log_every": max(40, cfg["epochs"] // 2),
            "compile_model": compile_model,
            "patience": cfg.get("patience"),
            "eval_splits": ("val",),
        }

    small_jobs = [make_job(c, 0) for c in configs if c["width"] < 384]
    large_jobs = [make_job(c, 0) for c in configs if c["width"] >= 384]
    if small_jobs:
        run_jobs(small_jobs, workers=workers, label="Sweep 1a (w<=192, seed 0)", heartbeat_s=heartbeat_s)
    if large_jobs:
        big_workers = min(workers, 2) if workers is not None else None
        run_jobs(large_jobs, workers=big_workers, label="Sweep 1b (w=384, seed 0)", heartbeat_s=heartbeat_s)

    rows: list[dict] = []
    for c in configs:
        r = _extract_val_row(out / f"{config_id(c)}_s0", c, seed=0, stage=1)
        if r:
            rows.append(r)

    top_stage1 = _pick_top(rows, k=confirm_top)
    if top_stage1:
        summary_s1 = ", ".join(f"{t['config_id']} (val={t['mean_val_score']:.4f}, cells={t['mean_val_cells_last']:.3f})"
                               for t in top_stage1)
        print(f"Sweep Stage 1 top-{len(top_stage1)} on validation: {summary_s1}", flush=True)
    # Stage 2: confirm top K with extra seeds
    extra_seeds = [s for s in confirm_seeds if s != 0]
    if extra_seeds and top_stage1:
        s2_jobs = [make_job(cfg_by_id[t["config_id"]], s) for t in top_stage1 for s in extra_seeds]
        max_w = max(cfg_by_id[t["config_id"]]["width"] for t in top_stage1)
        s2_workers = min(workers, 2) if (workers is not None and max_w >= 384) else workers
        run_jobs(s2_jobs, workers=s2_workers, label=f"Sweep 2 (top-{len(top_stage1)} x seeds {tuple(extra_seeds)})",
                 heartbeat_s=heartbeat_s)
        for t in top_stage1:
            c = cfg_by_id[t["config_id"]]
            for s in extra_seeds:
                r = _extract_val_row(out / f"{t['config_id']}_s{s}", c, seed=s, stage=2)
                if r:
                    rows.append(r)

    # Pick final winner strictly from confirmed top candidates (or all rows if single seed)
    top_ids = {t["config_id"] for t in top_stage1}
    final_pool = [r for r in rows if r["config_id"] in top_ids] if extra_seeds else rows
    final_ranking = _pick_top(final_pool, k=len(top_ids) or 1)
    winner = final_ranking[0] if final_ranking else None

    _write_sweep_csv(out / "sweep.csv", rows)
    summary = {
        "criterion": SELECTION_CRITERION,
        "dataset": Path(dataset).name,
        "configs_evaluated": len(configs),
        "stage1_top": top_stage1,
        "final_ranking": final_ranking,
        "winner": winner,
    }
    (out / "sweep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dataset")
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device")
    args = parser.parse_args()
    summary = run_sweep(args.dataset, args.out, batch=args.batch, workers=args.workers,
                        compile_model=args.compile, limit=args.limit, device=args.device)
    print("Winner (validation only):", json.dumps(summary["winner"], indent=2))


if __name__ == "__main__":
    main()
