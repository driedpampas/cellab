"""Draw training and validation curves (`curves.png`) from `history.json` (guide points 6 & 13).

    python -m ml.curves results/answers_elementary
    python -m ml.curves results/                     # every subfolder containing history.json
"""

import argparse
import json
from pathlib import Path


def plot_curves(history_path: str | Path, out_path: str | Path | None = None) -> Path | None:
    """Render train vs. validation loss and per-epoch validation metrics into `curves.png`."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    hpath = Path(history_path)
    hist = json.loads(hpath.read_text(encoding="utf-8"))
    epochs_data = hist.get("epochs", [])
    if not epochs_data:
        return None

    cfg = hist.get("config", {})
    out = Path(out_path) if out_path else hpath.parent / "curves.png"
    xs = [e["epoch"] for e in epochs_data]
    val_scores = [e["val_score"] for e in epochs_data]
    best_i = min(range(len(val_scores)), key=lambda i: val_scores[i])
    best_ep = xs[best_i]

    has_raw = "train_raw" in epochs_data[0]
    has_val_metrics = "val_metrics" in epochs_data[0]
    kind = cfg.get("kind", "answers")
    tasks = cfg.get("tasks", []) if kind == "answers" else ["step"]

    n_panels = 3 if (kind == "answers" and has_val_metrics) else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 3.8))
    if n_panels == 2:
        axes = list(axes)

    # Panel 1: train vs validation loss (overfitting check)
    ax = axes[0]
    if has_raw:
        ax.plot(xs, [e["train_raw"] for e in epochs_data], label="train (unweighted)", linewidth=1.8)
    else:
        ax.plot(xs, [e["train_loss"] for e in epochs_data], label="train (weighted)", linewidth=1.5, linestyle="--")
    ax.plot(xs, val_scores, label="validation", linewidth=2.0)
    ax.axvline(best_ep, color="gray", linestyle=":", linewidth=1.2, label=f"best ep {best_ep}")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss")
    ax.set_title(f"{hpath.parent.name}: train vs val loss")
    ax.legend(fontsize=8)

    # Panel 2: per-task validation losses
    ax = axes[1]
    for task in tasks:
        if task in epochs_data[0].get("val", {}):
            ax.plot(xs, [e["val"][task] for e in epochs_data], label=task, linewidth=1.6)
    ax.axvline(best_ep, color="gray", linestyle=":", linewidth=1.2)
    ax.set_xlabel("epoch"); ax.set_ylabel("val loss")
    ax.set_title("Validation loss per task")
    ax.legend(fontsize=8)

    # Panel 3: validation metrics (cells, F1)
    if n_panels == 3:
        ax = axes[2]
        for key, label in (("cells", "cells right"), ("stable_f1", "stable F1"), ("occurs_f1", "occurs F1")):
            if key in epochs_data[0]["val_metrics"]:
                ax.plot(xs, [e["val_metrics"][key] for e in epochs_data], label=label, linewidth=1.8)
        ax.axvline(best_ep, color="gray", linestyle=":", linewidth=1.2)
        ax.set_ylim(0, 1.03)
        ax.set_xlabel("epoch"); ax.set_ylabel("score")
        ax.set_title("Validation metrics")
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def summarize_overfitting(history_path: str | Path) -> dict:
    """One-line overfitting diagnostic from `history.json`."""
    hist = json.loads(Path(history_path).read_text(encoding="utf-8"))
    ep = hist.get("epochs", [])
    if not ep:
        return {"epochs": 0, "best_epoch": 0, "overfit_ratio": 1.0}
    best_i = min(range(len(ep)), key=lambda i: ep[i]["val_score"])
    best_val = ep[best_i]["val_score"]
    end_val = ep[-1]["val_score"]
    ratio = end_val / max(best_val, 1e-9)
    return {
        "epochs": len(ep),
        "best_epoch": ep[best_i]["epoch"],
        "best_val_score": round(best_val, 4),
        "final_val_score": round(end_val, 4),
        "overfit_ratio": round(ratio, 3),
        "overfit": bool(ratio > 1.05 and ep[-1]["epoch"] > ep[best_i]["epoch"]),
    }


def plot_all(root: str | Path) -> list[Path]:
    root = Path(root)
    files = [root / "history.json"] if (root / "history.json").exists() else sorted(root.glob("*/history.json"))
    written = []
    for f in files:
        p = plot_curves(f)
        if p is not None:
            written.append(p)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("target", help="model folder or results directory containing model subfolders")
    args = parser.parse_args()
    written = plot_all(args.target)
    print(f"wrote {len(written)} curves.png file(s)")


if __name__ == "__main__":
    main()
