"""Measuring a trained network, next to trivial and simple baselines.

    python -m ml.evaluate step    data/elementary_w16.npz results/step/best.pt    --out results/step
    python -m ml.evaluate answers data/elementary_w16.npz results/answers/best.pt --out results/answers
    python -m ml.evaluate answers data/elementary_w16.npz s0/best.pt --ensemble s1/best.pt s2/best.pt --out results/ens

Writes metrics.json (and, if matplotlib is installed, accuracy_by_horizon.png). Everything
is reported for the test split (rules seen in training, runs not seen) and, for the
elementary rules, for the "unseen" split (rule families never seen), each also broken
down by Wolfram class and by the number of steps N.

Metrics
    state after N    cells correct, grids completely correct, macro F1 over cell states
                     (and MAE / RMSE for decimal-valued automata)
    count after N    MAE in cells
    stable?          accuracy, precision, recall, F1, F1(no), macro F1, TP/FP/FN/TN,
                     plus always-yes / always-no / majority baselines and val-tuned threshold
    cycle / step     MAE, MSE, RMSE, log error, exact share (next to training-median baseline)
    does C occur?    same binary metrics + baselines + val-tuned threshold
"""

import argparse
import json
import math
from pathlib import Path

import torch

from . import eca
from .data import Data, known, load
from .models import one_hot
from .train import answer_batch, build


def f1_score(hits: int, said_yes: int, truly_yes: int) -> float:
    """F1 of the positive class. With no positives in truth and none claimed, every answer is right: 1.0."""
    if not said_yes and not truly_yes:
        return 1.0
    precision, recall = hits / max(said_yes, 1), hits / max(truly_yes, 1)
    return 2 * precision * recall / max(precision + recall, 1e-9)


def grid_scores(prediction: torch.Tensor, target: torch.Tensor, continuous: bool = False,
                scale: float = 1.0, values: int = 2) -> dict[str, float]:
    if continuous:
        err = (prediction - target).abs() * scale
        tol = 0.01 * scale
        within = (err <= tol).flatten(1).float().mean(dim=1)
        mse = (err ** 2).mean().item()
        return {"cells_correct": within.mean().item(), "grids_correct": (within == 1).float().mean().item(),
                "mae": err.mean().item(), "mse": mse, "rmse": math.sqrt(mse)}
    right = (prediction == target).flatten(1).float().mean(dim=1)
    p_flat, t_flat = prediction.reshape(-1), target.reshape(-1)
    f1s = []
    for v in range(values):
        pm, tm = p_flat == v, t_flat == v
        said_v, truly_v = int(pm.sum().item()), int(tm.sum().item())
        if said_v or truly_v:
            f1s.append(f1_score(int((pm & tm).sum().item()), said_v, truly_v))
    macro_f1 = sum(f1s) / max(len(f1s), 1)
    return {"cells_correct": right.mean().item(), "grids_correct": (right == 1).float().mean().item(),
            "macro_f1": macro_f1}


def yes_no_scores(prediction: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    pred = prediction.bool()
    truth = target.bool()
    tp = int((pred & truth).sum().item())
    fp = int((pred & ~truth).sum().item())
    fn = int((~pred & truth).sum().item())
    tn = int((~pred & ~truth).sum().item())
    n = max(tp + fp + fn + tn, 1)
    said_yes, truly_yes = tp + fp, tp + fn
    precision = 1.0 if (not said_yes and not truly_yes) else tp / max(said_yes, 1)
    recall = 1.0 if (not said_yes and not truly_yes) else tp / max(truly_yes, 1)
    f1_yes = f1_score(tp, said_yes, truly_yes)
    f1_no = f1_score(tn, tn + fn, tn + fp)
    return {
        "accuracy": (tp + tn) / n,
        "precision": precision,
        "recall": recall,
        "f1": f1_yes,
        "f1_no": f1_no,
        "macro_f1": 0.5 * (f1_yes + f1_no),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "share_yes": truly_yes / n,
    }


def trivial_yes_no_baselines(target: torch.Tensor, train_target: torch.Tensor | None = None) -> dict[str, dict]:
    """Trivial binary baselines required by the rubric: always yes, always no, and training majority."""
    ones = torch.ones_like(target, dtype=torch.bool)
    zeros = torch.zeros_like(target, dtype=torch.bool)
    ref = train_target if (train_target is not None and len(train_target)) else target
    maj_yes = bool(ref.float().mean().item() >= 0.5)
    maj = ones if maj_yes else zeros
    return {
        "always_yes": yes_no_scores(ones, target),
        "always_no": yes_no_scores(zeros, target),
        "majority": {**yes_no_scores(maj, target), "label": "yes" if maj_yes else "no"},
    }


def tune_threshold(scores: torch.Tensor, target: torch.Tensor) -> float:
    """Pick the logit threshold maximizing F1 on the validation split (tie-break closest to 0)."""
    if not len(scores):
        return 0.0
    truth = target.bool()
    lo = float(scores.min().item())
    hi = float(scores.max().item())
    grid = torch.linspace(max(lo, -6.0), min(hi, 6.0), 81, device=scores.device).tolist()
    candidates = sorted(set([0.0, *grid]))
    best_t, best_f1 = 0.0, -1.0
    for t in candidates:
        f1 = yes_no_scores(scores > t, truth)["f1"]
        if f1 > best_f1 + 1e-9 or (abs(f1 - best_f1) <= 1e-9 and abs(t) < abs(best_t)):
            best_f1, best_t = f1, float(t)
    return round(best_t, 4)


def shares(grid: torch.Tensor, values: int) -> torch.Tensor:
    return one_hot(grid, values).flatten(2).mean(dim=2)


def _load_model(kind: str, data: Data, saved: dict, device: str):
    cfg = saved["config"]
    model = build(kind, data, cfg.get("width"), layers=cfg.get("layers", 1),
                  dropout=cfg.get("dropout", 0.15)).to(device)
    model.load_state_dict(saved["model"])
    model.eval()
    return model


@torch.no_grad()
def raw_predictions(kind: str, model, data: Data, index: torch.Tensor, batch: int = 2048) -> dict[str, torch.Tensor]:
    """Raw model outputs (logits for AnswerNet state, grids for StepNet rollout) so ensembles can average."""
    horizons, queries = len(data.horizons), data.queries.shape[1]
    parts: dict[str, list] = {}

    def keep(name, value):
        parts.setdefault(name, []).append(value)

    for start in range(0, len(index), batch):
        part = index[start:start + batch]
        if kind == "step":
            grid, states, done = data.initial[part], [], 0
            for n in data.horizons.tolist():
                grid = model.rollout(grid, data.cond[part], n - done)
                states.append(grid)
                done = n
            keep("state", torch.stack(states, dim=1))
            continue
        per_h = [model(**{k: v for k, v in answer_batch(data, part, torch.full_like(part, h), torch.zeros_like(part)).items()
                          if k in ("grid", "extra", "query", "cond", "n")}) for h in range(horizons)]
        if data.continuous:
            keep("state_logits", torch.stack([out["state"].squeeze(1) for out in per_h], dim=1))
        else:
            keep("state_logits", torch.stack([out["state"] for out in per_h], dim=1))
        keep("count", torch.stack([out["count"] for out in per_h], dim=1))
        middle = per_h[horizons // 2]           # the whole-run answers do not depend on N: read them at one N
        for name in ("stable", "stable_at", "start", "length"):
            keep(name, middle[name])
        last_n = torch.full_like(part, horizons // 2)
        keep("occurs", torch.stack([model(**{k: v for k, v in answer_batch(data, part, last_n, torch.full_like(part, q)).items()
                                             if k in ("grid", "extra", "query", "cond", "n")})["occurs"] for q in range(queries)], dim=1))
    result = {name: torch.cat(values) for name, values in parts.items()}
    if kind == "step":
        if data.continuous:
            result["count"] = result["state"].flatten(2).mean(dim=2, keepdim=True)
        else:
            result["count"] = torch.stack([shares(result["state"][:, h], data.values) for h in range(horizons)], dim=1)
    return result


def finalize_predictions(kind: str, raw: dict[str, torch.Tensor], data: Data) -> dict[str, torch.Tensor]:
    if kind == "step":
        return raw
    out = {k: v for k, v in raw.items() if k != "state_logits"}
    out["state"] = raw["state_logits"] if data.continuous else raw["state_logits"].argmax(dim=2)
    return out


@torch.no_grad()
def predictions(kind: str, model, data: Data, index: torch.Tensor, batch: int = 2048) -> dict[str, torch.Tensor]:
    """Everything the model says about samples `index`: per horizon [n, H, ...] and per query [n, Q]."""
    return finalize_predictions(kind, raw_predictions(kind, model, data, index, batch), data)


def score(kind: str, data: Data, index: torch.Tensor, said: dict, train: torch.Tensor,
          thresholds: dict[str, float] | None = None) -> dict:
    """All metrics for samples `index` (said = predictions for exactly those samples)."""
    cells, result = data.cells, {"samples": len(index)}
    if not len(index):
        return result
    target_states = data.states[index]
    if data.continuous:
        common_grid = data.states[train].flatten(0, 1).mean(dim=0)
    else:
        target_share = torch.stack([shares(target_states[:, h], data.values) for h in range(len(data.horizons))], dim=1)
        common_grid = data.states[train].flatten(0, 1).mode(dim=0).values
    by_horizon = []
    for h, n in enumerate(data.horizons.tolist()):
        truth = target_states[:, h]
        row = {"n": n, "model": grid_scores(said["state"][:, h], truth, data.continuous, data.scale, data.values),
               "copy": grid_scores(data.initial[index], truth, data.continuous, data.scale, data.values),
               "common": grid_scores(common_grid.expand_as(truth), truth, data.continuous, data.scale, data.values)}
        if data.continuous:
            truth_mean = truth.flatten(1).mean(dim=1)
            row["model"]["count_error"] = (said["count"][:, h].squeeze(-1) - truth_mean).abs().mean().item() * data.scale
            row["copy"]["count_error"] = (data.initial[index].flatten(1).mean(dim=1) - truth_mean).abs().mean().item() * data.scale
        else:
            row["model"]["count_error"] = (said["count"][:, h] - target_share[:, h]).abs().sum(dim=1).mean().item() * cells / 2
            row["copy"]["count_error"] = (shares(data.initial[index], data.values) - target_share[:, h]).abs().sum(dim=1).mean().item() * cells / 2
        by_horizon.append(row)
    result["by_horizon"] = by_horizon
    if kind == "step":
        return result

    def steps(prediction: torch.Tensor) -> torch.Tensor:
        return torch.expm1(prediction.float()).round().clamp(min=0)

    def number_scores(prediction, truth, baseline) -> dict:
        said_n = steps(prediction)
        diff = said_n - truth
        base_diff = baseline - truth
        mse = (diff ** 2).mean().item()
        common_mse = (base_diff ** 2).mean().item()
        return {"error": diff.abs().mean().item(), "mse": mse, "rmse": math.sqrt(mse),
                "exactly_right": (said_n == truth).float().mean().item(),
                "common_error": base_diff.abs().mean().item(), "common_mse": common_mse,
                "common_rmse": math.sqrt(common_mse), "samples": len(truth),
                # error in log(1 + steps): "how many times too big or too small", not dominated by a few huge cycles
                "log_error": (torch.log1p(said_n) - torch.log1p(truth)).abs().mean().item(),
                "common_log_error": (torch.log1p(baseline) - torch.log1p(truth)).abs().mean().item(),
                "common_exactly_right": (baseline.round() == truth).float().mean().item()}

    is_stable = known(data.stable_from[index])
    stable_known = is_stable | known(data.cycle_length[index]) if data.deterministic else torch.ones_like(is_stable)
    train_stable = known(data.stable_from[train])
    train_stable_known = train_stable | known(data.cycle_length[train]) if data.deterministic else torch.ones_like(train_stable)
    if stable_known.any():
        result["stable"] = yes_no_scores(said["stable"][stable_known] > 0, is_stable[stable_known])
        result["stable"]["baselines"] = trivial_yes_no_baselines(is_stable[stable_known], train_stable[train_stable_known])
        if thresholds and "stable" in thresholds:
            t_st = thresholds["stable"]
            result["stable_tuned"] = {**yes_no_scores(said["stable"][stable_known] > t_st, is_stable[stable_known]),
                                      "threshold": t_st}
        if is_stable.any():
            result["stable"]["step"] = number_scores(said["stable_at"][is_stable], data.stable_from[index][is_stable].float(),
                                                     data.stable_from[train][known(data.stable_from[train])].float().median())
    cycle_known = known(data.cycle_length[index])
    if cycle_known.any():
        seen = known(data.cycle_length[train])
        for name, values in (("start", data.cycle_start), ("length", data.cycle_length)):
            result[f"cycle_{name}"] = number_scores(said[name][cycle_known], values[index][cycle_known].float(),
                                                    values[train][seen].float().median())
    occurs_known = known(data.occurs[index])
    train_occurs_known = known(data.occurs[train])
    if occurs_known.any():
        truth_occ = data.occurs[index][occurs_known] == 1
        train_occ = (data.occurs[train][train_occurs_known] == 1) if train_occurs_known.any() else None
        result["occurs"] = yes_no_scores(said["occurs"][occurs_known] > 0, truth_occ)
        result["occurs"]["baselines"] = trivial_yes_no_baselines(truth_occ, train_occ)
        if thresholds and "occurs" in thresholds:
            t_occ = thresholds["occurs"]
            result["occurs_tuned"] = {**yes_no_scores(said["occurs"][occurs_known] > t_occ, truth_occ),
                                      "threshold": t_occ}
    return result


def _tune_val_thresholds(kind: str, data: Data, predict_fn) -> dict[str, float]:
    """Tune yes/no thresholds strictly on the validation split."""
    if kind != "answers" or "val" not in data.splits or not len(data.splits["val"]):
        return {}
    val_idx = data.splits["val"]
    said = predict_fn(val_idx)
    thresholds: dict[str, float] = {}
    is_stable = known(data.stable_from[val_idx])
    stable_known = is_stable | known(data.cycle_length[val_idx]) if data.deterministic else torch.ones_like(is_stable)
    if stable_known.any():
        thresholds["stable"] = tune_threshold(said["stable"][stable_known], is_stable[stable_known])
    occurs_known = known(data.occurs[val_idx])
    if occurs_known.any():
        thresholds["occurs"] = tune_threshold(said["occurs"][occurs_known], data.occurs[val_idx][occurs_known] == 1)
    return thresholds


def _build_report(kind: str, data: Data, meta: dict, predict_fn, splits: tuple[str, ...]) -> dict:
    thresholds = _tune_val_thresholds(kind, data, predict_fn)
    report = {**meta, "splits": {}}
    if thresholds:
        report["tuned_thresholds"] = thresholds
    for split in splits:
        if split not in data.splits:
            continue
        index = data.splits[split]
        said = predict_fn(index)
        part = {"all": score(kind, data, index, said, data.splits["train"], thresholds=thresholds)}
        for group in sorted(set(data.group[index].tolist()) - {0}):
            mask = data.group[index] == group
            part[eca.CLASS_NAMES[group]] = score(kind, data, index[mask], {k: v[mask] for k, v in said.items()},
                                                 data.splits["train"], thresholds=thresholds)
        report["splits"][split] = part
    return report


def evaluate(kind: str, dataset: str | Path | Data, checkpoint: str | Path, device: str | None = None,
             splits: tuple[str, ...] = ("test", "unseen")) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    data = dataset if isinstance(dataset, Data) else load(dataset, device)
    saved = torch.load(checkpoint, map_location=device, weights_only=False)
    model = _load_model(kind, data, saved, device)
    meta = {"kind": kind, "dataset": data.name, "trained_on": saved["config"]["dataset"], "epoch": saved["epoch"],
            "parameters": saved["config"]["parameters"]}
    return _build_report(kind, data, meta, lambda idx: predictions(kind, model, data, idx), splits)


@torch.no_grad()
def evaluate_ensemble(kind: str, dataset: str | Path | Data, checkpoints: list[str | Path], device: str | None = None,
                      splits: tuple[str, ...] = ("test", "unseen")) -> dict:
    """Average raw outputs across multiple trained checkpoints (e.g. 3 seeds)."""
    if kind != "answers":
        raise SystemExit("--ensemble is supported for the answers network")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    data = dataset if isinstance(dataset, Data) else load(dataset, device)
    loaded = [torch.load(ckpt, map_location=device, weights_only=False) for ckpt in checkpoints]
    models = [_load_model(kind, data, saved, device) for saved in loaded]

    def predict_avg(index: torch.Tensor) -> dict[str, torch.Tensor]:
        all_raw = [raw_predictions(kind, m, data, index) for m in models]
        avg = {k: torch.stack([r[k].float() for r in all_raw]).mean(dim=0) for k in all_raw[0]}
        return finalize_predictions(kind, avg, data)

    meta = {"kind": kind, "dataset": data.name, "trained_on": loaded[0]["config"]["dataset"],
            "epoch": [s["epoch"] for s in loaded], "ensemble_size": len(models),
            "parameters": loaded[0]["config"]["parameters"]}
    return _build_report(kind, data, meta, predict_avg, splits)


def evaluate_and_save(kind: str, dataset: str | Path | Data, checkpoint: str | Path, out: str | Path,
                      device: str | None = None, ensemble: list[str | Path] | None = None,
                      splits: tuple[str, ...] = ("test", "unseen")) -> dict:
    if ensemble:
        report = evaluate_ensemble(kind, dataset, [checkpoint, *ensemble], device, splits=splits)
    else:
        report = evaluate(kind, dataset, checkpoint, device, splits=splits)
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for split, groups in report["splits"].items():
        rows = groups["all"].get("by_horizon", [])
        print(f"{split}: " + "  ".join(f"N={row['n']}: {row['model']['cells_correct']:.3f}" for row in rows))
    try:
        plot(report, out_dir / "accuracy_by_horizon.png")
    except ImportError:
        print("(matplotlib is not installed: no picture)")
    return report


def plot(report: dict, path: Path) -> None:
    """Cells correct against the number of steps, one line per Wolfram class, for each split."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    splits = report["splits"]
    figure, axes = plt.subplots(1, len(splits), figsize=(6 * len(splits), 4), squeeze=False)
    for axis, (split, groups) in zip(axes[0], splits.items()):
        for name, scores in groups.items():
            if "by_horizon" in scores:
                axis.plot([row["n"] for row in scores["by_horizon"]], [row["model"]["cells_correct"] for row in scores["by_horizon"]],
                          marker="o", label=name, linewidth=3 if name == "all" else 1.5)
        copy = groups["all"]["by_horizon"]
        axis.plot([row["n"] for row in copy], [row["copy"]["cells_correct"] for row in copy], "k--", label="copy the start")
        axis.set_xscale("log", base=2); axis.set_ylim(0.4, 1.02)
        axis.set_xlabel("steps ahead (N)"); axis.set_ylabel("cells correct")
        axis.set_title(f"{report['kind']} network on {report['dataset']}: {split} split"); axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("kind", choices=("step", "answers"))
    parser.add_argument("dataset")
    parser.add_argument("checkpoint")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device")
    parser.add_argument("--ensemble", nargs="+", help="extra checkpoints to average with `checkpoint`")
    args = parser.parse_args()
    evaluate_and_save(args.kind, args.dataset, args.checkpoint, args.out, args.device, args.ensemble)


if __name__ == "__main__":
    main()
