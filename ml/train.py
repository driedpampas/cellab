"""Training either network.

    python -m ml.train step    data/elementary_w16.npz --out results/step
    python -m ml.train answers data/elementary_w16.npz --out results/answers
    python -m ml.train answers data/elementary_w16.npz --out results/only_count --tasks count

Method (the same for both networks): AdamW, learning rate warmed up for one epoch
and then lowered along a cosine curve, mixed precision on a GPU, fixed seeds. After
every epoch the validation loss is computed; the best model so far is kept in
best.pt and the complete training state in last.pt, so `--resume` continues an
interrupted run (Colab sessions end without warning). history.json holds the
numbers of every epoch.

The answers network learns its heads together. Each head's loss is divided by a
learned weight (Kendall et al., 2018), so no head has to be balanced by hand.
`--tasks` restricts training to some heads: that gives the "five separate
networks" the shared one is compared with.
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import Data, known, load
from .models import AnswerNet, StepNet

TASKS = ("state", "count", "stable", "cycle", "occurs")


# ------------------------------------------------------------ losses

def step_loss(model: StepNet, data: Data, index: torch.Tensor) -> torch.Tensor:
    """One step: generation 0 -> generation 1 (plus 1 -> 2 when horizon 2 is present)."""
    cond = data.cond[index]
    x0, y0 = data.initial[index], data.states[index, 0]
    if len(data.horizons) >= 2 and int(data.horizons[1]) == 2:
        x = torch.cat([x0, y0], dim=0)
        y = torch.cat([y0, data.states[index, 1]], dim=0)
        cond = torch.cat([cond, cond], dim=0)
    else:
        x, y = x0, y0
    pred = model(x, cond)
    if data.continuous:
        return F.l1_loss(pred.squeeze(1), y)
    return F.cross_entropy(pred, y)


def answer_batch(data: Data, index: torch.Tensor, h: torch.Tensor, q: torch.Tensor,
                 shifts: tuple[int, ...] = ()) -> dict:
    """Inputs and targets for samples `index`, each with horizon number h and query number q."""
    grid, extra, query, state = data.initial[index], data.extra[index], data.queries[index, q], data.states[index, h]
    if shifts:
        dims_grid = tuple(range(1, 1 + len(shifts)))
        dims_extra = tuple(range(2, 2 + len(shifts)))
        grid = torch.roll(grid, shifts=shifts, dims=dims_grid)
        query = torch.roll(query, shifts=shifts, dims=dims_grid)
        state = torch.roll(state, shifts=shifts, dims=dims_grid)
        if extra.shape[1]:
            extra = torch.roll(extra, shifts=shifts, dims=dims_extra)
    return {"grid": grid, "extra": extra, "query": query,
            "cond": data.cond[index], "n": data.horizons[h], "state": state,
            "occurs": data.occurs[index, q], "start": data.cycle_start[index],
            "length": data.cycle_length[index], "stable_from": data.stable_from[index]}


def answer_losses(model: AnswerNet, data: Data, batch: dict) -> dict[str, torch.Tensor]:
    """The loss of each head on a batch (a head with nothing to learn from in the batch gives 0)."""
    out = model(batch["grid"], batch["extra"], batch["query"], batch["cond"], batch["n"])

    def masked(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return (values * mask).sum() / mask.sum().clamp(min=1)

    def far(prediction: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
        return F.smooth_l1_loss(prediction, torch.log1p(steps.clamp(min=0).float()), reduction="none")

    is_stable = known(batch["stable_from"])
    # Whether a run becomes stable is known if it did, or if its cycle (longer than 1) was found.
    stable_known = is_stable | known(batch["length"]) if data.deterministic else torch.ones_like(is_stable)
    occurs_known = known(batch["occurs"])
    if data.continuous:
        state_loss = F.l1_loss(out["state"].squeeze(1), batch["state"])
        count_loss = F.l1_loss(out["count"].squeeze(1), batch["state"].flatten(1).mean(dim=1))
    else:
        target_share = F.one_hot(batch["state"], data.values).float().flatten(1, -2).mean(dim=1)
        state_loss = F.cross_entropy(out["state"], batch["state"])
        count_loss = F.l1_loss(out["count"], target_share) * data.values
    return {
        "state": state_loss,
        "count": count_loss,
        "stable": masked(F.binary_cross_entropy_with_logits(out["stable"], is_stable.float(), reduction="none"), stable_known)
                  + masked(far(out["stable_at"], batch["stable_from"]), is_stable),
        "cycle": masked(far(out["start"], batch["start"]) + far(out["length"], batch["length"]), known(batch["length"])),
        "occurs": masked(F.binary_cross_entropy_with_logits(out["occurs"], (batch["occurs"] == 1).float(), reduction="none"), occurs_known),
    }


class Weighting(torch.nn.Module):
    """Combines the heads' losses: sum of loss / weight + log(weight), with clamped learned weights."""

    def __init__(self, tasks: tuple[str, ...]):
        super().__init__()
        self.tasks = tasks
        self.log_weight = torch.nn.Parameter(torch.zeros(len(tasks)))

    def forward(self, losses: dict[str, torch.Tensor]) -> torch.Tensor:
        chosen = torch.stack([losses[task] for task in self.tasks])
        lw = self.log_weight.clamp(-2.0, 2.0)
        return (chosen * torch.exp(-lw) + lw).sum()


# ------------------------------------------------------------ the loop

def build(kind: str, data: Data, width: int | None = None, layers: int = 1, dropout: float = 0.15):
    if kind == "step":
        return StepNet(data.dims, data.values, data.cond.shape[1], width or 64, data.wrap, layers=layers)
    return AnswerNet(data.dims, data.values, data.cond.shape[1], data.extra.shape[1], width or 96, data.wrap,
                     dropout=dropout)


def _bin_f1(tp: int, said: int, truly: int) -> float:
    if not said and not truly:
        return 1.0
    p, r = tp / max(said, 1), tp / max(truly, 1)
    return 2 * p * r / max(p + r, 1e-9)


def train(kind: str, dataset: str | Path | Data, out: str, epochs: int = 30, batch: int = 512, lr: float = 2e-3,
          tasks: tuple[str, ...] = TASKS, width: int | None = None, seed: int = 0, device: str | None = None,
          resume: bool = False, limit: int | None = None, save_every: int = 1, log_every: int = 1,
          layers: int = 1, dropout: float = 0.15, compile_model: bool = False,
          patience: int | None = None, on_progress=None, log_seconds: float | None = 15.0,
          quiet: bool = False) -> dict:
    """Train and return the history. `limit` uses only that many training samples (for quick checks)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = str(device).startswith("cuda")
    device_type = "cuda" if is_cuda else "cpu"
    if is_cuda:
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(seed)
    if isinstance(dataset, Data):
        data, dataset_name = dataset, f"{dataset.name}.npz"
    else:
        data, dataset_name = load(dataset, device), Path(dataset).name
    if kind == "step" and (int(data.horizons[0]) != 1 or data.extra.shape[1] or not data.deterministic):
        raise SystemExit("the step network needs a deterministic automaton without layers, and horizon 1 in the dataset")
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_model = build(kind, data, width, layers=layers, dropout=dropout).to(device)
    train_index = data.splits["train"]
    if limit:
        # The samples are stored rule by rule, so take a random subset: the first `limit` would hold only a few rules.
        # The fixed seed makes every smaller subset part of the larger ones.
        order = torch.randperm(len(train_index), generator=torch.Generator().manual_seed(0))
        train_index = train_index[order[:limit].to(train_index.device)]
    # A head whose answer is never known in this dataset (e.g. cycles of random automata) is left out.
    has_labels = {"cycle": bool(known(data.cycle_length[train_index]).any()), "occurs": bool(known(data.occurs[train_index]).any())}
    tasks = tuple(task for task in tasks if has_labels.get(task, True))
    weighting = Weighting(tasks).to(device)
    steps_per_epoch = math.ceil(len(train_index) / batch)
    optimizer = torch.optim.AdamW([*raw_model.parameters(), *weighting.parameters()], lr=lr, weight_decay=5e-4, fused=is_cuda)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(
        (s + 1) / steps_per_epoch, 0.5 * (1 + math.cos(math.pi * min(1.0, s / (epochs * steps_per_epoch))))))
    amp_dtype = torch.bfloat16 if (is_cuda and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = is_cuda and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler(device_type, enabled=use_scaler)
    generator = torch.Generator(device=device).manual_seed(seed)
    config = {"kind": kind, "dataset": dataset_name, "epochs": epochs, "batch": batch, "lr": lr,
              "tasks": list(tasks), "width": width, "layers": layers, "dropout": dropout,
              "seed": seed, "parameters": sum(p.numel() for p in raw_model.parameters())}
    history = {"config": config, "epochs": []}
    best = math.inf
    best_epoch = 0

    last = out_dir / "last.pt"
    if resume and last.exists():
        saved = torch.load(last, map_location=device, weights_only=False)
        raw_model.load_state_dict(saved["model"]); weighting.load_state_dict(saved["weighting"])
        optimizer.load_state_dict(saved["optimizer"]); schedule.load_state_dict(saved["schedule"])
        gen_state = saved["generator"].cpu()
        if gen_state.numel() == generator.get_state().numel():
            generator.set_state(gen_state)
        history, best = saved["history"], saved["best"]
        best_epoch = saved.get("best_epoch", len(history["epochs"]))

    model = torch.compile(raw_model) if (compile_model and is_cuda) else raw_model

    def loss_of(index: torch.Tensor, h=None, q=None, shifts: tuple[int, ...] = ()) -> tuple[torch.Tensor, dict]:
        if kind == "step":
            loss = step_loss(model, data, index)
            return loss, {"step": loss}
        if h is None:       # training: a random horizon and query for every sample
            h = torch.randint(len(data.horizons), (len(index),), device=device, generator=generator)
            q = torch.randint(data.queries.shape[1], (len(index),), device=device, generator=generator)
        losses = answer_losses(model, data, answer_batch(data, index, h, q, shifts=shifts))
        return weighting(losses), losses

    @torch.no_grad()
    def validate() -> tuple[dict[str, float], dict[str, float]]:
        model.eval()
        index, totals, batches = data.splits["val"], {}, 0
        cell_hits, cell_total = 0.0, 0
        st_tp = st_said = st_true = 0
        oc_tp = oc_said = oc_true = 0
        with torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=is_cuda):
            for start in range(0, len(index), 4 * batch):
                part = index[start:start + 4 * batch]
                if kind == "step":
                    pred = model(data.initial[part], data.cond[part])
                    truth = data.states[part, 0]
                    loss = F.l1_loss(pred.squeeze(1), truth) if data.continuous else F.cross_entropy(pred, truth)
                    losses = {"step": loss}
                    if data.continuous:
                        cell_hits += float(((pred.squeeze(1) - truth).abs() <= 0.01).float().sum().item())
                    else:
                        cell_hits += float((pred.argmax(dim=1) == truth).float().sum().item())
                    cell_total += truth.numel()
                else:           # validation: every sample with a fixed horizon and query, so epochs are comparable
                    # Validation sample numbers all end in 8, so number them 0, 1, 2, ... first: `part % 2` would
                    # always ask query 0 (the one that does occur) and `part % 6` would skip half of the horizons.
                    k = part // 10
                    h = (k % len(data.horizons)).to(device)
                    q = ((k // len(data.horizons)) % data.queries.shape[1]).to(device)
                    b = answer_batch(data, part, h, q)
                    out = model(b["grid"], b["extra"], b["query"], b["cond"], b["n"])
                    is_stable = known(b["stable_from"])
                    stable_known = is_stable | known(b["length"]) if data.deterministic else torch.ones_like(is_stable)
                    occurs_known = known(b["occurs"])
                    if data.continuous:
                        state_loss = F.l1_loss(out["state"].squeeze(1), b["state"])
                        count_loss = F.l1_loss(out["count"].squeeze(1), b["state"].flatten(1).mean(dim=1))
                        cell_hits += float(((out["state"].squeeze(1) - b["state"]).abs() <= 0.01).float().sum().item())
                    else:
                        target_share = F.one_hot(b["state"], data.values).float().flatten(1, -2).mean(dim=1)
                        state_loss = F.cross_entropy(out["state"], b["state"])
                        count_loss = F.l1_loss(out["count"], target_share) * data.values
                        cell_hits += float((out["state"].argmax(dim=1) == b["state"]).float().sum().item())
                    cell_total += b["state"].numel()
                    def _m(vals, msk):
                        return (vals * msk).sum() / msk.sum().clamp(min=1)
                    def _far(p_, s_):
                        return F.smooth_l1_loss(p_, torch.log1p(s_.clamp(min=0).float()), reduction="none")
                    losses = {
                        "state": state_loss, "count": count_loss,
                        "stable": _m(F.binary_cross_entropy_with_logits(out["stable"], is_stable.float(), reduction="none"), stable_known)
                                  + _m(_far(out["stable_at"], b["stable_from"]), is_stable),
                        "cycle": _m(_far(out["start"], b["start"]) + _far(out["length"], b["length"]), known(b["length"])),
                        "occurs": _m(F.binary_cross_entropy_with_logits(out["occurs"], (b["occurs"] == 1).float(), reduction="none"), occurs_known),
                    }
                    if stable_known.any():
                        ps, ts = out["stable"][stable_known] > 0, is_stable[stable_known]
                        st_tp += int((ps & ts).sum().item()); st_said += int(ps.sum().item()); st_true += int(ts.sum().item())
                    if occurs_known.any():
                        po, to = out["occurs"][occurs_known] > 0, b["occurs"][occurs_known] == 1
                        oc_tp += int((po & to).sum().item()); oc_said += int(po.sum().item()); oc_true += int(to.sum().item())
                for name, value in losses.items():
                    totals[name] = value.detach().float() if name not in totals else totals[name] + value.detach().float()
                batches += 1
        model.train()
        val_losses = {name: (value / batches).item() for name, value in totals.items()}
        val_metrics = {"cells": round(cell_hits / max(cell_total, 1), 4)}
        if kind == "answers":
            val_metrics["stable_f1"] = round(_bin_f1(st_tp, st_said, st_true), 4)
            val_metrics["occurs_f1"] = round(_bin_f1(oc_tp, oc_said, oc_true), 4)
        return val_losses, val_metrics

    spatial_shape = tuple(data.initial.shape[1:])
    active_tasks = tasks if kind == "answers" else ("step",)
    start_epoch = len(history["epochs"]) + 1
    if start_epoch <= epochs:
        init_stage = "compiling (ep 1)" if (compile_model and is_cuda) else "training"
        if on_progress is not None:
            on_progress({"stage": init_stage, "epoch": start_epoch - 1, "epochs": epochs, "best_epoch": best_epoch})
        elif compile_model and is_cuda and not quiet:
            print("compiling model with torch.compile (first epoch includes kernel warmup)...", flush=True)
    last_log = time.time()
    for epoch in range(start_epoch, epochs + 1):
        started = time.time()
        running = torch.zeros((), device=device)
        running_raw = torch.zeros((), device=device)
        order = train_index[torch.randperm(len(train_index), device=device, generator=generator)]
        for step_idx, start in enumerate(range(0, len(order), batch)):
            shifts: tuple[int, ...] = ()
            if kind == "answers" and data.wrap:
                shifts = tuple((seed * (37 + 16 * a) + epoch * (13 + 4 * a) + step_idx * (7 + 4 * a)) % s
                               for a, s in enumerate(spatial_shape))
            with torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=is_cuda):
                loss, raw_losses = loss_of(order[start:start + batch], shifts=shifts)
            optimizer.zero_grad(set_to_none=True)
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                scaler.step(optimizer); scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                optimizer.step()
            schedule.step()
            running += loss.detach()
            running_raw += sum(raw_losses[t].detach() for t in active_tasks)
        val, val_metrics = validate()
        train_loss = (running / steps_per_epoch).item()
        train_raw = (running_raw / steps_per_epoch).item()
        score = sum(val[task] for task in active_tasks)
        elapsed = time.time() - started
        history["epochs"].append({"epoch": epoch, "train_loss": train_loss, "train_raw": train_raw,
                                  "val": val, "val_score": score, "val_metrics": val_metrics,
                                  "seconds": round(elapsed, 2)})
        if score < best:
            best = score
            best_epoch = epoch
            torch.save({"model": raw_model.state_dict(), "config": config, "epoch": epoch}, out_dir / "best.pt")
        if on_progress is not None:
            on_progress({"stage": "training", "epoch": epoch, "epochs": epochs, "best_epoch": best_epoch,
                         "val_score": round(score, 4), "cells": val_metrics["cells"], "epoch_s": round(elapsed, 2)})
        stop_early = bool(patience and epoch >= max(20, patience) and (epoch - best_epoch) >= patience)
        if epoch % save_every == 0 or epoch == epochs or stop_early:
            torch.save({"model": raw_model.state_dict(), "weighting": weighting.state_dict(), "optimizer": optimizer.state_dict(),
                        "schedule": schedule.state_dict(), "generator": generator.get_state(), "history": history,
                        "best": best, "best_epoch": best_epoch}, last)
            (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        now = time.time()
        due_time = log_seconds is not None and (now - last_log) >= log_seconds
        if not quiet and (epoch == 1 or epoch == epochs or epoch % log_every == 0 or stop_early or due_time):
            shown = "  ".join(f"{name} {value:.4f}" for name, value in val.items())
            print(f"epoch {epoch:3d}/{epochs}  train {train_raw:.4f}  val: {shown}  cells {val_metrics['cells']:.3f}  ({elapsed:.1f}s)", flush=True)
            last_log = now
        if stop_early:
            if not quiet:
                print(f"early stop at epoch {epoch} (best epoch {best_epoch}, val_score {best:.4f})", flush=True)
            break
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("kind", choices=("step", "answers"))
    parser.add_argument("dataset")
    parser.add_argument("--out", required=True, help="folder for best.pt, last.pt and history.json")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS), help="heads to train (answers network)")
    parser.add_argument("--width", type=int)
    parser.add_argument("--layers", type=int, default=1, help="stacked 3-wide conv layers for StepNet")
    parser.add_argument("--dropout", type=float, default=0.15, help="dropout in AnswerNet summary layer")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device")
    parser.add_argument("--resume", action="store_true", help="continue from last.pt in --out")
    parser.add_argument("--limit", type=int, help="use only this many training samples")
    parser.add_argument("--save-every", type=int, default=1, help="write last.pt and history.json every N epochs")
    parser.add_argument("--log-every", type=int, default=1, help="print progress every N epochs")
    parser.add_argument("--compile", action="store_true", help="use torch.compile on CUDA")
    parser.add_argument("--patience", type=int, help="early-stop if val_score does not improve for N epochs")
    args = parser.parse_args()
    train(args.kind, args.dataset, args.out, args.epochs, args.batch, args.lr, tuple(args.tasks), args.width,
          args.seed, args.device, args.resume, args.limit, args.save_every, args.log_every,
          args.layers, args.dropout, args.compile, args.patience)


if __name__ == "__main__":
    main()
