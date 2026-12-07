"""One test, answered three ways, timed: the simulator, StepNet (the learned step, run N times)
and AnswerNet (all five answers in one pass, no simulation). Used by the GUI (gui/app.py).

The simulator's answers are the truth; the networks' answers are compared with them.
Trained networks are found in results/<model>/best.pt (the layout the Colab notebook writes).
"""

import json
import math
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from cellab.engine import step
from cellab.experiment import load_experiment, make_initial_grid
from cellab.fingerprints import History, fingerprint
from cellab.randomness import make_generator
from ml import eca
from ml.models import AnswerNet, StepNet

ROOT = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------ which automata have trained networks

@dataclass
class Model:
    """An automaton (as described by its dataset) and the networks trained on it."""
    dataset: str
    name: str
    automaton_file: Path
    dims: int
    size: list[int]
    values: list[int]
    state_names: list[str]
    wrap: bool
    has_rule: bool               # elementary rules: the rule number is an input of the networks
    parameters: dict             # the automaton's parameters used for the dataset
    horizons: list[int]          # the N the networks were trained on
    checkpoints: dict[str, Path] = field(default_factory=dict)   # "step" / "answers" -> best.pt


def find_models(results: Path | None = None, data: Path = ROOT / "data") -> dict[str, Model]:
    """Automata the GUI can compare: deterministic, whole-number states, no layers, at least one network.
    Searches `models/` first (committed weights), then `results/` (local training outputs)."""
    roots = [results] if results is not None else [ROOT / "models", ROOT / "results"]
    found: dict[str, Model] = {}
    for folder in roots:
        if not folder.exists():
            continue
        for checkpoint in sorted(folder.glob("*/best.pt"), key=lambda p: len(p.parent.name)):
            config = torch.load(checkpoint, map_location="cpu", weights_only=False)["config"]
            kind, dataset = config["kind"], Path(config["dataset"]).stem
            if config.get("tasks") and kind == "answers" and len(config["tasks"]) < 5:
                continue                                   # single-question networks: not for this page
            meta_file = data / f"{dataset}.json"
            if not meta_file.exists():
                continue
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            info, spec = meta["automaton"], meta["spec"]
            if not info["deterministic"] or info["layers"] or not info["values"]:
                continue
            if dataset not in found:
                found[dataset] = Model(
                    dataset=dataset, name=info["name"], automaton_file=(ROOT / "datasets" / spec["automaton"]).resolve(),
                    dims=info["dimensions"], size=spec["size"], values=info["values"],
                    state_names=info.get("state_names") or [str(v) for v in info["values"]], wrap=info["edges"] == "wrap",
                    has_rule="rule" in spec["settings"], parameters=meta["settings"][0] if meta["settings"] else {},
                    horizons=spec["horizons"])
            found[dataset].checkpoints.setdefault(kind, checkpoint)   # models/ wins over results/; shortest name wins
    return found


def load_network(model: Model, kind: str):
    saved = torch.load(model.checkpoints[kind], map_location="cpu", weights_only=False)
    cond = 8 if model.has_rule else 0
    cfg = saved["config"]
    width = cfg.get("width")
    if kind == "step":
        net = StepNet(model.dims, len(model.values), cond, width or 64, model.wrap, layers=cfg.get("layers", 1))
    else:
        net = AnswerNet(model.dims, len(model.values), cond, 0, width or 96, model.wrap,
                        dropout=cfg.get("dropout", 0.15))
    net.load_state_dict(saved["model"])
    return net.eval(), saved


# ------------------------------------------------------------ the test

@dataclass
class Answers:
    grids: list[np.ndarray]          # step 0 .. N (only the last one for AnswerNet)
    counts: dict[int, int]           # value -> cells holding it after N
    stable_from: int | None          # None: never stable (or not known)
    cycle: tuple[int, int] | None    # (start, length); None if no repeat found
    occurs: bool | None
    occurs_at: int | None
    seconds_to_n: float              # time for "the grid after N"
    seconds_total: float             # time for all five answers
    searched: int = 0                # how far the cycle search went


def make_experiment(model: Model, start: dict, size: list[int], rule: int | None, seed: int):
    parameters = dict(model.parameters)
    if rule is not None:
        parameters["rule"] = rule
    raw = {"name": "gui", "automaton": str(model.automaton_file), "size": size, "initial": start,
           "steps": 0, "seed": seed, "parameters": parameters}
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "experiment.json"
        file.write_text(json.dumps(raw), encoding="utf-8")
        experiment = load_experiment(file)
    return experiment, make_initial_grid(experiment, make_generator(seed))


def simulate(experiment, start: np.ndarray, n: int, query: np.ndarray, max_steps: int) -> Answers:
    """The real engine: the truth."""
    automaton, rng = experiment.automaton, make_generator(0)
    began = time.perf_counter()
    grids, history, state, to_n = [], History(), start, None
    while True:
        history.record(fingerprint(state))
        k = history.last_step
        if k <= n:
            grids.append(state)
        if k == n:
            to_n = time.perf_counter() - began
        if k >= n and (history.repeat is not None or k >= max_steps):
            break
        state = step(automaton, state, rng, k)
    occurs_at = history.grid_seen.get(fingerprint(query.astype(start.dtype)))
    cycle = history.cycle
    total = time.perf_counter() - began
    stable = history.standstill - 1 if history.standstill is not None else None
    return Answers(grids, _counts(grids[-1], experiment.automaton.states), stable, cycle,
                   True if occurs_at is not None else (False if cycle else None), occurs_at, to_n, total,
                   history.last_step)


def _counts(grid: np.ndarray, states) -> dict[int, int]:
    low = int(states.lowest)
    return {low + v: int(c) for v, c in enumerate(np.bincount(grid.ravel().astype(int) - low,
                                                             minlength=int(states.highest) - low + 1))}


def _cond(model: Model, rule: int | None) -> torch.Tensor:
    if not model.has_rule:
        return torch.zeros((1, 0))
    return torch.as_tensor(eca.rule_bits(rule), dtype=torch.float32).unsqueeze(0)


@torch.no_grad()
def step_net(model: Model, net, start: np.ndarray, rule: int | None, n: int, query: np.ndarray,
             max_steps: int) -> Answers:
    """StepNet applied step by step, remembering every grid like the simulator does: the network
    replaces only the engine's step function."""
    low = model.values[0]
    cond = _cond(model, rule)
    grid = torch.as_tensor(start.astype(np.int64) - low).unsqueeze(0)
    net(grid, cond)                                       # warm-up, so the timing is not the first call's set-up
    began = time.perf_counter()
    grids, seen, cycle, to_n, k = [], {}, None, None, 0
    while True:
        key = grid.numpy().tobytes()
        if k <= n:
            grids.append(grid[0].numpy() + low)
        if k == n:
            to_n = time.perf_counter() - began
        if key in seen and cycle is None:
            cycle = (seen[key], k - seen[key])
        seen.setdefault(key, k)
        if k >= n and (cycle is not None or k >= max_steps):
            break
        grid = net(grid, cond).argmax(dim=1)
        k += 1
    total = time.perf_counter() - began
    occurs_at = seen.get((query.astype(np.int64) - low)[np.newaxis].tobytes())
    stable = cycle[0] if cycle and cycle[1] == 1 else None
    final = grids[-1]
    return Answers(grids, {v: int((final == v).sum()) for v in model.values}, stable, cycle,
                   True if occurs_at is not None else (False if cycle else None), occurs_at, to_n, total, k)


@torch.no_grad()
def answer_net(model: Model, net, start: np.ndarray, rule: int | None, n: int, query: np.ndarray) -> Answers:
    """AnswerNet: one pass, no simulation."""
    low = model.values[0]
    inputs = dict(grid=torch.as_tensor(start.astype(np.int64) - low).unsqueeze(0),
                  extra=torch.zeros((1, 0, *start.shape)),
                  query=torch.as_tensor(query.astype(np.int64) - low).unsqueeze(0),
                  cond=_cond(model, rule), n=torch.tensor([n]))
    net(**inputs)                                         # warm-up
    began = time.perf_counter()
    out = net(**inputs)
    seconds = time.perf_counter() - began
    grid = out["state"].argmax(dim=1)[0].numpy() + low
    counts = (out["count"][0] * start.size).round().int().tolist()
    number = lambda key: max(int(round(math.expm1(float(out[key][0])))), 0)
    stable = number("stable_at") if out["stable"][0] > 0 else None
    cycle = (number("start"), max(number("length"), 1))
    return Answers([grid], {low + v: c for v, c in enumerate(counts)}, stable, cycle,
                   bool(out["occurs"][0] > 0), None, seconds, seconds)
