"""The training code runs and learns (skipped where PyTorch is not installed).

These are small, fast checks on a toy dataset. The real training happens on a GPU;
what is checked here is that nothing in it is broken: shapes, splits, losses going
down, saving, resuming and evaluating.
"""

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cellab.dataset import build_dataset  # noqa: E402
from helpers import AUTOMATA, write_json  # noqa: E402
from ml import eca  # noqa: E402
from ml.baselines import run_gbdt_baseline  # noqa: E402
from ml.data import load  # noqa: E402
from ml.evaluate import evaluate, evaluate_and_save  # noqa: E402
from ml.models import AnswerNet, Look, StepNet  # noqa: E402
from ml.train import train  # noqa: E402
from ml.verify import run_verification, validate_model  # noqa: E402


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    folder = tmp_path_factory.mktemp("ml")
    spec = {"name": "toy", "automaton": str(AUTOMATA / "elementary.json"), "size": [12],
            "settings": {"rule": {"range": [0, 255]}}, "initials": [{"type": "random", "weights": {"0": 1, "1": 1}}],
            "samples_per_setting": 10, "horizons": [1, 2, 4, 8], "max_steps": 40, "occurs_queries": 2, "seed": 1}
    return build_dataset(write_json(folder / "toy.json", spec), folder, workers=2)


def test_rule_families_and_classes():
    families = {eca.representative(rule) for rule in range(256)}
    assert len(families) == 88
    assert eca.family(30) == (30, 86, 135, 149) and eca.mirror(110) == 124 and eca.complement(110) == 137
    assert all(eca.representative(rule) == rule for rule in eca.CLASS_1 | eca.CLASS_3 | eca.CLASS_4)
    assert [eca.wolfram_class(rule) for rule in (0, 184, 30, 110, 86)] == [1, 2, 3, 4, 3]
    held = eca.held_out_families()
    assert held == eca.held_out_families() and {eca.wolfram_class(f) for f in held} == {1, 2, 3, 4}
    # mirroring a row and the rule gives the mirrored result: the families really are the same behaviour
    row = np.array([0, 1, 1, 0, 1, 0, 0, 0, 1, 1])

    def step(rule, cells):
        return (rule >> (4 * np.roll(cells, 1) + 2 * cells + np.roll(cells, -1))) & 1
    assert (step(eca.mirror(30), row[::-1])[::-1] == step(30, row)).all()
    assert (1 - step(eca.complement(30), 1 - row) == step(30, row)).all()


def test_splits_keep_whole_families_out_of_training(dataset):
    data = load(dataset)
    held = eca.held_out_families()
    seen = set(data.rule[torch.cat([data.splits[name] for name in ("train", "val", "test")])].tolist())
    unseen = set(data.rule[data.splits["unseen"]].tolist())
    assert not seen & unseen and len(seen) + len(unseen) == 256
    assert all(eca.representative(rule) in held for rule in unseen)
    assert not any(eca.representative(rule) in held for rule in seen)
    assert sum(len(index) for index in data.splits.values()) == 2560
    assert data.cond.shape == (2560, 8) and data.values == 2 and data.wrap


def test_networks_accept_one_and_two_dimensions():
    for dims, shape in ((1, (9,)), (2, (6, 7))):
        grid = torch.randint(0, 3, (4, *shape))
        cond = torch.rand(4, 5)
        assert StepNet(dims, 3, cond=5)(grid, cond).shape == (4, 3, *shape)
        out = AnswerNet(dims, 3, cond=5, extra=2, width=16)(grid, torch.rand(4, 2, *shape), grid, cond, torch.tensor([1, 2, 4, 8]))
        assert out["state"].shape == (4, 3, *shape) and out["count"].shape == (4, 3)
        assert torch.allclose(out["count"].sum(dim=1), torch.ones(4), atol=1e-5)
        assert all(out[name].shape == (4,) for name in ("stable", "stable_at", "start", "length", "occurs"))


def test_step_network_learns_the_rules_and_simulates_unseen_ones(dataset, tmp_path):
    history = train("step", str(dataset), str(tmp_path / "step"), epochs=30, batch=128, device="cpu")
    losses = [epoch["val"]["step"] for epoch in history["epochs"]]
    assert losses[-1] < 0.02 < losses[0]
    report = evaluate("step", str(dataset), str(tmp_path / "step" / "best.pt"), device="cpu")
    for split in ("test", "unseen"):                       # 8 steps ahead by applying the learned step 8 times
        assert report["splits"][split]["all"]["by_horizon"][-1]["model"]["cells_correct"] > 0.97
    assert set(report["splits"]["unseen"]) == {"all", *eca.CLASS_NAMES.values()}


def test_answers_network_trains_resumes_and_is_evaluated(dataset, tmp_path):
    out = tmp_path / "answers"
    first = train("answers", str(dataset), str(out), epochs=2, batch=128, width=16, device="cpu")
    again = train("answers", str(dataset), str(out), epochs=3, batch=128, width=16, device="cpu", resume=True)
    assert [e["epoch"] for e in again["epochs"]] == [1, 2, 3] and again["epochs"][:2] == first["epochs"]
    assert again["epochs"][-1]["val"]["state"] < first["epochs"][0]["val"]["state"]
    assert json.loads((out / "history.json").read_text())["config"]["tasks"] == ["state", "count", "stable", "cycle", "occurs"]
    report = evaluate("answers", str(dataset), str(out / "best.pt"), device="cpu")
    scores = report["splits"]["test"]["all"]
    assert {"by_horizon", "stable", "cycle_start", "cycle_length", "occurs"} <= set(scores)
    assert 0 <= scores["occurs"]["f1"] <= 1 and scores["by_horizon"][0]["copy"]["cells_correct"] < 1

    only_count = train("answers", str(dataset), str(tmp_path / "count"), epochs=1, batch=128, width=16, device="cpu",
                       tasks=("count",), limit=256)
    assert only_count["config"]["tasks"] == ["count"]


def test_look_circular_pad_matches_index_select():
    for dims, shape in ((1, (16,)), (2, (16, 16))):
        for reach in (1, 4, 8):
            layer = Look(dims, 3, 4, wrap=True, dilation=reach)
            x = torch.randn(2, 3, *shape)
            got = layer(x)
            ref = x
            for axis in range(2, x.dim()):
                s = ref.shape[axis]
                ref = ref.index_select(axis, torch.arange(-reach, s + reach) % s)
            assert torch.allclose(got, layer.conv(ref), atol=1e-6)


def test_preloaded_data_save_every_and_verification(dataset, tmp_path):
    data = load(dataset, "cpu")
    res_dir = tmp_path / "results"
    step_dir = res_dir / "step_elementary"
    ans_dir = res_dir / "answers_elementary"
    train("step", data, str(step_dir), epochs=3, batch=128, device="cpu", save_every=2, log_every=2)
    evaluate_and_save("step", data, step_dir / "best.pt", step_dir, device="cpu")
    train("answers", data, str(ans_dir), epochs=2, batch=128, width=16, device="cpu", save_every=2, log_every=2, limit=256)
    evaluate_and_save("answers", data, ans_dir / "best.pt", ans_dir, device="cpu")

    assert (step_dir / "last.pt").exists() and (step_dir / "metrics.json").exists()
    assert (ans_dir / "last.pt").exists() and (ans_dir / "metrics.json").exists()

    v = validate_model(res_dir, "step_elementary", datasets_dir=Path("datasets"), device="cpu")
    assert v["status"] in ("PASS", "WARN", "FAIL") and v["live_sim"]

    report = run_verification(res_dir, datasets_dir=Path("datasets"), device="cpu", save=True)
    assert (res_dir / "verification.json").exists() and (res_dir / "verification_report.md").exists()
    assert report["summary"]["models_audited"] == 2
    assert report["summary"]["failed"] <= len(report["hypotheses"]) + len(report["live_simulator_checks"])
    assert len(report["speed_benchmarks"]) >= 3
    assert any(r["model"] == "step_elementary" for r in report["live_simulator_checks"])


def test_gbdt_baseline_and_continuous_diffusion(dataset, tmp_path):
    gbdt = run_gbdt_baseline(dataset, max_iter=20)
    assert gbdt["kind"] == "gbdt"
    assert {"test", "unseen"} <= set(gbdt["splits"])
    assert "stable" in gbdt["splits"]["test"]["all"] and "occurs" in gbdt["splits"]["test"]["all"]

    diff_path = Path("data/diffusion_16.npz")
    if diff_path.exists():
        d = load(diff_path, "cpu")
        assert d.continuous and d.scale > 1.0 and d.values == 1
        out_s = tmp_path / "step_diff"
        train("step", d, str(out_s), epochs=1, batch=64, device="cpu", limit=64)
        rep_s = evaluate("step", d, out_s / "best.pt", device="cpu")
        assert "mae" in rep_s["splits"]["test"]["all"]["by_horizon"][0]["model"]
        out_a = tmp_path / "ans_diff"
        train("answers", d, str(out_a), epochs=1, batch=64, width=16, device="cpu", limit=64)
        rep_a = evaluate("answers", d, out_a / "best.pt", device="cpu")
        assert "mae" in rep_a["splits"]["test"]["all"]["by_horizon"][0]["model"]


def _exact_elementary_step(rules: torch.Tensor):
    """The true elementary step on rings, as a Stepper-like function (grid, rows) -> next grid."""
    def step(grid, rows):
        left, right = grid.roll(1, dims=1), grid.roll(-1, dims=1)
        pattern = 4 * left + 2 * grid + right
        return (rules[rows].unsqueeze(1) >> pattern) & 1
    return step


def test_brent_finds_the_cycles_of_the_dataset(dataset):
    from ml.simulate import find_cycles, visit
    data = load(dataset)
    index = torch.nonzero(data.cycle_length >= 0).flatten()
    step = _exact_elementary_step(data.rule[index])
    start, length, _ = find_cycles(step, data.initial[index], max_steps=5000)
    assert torch.equal(length, data.cycle_length[index]) and torch.equal(start, data.cycle_start[index])
    states, seen = visit(step, data.initial[index], data.queries[index], data.horizons.tolist(), start + length)
    assert torch.equal(states, data.states[index])
    known_q = data.occurs[index] >= 0
    assert torch.equal(seen[known_q], data.occurs[index][known_q] == 1)


def test_simulated_answers_of_a_trained_step_network(dataset, tmp_path):
    from ml.simulate import simulate_and_save
    data = load(dataset)
    train("step", data, str(tmp_path / "step"), epochs=40, batch=64)
    report = simulate_and_save(data, tmp_path / "step" / "best.pt", tmp_path / "sim")
    assert (tmp_path / "sim" / "metrics.json").exists() and report["kind"] == "simulated"
    everything = report["splits"]["test"]["all"]
    assert {"cycle_start", "cycle_length", "stable", "occurs", "by_horizon"} <= set(everything)
    assert "log_error" in everything["cycle_length"]


def test_f1_when_nobody_is_stable():
    from ml.evaluate import f1_score, yes_no_scores
    assert f1_score(0, 0, 0) == 1.0 and f1_score(0, 3, 0) == 0.0
    none = torch.zeros(5, dtype=torch.bool)
    assert yes_no_scores(none, none)["f1"] == 1.0


def test_complete_metrics_trivial_baselines_and_thresholds():
    from ml.evaluate import grid_scores, trivial_yes_no_baselines, tune_threshold, yes_no_scores
    # Hand-crafted binary case: 2 TP, 1 FP, 1 FN, 2 TN -> prec=2/3, rec=2/3, f1=2/3, f1_no=2/3, macro_f1=2/3
    pred = torch.tensor([1, 1, 1, 0, 0, 0], dtype=torch.bool)
    truth = torch.tensor([1, 1, 0, 1, 0, 0], dtype=torch.bool)
    s = yes_no_scores(pred, truth)
    assert (s["tp"], s["fp"], s["fn"], s["tn"]) == (2, 1, 1, 2)
    assert abs(s["precision"] - 2 / 3) < 1e-6 and abs(s["recall"] - 2 / 3) < 1e-6
    assert abs(s["f1"] - 2 / 3) < 1e-6 and abs(s["macro_f1"] - 2 / 3) < 1e-6

    # Trivial baselines: always_yes has recall=1, constant answers have macro_f1 <= 0.5
    base = trivial_yes_no_baselines(truth)
    assert base["always_yes"]["recall"] == 1.0
    assert base["always_yes"]["macro_f1"] <= 0.5 + 1e-9
    assert base["always_no"]["macro_f1"] <= 0.5 + 1e-9

    # Grid macro F1 cannot be cheated by predicting all zeros
    g_true = torch.tensor([[0, 0, 0, 1]])
    g_zero = torch.zeros_like(g_true)
    gs = grid_scores(g_zero, g_true, values=2)
    assert gs["cells_correct"] == 0.75 and gs["macro_f1"] < 0.5

    # Validation threshold tuning shifts threshold cleanly when logits are offset
    logits = torch.tensor([2.0, 2.5, 0.5, 0.2, -1.0, -2.0])
    t_truth = torch.tensor([1, 1, 0, 0, 0, 0], dtype=torch.bool)
    t = tune_threshold(logits, t_truth)
    assert yes_no_scores(logits > t, t_truth)["f1"] == 1.0


def test_wider_stepnet_curves_ensemble_and_val_only_sweep(dataset, tmp_path):
    from ml.curves import plot_curves, summarize_overfitting
    from ml.evaluate import evaluate_ensemble
    from ml.sweep import run_sweep

    data = load(dataset, "cpu")
    # Wider 2-layer StepNet trains and evaluates cleanly
    s_out = tmp_path / "step_l2"
    train("step", data, str(s_out), epochs=2, batch=128, layers=2, device="cpu", limit=256)
    rep_s = evaluate("step", data, s_out / "best.pt", device="cpu")
    assert "macro_f1" in rep_s["splits"]["test"]["all"]["by_horizon"][0]["model"]

    # Validation-only sweep produces sweep.csv & sweep_summary.json without touching test/unseen
    sweep_out = tmp_path / "sweep"
    cfgs = [
        {"width": 16, "dropout": 0.0, "lr": 2e-3, "epochs": 2, "patience": None},
        {"width": 16, "dropout": 0.15, "lr": 1e-3, "epochs": 2, "patience": None},
    ]
    summary = run_sweep(dataset, sweep_out, configs=cfgs, confirm_top=1, confirm_seeds=(0, 1),
                        batch=128, workers=1, limit=256, device="cpu")
    assert (sweep_out / "sweep.csv").exists() and summary["winner"] is not None
    # Verify val_metrics.json has ONLY the val split (never test or unseen)
    cid = summary["winner"]["config_id"]
    vm = json.loads((sweep_out / f"{cid}_s0" / "val_metrics.json").read_text())
    assert list(vm["splits"].keys()) == ["val"]

    # Curves + overfitting diagnostic from history.json
    hist_path = sweep_out / f"{cid}_s0" / "history.json"
    hist = json.loads(hist_path.read_text())
    assert "val_metrics" in hist["epochs"][0] and "train_raw" in hist["epochs"][0]
    assert plot_curves(hist_path) is not None and (hist_path.parent / "curves.png").exists()
    assert summarize_overfitting(hist_path)["epochs"] == 2

    # 2-seed ensemble evaluation includes tuned thresholds, RMSE, and trivial baselines
    ckpts = [sweep_out / f"{cid}_s0" / "best.pt", sweep_out / f"{cid}_s1" / "best.pt"]
    ens = evaluate_ensemble("answers", data, ckpts, device="cpu")
    assert ens["ensemble_size"] == 2 and "tuned_thresholds" in ens
    test_all = ens["splits"]["test"]["all"]
    assert "baselines" in test_all["stable"] and "stable_tuned" in test_all
    assert "rmse" in test_all["cycle_length"] and "mse" in test_all["cycle_length"]


def test_runner_progress_heartbeat_skip_and_cleanup(dataset, tmp_path, capsys):
    from ml.runner import PROGRESS_FILE, _format_active, run_jobs

    # Unit check stale-worker and epoch formatting
    s_ep = _format_active({"name": "jobA", "stage": "training", "epoch": 12, "epochs": 80,
                           "cells": 0.875, "epoch_s": 0.4, "updated": 100.0}, now=105.0, stale_s=90.0)
    assert "jobA ep 12/80" in s_ep and "cells 0.875" in s_ep and "STALE" not in s_ep
    s_stale = _format_active({"name": "jobB", "stage": "compiling (ep 1)", "started": 0.0,
                              "stage_started": 0.0, "updated": 0.0}, now=100.0, stale_s=90.0)
    assert "compiling (ep 1) 100s" in s_stale and "[STALE 100s!]" in s_stale

    # Parallel spawn run with tiny heartbeat verifies progress reporting, cleanup, and skip-on-rerun
    jobs = [
        {"name": f"j{i}", "kind": "step", "dataset": str(dataset), "out": str(tmp_path / f"j{i}"),
         "epochs": 2, "batch": 128, "width": 16, "seed": i, "device": "cpu", "limit": 128, "eval_splits": ()}
        for i in range(2)
    ]
    res = run_jobs(jobs, workers=2, label="TestBatch", heartbeat_s=0.2)
    out = capsys.readouterr().out
    assert all(r["status"] == "OK" for r in res)
    assert "TestBatch:" in out and "finished 2/2 (2 ok, 0 err, 0 skip)" in out
    assert not (tmp_path / "j0" / PROGRESS_FILE).exists() and not (tmp_path / "j1" / PROGRESS_FILE).exists()

    # Re-running the exact same jobs skips cleanly without spawning workers
    res2 = run_jobs(jobs, workers=2, label="TestBatch", heartbeat_s=0.2)
    out2 = capsys.readouterr().out
    assert all(r["status"] == "SKIP" for r in res2)
    assert "skipping 2/2 already-completed jobs" in out2


def test_validation_index_coverage_and_limit_random_subset(dataset):
    # Validation indices end in 8 (even); k = part // 10 must cover all horizons and both occurs queries.
    data = load(dataset, "cpu")
    val_idx = data.splits["val"]
    k = val_idx // 10
    h = k % len(data.horizons)
    q = (k // len(data.horizons)) % data.queries.shape[1]
    assert set(h.tolist()) == set(range(len(data.horizons)))
    assert set(q.tolist()) == set(range(data.queries.shape[1]))

    # Fixed-seed random subset for --limit must draw from across multiple rules, not only the first rule.
    tr = data.splits["train"]
    order = torch.randperm(len(tr), generator=torch.Generator().manual_seed(0))
    sub = tr[order[:50]]
    assert len(set(data.rule[sub].tolist())) > 1
