"""The GUI's comparison code (gui/compare.py): the simulator side gives the dataset's labels, and
the StepNet side, given a perfect step, gives exactly the simulator's answers."""

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cellab.dataset import run_sample                     # noqa: E402
from cellab.engine import step                             # noqa: E402
from cellab.randomness import make_generator               # noqa: E402
from gui import compare                                    # noqa: E402
from ml import eca                                         # noqa: E402
from ml.models import AnswerNet                            # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def elementary() -> compare.Model:
    meta = json.loads((ROOT / "data" / "elementary_w16.json").read_text(encoding="utf-8"))
    return compare.Model(dataset="elementary_w16", name="Elementary rule",
                         automaton_file=(ROOT / "datasets" / meta["spec"]["automaton"]).resolve(), dims=1, size=[16],
                         values=[0, 1], state_names=["0", "1"], wrap=True, has_rule=True, parameters={},
                         horizons=meta["spec"]["horizons"])


class PerfectStep(torch.nn.Module):
    """Stands in for a StepNet that learned the rule exactly: scores from the real engine."""

    def __init__(self, experiment):
        super().__init__()
        self.experiment = experiment

    def forward(self, grid, cond):
        nxt = step(self.experiment.automaton, grid[0].numpy().astype(np.uint8), make_generator(0), 0)
        return torch.nn.functional.one_hot(torch.as_tensor(nxt.astype(np.int64)), 2).T.unsqueeze(0).float()


@pytest.mark.parametrize("rule", [30, 110, 4, 90])
def test_simulator_answers_equal_the_dataset_labels(rule):
    model = elementary()
    experiment, grid = compare.make_experiment(model, {"type": "random", "weights": {"0": 1, "1": 1}}, [16], rule, 5)
    sample = run_sample(experiment, 5, [8], 20_000, 0)
    assert np.array_equal(sample["initial"], grid)
    sim = compare.simulate(experiment, grid, 8, grid, 20_000)
    assert np.array_equal(sim.grids[-1], sample["states"][0])
    assert sim.cycle == (sample["cycle_start"], sample["cycle_length"])
    assert (sim.stable_from if sim.stable_from is not None else -1) == sample["stable_from"]
    assert sim.counts[1] == sample["counts"][0][1]


@pytest.mark.parametrize("rule", [30, 110, 4, 90])
def test_a_perfect_step_gives_the_simulators_answers(rule):
    model = elementary()
    experiment, grid = compare.make_experiment(model, {"type": "random", "weights": {"0": 1, "1": 1}}, [12], rule, 3)
    query = grid.copy()
    query[0] ^= 1
    sim = compare.simulate(experiment, grid, 20, query, 20_000)
    net = compare.step_net(model, PerfectStep(experiment), grid, rule, 20, query, 20_000)
    assert all(np.array_equal(a, b) for a, b in zip(sim.grids, net.grids))
    assert (net.cycle, net.stable_from, net.counts) == (sim.cycle, sim.stable_from, sim.counts)
    assert (net.occurs, net.occurs_at) == (sim.occurs, sim.occurs_at)


def test_answer_net_gives_every_answer():
    model = elementary()
    _, grid = compare.make_experiment(model, {"type": "single", "value": "1", "background": "0"}, [16], 30, 0)
    net = AnswerNet(1, 2, 8, 0, 32, True).eval()
    out = compare.answer_net(model, net, grid, 30, 64, grid)
    assert out.grids[0].shape == grid.shape and set(out.counts) == {0, 1}
    assert isinstance(out.occurs, bool) and out.cycle[1] >= 1 and out.seconds_total > 0


def test_rule_bits_reach_the_networks():
    assert compare._cond(elementary(), 30)[0].tolist() == eca.rule_bits(30).tolist()
