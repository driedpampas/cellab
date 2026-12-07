"""CelLab GUI: run one test with the simulator and the two networks side by side.

    streamlit run gui/app.py
"""

import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for folder in (ROOT, ROOT / "src"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import numpy as np
import streamlit as st
from PIL import Image

from cellab.engine import step
from cellab.randomness import make_generator
from gui import compare
from ml import eca

WRONG = (34, 116, 165)                                                       # rich cerulean
STATE_COLOURS = [(19, 27, 35), (233, 241, 247), (129, 108, 97), (231, 223, 198)]   # ink black, alice blue, taupe, sand dune
FRAME = (129, 108, 97)

st.set_page_config(page_title="CelLab", layout="wide")
st.markdown("""<style>
table.answers {border-collapse: collapse; width: 100%; font-size: 0.95rem}
table.answers th, table.answers td {border-bottom: 1px solid #816c61; padding: 6px 10px; text-align: left}
table.answers th {color: #e7dfc6; font-weight: 600}
table.answers td.wrong {background: rgba(34, 116, 165, 0.28); color: #e9f1f7; font-weight: 700;
                        border-left: 3px solid #2274a5}
table.answers tr.differs td:first-child {border-left: 3px solid #2274a5}
.muted {color: #816c61}
.note {padding: 6px 10px; margin: 4px 0 10px 0; border-radius: 4px; font-size: 0.9rem}
.note.same {color: #e7dfc6; border-left: 3px solid #816c61}
.note.diff {background: rgba(34, 116, 165, 0.28); border-left: 3px solid #2274a5; font-weight: 600}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------ helpers

@st.cache_resource
def models():
    return compare.find_models()


@st.cache_resource
def network(dataset: str, kind: str):
    return compare.load_network(models()[dataset], kind)


def colour_table(count: int) -> np.ndarray:
    colours = list(STATE_COLOURS)
    while len(colours) < count:                         # more states than colours: extra shades of grey
        shade = int(40 + 180 * len(colours) / count)
        colours.append((shade, shade, shade))
    return np.array(colours[:count], dtype=np.uint8)


def picture(grid: np.ndarray, model, wrong: np.ndarray | None = None, width_px: int = 380,
            height_px: int = 520) -> Image.Image:
    """Cells as coloured squares; wrong cells (compared with the simulator) in blue; a taupe frame."""
    rgb = colour_table(len(model.values))[grid.astype(int) - model.values[0]]
    if wrong is not None:
        rgb[wrong] = WRONG
    if rgb.ndim == 2:
        rgb = rgb[np.newaxis]
    cell = max(1, min(width_px // rgb.shape[1], height_px // rgb.shape[0]))
    rgb = np.pad(rgb.repeat(cell, 0).repeat(cell, 1), ((1, 1), (1, 1), (0, 0)))
    rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1] = FRAME, FRAME, FRAME, FRAME
    return Image.fromarray(rgb)


def parse_grid(text: str, model) -> np.ndarray:
    """Digits are values; '.' or space is the first value; '#', 'X', 'x', '*' the second."""
    rows = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if not rows:
        raise ValueError("the grid is empty")
    low = model.values[0]
    table = {".": low, "_": low, "#": low + 1, "X": low + 1, "x": low + 1, "*": low + 1}
    grid = []
    for row in rows:
        values = []
        for ch in row.replace(" ", ""):
            if ch.isdigit():
                values.append(int(ch))
            elif ch in table:
                values.append(table[ch])
            else:
                raise ValueError(f"unknown symbol '{ch}' (use digits, '.' and '#')")
        grid.append(values)
    if len({len(r) for r in grid}) > 1:
        raise ValueError("all rows must have the same length")
    grid = np.array(grid)
    if model.dims == 1:
        if len(grid) > 1:
            raise ValueError("a 1D automaton needs a single row")
        grid = grid[0]
    bad = sorted(set(np.unique(grid).tolist()) - set(model.values))
    if bad:
        raise ValueError(f"values {bad} are not states of this automaton (allowed: {model.values})")
    return grid


def ms(seconds: float) -> str:
    return f"{seconds * 1000:,.1f} ms" if seconds < 10 else f"{seconds:,.1f} s"


# ------------------------------------------------------------ the form

found = models()
if not found:
    st.error("No trained networks found. Put the Colab results (folders with best.pt) into `results/`.")
    st.stop()

with st.sidebar:
    st.title("CelLab")
    st.caption("One test, answered by the simulator and by two neural networks.")
    names = {m.name + (f"  ({m.dataset})" if sum(o.name == m.name for o in found.values()) > 1 else ""): k
             for k, m in found.items()}
    model = found[names[st.selectbox("Automaton", list(names))]]

    with st.form("test"):
        rule = None
        if model.has_rule:
            rule = int(st.number_input("Rule number (0–255)", 0, 255, 30))
            family = eca.representative(rule)
            unseen = family in eca.held_out_families()
            st.caption(f"Wolfram class {eca.CLASS_NAMES[eca.wolfram_class(rule)]}. "
                       + ("**Never seen in training.**" if unseen else "Its family was seen in training."))

        start_kind = st.radio("Starting grid", ["Random", "One cell in the middle", "Type it"], horizontal=True)
        if model.dims == 1:
            size = [int(st.slider("Width (cells)", 8, 64, model.size[0]))]
        else:
            side = int(st.slider("Size (cells per side)", 8, 32, model.size[0]))
            size = [side, side]
        density = st.slider("Share of non-empty cells (random)", 0.05, 0.95, 0.5, 0.05)
        seed = int(st.number_input("Seed (random)", 0, 10**9, 7))
        typed = st.text_area("Grid (when typed)", "0000000100000000" if model.dims == 1 else
                             "................\n" * 7 + ".......###......\n" + "................\n" * 8,
                             help="One character per cell: digits for values, '.' for empty, '#' for the second state.")

        n = int(st.number_input("N: steps ahead", 1, 2000, max(model.horizons)))
        query_kind = st.radio("\"Does C occur?\": C is", ["The grid at step k", "That grid, one cell changed", "Typed below"])
        k = int(st.number_input("k", 0, 2000, 10))
        typed_query = st.text_area("C (when typed)", "0" * 16 if model.dims == 1 else ("." * 16 + "\n") * 16)
        with st.expander("Advanced"):
            max_steps = int(st.number_input("Look for a repeat for at most this many steps", 100, 200_000, 20_000, 1000))
        run = st.form_submit_button("Run", type="primary", use_container_width=True)


# ------------------------------------------------------------ the run

if not run and "result" not in st.session_state:
    st.header("Simulator vs neural networks")
    st.markdown(
        "Choose an automaton and a test on the left, then press **Run**. The same test is answered three ways:\n\n"
        "- **Simulator**: the CelLab engine runs the rules. Its answers are the truth.\n"
        "- **StepNet**: a network that learned *one* step, run N times like the simulator.\n"
        "- **AnswerNet**: a network that answers all five questions *in one pass*, without simulating.\n\n"
        "Every cell and answer that differs from the simulator is highlighted in blue.")
    st.stop()

if run:
    try:
        token = dict(zip(model.values, model.state_names))     # files name states by their names
        weights_rest = density / (len(model.values) - 1)
        if start_kind == "Random":
            start = {"type": "random", "weights": {token[model.values[0]]: 1 - density,
                                                   **{token[v]: weights_rest for v in model.values[1:]}}}
        elif start_kind == "One cell in the middle":
            start = {"type": "single", "value": token[model.values[1]], "background": token[model.values[0]]}
        else:
            grid = parse_grid(typed, model)
            size = list(grid.shape)
            start = {"type": "text", "rows": [" ".join(token[int(v)] for v in row) for row in np.atleast_2d(grid)]}
        experiment, grid0 = compare.make_experiment(model, start, size, rule, seed)

        rng, query = make_generator(0), grid0
        for i in range(min(k, 10_000)):
            query = step(experiment.automaton, query, rng, i)
        if query_kind == "That grid, one cell changed":
            query = query.copy()
            where = tuple(int(make_generator(seed).integers(s)) for s in query.shape)
            query[where] = model.values[(model.values.index(int(query[where])) + 1) % len(model.values)]
        elif query_kind == "Typed below":
            query = parse_grid(typed_query, model)
            if query.shape != grid0.shape:
                raise ValueError(f"C has size {list(query.shape)}, the grid has {list(grid0.shape)}")

        with st.spinner("Running the simulator and the networks..."):
            result = {"sim": compare.simulate(experiment, grid0, n, query, max_steps)}
            if "step" in model.checkpoints:
                result["step"] = compare.step_net(model, network(model.dataset, "step")[0], grid0, rule, n, query, max_steps)
            if "answers" in model.checkpoints:
                result["answers"] = compare.answer_net(model, network(model.dataset, "answers")[0], grid0, rule, n, query)
        st.session_state.result = dict(result=result, model=model.dataset, rule=rule, n=n, grid0=grid0, query=query,
                                       max_steps=max_steps)
    except Exception as error:   # shown to the user, not a crash
        st.error(f"Could not run this test: {error}")
        st.stop()

saved = st.session_state.result
model, result, n = found[saved["model"]], saved["result"], saved["n"]
sim = result["sim"]
names = {v: model.state_names[i] for i, v in enumerate(model.values)}

title = model.name + (f", rule {saved['rule']}" if saved["rule"] is not None else "")
st.header(title)
st.caption(f"Grid of {' × '.join(map(str, saved['grid0'].shape))} cells, N = {n}. "
           f"The networks were trained on grids of {' × '.join(map(str, model.size))} cells and N up to {max(model.horizons)}.")


# ------------------------------------------------------------ the three columns

def difference_note(answers) -> str:
    """One line under a network's picture: the same as the simulator, or how much differs and from when."""
    final, truth = answers.grids[-1], sim.grids[-1]
    differ = int((final != truth).sum())
    if len(answers.grids) == len(sim.grids):            # every step is known: say where it first went wrong
        first = next((i for i, (a, b) in enumerate(zip(answers.grids, sim.grids)) if not np.array_equal(a, b)), None)
        if first is None:
            return "<div class='note same'>✓ Every step identical to the simulator</div>"
        return (f"<div class='note diff'>✗ Differs from step {first:,}; after {n:,} steps "
                f"{differ:,} of {final.size:,} cells differ</div>")
    if not differ:
        return "<div class='note same'>✓ Grid after N identical to the simulator</div>"
    return f"<div class='note diff'>✗ {differ:,} of {final.size:,} cells differ from the simulator</div>"


COLUMNS = [("sim", "Simulator", "The engine runs the rules (the truth)."),
           ("step", "StepNet", "The learned step, applied N times."),
           ("answers", "AnswerNet", "All five answers in one pass.")]

columns = st.columns(3)
for column, (key, label, about) in zip(columns, COLUMNS):
    with column:
        st.subheader(label)
        st.caption(about)
        if key not in result:
            st.info(f"No trained {label} for this automaton yet.")
            continue
        answers = result[key]
        st.metric("Time, all five answers", ms(answers.seconds_total))
        if model.dims == 1 and key != "answers":
            rows = np.array(answers.grids)
            wrong = rows != np.array(sim.grids) if key != "sim" else None
            st.image(picture(rows, model, wrong), caption=f"Steps 0 to {n}, top to bottom")
        elif model.dims == 1:
            both = np.stack([sim.grids[-1], answers.grids[-1]])
            st.image(picture(both, model, np.stack([np.zeros_like(both[0], bool), both[1] != both[0]])),
                     caption=f"After {n} steps. Top: simulator; bottom: AnswerNet")
        else:
            final = answers.grids[-1]
            st.image(picture(final, model, final != sim.grids[-1] if key != "sim" else None),
                     caption=f"Grid after {n} steps")
        if key != "sim":
            st.markdown(difference_note(answers), unsafe_allow_html=True)
        if key == "answers" and n > max(model.horizons):
            st.warning(f"AnswerNet was trained only up to N = {max(model.horizons)}.")


# ------------------------------------------------------------ the answers table

def stable_text(a) -> str:
    return f"yes, from step {a.stable_from:,}" if a.stable_from is not None else "no"


def cycle_text(a, searched: int) -> str:
    if a.cycle is None:
        return f"no repeat within {searched:,} steps"
    start, length = a.cycle
    return "stays the same from step {:,}".format(start) if length == 1 else f"from step {start:,}, length {length:,}"


def occurs_text(a) -> str:
    if a.occurs is None:
        return "not known (no repeat found)"
    if not a.occurs:
        return "no"
    return f"yes, first at step {a.occurs_at:,}" if a.occurs_at is not None else "yes"


NETWORKS = ("step", "answers")
cells = saved["grid0"].size
truth_final = sim.grids[-1]
table = []      # (question, {method: text}, {network: True same / False differs / None not comparable})


def add(question, texts, verdicts):
    table.append((question, texts, verdicts))


right = {key: int((result[key].grids[-1] == truth_final).sum()) for key in NETWORKS if key in result}
add("Grid after N", {"sim": "shown above",
                     **{key: "identical" if r == cells else f"{cells - r:,} of {cells:,} cells differ" for key, r in right.items()}},
    {key: r == cells for key, r in right.items()})
for v in model.values[1:] if len(model.values) == 2 else model.values:
    add(f"How many cells are {names[v]} after N", {key: f"{a.counts[v]:,}" for key, a in result.items()},
        {key: result[key].counts[v] == sim.counts[v] for key in NETWORKS if key in result})

known = sim.cycle is not None
for question, text, same in (
        ("Becomes stable?", stable_text, lambda a: a.stable_from == sim.stable_from),
        ("Cycle", lambda a: cycle_text(a, saved["max_steps"]), lambda a: a.cycle == sim.cycle),
        ("Does C occur?", occurs_text, lambda a: a.occurs == sim.occurs)):
    comparable = known or (question == "Does C occur?" and sim.occurs)
    texts = {key: text(a) for key, a in result.items()}
    if question == "Cycle":
        texts["sim"] = cycle_text(sim, sim.searched)
    add(question, texts, {key: same(result[key]) if comparable else None for key in NETWORKS if key in result})

st.subheader("Answers")
summary = []
for key, label in (("step", "StepNet"), ("answers", "AnswerNet")):
    if key in result:
        wrong = sum(verdicts.get(key) is False for _, _, verdicts in table)
        summary.append(f"<b>{label}</b>: " + ("same answers as the simulator" if not wrong else
                                              f"{wrong} of {len(table)} answers differ from the simulator"))
st.markdown(f"<div class='note {'diff' if 'differ ' in ' '.join(summary) else 'same'}'>" + " &nbsp;·&nbsp; ".join(summary)
            + "</div>", unsafe_allow_html=True)
only_differences = st.checkbox("Show only the answers that differ")

html = ["<table class='answers'><tr><th>Question</th><th>Simulator</th><th>StepNet</th><th>AnswerNet</th></tr>"]
for question, texts, verdicts in table:
    differs = any(v is False for v in verdicts.values())
    if only_differences and not differs:
        continue
    row = [f"<td>{escape(question)}</td>",
           f"<td class='muted'>{escape(texts['sim'])}</td>" if question == "Grid after N" else f"<td>{escape(texts['sim'])}</td>"]
    for key in NETWORKS:
        if key not in result:
            row.append("<td class='muted'>—</td>")
        elif verdicts.get(key) is False:
            row.append(f"<td class='wrong'>{escape(texts[key])} ✗</td>")
        else:
            row.append(f"<td>{escape(texts[key])}</td>")
    html.append(f"<tr class='{'differs' if differs else ''}'>{''.join(row)}</tr>")

if only_differences and len(html) == 1:
    html.append("<tr><td colspan='4' class='muted'>No differences: every answer matches the simulator.</td></tr>")
if not only_differences:
    for label, attribute in (("Time for the grid after N", "seconds_to_n"), ("Time for all five answers", "seconds_total")):
        row = [f"<td>{label}</td>"]
        for key in ("sim", *NETWORKS):
            if key not in result:
                row.append("<td class='muted'>—</td>")
                continue
            seconds = getattr(result[key], attribute)
            ratio = ""
            if key != "sim" and seconds:
                factor = getattr(sim, attribute) / seconds
                ratio = f" ({factor:,.1f}× faster)" if factor >= 1 else f" ({1 / factor:,.1f}× slower)"
            row.append(f"<td>{ms(seconds)}<span class='muted'>{ratio}</span></td>")
        html.append(f"<tr>{''.join(row)}</tr>")
html.append("</table>")
st.markdown("".join(html), unsafe_allow_html=True)
st.caption("Highlighted: answers that differ from the simulator's. Times are measured on this computer's CPU, one test "
           "at a time. AnswerNet's time is a single pass; StepNet and the simulator keep stepping until the grid repeats "
           "(that is how they know the cycle).")

with st.expander("The question's configuration C"):
    st.image(picture(saved["query"], model), width=380)
