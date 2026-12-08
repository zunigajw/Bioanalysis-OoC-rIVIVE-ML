"""Does retention measured on one column carry over to another? The stationary phase is the limit, not the gradient.

The study's retention models are fitted across methods at once, with the method's own recorded quantities as
covariates, so they assume a compound's retention on one method says something about its retention on another. This
stage measures how far that holds, and where it stops.

For every ordered pair of methods that share compounds, the compounds' retention on the first is mapped onto the
second by isotonic regression, which is the weakest useful assumption: it asks only that the two methods put the
compounds in the same order, not that any equation relates them. The map is scored leave-one-compound-out, so no
compound helps predict itself, and the error is divided by the second method's elution window (its gradient end
less its void and dwell time), which makes a 10 min method and a 60 min one comparable. Each pair also carries the
Spearman rank correlation, which is what the isotonic map can at best exploit.

The pairs are grouped by what changes between the two methods:
  within one column   only the gradient differs, so this is the floor: how well any map can do.
  between columns     a different bonded phase, the quantity of interest.
Both groups are measured twice over, inside MCMRT (Zhang 2024: six columns, every one of them alkyl, none aromatic)
and inside this study's own methods (biphenyl and C18). MCMRT's between-column pairs are an alkyl-to-alkyl transfer
over six real columns and set what a change of column costs when the selector does not change in kind; this study's
biphenyl-to-C18 pairs are the same measurement across a change of selector. No pair crosses the two datasets,
because they share only twelve compounds, which is too few to fit a map on.

Input : tables lc_peaks, lc_methods, lc_columns; output/mcmrt.xlsx (sheets Rows, Methods)
Output: "Figures/RT/Across the sets/Phase transfer between columns.png", output/phase_transfer.json
Usage : python scripts/phase_transfer.py <database.db>
"""
import itertools
import json
import sqlite3
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np   # noqa: E402
import pandas as pd   # noqa: E402
from chemometrics import STYLE, darker, endpoint_folder, method_labels   # noqa: E402
from matplotlib.lines import Line2D   # noqa: E402
from plots import headline, panel   # noqa: E402
from scipy.stats import spearmanr   # noqa: E402
from sklearn.isotonic import IsotonicRegression   # noqa: E402

MIN_SHARED = 20          # compounds a pair needs before its transfer error means anything
SEED_JITTER = 42         # the sideways scatter in panel C, so the same pairs land in the same places every run
MCMRT_BOOK = "mcmrt.xlsx"
GRADIENT_TOLERANCE_MIN = 1.0   # min: two methods whose gradient times differ by less than this are the same length,
#                                so a pair of them changes the column and nothing else
# The four groups separate the two things that can change between a pair of methods. Comparing "different column"
# against "same column" without holding the gradient time fixed measures both at once, and the gradient is the
# larger effect, so it would hide whatever the phase costs.
KIND_COLORS = {"MCMRT, same column, same gradient": "#BDBDBD",
               "MCMRT, different column, same gradient": "#00838F",
               "MCMRT, same column, different gradient": "#757575",
               "MCMRT, different column, different gradient": "#004D52",
               "This study, same phase, same gradient": "#E69F00",
               "This study, BiP to C18, same gradient": "#C62828",
               "This study, same phase, different gradient": "#8D6E00",
               "This study, BiP to C18, different gradient": "#7F1010"}
db = Path(sys.argv[1])
root = db.parent.parent
plt.rcParams.update(STYLE)


def transfer(a, b):
    """One ordered pair: isotonic regression from retention on method `a` onto retention on method `b`.

    `a` and `b` are Series of retention time indexed by compound. Scored leave-one-compound-out, so the map that
    predicts a compound was fitted without it. Returns None where too few compounds are shared."""
    both = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    if len(both) < MIN_SHARED:
        return None
    x, y = both.a.to_numpy(float), both.b.to_numpy(float)
    held = np.empty(len(x))
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        # out_of_bounds="clip" because a left-out compound can sit outside the range the rest spans, and the nearest
        # end of a monotone map is the only answer it has for such a compound.
        held[i] = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(x[keep], y[keep]) \
            .predict(x[i:i + 1])[0]
    fitted = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(x, y)
    return {"n": len(both), "rank_r": float(spearmanr(x, y).statistic),
            "rmse_min": float(np.sqrt(np.mean((held - y) ** 2))),
            "fit_rmse_min": float(np.sqrt(np.mean((fitted.predict(x) - y) ** 2))),
            "x": x, "y": y, "line": (np.sort(x), fitted.predict(np.sort(x)))}


# ---- this study's methods ----------------------------------------------------------------------------------------------
con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
mine = pd.read_sql("""
    select p.compound_id, p.method_id, p.rt_min,
           k.stationary_phase as phase, m.gradient_time_min as tg,
           m.initial_hold_min + m.gradient_time_min - m.void_time_min - m.dwell_time_min as window
      from lc_peaks p
      join lc_methods m on m.method_id = p.method_id
      join lc_columns k on k.column_id = m.column_id
     where p.left_out is null and m.reversed_phase = 1""", con)
# The label a chromatographer reads, from the one place the project builds it: phase, column length, run time.
label = pd.Series(method_labels(pd.read_sql(
    "SELECT m.method_id, m.gradient_table, m.gradient_end_min, m.flow_ml_min, m.gradient_curve, "
    "m.initial_hold_min, c.stationary_phase, c.length_mm FROM lc_methods m JOIN lc_columns c USING (column_id)",
    con)))
con.close()
# One retention time per compound per method: the median over its injections, which is what every other stage uses.
mine_rt = mine.groupby(["method_id", "compound_id"]).rt_min.median().unstack(0)
mine_info = mine.groupby("method_id").agg(phase=("phase", "first"), window=("window", "first"), tg=("tg", "first"))
mine_info["label"] = [label[m] for m in mine_info.index]

# ---- MCMRT -------------------------------------------------------------------------------------------------------------
book = pd.ExcelFile(db.parent / MCMRT_BOOK)
mc_rows = book.parse("Rows")
mc_info = book.parse("Methods").set_index("method")
mc_info["window"] = mc_info.initial_hold_min + mc_info.gradient_time_min - mc_info.void_time_min \
    - mc_info.dwell_time_min
mc_info["phase_code"] = mc_info.lc_method_name.str.split("_").str[0]
mc_rt = mc_rows.pivot_table(index="number", columns="method", values="rt_min")
mc_rt = mc_rt[[m for m in mc_rt.columns if m in mc_info.index]]

# ---- every pair, grouped by what changes between the two methods -------------------------------------------------------
pairs = []


def add(kind, a_key, b_key, a_rt, b_rt, a_label, b_label, window):
    got = transfer(a_rt, b_rt)
    if got is None:
        return
    got.update(kind=kind, a=str(a_key), b=str(b_key), a_label=a_label, b_label=b_label,
               window_min=float(window), percent=100 * got["rmse_min"] / float(window))
    pairs.append(got)


def gradient_word(t_a, t_b):
    return "same gradient" if abs(float(t_a) - float(t_b)) < GRADIENT_TOLERANCE_MIN else "different gradient"


for a_, b_ in itertools.permutations(mc_rt.columns, 2):
    column = "same column" if mc_info.column[a_] == mc_info.column[b_] else "different column"
    add(f"MCMRT, {column}, {gradient_word(mc_info.gradient_time_min[a_], mc_info.gradient_time_min[b_])}",
        a_, b_, mc_rt[a_], mc_rt[b_], f"MCMRT {a_} ({mc_info.phase_code[a_]})",
        f"MCMRT {b_} ({mc_info.phase_code[b_]})", mc_info.window[b_])
for a_, b_ in itertools.permutations(mine_rt.columns, 2):
    phase = "same phase" if mine_info.phase[a_] == mine_info.phase[b_] else "BiP to C18"
    add(f"This study, {phase}, {gradient_word(mine_info.tg[a_], mine_info.tg[b_])}",
        a_, b_, mine_rt[a_], mine_rt[b_], mine_info.label[a_], mine_info.label[b_], mine_info.window[b_])
# No pair crosses the two datasets. mcmrt.py reports that only twelve of the compounds measured here were also run
# in MCMRT, and a dozen compounds cannot fit a transfer map worth reporting, so every pair below lives inside one
# dataset. The comparison between the datasets is between the groups, which is what panel C draws.
print(f"phase_transfer: {len(pairs)} method pairs with at least {MIN_SHARED} shared compounds "
      f"({mine_rt.shape[1]} methods here, {mc_rt.shape[1]} in MCMRT)", flush=True)

table = pd.DataFrame([{k: v for k, v in p.items() if k not in ("x", "y", "line")} for p in pairs])
summary_by_kind = table.groupby("kind").agg(
    pairs=("percent", "size"), compounds_median=("n", "median"), rank_r_lo=("rank_r", "min"),
    rank_r_hi=("rank_r", "max"), percent_median=("percent", "median"), percent_lo=("percent", "min"),
    percent_hi=("percent", "max")).reindex([k for k in KIND_COLORS if k in set(table.kind)])
print(summary_by_kind.to_string(float_format=lambda v: f"{v:8.2f}"), flush=True)

# ---- the figure --------------------------------------------------------------------------------------------------------
# Landscape, three panels: one transfer that works, one that does not, and every pair behind them.
fig, axes = plt.subplots(1, 3, figsize=(18, 5.8))


def scatter(ax, p, title):
    ax.scatter(p["x"], p["y"], s=26, color=KIND_COLORS[p["kind"]], edgecolor=darker(KIND_COLORS[p["kind"]]),
               linewidth=0.6, alpha=0.85, zorder=3)
    ax.plot(*p["line"], color=darker(KIND_COLORS[p["kind"]]), lw=2.0, zorder=4)
    lo = min(p["x"].min(), p["y"].min())
    hi = max(p["x"].max(), p["y"].max())
    ax.plot([lo, hi], [lo, hi], color="0.75", lw=1.0, ls="--", zorder=2)
    panel(ax, title)
    ax.set_xlabel(f"{p['a_label']} (min)")
    ax.set_ylabel(f"{p['b_label']} (min)")
    ax.grid(color="0.93", lw=0.8, zorder=0)
    ax.text(0.03, 0.97, f"{p['n']} compounds\nSpearman r {p['rank_r']:.2f}\n"
                        f"held-out error {p['rmse_min']:.2f} min\n= {p['percent']:.1f}% of the window",
            transform=ax.transAxes, va="top", ha="left", fontsize=11.5,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="0.8", lw=0.8))


# The pair of each kind with the most shared compounds, so the two scatters are the best case of each.
def pick(kind):
    got = [p for p in pairs if p["kind"] == kind]
    return max(got, key=lambda p: p["n"]) if got else None


same = pick("This study, same phase, same gradient")
across = pick("This study, BiP to C18, same gradient")
if same:
    scatter(axes[0], same, "A  Biphenyl to biphenyl, same gradient")
if across:
    scatter(axes[1], across, "B  Biphenyl to C18, same gradient")

# Four positions for what changed about the column, and inside each, the pairs that kept the gradient time beside
# the pairs that changed it. Eight groups in a row would give each about an inch and no label would fit; this way
# the comparison the panel is making reads along the axis and the gradient's effect reads within each position.
ax = axes[2]
columns = ["MCMRT, same column", "MCMRT, different column", "This study, same phase", "This study, BiP to C18"]
gradients = ["same gradient", "different gradient"]
rng = np.random.default_rng(SEED_JITTER)
for i, group in enumerate(columns):
    for j, when in enumerate(gradients):
        kind = f"{group}, {when}"
        v = table.percent[table.kind == kind].to_numpy(float)
        if not len(v):
            continue
        at = i + (j - 0.5) * 0.38
        ax.scatter(at + rng.uniform(-0.12, 0.12, len(v)), v, s=28, color=KIND_COLORS[kind],
                   edgecolor=darker(KIND_COLORS[kind]), linewidth=0.6, alpha=0.75, zorder=3)
        ax.plot([at - 0.16, at + 0.16], [np.median(v)] * 2, color=darker(KIND_COLORS[kind]), lw=2.8, zorder=5)
        ax.annotate(f"{np.median(v):.1f}", (at, np.median(v)), textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=10.5, weight="bold", color=darker(KIND_COLORS[kind]), zorder=6)
panel(ax, "C  Every pair, by what changed between the two methods")
ax.set_xticks(range(len(columns)))
ax.set_xticklabels([c.replace(", ", "\n") for c in columns], fontsize=10.5)
ax.set_ylabel("Held-out transfer error\n(% of the receiving method's window)")
ax.grid(axis="y", color="0.93", lw=0.8, zorder=0)
ax.set_ylim(bottom=0)
# Every group is drawn in two shades of its own colour, the lighter one for the pairs that kept the gradient time;
# the legend carries the same two shades in grey, so it reads as shade and not as a fifth colour.
ax.legend(handles=[Line2D([], [], ls="", marker="o", mfc="0.78" if j == 0 else "0.42", mec="0.25", ms=9,
                          label=when.capitalize()) for j, when in enumerate(gradients)],
          loc="upper left", frameon=False, fontsize=11, title="Gradient time", title_fontsize=11)
fig.tight_layout(w_pad=2.6)
headline(fig, "Retention order survives a change of stationary phase",
         note="Every ordered pair of methods sharing at least "
              f"{MIN_SHARED} compounds, mapped by isotonic regression (order only, no equation) and scored "
              "leave-one-compound-out; the error is divided by the receiving method's elution window, so methods of "
              "different length compare. Pairs are split by whether the gradient time also changes, because that is "
              "the larger effect and would otherwise be read as the phase's. MCMRT (Zhang 2024) spans six columns, "
              "every one of them alkyl, so its between-column pairs change the column without changing the kind of "
              "selector.")
folder = root / endpoint_folder("retention") / "Across the sets"
folder.mkdir(parents=True, exist_ok=True)
out = folder / "Phase transfer between columns.png"
fig.savefig(out, bbox_inches="tight")
plt.close(fig)

(db.parent / "phase_transfer.json").write_text(json.dumps({
    "min_shared": MIN_SHARED,
    "methods_here": {str(k): mine_info.label[k] for k in mine_rt.columns},
    "mcmrt_columns": {str(k): str(mc_info.column[k]) for k in mc_rt.columns},
    "by_kind": json.loads(summary_by_kind.to_json(orient="index")),
    "pairs": table.to_dict(orient="records"),
    "figure": out.relative_to(root).as_posix()}, indent=1))
print(f"phase_transfer: -> {out.relative_to(root).as_posix()}, phase_transfer.json", flush=True)
