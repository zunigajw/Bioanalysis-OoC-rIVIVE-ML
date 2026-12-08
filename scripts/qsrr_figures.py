"""QSRR figures from the saved results: the algorithm grid for every cluster set and every method, the
peak window (the predicted apex against the observed peak, which is the acceptance test: a prediction is right when
its apex falls inside the observed peak, the observed half-width being the tolerance), the algorithms and their
composites compared across the sets, SHAP pooled and by cluster, the controls and the learning curves
-> "Figures/RT". Nothing is drawn twice: a cluster set's figures live in its own folder and the comparisons across
the sets in "Across the sets".

Drawn from output/results.json and the saved tensors and predictions, so the figures are redrawn without fitting
again. Markers are bold, full-strength colors with a darker edge; 300 dpi. Every cluster set (chemometrics.SETS)
gets its own figures, drawn on the same axis ranges; the bar charts compare their validation and test errors.

What is drawn where. The grid is seven columns wide - every algorithm fitted for retention
(chemometrics.QSRR_ALGORITHMS: MLR, PLSR, SVR, RF, GBM, Symbolic Regression, Window) - and is
drawn by plots.algorithm_grid: qsrr_model.py draws every method's grid the moment that method's models come back,
so this script keeps those files (plots.clear_but_grids) and draws a grid itself only where none is on disk.
"Best of each method" and the consensus are composites rather than fitted algorithms, so they stay in the
comparison and control figures and in the report's tables. Nothing indexes
an algorithm by position: every series is named, and the saved predictions are read by name
(<set>.<target index>.<algorithm>, .best, .consensus). The cluster design figures are not drawn here:
chemometric_figures.py draws them once in Figures/Chemometrics/01 Cluster design, and this script copies their paths
from output/figures_clusters.json into its own catalogue, so the report reads F.clusters as it always did (they are
drawn first if that file is not there yet).

Input : output/results.json, output/qsrr_<set>.safetensors for every set, qsrr_predictions.safetensors,
        figures_clusters.json
Output: "Figures/RT" in the project folder (one "<set> clusters" folder per set, Across the sets), with "00 Index.txt"
        (what each figure shows), and output/figures_retention.json (every figure's file, read by the report). The
        folder comes from the endpoint registry in chemometrics.py, which is also what puts the shared chemometrics
        and the other endpoints beside it under the one Figures folder.
Usage : python scripts/qsrr_figures.py <database.db>
"""
import json
import math
import subprocess
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np   # noqa: E402
from chemometrics import (QSRR_ALGORITHMS, ALGORITHM_COLORS, CLUSTER_COLORS, CONTROLS,  # noqa: E402
                          CONTROL_COLORS, ENDPOINTS, SETS, SET_COLORS, SHAP_CMAP, SHAP_TOP, SPLITS, STYLE,
                          cluster_handles, darker, endpoint_folder, swarm)
from joblib import Parallel, delayed   # noqa: E402
from matplotlib.cm import ScalarMappable   # noqa: E402
from matplotlib.lines import Line2D   # noqa: E402
from matplotlib.ticker import MaxNLocator   # noqa: E402
from plots import GRID_SUFFIX, algorithm_grid, clear_but_grids, method_file_name   # noqa: E402
from safetensors import safe_open   # noqa: E402
from safetensors.numpy import load_file   # noqa: E402

warnings.filterwarnings("ignore")
PRIMARY = "normalized % organic, peak apex"
# The observed half-width is never predicted: it is read from the tensors to draw the observed peak (apex +/-
# half-width) behind every predicted apex, which is the acceptance test of the retention models.
HALF_WIDTH = "normalized % organic, peak half-width"
WINDOW_SIZE = (17.5, 5.8)     # inches, the peak-window row (three splits, landscape)
# The two composites are not fitted algorithms, so they have no entry in ALGORITHM_COLORS; each gets a color of its
# own here, unlike any algorithm and unlike the black and greys of the controls.
BEST, CONSENSUS = "Best of each method", "Consensus"
COMPOSITE_COLORS = {BEST: "#7B1FA2", CONSENSUS: "#7F4F24"}
COMPARED = QSRR_ALGORITHMS + [BEST, CONSENSUS]   # what the comparison and control figures show, in this order
TICK = {BEST: "\nBest of\neach method"}         # the long name drops a line, so it cannot run into "Consensus"
# Slide-ready: the figures go straight into PowerPoint, so none may be taller than it is wide.
db = Path(sys.argv[1])
OUT = db.parent
ROOT = Path(__file__).resolve().parent.parent
ENDPOINT = ENDPOINTS["retention"]
REL = endpoint_folder("retention")     # "Figures/RT", relative to the project folder
FIG = ROOT / REL
FOLDER = {**{s: f"{n} clusters" for s, n in SETS.items()}, "side": "Across the sets"}
plt.rcParams.update(STYLE)

results = json.loads((OUT / "results.json").read_text())
sets = {s: load_file(OUT / f"qsrr_{s}.safetensors") for s in SETS}
saved = load_file(OUT / "qsrr_predictions.safetensors")
with safe_open(OUT / "qsrr_pca.safetensors", "np") as f:
    info = json.loads(f.metadata()["info"])
code = {c: s for s, c in info["split_codes"].items()}
split = {s: np.array([code[int(c)] for c in sets[s]["split"]]) for s in SETS}
# The targets in the order qsrr_model.py fitted them, which is also the <target index> of the saved predictions.
targets = {e["key"]: e for e in results["sets"]["pca"]["targets"]}
target_index = {t: i for i, t in enumerate(targets)}
column = {t: info["targets"].index(t) for t in targets}
k_of = info["n_clusters"]   # number of clusters of each set
# Which clustering is each set's design (Ward then k-means in PCA; the Gaussian mixture on the manifolds), named in
# the titles so a figure never claims a clustering that was not used.
clustering_of = info.get("clustering_of", {s: "Ward then k-means" for s in SETS})
y, y_low, y_high = sets["pca"]["y"], sets["pca"]["y_low"], sets["pca"]["y_high"]
n_inj, method_id = sets["pca"]["n_injections"], sets["pca"]["method_id"]


def color_of(name):
    """The fixed color of an algorithm, a composite or a control."""
    return ALGORITHM_COLORS.get(name) or COMPOSITE_COLORS.get(name) or CONTROL_COLORS[name]


def glossy(ax, x, y_, color, marker, size=46, z=3):
    """Bold dot with a darker edge."""
    if len(x) == 0:
        return
    ax.scatter(x, y_, s=size, c=[color], marker=marker, edgecolors=[darker(color)], linewidths=0.9, zorder=z)


def shap_by_cluster(s):
    """SHAP of the normalized % organic at the apex (best algorithm of each method, methods pooled): one beeswarm of
    the SHAP_TOP descriptors with the largest mean |SHAP| over every explained row, points colored by the descriptor's
    value with one colorbar, and beside it the mean |SHAP| of those same descriptors inside each cluster, in the same
    order and on one axis, so the clusters are compared on what the model actually leans on. One pooled picture
    rather than a beeswarm per cluster: a cluster of a few dozen rows cannot carry ten descriptors' distributions,
    and the models' descriptors are pruned at VIF 5, so each effect is carried by one descriptor and cannot flip its
    sign between clusters by being split with a twin."""
    values, cl, x_raw = saved[f"{s}.shap"], sets[s]["cluster"], sets[s]["x"]
    explained = ~np.isnan(values[:, 0])
    v, cl_v = values[explained], cl[explained]
    if not len(v):
        return None
    top = np.argsort(np.abs(v).mean(axis=0))[::-1][:SHAP_TOP]
    names = [info["features"][j].replace("run: ", "") for j in top]
    clusters = sorted(int(c) for c in np.unique(cl_v))
    rows_y = np.array([SHAP_TOP - 1 - r for r in range(len(top))])
    fig, (ax, axb) = plt.subplots(1, 2, figsize=(16.5, 6.4), gridspec_kw={"width_ratios": [1.55, 1]})
    x_lim = 1.08 * float(np.nanmax(np.abs(v[:, top]))) if np.isfinite(v[:, top]).any() else 1.0
    for rank, j in enumerate(top):
        fx = x_raw[explained, j]
        lo, hi = np.nanpercentile(fx, [5, 95])
        color = np.clip((fx - lo) / (hi - lo), 0, 1) if hi > lo else np.full(len(fx), 0.5)
        # swarm() hands back a list for a single point, so it is made an array before it is added to the row.
        ax.scatter(v[:, j], rows_y[rank] + np.asarray(swarm(v[:, j])), s=9, c=color, cmap=SHAP_CMAP, vmin=0,
                   vmax=1, linewidths=0, zorder=3)
    ax.axvline(0, color="0.55", lw=0.9, zorder=1)
    ax.set_yticks(rows_y)
    ax.set_yticklabels(names, fontsize=12)
    ax.set_ylim(SHAP_TOP - len(top) - 0.6, SHAP_TOP - 0.4)
    ax.set_xlim(-x_lim, x_lim)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("SHAP value (shift of the predicted normalized % organic)")
    # The letter leads the title (one left-aligned title): a separate left title and a centred one met in the middle.
    ax.set_title(f"A. Every explained row pooled (n = {len(v)})", loc="left", fontsize=14)
    bar = fig.colorbar(ScalarMappable(cmap=SHAP_CMAP), ax=ax, ticks=[0, 1], aspect=30, pad=0.02)
    bar.ax.set_yticklabels(["Low", "High"])
    bar.set_label("Descriptor value", labelpad=-6)
    bar.outline.set_visible(False)
    # B: the same descriptors, mean |SHAP| inside each cluster, grouped bars in the cluster colors.
    height = 0.8 / max(1, len(clusters))
    for n_, c in enumerate(clusters):
        sel = cl_v == c
        if not sel.any():
            continue
        m = np.abs(v[sel][:, top]).mean(axis=0)
        axb.barh(rows_y - (n_ - (len(clusters) - 1) / 2) * height, m, height, color=CLUSTER_COLORS[c - 1],
                 edgecolor=darker(CLUSTER_COLORS[c - 1]), linewidth=0.6, label=f"Cluster {c} (n = {int(sel.sum())})",
                 zorder=3)
    axb.set_yticks(rows_y)
    axb.set_yticklabels([""] * len(top))
    axb.set_ylim(SHAP_TOP - len(top) - 0.6, SHAP_TOP - 0.4)
    axb.tick_params(axis="y", length=0)
    axb.set_xlabel("Mean |SHAP| inside the cluster")
    axb.set_title("B. The same descriptors, by cluster", loc="left", fontsize=14)
    axb.grid(axis="x", color="0.92", lw=0.8, zorder=0)
    # The legend hangs to the right of B: inside the panel it covered the bars of the longest descriptors.
    axb.legend(frameon=False, fontsize=10.5, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.suptitle(f"{SETS[s]} clusters ({clustering_of[s]}): SHAP of the normalized % organic at the apex, "
                 "best algorithm of each method, methods pooled", fontsize=15, weight="bold")
    # Set directly rather than by tight_layout, which does not see the colorbar: the gap between A and B holds the
    # colorbar and its label without touching B's letter.
    fig.subplots_adjust(left=0.27, right=0.86, bottom=0.11, top=0.84, wspace=0.45)
    rel = f"{REL}/{FOLDER[s]}/{SETS[s]} - SHAP by cluster.png"
    fig.savefig(ROOT / rel, bbox_inches="tight")
    plt.close(fig)
    return rel


def window_row(path, title, s, p_apex, score_of):
    """The peak window, one landscape row (train, validation, test): the predicted apex against the observed apex,
    each point with a horizontal bar spanning the observed peak (apex +/- the observed half-width). A prediction is
    inside the observed peak exactly when its bar crosses the identity line. score_of(split) -> that split's window
    scores from results.json, printed in the panel title."""
    obs, obs_half = y[:, column[PRIMARY]], y[:, info["targets"].index(HALF_WIDTH)]
    done = ~np.isnan(p_apex)
    lo, hi = axis[PRIMARY]
    fig, axes = plt.subplots(1, len(SPLITS), figsize=WINDOW_SIZE)
    for ax, p_ in zip(axes, SPLITS):
        sel = done & (split[s] == p_) & np.isfinite(obs_half)
        clusters = sets[s]["cluster"][sel]
        line = np.array([lo, hi])
        ax.plot(line, line, color="black", lw=1.4, zorder=1)
        for c in sorted(np.unique(clusters)):
            m = clusters == c
            color = CLUSTER_COLORS[c - 1]
            ax.errorbar(obs[sel][m], p_apex[sel][m], xerr=obs_half[sel][m], fmt="none", ecolor=color,
                        elinewidth=1.0, alpha=0.5, zorder=2)
            glossy(ax, obs[sel][m], p_apex[sel][m], color, "o", 40)
        w = score_of(p_) or {"n": int(sel.sum()), "inside": None, "shift_median": None}
        inside = "n/a" if w["inside"] is None else f"{w['inside']:.0%}"
        shift = "n/a" if w["shift_median"] is None else f"{w['shift_median']:.2f}"
        ax.set_title(f"{p_.capitalize()} (n = {w['n']})\ninside the observed peak {inside}\nmedian shift {shift} "
                     "half-widths", fontsize=12)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.grid(color="0.92", lw=0.8, zorder=-1)
        ax.set_xlabel("Observed apex (% organic)")
        if ax is axes[0]:
            ax.set_ylabel("Predicted apex")
    fig.suptitle(title, fontsize=14, weight="bold")
    # right 0.96, not 0.99: the last panel's x label ran off the edge of the page.
    fig.subplots_adjust(left=0.05, right=0.96, bottom=0.2, top=0.78, wspace=0.25)
    handles = cluster_handles(range(1, k_of[s] + 1)) + [
        Line2D([], [], color="black", lw=1.4, label="Identity"),
        Line2D([], [], color="0.35", lw=1.1, label="Bars: the observed peak, apex ± half-width")]
    fig.legend(handles=handles, loc="upper center", ncol=min(len(handles), 5), bbox_to_anchor=(0.5, 0.07),
               frameon=False)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def limits(t):
    """One axis range per target for every set and every series, so separate figures compare directly."""
    i = target_index[t]
    values = [y[:, column[t]]] + [saved[f"{s}.{i}.{a}"] for s in SETS for a in QSRR_ALGORITHMS + ["best", "consensus"]]
    stack = np.concatenate([v[~np.isnan(v)] for v in values])
    pad = 0.04 * (stack.max() - stack.min())
    return float(stack.min() - pad), float(stack.max() + pad)


def method_figures(s, entry, lo, hi):
    """One method: train / validation / test of its best algorithm, and its SHAP per cluster (primary target)."""
    warnings.simplefilter("ignore")
    matplotlib.use("Agg")
    plt.rcParams.update(STYLE)
    res = entry["targets"][PRIMARY]
    if not res.get("fitted"):
        return entry["method_id"], None
    t, i = PRIMARY, target_index[PRIMARY]
    j = column[t]
    folder = FIG / FOLDER[s] / "Each method"
    # The chromatographer's label (phase, column length, run time) names the method in titles and file names; the
    # database name is the fallback for a results.json written before the producer carried labels.
    shown = entry.get("label", entry["method"])
    name = method_file_name(entry["method_id"], shown)
    # The grid was drawn by qsrr_model.py the moment this method's models came back; it is drawn here only when it is
    # not on disk (a figures run without the model stage's files).
    if not (folder / f"{name}{GRID_SUFFIX}").exists():
        algs = {a["name"]: a for a in res["algorithms"]}
        # A row the method's models predicted has a "best of each method" value; one they did not reads NaN.
        in_method = (method_id == entry["method_id"]) & ~np.isnan(saved[f"{s}.{i}.best"])
        data = {}
        for p_ in SPLITS:
            sel = in_method & (split[s] == p_)
            data[p_] = (y[sel, j], {a: saved[f"{s}.{i}.{a}"][sel] for a in QSRR_ALGORITHMS}, y_low[sel, j],
                        y_high[sel, j], n_inj[sel], sets[s]["cluster"][sel])
        algorithm_grid(folder / f"{name}{GRID_SUFFIX}",
                       f"{shown}\n{SETS[s]} clusters: normalized % organic at the peak apex "
                       f"(best: {res['best_algorithm']})", data, lambda a, p_: algs[a]["metrics"][p_],
                       "Observed normalized % organic", "Predicted normalized % organic",
                       algorithms=QSRR_ALGORITHMS)
    rel = f"{REL}/{FOLDER[s]}/Each method/{name}"
    files = {"figure": f"{rel}{GRID_SUFFIX}"}
    if not entry.get("shap"):   # SHAP is kept for the primary target only, and only when its model was fitted
        return entry["method_id"], files
    top = entry["shap"]["top_by_cluster"]
    clusters = sorted(int(c) for c in top)
    # Slide-ready: two columns up to four clusters, three beyond, so the figure never grows taller than it is wide.
    ncol = min(len(clusters), 2 if len(clusters) <= 4 else 3)
    nrow = math.ceil(len(clusters) / ncol)
    # Wide columns and a small label face: the descriptor names are long, and on narrower panels they pushed the bars
    # into a strip so thin that its two tick labels overlapped.
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.0 * ncol, 3.7 * nrow), squeeze=False)
    for ax in axes.ravel()[len(clusters):]:
        ax.axis("off")
    for ax, c in zip(axes.ravel(), clusters):
        feats = top[str(c)]["features"]
        names = [f.replace("run: ", "") for f, _ in feats][::-1]
        values = [v for _, v in feats][::-1]
        color = CLUSTER_COLORS[c - 1]
        ax.barh(range(len(values)), values, color=color, edgecolor=darker(color), linewidth=1.0)
        ax.set_yticks(range(len(values)))
        ax.set_yticklabels(names, fontsize=10)
        ax.set_title(f"{SETS[s]} cluster {c} (n = {top[str(c)]['n']})", color=darker(color, 0.85), weight="bold",
                     fontsize=12)
        ax.set_xlabel("mean |SHAP| (fraction of the gradient)", fontsize=10.5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.tick_params(axis="x", labelsize=10)
    fig.suptitle(f"{shown}\n{SETS[s]} clusters, {entry['shap']['algorithm']}, normalized % organic at the apex",
                 fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(folder / f"{name} - SHAP.png", bbox_inches="tight")
    plt.close(fig)
    files["shap"] = f"{rel} - SHAP.png"
    return entry["method_id"], files


# Everything but the grids qsrr_model.py drew as the methods came back is redrawn, so the folder is emptied of it.
clear_but_grids(FIG)
for name in FOLDER.values():
    (FIG / name).mkdir(parents=True, exist_ok=True)
for s in SETS:
    (FIG / FOLDER[s] / "Each method").mkdir(exist_ok=True)
# The cluster design figures are shared: chemometric_figures.py draws them once, before any endpoint is fitted. Their
# paths are copied into this catalogue so the report reads F.clusters as it always did. If the shared catalogue is not
# on disk (this script run on its own before the cluster stage), they are drawn now rather than left missing.
shared = OUT / "figures_clusters.json"
if not shared.exists():
    subprocess.run([sys.executable, str(Path(__file__).with_name("chemometric_figures.py")), str(db)], check=True)
catalogue = {"clusters": json.loads(shared.read_text())["clusters"], "sets": {}, "per_method": {}, "side_by_side": {}}

# ---- every set: one train / validation / test figure per target ----------------------------------------------------------
axis = {t: limits(t) for t in targets}
for s in SETS:
    catalogue["sets"][s] = {}
    for entry in results["sets"][s]["targets"]:
        t, i = entry["key"], target_index[entry["key"]]
        j = column[t]
        lo, hi = axis[t]
        done = ~np.isnan(saved[f"{s}.{i}.best"])   # rows some method's models predicted for this target
        algs = {a["name"]: a for a in entry["algorithms"]}
        data = {}
        for p_ in SPLITS:
            sel = done & (split[s] == p_)
            data[p_] = (y[sel, j], {a: saved[f"{s}.{i}.{a}"][sel] for a in QSRR_ALGORITHMS}, y_low[sel, j],
                        y_high[sel, j], n_inj[sel], sets[s]["cluster"][sel])
        quantity = entry["name"][0].lower() + entry["name"][1:]
        rel = f"{REL}/{FOLDER[s]}/{SETS[s]} clusters - {entry['short']}{GRID_SUFFIX}"
        algorithm_grid(ROOT / rel, f"{SETS[s]} clusters: {entry['name']}, all methods (each fitted separately)",
                       data, lambda a, p_: algs[a]["metrics"][p_], f"Observed {quantity}", f"Predicted {quantity}",
                       algorithms=QSRR_ALGORITHMS)
        catalogue["sets"][s][t] = rel
        # The peak window: the predicted apex (best algorithm of each method) against the observed peak.
        if t == PRIMARY and entry.get("window"):
            rel = f"{REL}/{FOLDER[s]}/{SETS[s]} clusters - peak window.png"
            window_row(ROOT / rel, f"{SETS[s]} clusters ({clustering_of[s]}): the predicted apex against the "
                                   "observed peak, best algorithm of each method", s, saved[f"{s}.{i}.best"],
                       lambda p_: entry["window"].get(BEST, {}).get(p_))
            catalogue["sets"][s]["window"] = rel

# ---- every method (in parallel) ----------------------------------------------------------------------------------------------
jobs = [(s, e) for s in SETS for e in results["sets"][s]["per_method"]]
done_methods = Parallel(n_jobs=-1)(delayed(method_figures)(s, e, *axis[PRIMARY]) for s, e in jobs)
for (s, _), (mid, files) in zip(jobs, done_methods):
    if files:
        catalogue["per_method"].setdefault(s, {})[str(mid)] = files

# ---- SHAP by cluster, every set -----------------------------------------------------------------------------------------
catalogue["shap_by_cluster"] = {s: shap_by_cluster(s) for s in SETS}

# ---- across the sets: the series compared, and the controls ---------------------------------------------------------------
for t, entry0 in targets.items():
    units = entry0["units"]
    catalogue["side_by_side"][t] = {"name": entry0["name"]}

    # How the cluster set changes the validation: every algorithm and both composites, one bar per set.
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    width = 0.8 / len(SETS)   # one group of bars per series, however many sets there are
    for n_, s in enumerate(SETS):
        entry = next(e for e in results["sets"][s]["targets"] if e["key"] == t)
        algs = {a["name"]: a for a in entry["algorithms"]}
        for ax, (p_, key) in zip(axes, (("validation", "R2"), ("validation", "RMSE"), ("test", "RMSE"))):
            v = [algs[a]["metrics"][p_][key] for a in COMPARED]
            ax.bar(np.arange(len(COMPARED)) + (n_ - (len(SETS) - 1) / 2) * width,
                   [np.nan if x is None else x for x in v], width, color=SET_COLORS[s],
                   edgecolor=darker(SET_COLORS[s]), linewidth=1.0, label=f"{SETS[s]} clusters")
    # Nine names on a third of the width: turned, so "Symbolic Regression" and "Best of each method" cannot run into
    # their neighbours.
    for ax, title in zip(axes, ("Validation R²", f"Validation RMSE ({units})", f"Test RMSE ({units})")):
        ax.set_xticks(range(len(COMPARED)))
        ax.set_xticklabels([{BEST: "Best of each method"}.get(a, a) for a in COMPARED], fontsize=11, rotation=30,
                           ha="right", rotation_mode="anchor")
        ax.set_title(title, weight="bold")
        ax.grid(axis="y", color="0.92", lw=0.8, zorder=-1)
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.suptitle(f"How the cluster set changes the validation: {entry0['name']}", fontsize=16, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    rel = f"{REL}/{FOLDER['side']}/Validation by cluster set - {entry0['short']}.png"
    fig.savefig(ROOT / rel, bbox_inches="tight")
    plt.close(fig)
    catalogue["side_by_side"][t]["validation"] = rel

    # The held-out test metric next to the controls: the positive control (five properties) and the two negative
    # controls (train median, shuffled labels) beside every algorithm and both composites, one group per cluster set.
    series = COMPARED + list(CONTROLS)
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    width = 0.84 / len(series)   # one group of bars per cluster set, however many series there are
    for n_, name in enumerate(series):
        color = color_of(name)
        for ax, key in zip(axes, ("R2", "RMSE")):
            v = []
            for s in SETS:
                entry = next(e for e in results["sets"][s]["targets"] if e["key"] == t)
                m = ({a["name"]: a["metrics"] for a in entry["algorithms"]}
                     | {c["name"]: c["metrics"] for c in entry["controls"]})[name]["test"][key]
                v.append(np.nan if m is None else m)
            ax.bar(np.arange(len(SETS)) + (n_ - (len(series) - 1) / 2) * width, v, width, color=color,
                   edgecolor=darker(color) if name != "median" else "0.4", linewidth=0.9, zorder=3)
    for ax, title, ylabel in zip(axes, ("Held-out test R²", "Held-out test RMSE"), ("R²", f"RMSE ({units})")):
        ax.set_xticks(range(len(SETS)))
        # Turned: "Tanimoto t-SNE clusters" beside "UMAP clusters" met in the middle when they were set flat.
        ax.set_xticklabels([f"{SETS[s]} clusters" for s in SETS], fontsize=11, rotation=18, ha="right",
                           rotation_mode="anchor")
        ax.axhline(0, color="0.35", lw=1.0, zorder=2)
        ax.set(title=title, ylabel=ylabel)
        ax.grid(axis="y", color="0.92", lw=0.8, zorder=0)
    fig.legend(handles=[Line2D([], [], color=color_of(n), lw=3, label=CONTROLS.get(n, n)) for n in series],
               loc="center left", bbox_to_anchor=(0.995, 0.5), frameon=False, fontsize=12)
    fig.suptitle(f"The algorithms and their composites against the controls on the held-out test rows: "
                 f"{entry0['name']}", fontsize=16, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    rel = f"{REL}/{FOLDER['side']}/Controls and algorithms - {entry0['short']}.png"
    fig.savefig(ROOT / rel, bbox_inches="tight")
    plt.close(fig)
    catalogue["side_by_side"][t]["controls"] = rel

# ---- the peak window across the sets: how often the predicted apex falls inside the observed peak -----------------------
# The acceptance test the observed peak defines, for every algorithm and both composites, one bar per cluster set:
# the share of predictions inside the observed peak on the validation and the test rows, and the median shift in
# observed half-widths on the test rows (1 = the edge of the peak).
apex = targets[PRIMARY]
if apex.get("window"):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6))
    width = 0.8 / len(SETS)
    for n_, s in enumerate(SETS):
        entry = next(e for e in results["sets"][s]["targets"] if e["key"] == PRIMARY)
        w = entry.get("window", {})
        panels = (("validation", "inside"), ("test", "inside"), ("test", "shift_median"))
        for ax, (p_, key) in zip(axes, panels):
            v = [(w.get(a, {}).get(p_) or {}).get(key) for a in COMPARED]
            ax.bar(np.arange(len(COMPARED)) + (n_ - (len(SETS) - 1) / 2) * width,
                   [np.nan if x is None else x for x in v], width, color=SET_COLORS[s],
                   edgecolor=darker(SET_COLORS[s]), linewidth=1.0, label=f"{SETS[s]} clusters", zorder=3)
    # Nine names on a third of the width: turned, so "Symbolic Regression" and "Best of each method" do not run
    # into their neighbours; the titles are two short lines for the same reason.
    for ax, title in zip(axes, ("Inside the observed peak\nvalidation rows", "Inside the observed peak\ntest rows",
                                "Median shift on the test rows\n(half-widths; 1 = the edge of the peak)")):
        ax.set_xticks(range(len(COMPARED)))
        ax.set_xticklabels([{BEST: "Best of each method"}.get(a, a) for a in COMPARED], fontsize=11, rotation=30,
                           ha="right", rotation_mode="anchor")
        ax.set_title(title, weight="bold", fontsize=13)
        ax.grid(axis="y", color="0.92", lw=0.8, zorder=0)
    for ax in axes[:2]:
        ax.set_ylim(0, 1)
        ax.set_ylabel("Share of predictions")
    axes[2].axhline(1, color="0.35", lw=1.0, ls="--", zorder=2)
    axes[2].set_ylabel("Median |shift| / observed half-width")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.suptitle("The peak window: a prediction is right when its apex falls inside the observed peak "
                 "(apex ± half-width)", fontsize=16, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    rel = f"{REL}/{FOLDER['side']}/Peak window acceptance.png"
    fig.savefig(ROOT / rel, bbox_inches="tight")
    plt.close(fig)
    catalogue["window"] = rel

# ---- learning curves of the primary target: each algorithm's curve, the median over the methods ------------------------
# qsrr_model.py refits every method's chosen setting on a growing share of that method's train rows and pools the
# curves as medians over the methods, so the x axis is the share, not a row count: the methods differ in size.
fig, axes = plt.subplots(1, len(SETS), figsize=(4.6 * len(SETS), 4.4), sharey=True)
for ax, s in zip(axes, SETS):
    curves = results["sets"][s].get("learning_curve", {})
    for a in QSRR_ALGORITHMS:
        curve = curves.get(a)
        if not curve or not curve.get("fractions"):
            continue
        share = [100 * f for f in curve["fractions"]]
        # A share with no validation rows anywhere reads None; matplotlib wants NaN for a gap, not None.
        ax.plot(share, [np.nan if v is None else v for v in curve["validation_rmse"]], color=ALGORITHM_COLORS[a],
                lw=2.2, marker="o", ms=5, zorder=3)
        ax.plot(share, [np.nan if v is None else v for v in curve["train_rmse"]], color=ALGORITHM_COLORS[a], lw=1.4,
                ls="--", alpha=0.8, zorder=2)
    ax.set_title(f"{SETS[s]} clusters")
    ax.grid(color="0.92", lw=0.8, zorder=0)
# One x label under the row: repeated under every panel, the four met end to end.
fig.supxlabel("Share of each method's train rows (%)", fontsize=13)
# Two lines: on one, the label was taller than the panel and its ends were cut off.
axes[0].set_ylabel(f"RMSE ({targets[PRIMARY]['units']})\nmedian over the methods", fontsize=11)
axes[-1].legend(handles=[Line2D([], [], color=ALGORITHM_COLORS[a], lw=2.2, label=a) for a in QSRR_ALGORITHMS]
                + [Line2D([], [], color="0.35", lw=2.2, label="Validation"),
                   Line2D([], [], color="0.35", lw=1.4, ls="--", label="Train")],
                loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
fig.suptitle(f"Learning curves: RMSE against the share of the train rows, {targets[PRIMARY]['name']}", fontsize=16,
             weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.92))
rel = f"{REL}/{FOLDER['side']}/Learning curves - {targets[PRIMARY]['short']}.png"
fig.savefig(ROOT / rel, bbox_inches="tight")
plt.close(fig)
catalogue["learning_curve"] = rel

(OUT / ENDPOINT["catalogue"]).write_text(json.dumps(catalogue, indent=1, sort_keys=True))
WHAT = {FOLDER["pca"]: "PCA cluster set, all methods: MLR, PLSR, SVR, RF (columns) x train, validation, test (rows) "
                       "for the normalized % organic at the peak apex; the peak window: the predicted apex against "
                       "the observed peak (apex +/- the observed half-width), best algorithm of each method; SHAP by "
                       "cluster: one pooled beeswarm of the ten most influential descriptors (single colorbar) beside "
                       "the mean |SHAP| of those descriptors inside each cluster; Each method: every method's grid in "
                       "the same layout (drawn by qsrr_model.py as the method's models came back) and its SHAP per "
                       "cluster",
        **{FOLDER[s]: f"{SETS[s]} cluster set, same figures as PCA clusters" for s in SETS if s != "pca"},
        FOLDER["side"]: "the validation and test errors of the algorithms, the best of each method and the consensus "
                        f"compared across the {len(SETS)} sets; the held-out test metric of each next to the "
                        "positive and negative controls; the share of predictions inside the observed peak for "
                        "every algorithm and set; and the learning curves of the normalized % organic at the apex"}
lines = [f"{ENDPOINT['title']} ({REL})", "",
         "Every figure of the retention models, redrawn on every run of qsrr_figures.py. The cluster design "
         f"(elbow, BIC, dendrogram, property profile, the strategies) is shared by every endpoint and lives in "
         "Figures/Chemometrics.", ""]
for folder in FOLDER.values():
    lines += [f"{folder}: {WHAT[folder]}"]
    lines += [f"    {p.relative_to(FIG / folder)}" for p in sorted((FIG / folder).rglob("*.png"))]
    lines.append("")
(FIG / "00 Index.txt").write_text("\n".join(lines), encoding="utf-8")
print(f"qsrr_figures: {len(list(FIG.rglob('*.png')))} figures in {REL} (each cluster set on its own) "
      f"-> {ENDPOINT['catalogue']}")
