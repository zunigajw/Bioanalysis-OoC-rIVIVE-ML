"""Protein binding figures from the saved results: the algorithm grid, the six algorithms and their
consensus compared, SHAP, the controls, the learning curves and the training diagnostics -> Figures/Protein-Binding.

Drawn from output/fu_results.json and the saved tensors and predictions, so the figures are redrawn without fitting
again. 300 dpi. The cluster design figures are not drawn here: the clusters are the same for every endpoint and
chemometric_figures.py draws them once in "Figures/Chemometrics/01 Cluster design"; this script copies their paths
from output/figures_clusters.json into its own catalogue, so protein_binding.typ finds them under the key it always read,
and draws them first if that file is not there yet. Every algorithm keeps the color it has in every other figure
(chemometrics.ALGORITHM_COLORS); the controls are black and grey, so a control never reads as an algorithm. The grid
is six columns wide - every algorithm fitted for this endpoint (chemometrics.ALL_ALGORITHMS: MLR, PLSR, SVR, RF, GBM,
Symbolic Regression). Retention's grid has a seventh, the Window model, which needs a peak width that a fraction
unbound has not. The consensus is a composite rather than a fitted algorithm, so it stays in the comparison,
control and learning-curve figures, and nothing indexes an algorithm by position.

Input : output/fu_results.json, output/fu_pca.safetensors, fu_tsne.safetensors, fu_umap.safetensors,
        fu_compounds.safetensors, fu_predictions.safetensors, clusters.safetensors, figures_clusters.json
Output: Figures/Protein-Binding and output/figures_protein_binding.json (read by protein_binding.typ)
Usage : python scripts/fu_figures.py <database.db>
"""
import json
import subprocess
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np   # noqa: E402
from chemometrics import (ALL_ALGORITHMS, ALGORITHM_COLORS, CLUSTER_COLORS, CONTROLS,  # noqa: E402
                          CONTROL_COLORS, ENDPOINTS, SETS, SET_COLORS, SHAP_CMAP, SHAP_TOP, SPLITS, STYLE, darker,
                          endpoint_folder, measured_only, swarm)
from matplotlib.cm import ScalarMappable   # noqa: E402
from matplotlib.lines import Line2D   # noqa: E402
from plots import GRID_SUFFIX, algorithm_grid, clear_but_grids   # noqa: E402
from safetensors import safe_open   # noqa: E402
from safetensors.numpy import load_file   # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve   # noqa: E402

warnings.filterwarnings("ignore")
# The consensus is not a fitted algorithm, so it has no entry in ALGORITHM_COLORS; it gets a brown of its own here,
# unlike any algorithm and unlike the black and greys of the controls.
CONSENSUS = "Consensus"
CONSENSUS_COLOR = "#7F4F24"
COMPARED = ALL_ALGORITHMS + [CONSENSUS]   # what the comparison figures show, in the registry's order
# Slide-ready: the figures go straight into PowerPoint, so none may be taller than it is wide.
ENDPOINT = ENDPOINTS["protein_binding"]
QUANTITY = ENDPOINT["quantity"]
BOUND_BELOW = 0.1   # a compound with fu below this is strongly bound; used only as a threshold diagnostic
# Every measured-against-predicted axis spans the endpoint's own range (chemometrics.ENDPOINTS), log10 fu from -4
# (the floor) to 0 with a little room; a prediction beyond the frame is drawn at its edge, so it stays visible.
AXIS = ENDPOINT["axis"]
db = Path(sys.argv[1])
OUT = db.parent
ROOT = Path(__file__).resolve().parent.parent
FOLDER = endpoint_folder("protein_binding")   # relative to the project folder
plt.rcParams.update(STYLE)

results = json.loads((OUT / "fu_results.json").read_text())
sets = {s: measured_only(load_file(OUT / f"fu_{s}.safetensors")) for s in SETS}
saved = load_file(OUT / "fu_predictions.safetensors")
with safe_open(OUT / "fu_pca.safetensors", "np") as f:
    info = json.loads(f.metadata()["info"])
code = {c: s for s, c in info["split_codes"].items()}
split = {s: np.array([code[int(c)] for c in sets[s]["split"]]) for s in SETS}
j = info["targets"].index(QUANTITY)
y = sets["pca"]["y"][:, j]
y_low, y_high = sets["pca"]["y_low"][:, j], sets["pca"]["y_high"][:, j]
n_rec = sets["pca"]["n_records"]
features = info["features"]
# Which clustering is each set's design (Ward then k-means in PCA; the Gaussian mixture on the manifolds).
clustering_of = info.get("clustering_of", {s: "Ward then k-means" for s in SETS})

# Everything but the grids fu_model.py drew as the sets' algorithms came in is redrawn, so the folder is emptied of it.
clear_but_grids(ROOT / FOLDER)
(ROOT / FOLDER).mkdir(parents=True, exist_ok=True)
# The cluster design figures are shared: chemometric_figures.py draws them once, before any endpoint is fitted. Their
# paths are copied into this catalogue so protein_binding.typ reads F.clusters as it always did. If the shared catalogue is
# not on disk (this script run on its own before the cluster stage), they are drawn now rather than left missing.
shared = OUT / "figures_clusters.json"
if not shared.exists():
    subprocess.run([sys.executable, str(Path(__file__).with_name("chemometric_figures.py")), str(db)], check=True)
catalogue = {"clusters": json.loads(shared.read_text())["clusters"], "sets": {}, "shap_by_cluster": {}}


def color_of(name):
    """The fixed color of an algorithm, a control or the consensus."""
    return ALGORITHM_COLORS.get(name) or CONTROL_COLORS.get(name) or CONSENSUS_COLOR


def save(fig, name):
    rel = f"{FOLDER}/{name}.png"
    fig.savefig(ROOT / rel, bbox_inches="tight")
    plt.close(fig)
    return rel


def shap_by_cluster(s):
    """SHAP of the log10 fraction unbound, best algorithm of the set: one beeswarm of the SHAP_TOP descriptors with
    the largest mean |SHAP| over every explained compound, points colored by the descriptor's value with one
    colorbar, and beside it the mean |SHAP| of those same descriptors inside each cluster, in the same order and on
    one axis. One pooled picture rather than a beeswarm per cluster: the models' descriptors are pruned at VIF 5, so
    each effect is carried by one descriptor and cannot flip its sign between clusters by being split with a twin."""
    values, cl, x_raw = saved[f"{s}.shap"], sets[s]["cluster"], sets[s]["x"]
    explained = ~np.isnan(values[:, 0])
    v, cl_v = values[explained], cl[explained]
    if not len(v):
        return None
    top = np.argsort(np.abs(v).mean(axis=0))[::-1][:SHAP_TOP]
    clusters = sorted(int(c) for c in np.unique(cl_v))
    rows_y = np.array([SHAP_TOP - 1 - r for r in range(len(top))])
    fig, (ax, axb) = plt.subplots(1, 2, figsize=(16.5, 6.4), gridspec_kw={"width_ratios": [1.55, 1]})
    x_lim = 1.08 * float(np.nanmax(np.abs(v[:, top]))) if np.isfinite(v[:, top]).any() else 1.0
    for rank, jj in enumerate(top):
        fx = x_raw[explained, jj]
        lo, hi = np.nanpercentile(fx, [5, 95])
        color = np.clip((fx - lo) / (hi - lo), 0, 1) if hi > lo else np.full(len(fx), 0.5)
        # swarm() hands back a list for a single point, so it is made an array before it is added to the row.
        ax.scatter(v[:, jj], rows_y[rank] + np.asarray(swarm(v[:, jj])), s=6, c=color, cmap=SHAP_CMAP, vmin=0,
                   vmax=1, linewidths=0, zorder=3)
    ax.axvline(0, color="0.55", lw=0.9, zorder=1)
    ax.set_yticks(rows_y)
    ax.set_yticklabels([features[jj] for jj in top], fontsize=12)
    ax.set_ylim(SHAP_TOP - len(top) - 0.6, SHAP_TOP - 0.4)
    ax.set_xlim(-x_lim, x_lim)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("SHAP value (shift of the predicted log10 fu)")
    # The letter leads the title (one left-aligned title): a separate left title and a centred one met in the middle.
    ax.set_title(f"A. Every explained compound pooled (n = {len(v)})", loc="left", fontsize=14)
    bar = fig.colorbar(ScalarMappable(cmap=SHAP_CMAP), ax=ax, ticks=[0, 1], aspect=30, pad=0.02)
    bar.ax.set_yticklabels(["Low", "High"])
    bar.set_label("Descriptor value", labelpad=-6)
    bar.outline.set_visible(False)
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
    fig.suptitle(f"{SETS[s]} clusters ({clustering_of[s]}): SHAP of the log10 fraction unbound, "
                 f"{results['sets'][s].get('best_algorithm', '')}", fontsize=15, weight="bold")
    # Set directly rather than by tight_layout, which does not see the colorbar: the gap between A and B holds the
    # colorbar and its label without touching B's letter.
    fig.subplots_adjust(left=0.27, right=0.86, bottom=0.11, top=0.84, wspace=0.45)
    return save(fig, f"{SETS[s]} - SHAP by cluster")


lo, hi = AXIS   # one frame for every set and every series: the endpoint's range, not the wildest prediction
for s in SETS:
    entry = results["sets"][s]
    algs = {a["name"]: a for a in entry["algorithms"]}
    data = {}
    for p_ in SPLITS:
        sel = split[s] == p_
        data[p_] = (y[sel], {a: saved[f"{s}.{a}"][sel] for a in ALL_ALGORITHMS}, y_low[sel], y_high[sel], n_rec[sel],
                    sets[s]["cluster"][sel])
    rel = f"{FOLDER}/{SETS[s]}{GRID_SUFFIX}"
    # fu_model.py drew the grid the moment the set's algorithms were in; it is drawn here only when it is
    # not on disk (a figures run without the model stage's files). Same style either way: the endpoint's fixed axis,
    # small points, light bars, each panel's frame in its algorithm's color.
    if not (ROOT / rel).exists():
        algorithm_grid(ROOT / rel, f"{SETS[s]} clusters: {QUANTITY}, all compounds together", data,
                       lambda a, p_: algs[a]["metrics"][p_], f"Measured {QUANTITY}", f"Predicted {QUANTITY}",
                       axis=AXIS, point=14, bar_width=0.6, bar_alpha=0.5, bars="Lowest to highest record",
                       none="compounds", spines=True, algorithms=ALL_ALGORITHMS)
    catalogue["sets"][s] = rel
    catalogue["shap_by_cluster"][s] = shap_by_cluster(s)

# ---- how the cluster set changes the validation ---------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
width = 0.8 / len(SETS)   # one group of bars per series, however many sets there are
for n_, s in enumerate(SETS):
    algs = {a["name"]: a for a in results["sets"][s]["algorithms"]}
    for ax, (p_, key) in zip(axes, (("validation", "R2"), ("validation", "RMSE"), ("test", "RMSE"))):
        v = [algs[a]["metrics"][p_][key] for a in COMPARED]
        ax.bar(np.arange(len(COMPARED)) + (n_ - (len(SETS) - 1) / 2) * width, [np.nan if x is None else x for x in v],
               width, color=SET_COLORS[s], edgecolor=darker(SET_COLORS[s]), linewidth=1.0,
               label=f"{SETS[s]} clusters")
for ax, title in zip(axes, ("Validation R²", "Validation RMSE (log10 units)", "Test RMSE (log10 units)")):
    ax.set_xticks(range(len(COMPARED)))
    # Turned: "Symbolic Regression" and "Consensus" ran into each other when they were set flat.
    ax.set_xticklabels(COMPARED, fontsize=11, rotation=30, ha="right", rotation_mode="anchor")
    ax.set_title(title, weight="bold")
    ax.grid(axis="y", color="0.92", lw=0.8, zorder=-1)
axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
fig.suptitle(f"How the cluster set changes the validation: {QUANTITY}", fontsize=16, weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.93))
catalogue["validation"] = save(fig, "Validation by cluster set")

# ---- the held-out test metric next to the controls -------------------------------------------------------------------
series = COMPARED + list(CONTROLS)
fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
width = 0.84 / len(series)   # one group of bars per cluster set, however many algorithms and controls there are
for i, name in enumerate(series):
    color = color_of(name)
    for ax, key in zip(axes, ("R2", "RMSE")):
        v = []
        for s in SETS:
            e = results["sets"][s]
            m = ({a["name"]: a["metrics"] for a in e["algorithms"]} | {n: c["metrics"] for n, c in
                                                                       e["controls"].items()})[name]["test"][key]
            v.append(np.nan if m is None else m)
        ax.bar(np.arange(len(SETS)) + (i - (len(series) - 1) / 2) * width, v, width, color=color,
               edgecolor=darker(color) if name != "median" else "0.4", linewidth=0.9, zorder=3)
for ax, title, ylabel in zip(axes, ("Held-out test R²", "Held-out test RMSE"), ("R²", "RMSE (log10 units)")):
    ax.set_xticks(range(len(SETS)))
    ax.set_xticklabels([f"{SETS[s]} clusters" for s in SETS], fontsize=11, rotation=18, ha="right",
                       rotation_mode="anchor")
    ax.axhline(0, color="0.35", lw=1.0, zorder=2)
    ax.set(title=title, ylabel=ylabel)
    ax.grid(axis="y", color="0.92", lw=0.8, zorder=0)
fig.legend(handles=[Line2D([], [], color=color_of(n), lw=3, label=CONTROLS.get(n, n)) for n in series],
           loc="center left", bbox_to_anchor=(0.995, 0.5), frameon=False, fontsize=12)
fig.suptitle(f"The algorithms and their consensus against the controls on the held-out test compounds: {QUANTITY}",
             fontsize=16, weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.93))
catalogue["controls"] = save(fig, "Controls and algorithms")

# ---- learning curves: does more training data still help? ------------------------------------------------------------
fig, axes = plt.subplots(1, len(SETS), figsize=(4.6 * len(SETS), 4.4), sharey=True)
for ax, s in zip(axes, SETS):
    algs = {a["name"]: a for a in results["sets"][s]["algorithms"]}
    for a in ALL_ALGORITHMS:
        curve = algs[a].get("learning_curve") or []   # the consensus carries an empty curve; a fitted algorithm
        if not curve:                                  # may still have none when a set has no validation rows
            continue
        n = [c["compounds"] for c in curve]
        # A point with no validation rows reads None; matplotlib wants NaN for a gap, not None.
        ax.plot(n, [np.nan if c["validation_rmse"] is None else c["validation_rmse"] for c in curve],
                color=ALGORITHM_COLORS[a], lw=2.2, marker="o", ms=5, zorder=3, label=a)
        ax.plot(n, [np.nan if c["train_rmse"] is None else c["train_rmse"] for c in curve],
                color=ALGORITHM_COLORS[a], lw=1.4, ls="--", alpha=0.8, zorder=2)
    ax.set(xlabel="Train compounds", title=f"{SETS[s]} clusters")
    ax.grid(color="0.92", lw=0.8, zorder=0)
axes[0].set_ylabel("RMSE (log10 units)")
axes[-1].legend(handles=[Line2D([], [], color=ALGORITHM_COLORS[a], lw=2.2, label=a) for a in ALL_ALGORITHMS]
                + [Line2D([], [], color="0.35", lw=2.2, label="Validation"),
                   Line2D([], [], color="0.35", lw=1.4, ls="--", label="Train")],
                loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
fig.suptitle(f"Learning curves: RMSE against the number of train compounds, {QUANTITY}", fontsize=16, weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.92))
catalogue["learning_curve"] = save(fig, "Learning curves")

# ---- training diagnostics: residuals, their spread, and the strongly bound compounds ---------------------------------
# Slide-ready: the sets are the columns and the three diagnostics the rows, so the figure stays wider than it is tall.
fig, axes = plt.subplots(3, len(SETS), figsize=(4.8 * len(SETS), 13.5), squeeze=False)
for col_, s in enumerate(SETS):
    entry = results["sets"][s]
    name = entry["best_algorithm"]
    best = next(a for a in entry["algorithms"] if a["name"] == name)
    p = saved[f"{s}.{name}"]
    color = ALGORITHM_COLORS[name]
    test = split[s] == "test"
    r = p[test] - y[test]
    cl = sets[s]["cluster"][test]
    ax = axes[0, col_]
    for c in sorted(np.unique(cl)):
        sel = cl == c
        ax.scatter(p[test][sel], r[sel], s=12, c=[CLUSTER_COLORS[c - 1]], edgecolors="none", zorder=3)
    ax.axhline(0, color="black", lw=1.3, zorder=2)
    q = best["prediction_interval_half_width"]
    if q is not None:
        ax.axhline(q, color=color, lw=1.2, ls="--", zorder=2)
        ax.axhline(-q, color=color, lw=1.2, ls="--", zorder=2)
    ax.set(xlabel=f"Predicted {QUANTITY}", ylabel="Predicted - measured",
           title=f"{SETS[s]}, {name}: residuals on test\n(dashed: the 95% interval)")
    ax.grid(color="0.92", lw=0.8, zorder=0)
    ax = axes[1, col_]
    ax.hist(r, bins=30, color=color, edgecolor=darker(color), linewidth=0.7, zorder=3)
    ax.axvline(0, color="black", lw=1.3, zorder=4)
    ax.set(xlabel="Predicted - measured", ylabel="Test compounds",
           title=f"{SETS[s]}, {name}: spread of the residuals\n"
                 f"(median |error| {np.median(np.abs(r)):.3f} log10 units)")
    ax.grid(axis="y", color="0.92", lw=0.8, zorder=0)
    ax = axes[2, col_]
    strongly = (10 ** y[test]) < BOUND_BELOW
    if 0 < strongly.sum() < len(strongly):
        fpr, tpr, _ = roc_curve(strongly, -p[test])
        auc = roc_auc_score(strongly, -p[test])
        ax.plot(fpr, tpr, color=color, lw=2.4, zorder=3, label=f"{name}, AUC = {auc:.3f}")
        for n_, c_name in enumerate(CONTROLS):
            cp = saved[f"{s}.control.{c_name}"][test]
            if np.std(cp) > 0:
                f_, t_, _ = roc_curve(strongly, -cp)
                ax.plot(f_, t_, color=CONTROL_COLORS[c_name], lw=1.6, zorder=2,
                        label=f"{CONTROLS[c_name].split(' (')[0]}, AUC = {roc_auc_score(strongly, -cp):.3f}")
        ax.plot([0, 1], [0, 1], color="0.6", ls=":", lw=1.2, zorder=1)
        ax.legend(frameon=False, fontsize=12, loc="lower right")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1),
           title=f"{SETS[s]}: telling strongly bound compounds\n(fu < {BOUND_BELOW}) apart on test, "
                 f"n = {int(strongly.sum())}")
    ax.set_box_aspect(1)
    ax.grid(color="0.92", lw=0.8, zorder=0)
fig.suptitle(f"Training diagnostics of the best algorithm of each cluster set: {QUANTITY}", fontsize=16,
             weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.975))
catalogue["diagnostics"] = save(fig, "Training diagnostics")

(OUT / ENDPOINT["catalogue"]).write_text(json.dumps(catalogue, indent=1, sort_keys=True))
print(f"fu_figures: {len(list((ROOT / FOLDER).glob('*.png')))} figures in {FOLDER} -> {ENDPOINT['catalogue']}")
