"""The three study figures: the whole project read at once -> "Figures/Chemometrics/03 Correlation".

Everything else in Figures shows one endpoint, one set or one step. These two read the saved results of both
endpoints, the cluster design and the strategy scores together, so the significance of the study is on one page:

  Study overview   A  the shared physicochemical atlas (PCA, every compound of the list, colored by its design
                      cluster, the LC-measured compounds ringed), the regimes named by the properties that set
                      each cluster apart;
                   B  the gain over the five-property baseline on the held-out test rows, both endpoints, every
                      space, with the coverage of the 95% conformal interval;
                   C  the peak window: how often the predicted apex falls inside the observed peak (apex +/-
                      half-width), the acceptance test the half-width defines;
                   D  the extrapolation risk: within-cluster q2 against leave-one-cluster-out q2;
                   E  the coverage of the unmeasured library: the share of its predictions inside the
                      applicability domain;
                   F  robustness: the real q2 against the best scrambled-label q2 (y-randomization);
                   G  what the clustering strategy does to prediction: every strategy's held-out test R2 in each
                      space, the design marked.
  Study geometry   top row  every space of chemometrics.SETS (PCA, t-SNE, UMAP, Tanimoto t-SNE), one panel each,
                        with the design's clusters and the LC-measured compounds ringed, each titled with its
                        clustering and its silhouette read in its own space;
                   then  the coupling of the two endpoints: log10 fu against the LC apex of the compounds that
                         have both, colored by PCA cluster, with the rank correlation;
                         the progression of the algorithms across the geometries: held-out test R2 from the
                         negative control to the nonlinear learners, one line per endpoint and space;
                         the interpolation-extrapolation gap: within-cluster q2 against leave-one-cluster-out
                         q2, both endpoints, every space.
                   The panels are lettered in that order, so the bottom row's letters follow however many spaces
                   there are.
  Study overview   the same seven measures read on a single LC method instead of pooled over the six: the
  (one method)     convex-gradient method beside the method that shares its column, its length and its gradient
                   time and differs only in the shape of the gradient, so each panel answers one question - what
                   does the gradient shape change? A is what the method reaches on the atlas, B every algorithm on
                   the method's own held-out rows against that method's five-property baseline, C the peak window,
                   D within-cluster against leave-one-cluster-out q2, E the share of the unmeasured library inside
                   the method's domain, F y-randomization, G the descriptors that move the predicted apex most on
                   each method. Nothing is refitted: it is read from the saved per-row predictions, the per-row
                   SHAP and the per-method results of the run.

Every number is read from output/results.json, output/fu_results.json, output/strategy_models.json and the saved
tensors; nothing is typed in. Where results.json carries no window scores they are computed from the saved
predictions and the observed peak (apex +/- the observed half-width, the tolerance a prediction is held to).

Input : output/results.json, fu_results.json, strategy_models.json, clusters.safetensors, qsrr_*.safetensors,
        fu_*.safetensors, qsrr_predictions.safetensors
Output: "Figures/Chemometrics/03 Correlation/Study overview - *.png", "Study geometry - *.png",
        output/figures_study.json
Usage : python scripts/study_figures.py <database.db>
"""
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np   # noqa: E402
from chemometrics import CLUSTER_COLORS, SETS, SET_COLORS, STYLE, darker, shared_folder   # noqa: E402
from matplotlib.gridspec import GridSpec   # noqa: E402
from matplotlib.lines import Line2D   # noqa: E402
from matplotlib.patches import Patch   # noqa: E402
from safetensors import safe_open   # noqa: E402
from safetensors.numpy import load_file   # noqa: E402
from scipy.stats import spearmanr   # noqa: E402

warnings.filterwarnings("ignore")
PRIMARY = "normalized % organic, peak apex"
HALF_WIDTH = "normalized % organic, peak half-width"
START, END = "normalized % organic, peak start", "normalized % organic, peak end"
BEST = "Best of each method"
NONLINEAR = ("SVR", "RF", "GBM")
# The two endpoints keep one color each across every panel; neither is a cluster or a set color.
ENDPOINT_COLORS = {"retention": "#1F6FB2", "fu": "#B5451B"}
ENDPOINT_SHORT = {"retention": "LC elution (apex)", "fu": "Plasma fu (log10)"}
RING = dict(s=30, facecolors="none", edgecolors="black", linewidths=0.8, zorder=4)
# Short names of the clustering properties for the regime labels of the atlas; anything not listed keeps its name.
SHORT_PROPERTY = {"logD 7.4": "log D", "MolLogP": "log P", "TPSA": "TPSA", "Strongest acid pKa": "acid pKa",
                  "Strongest base pKa": "base pKa", "Anionic charge": "anionic charge",
                  "Cationic charge": "cationic charge", "MaxPartialCharge": "partial charge (+)",
                  "MinPartialCharge": "partial charge (−)", "NumHDonors": "H-bond donors",
                  "NumHAcceptors": "H-bond acceptors", "MolMR": "molar refractivity", "LabuteASA": "surface area",
                  "MolWt": "molecular weight"}
db = Path(sys.argv[1])
OUT = db.parent
ROOT = Path(__file__).resolve().parent.parent
FOLDER = shared_folder("correlation")
plt.rcParams.update(STYLE)
(ROOT / FOLDER).mkdir(parents=True, exist_ok=True)


def num(x):
    return np.nan if x is None else float(x)


def meta_of(path):
    with safe_open(path, "np") as f:
        return json.loads(f.metadata()["info"])


def nanmed(values):
    v = np.asarray([num(x) for x in values], dtype=float)
    return float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan


def short(name):
    return SHORT_PROPERTY.get(name, name)


# ---- what is read ---------------------------------------------------------------------------------------------------
rt = json.loads((OUT / "results.json").read_text())
fu = json.loads((OUT / "fu_results.json").read_text())
strategy_path = OUT / "strategy_models.json"
strategies = json.loads(strategy_path.read_text())["summary"] if strategy_path.exists() else []
design = load_file(OUT / "clusters.safetensors")
dmeta = meta_of(OUT / "clusters.safetensors")
q_sets = {s: load_file(OUT / f"qsrr_{s}.safetensors") for s in SETS}
qmeta = meta_of(OUT / "qsrr_pca.safetensors")
f_sets = {s: load_file(OUT / f"fu_{s}.safetensors") for s in SETS}
fmeta = meta_of(OUT / "fu_pca.safetensors")
q_comp, f_comp = load_file(OUT / "qsrr_compounds.safetensors"), load_file(OUT / "fu_compounds.safetensors")
q_pred = load_file(OUT / "qsrr_predictions.safetensors")
pmeta = meta_of(OUT / "qsrr_predictions.safetensors")
q_pred_targets = pmeta["targets"]

ids = design["compound_id"]
index = {int(c): i for i, c in enumerate(ids)}
lc_measured = np.zeros(len(ids), dtype=bool)
lc_measured[[index[int(c)] for c in q_comp["compound_id"][q_comp["in_model"] == 1] if int(c) in index]] = True
fu_measured = np.zeros(len(ids), dtype=bool)
fu_measured[[index[int(c)] for c in f_comp["compound_id"][f_comp["in_model"] == 1] if int(c) in index]] = True
clustering_of = dmeta.get("clustering_of", {s: "Ward then k-means" for s in SETS})
original = dmeta.get("original_space_scores", {})
k_of = dmeta["n_clusters"]
n_list = len(ids)
n_lc, n_fu = int(lc_measured.sum()), int(fu_measured.sum())
n_lc_library, n_fu_library = int(rt["prediction_group"]["compounds"]), int(fu["prediction_group"]["compounds"])
n_methods = int(rt["prediction_group"]["methods"])


def apex_of(s):
    return next(e for e in rt["sets"][s]["targets"] if e["key"] == PRIMARY)


def rt_metric(s, name, split="test", key="R2"):
    """Held-out metric of one retention algorithm, composite or control by name (NaN if absent)."""
    e = apex_of(s)
    for a in e["algorithms"]:
        if a["name"] == name:
            return num(a["metrics"][split][key])
    for c in e["controls"]:
        if c["name"] == name:
            return num(c["metrics"][split][key])
    return np.nan


def fu_metric(s, name, split="test", key="R2"):
    e = fu["sets"][s]
    for a in e["algorithms"]:
        if a["name"] == name:
            return num(a["metrics"][split][key])
    c = e["controls"].get(name)
    return num(c["metrics"][split][key]) if c else np.nan


def rt_best(s):
    return next(a for a in apex_of(s)["algorithms"] if a["name"] == BEST)


def fu_best(s):
    e = fu["sets"][s]
    return next(a for a in e["algorithms"] if a["name"] == e["best_algorithm"])


def rt_methods(s):
    return [p["targets"][PRIMARY] for p in rt["sets"][s]["per_method"]
            if p["targets"].get(PRIMARY, {}).get("fitted")]


def rt_q2(s):
    """Within-cluster (compound-group cross-validation) and leave-one-cluster-out q2 of the best algorithm of each
    method, the median over the methods."""
    inter, extra = [], []
    for res in rt_methods(s):
        loco = res.get("loco", {}).get(res["best_algorithm"])
        if loco:
            inter.append(loco.get("q2_stratified"))
            extra.append(loco.get("q2_loco"))
    return nanmed(inter), nanmed(extra)


def fu_q2(s):
    e = fu["sets"][s]
    loco = e.get("loco", {}).get(e["best_algorithm"], {})
    return num(loco.get("q2_stratified")), num(loco.get("q2_loco"))


def rt_randomization(s):
    real = [res.get("y_randomization", {}).get("q2") for res in rt_methods(s)]
    scrambled = [res.get("y_randomization", {}).get("scrambled_max") for res in rt_methods(s)]
    v = np.asarray([num(x) for x in scrambled], dtype=float)
    return nanmed(real), (float(np.nanmax(v)) if np.isfinite(v).any() else np.nan)


def fu_randomization(s):
    y = fu["sets"][s].get("y_randomization", {})
    return num(y.get("q2")), num(y.get("scrambled_max"))


def window(s, split_name):
    """The peak-window scores of the best algorithm of each method on one split: from results.json when the run
    scored them, otherwise computed from the saved predictions and the observed peak start and end."""
    w = apex_of(s).get("window", {}).get(BEST, {}).get(split_name)
    if w:
        return w
    targets = qmeta["targets"]
    y = q_sets[s]["y"]
    code = {c: n for n, c in qmeta["split_codes"].items()}
    spl = np.array([code[int(c)] for c in q_sets[s]["split"]])
    if PRIMARY not in q_pred_targets:
        return {"n": 0, "inside": np.nan, "shift_median": np.nan}
    p = q_pred[f"{s}.{q_pred_targets.index(PRIMARY)}.best"]
    obs = y[:, targets.index(PRIMARY)]
    half = (y[:, targets.index(HALF_WIDTH)] if HALF_WIDTH in targets
            else (y[:, targets.index(END)] - y[:, targets.index(START)]) / 2)
    m = (spl == split_name) & np.isfinite(p) & np.isfinite(obs) & np.isfinite(half) & (half > 0)
    if not m.any():
        return {"n": 0, "inside": np.nan, "shift_median": np.nan}
    shift = np.abs(p[m] - obs[m]) / half[m]
    return {"n": int(m.sum()), "inside": float(np.mean(shift <= 1)), "shift_median": float(np.median(shift))}


def loading_label(pc, share):
    """'PC1 (36% of the variance): + log D, − TPSA' from the two largest loadings."""
    load = dmeta["pca_loadings"].get(pc, {})
    top = sorted(load, key=lambda p: -abs(load[p]))[:2]
    signs = ", ".join(f"{'+' if load[p] > 0 else '−'} {short(p)}" for p in top)
    return f"{pc} ({100 * share:.0f}% of the variance): {signs}"


def regime(c, cl, z, properties):
    """'high log D, low TPSA': the two properties whose block-scaled median inside the cluster is furthest from 0."""
    med = np.nanmedian(z[cl == c], axis=0)
    top = np.argsort(-np.abs(med))[:2]
    return ", ".join(f"{'high' if med[j] > 0 else 'low'} {short(properties[j])}" for j in top)


def space_panel(ax, s, letter, size=5):
    """One 2D view of a space: every compound colored by the design's cluster, the LC-measured ringed."""
    xy, cl = design[f"{s}_coordinates"][:, :2], design[f"{s}_cluster"]
    for c in sorted(np.unique(cl), key=lambda c: -int(np.sum(cl == c))):
        m = cl == c
        ax.scatter(xy[m, 0], xy[m, 1], s=size, c=[CLUSTER_COLORS[c - 1]], alpha=0.45, linewidths=0, zorder=2)
    ax.scatter(xy[lc_measured, 0], xy[lc_measured, 1], **RING)
    sil = original.get(s, {}).get("design", {})
    sil = sil.get("silhouette") if sil else None
    if sil is None:
        sil = rt["clusters"].get("silhouette", {}).get(s)
        where = "in the embedding"
    else:
        where = "in the descriptor space"
    # Three short lines, not one long one: "Gaussian mixture (full covariance), k by BIC" on a single line was wider
    # than its panel and ran into the next panel's title.
    ax.set_title(f"{letter}. {SETS[s]} space, k = {k_of[s]}\n{clustering_of[s]}\n"
                 f"silhouette {where} = {num(sil):.2f}", loc="left", fontsize=11.5, weight="bold")
    if s == "pca":
        # The short form here (the loadings are spelled out on the atlas): the full label ran off the figure.
        ax.set_xlabel(loading_label("PC1", dmeta["pca_explained"][0]).split(":")[0], fontsize=12)
        ax.set_ylabel(loading_label("PC2", dmeta["pca_explained"][1]).split(":")[0], fontsize=12)
    elif s == "tsne":
        ax.set_xlabel(f"t-SNE 1 (perplexity {dmeta['tsne']['perplexity']})")
        ax.set_ylabel("t-SNE 2")
    elif s == "umap":
        ax.set_xlabel(f"UMAP 1 ({dmeta['umap']['n_neighbors']} neighbours, min_dist {dmeta['umap']['min_dist']})")
        ax.set_ylabel("UMAP 2")
    else:
        ax.set_xlabel(f"t-SNE 1 on Morgan bits, Jaccard (perplexity {dmeta['tanimoto'].get('perplexity')})")
        ax.set_ylabel("t-SNE 2")
    ax.grid(color="0.93", lw=0.7, zorder=0)


def set_tick(s):
    """A cluster set's name as an axis tick. On an axis of four sets "Tanimoto t-SNE" is wider than its share, so it
    is split over two lines and its neighbour is left alone."""
    return SETS[s].replace("Tanimoto t-SNE", "Tanimoto\nt-SNE") + "\nclusters"


def bar_label(ax, x, y, text, dy=0.01, fontsize=10, color="0.2"):
    if np.isfinite(y):
        ax.text(x, y + dy, text, ha="center", va="bottom", fontsize=fontsize, color=color)


catalogue = {}

# =====================================================================================================================
# Figure 1: the study overview
# =====================================================================================================================
fig = plt.figure(figsize=(27, 12))
grid = GridSpec(2, 5, figure=fig, width_ratios=[1.25, 1.25, 1, 1, 1], wspace=0.5, hspace=0.62,
                left=0.035, right=0.985, top=0.87, bottom=0.08)
ax_a = fig.add_subplot(grid[:, :2])
ax_b, ax_c, ax_d = (fig.add_subplot(grid[0, j]) for j in (2, 3, 4))
ax_e, ax_f, ax_g = (fig.add_subplot(grid[1, j]) for j in (2, 3, 4))

# ---- A: the atlas ----------------------------------------------------------------------------------------------------
s0 = "pca"
xy, cl = design[f"{s0}_coordinates"][:, :2], design[f"{s0}_cluster"]
properties = dmeta["properties"]
z = design["properties"].astype(float)
clusters = sorted(int(c) for c in np.unique(cl))
for c in sorted(clusters, key=lambda c: -int(np.sum(cl == c))):
    m = cl == c
    ax_a.scatter(xy[m, 0], xy[m, 1], s=7, c=[CLUSTER_COLORS[c - 1]], alpha=0.45, linewidths=0, zorder=2)
ax_a.scatter(xy[lc_measured, 0], xy[lc_measured, 1], s=34, facecolors="none", edgecolors="black", linewidths=0.9,
             zorder=4)
# A short tag at each cluster's median compound; the regime it stands for is spelled out in the legend. The full
# description in a box at the median overlapped the neighbouring cluster's box where two medians sit close.
for c in clusters:
    m = cl == c
    cx, cy = np.median(xy[m, 0]), np.median(xy[m, 1])
    ax_a.annotate(f"C{c}", xy=(cx, cy), fontsize=12, weight="bold", ha="center", va="center", zorder=6,
                  bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=CLUSTER_COLORS[c - 1], lw=1.4, alpha=0.92))
ax_a.set_xlabel(loading_label("PC1", dmeta["pca_explained"][0]))
ax_a.set_ylabel(loading_label("PC2", dmeta["pca_explained"][1]))
ax_a.set_title(f"A. One physicochemical atlas: {n_list:,} compounds on {len(properties)} properties in "
               f"{len(dmeta.get('mechanistic_blocks', dmeta.get('blocks', {})))} mechanistic blocks, no endpoint "
               f"seen\n{SETS[s0]} clusters ({clustering_of[s0]}, k = {k_of[s0]}); ringed = LC-measured "
               f"(n = {n_lc}); {n_fu:,} have a measured fu", loc="left", fontsize=13, weight="bold")
ax_a.grid(color="0.93", lw=0.7, zorder=0)
handles = [Line2D([], [], ls="", marker="o", mfc=CLUSTER_COLORS[c - 1], mec="none", ms=8,
                  label=f"C{c}: {regime(c, cl, z, properties)} ({int((cl == c).sum()):,} compounds, "
                        f"{int(((cl == c) & lc_measured).sum())} LC-measured)")
           for c in clusters] + [Line2D([], [], ls="", marker="o", mfc="none", mec="black", mew=1.0, ms=8,
                                        label=f"LC-measured (n = {n_lc})")]
ax_a.legend(handles=handles, loc="lower left", fontsize=10, ncol=1, frameon=True, framealpha=0.92)

# ---- B: the gain over the baseline, with the conformal coverage ---------------------------------------------------------
rows = []
for key, name, best_of, metric, coverage_of in (
        ("retention", "LC elution (apex)", rt_best, rt_metric, lambda s: rt_best(s).get("test_coverage")),
        ("fu", "Plasma fu (log10)", fu_best, fu_metric, lambda s: fu_best(s).get("test_coverage"))):
    for s in SETS:
        base = metric(s, "five properties", key="RMSE")
        model = num(best_of(s)["metrics"]["test"]["RMSE"])
        rows.append((key, f"{name}\n{SETS[s]}", 100 * model / base if base else np.nan, num(coverage_of(s)),
                     best_of(s).get("name") if key == "fu" else BEST))
ypos = np.arange(len(rows))[::-1]
ax_b.barh(ypos, [100] * len(rows), 0.62, color="0.86", zorder=2)
for yp, (key, lab, rel, cov, _) in zip(ypos, rows):
    ax_b.barh(yp, rel, 0.62, color=ENDPOINT_COLORS[key], edgecolor=darker(ENDPOINT_COLORS[key]), lw=0.8, zorder=3)
    if np.isfinite(rel):
        # The label starts right of both the bar and the baseline, so it never crosses the dashed line.
        ax_b.text(max(rel, 100) + 2, yp, f"{rel - 100:+.0f}% RMSE; PI covers {cov:.0%}"
                  if np.isfinite(cov) else f"{rel - 100:+.0f}% RMSE",
                  va="center", ha="left", fontsize=9, color="0.15", zorder=5)
ax_b.axvline(100, color="0.35", ls="--", lw=1.1, zorder=4)
ax_b.set_yticks(ypos)
ax_b.set_yticklabels([r[1] for r in rows], fontsize=10.5)
ax_b.set_xlim(0, max(175.0, float(np.nanmax([r[2] for r in rows] + [0.0])) + 70))
ax_b.set_xlabel("Held-out test RMSE, % of the five-property baseline\n(dashed = the baseline; PI = the 95% interval)")
# Panel titles of the small panels: three short lines each, because a long line at this width ran into the next
# panel's title and y-label.
ax_b.set_title("B. Gain over the five-property baseline,\nand conformal calibration (best model\nof each space; "
               "retention: best per method)", loc="left", fontsize=12, weight="bold")
ax_b.grid(axis="x", color="0.93", lw=0.7, zorder=0)

# ---- C: the peak window ---------------------------------------------------------------------------------------------
width = 0.36
for n_, s in enumerate(SETS):
    wv, wt = window(s, "validation"), window(s, "test")
    iv, it, miss = num(wv["inside"]), num(wt["inside"]), num(wt["shift_median"])
    ax_c.bar(n_ - width / 2, iv, width, color=SET_COLORS[s], alpha=0.55, edgecolor=darker(SET_COLORS[s]), lw=0.8,
             zorder=3)
    ax_c.bar(n_ + width / 2, it, width, color=SET_COLORS[s], edgecolor=darker(SET_COLORS[s]), lw=0.8, zorder=3)
    bar_label(ax_c, n_ - width / 2, iv, f"{iv:.0%}", fontsize=10)
    bar_label(ax_c, n_ + width / 2, it, f"{it:.0%}", fontsize=10)
    # The miss is one line per set above both bars: on bars this short, a label per bar met its neighbour.
    if np.isfinite(miss):
        ax_c.text(n_, np.nanmax([iv, it, 0.0]) + 0.1, f"miss\n{miss:.0f}", ha="center", va="bottom", fontsize=9.5,
                  color="0.2")
ax_c.set_xticks(range(len(SETS)))
ax_c.set_xticklabels([set_tick(s) for s in SETS], fontsize=11)
ax_c.set_ylim(0, 1.18)
ax_c.set_ylabel("Predicted apex inside the observed peak")
ax_c.set_title("C. The peak window: a prediction is right\nwhen its apex falls inside the observed\npeak "
               "(apex ± half-width)", loc="left", fontsize=12, weight="bold")
ax_c.legend(handles=[Patch(fc="0.6", alpha=0.55, label="validation rows"), Patch(fc="0.3", label="test rows"),
                     Line2D([], [], ls="", label="miss = median |apex shift| of the test\nrows, in half-widths")],
            loc="upper right", fontsize=10, frameon=False)
ax_c.grid(axis="y", color="0.93", lw=0.7, zorder=0)

# ---- D: extrapolation risk ------------------------------------------------------------------------------------------
width = 0.2
for n_, s in enumerate(SETS):
    for j, (key, q2_of) in enumerate((("retention", rt_q2), ("fu", fu_q2))):
        inter, extra = q2_of(s)
        x0 = n_ + (j - 0.5) * 2 * width
        ax_d.bar(x0 - width / 2, inter, width, color=ENDPOINT_COLORS[key], edgecolor=darker(ENDPOINT_COLORS[key]),
                 lw=0.8, zorder=3)
        ax_d.bar(x0 + width / 2, extra, width, color=ENDPOINT_COLORS[key], alpha=0.45, hatch="//",
                 edgecolor=darker(ENDPOINT_COLORS[key]), lw=0.8, zorder=3)
        # Upright labels: four bars to a group are narrower than a four-digit label, which then sat on its neighbour.
        for xb, vb in ((x0 - width / 2, inter), (x0 + width / 2, extra)):
            if np.isfinite(vb):
                ax_d.text(xb, vb + 0.01, f"{vb:.2f}", ha="center", va="bottom", fontsize=8.5, color="0.2",
                          rotation=90)
ax_d.set_xticks(range(len(SETS)))
ax_d.set_xticklabels([set_tick(s) for s in SETS], fontsize=11)
ax_d.axhline(0, color="0.35", lw=1.0, zorder=2)
ax_d.set_ylim(min(0.0, ax_d.get_ylim()[0]), 1.5 * ax_d.get_ylim()[1])   # headroom: the legend above the labels
ax_d.set_ylabel("Cross-validated q²")
ax_d.set_title("D. Extrapolation risk: within-cluster q²\n(solid) against leave-one-cluster-out\nq² (hatched)",
               loc="left", fontsize=12, weight="bold")
ax_d.legend(handles=[Patch(fc=ENDPOINT_COLORS[k], label=ENDPOINT_SHORT[k]) for k in ENDPOINT_COLORS]
            + [Patch(fc="0.75", hatch="//", label="leave one cluster out")], loc="upper right", fontsize=10,
            frameon=False)
ax_d.grid(axis="y", color="0.93", lw=0.7, zorder=0)

# ---- E: the unmeasured library inside the domain -------------------------------------------------------------------------
width = 0.36
for n_, s in enumerate(SETS):
    r_dom = rt["prediction_group"]["sets"][s]["applicability"]
    r_ins = apex_of(s)["applicability"].get("prediction_group_insubria") or {}
    f_dom = fu["sets"][s]["applicability"].get("prediction_group") or {}
    f_ins = fu["sets"][s]["applicability"].get("prediction_group_insubria") or {}
    for j, (key, dom, ins) in enumerate((("retention", r_dom, r_ins), ("fu", f_dom, f_ins))):
        x0 = n_ + (j - 0.5) * width
        v, vi = num(dom.get("fraction_inside")), num(ins.get("fraction_inside"))
        ax_e.bar(x0, v, width, color=ENDPOINT_COLORS[key], edgecolor=darker(ENDPOINT_COLORS[key]), lw=0.8, zorder=3)
        if np.isfinite(vi):
            ax_e.plot([x0 - width / 2, x0 + width / 2], [vi, vi], color="black", lw=1.6, zorder=4)
        bar_label(ax_e, x0, v, f"{v:.0%}", fontsize=10)
ax_e.set_xticks(range(len(SETS)))
ax_e.set_xticklabels([set_tick(s) for s in SETS], fontsize=11)
ax_e.set_ylim(0, 1.5)   # headroom: the legend sits above the bars and the Insubria lines, not on them
ax_e.set_ylabel("Share of library predictions inside the domain")
ax_e.set_title(f"E. The unmeasured library inside the\napplicability domain ({n_lc_library:,} compounds ×\n"
               f"{n_methods} LC methods; {n_fu_library:,} compounds for fu)", loc="left", fontsize=12,
               weight="bold")
ax_e.legend(handles=[Patch(fc=ENDPOINT_COLORS[k], label=ENDPOINT_SHORT[k]) for k in ENDPOINT_COLORS]
            + [Line2D([], [], color="black", lw=1.6, label="Insubria graph (leverage and response range)")],
            loc="upper left", fontsize=10, frameon=False)
ax_e.grid(axis="y", color="0.93", lw=0.7, zorder=0)

# ---- F: robustness -------------------------------------------------------------------------------------------------
width = 0.36
for n_, s in enumerate(SETS):
    for j, (key, rand_of) in enumerate((("retention", rt_randomization), ("fu", fu_randomization))):
        real, scrambled = rand_of(s)
        x0 = n_ + (j - 0.5) * width
        ax_f.bar(x0, real, width, color=ENDPOINT_COLORS[key], edgecolor=darker(ENDPOINT_COLORS[key]), lw=0.8, zorder=3)
        if np.isfinite(scrambled):
            ax_f.plot([x0 - width / 2, x0 + width / 2], [scrambled, scrambled], color="black", lw=1.8, zorder=4)
        bar_label(ax_f, x0, real, f"{real:.2f}", fontsize=10)
ax_f.set_xticks(range(len(SETS)))
ax_f.set_xticklabels([set_tick(s) for s in SETS], fontsize=11)
ax_f.axhline(0, color="0.35", lw=1.0, zorder=2)
ax_f.set_ylim(ax_f.get_ylim()[0], 1.5 * ax_f.get_ylim()[1])   # headroom: the legend above the labels
ax_f.set_ylabel("q² (bars: true labels;\nline: the best scrambled run)")
ax_f.set_title("F. Robustness: the real q² against the best\nq² reached with scrambled labels, feature\n"
               "selection repeated (y-randomization)", loc="left", fontsize=12, weight="bold")
ax_f.legend(handles=[Patch(fc=ENDPOINT_COLORS[k], label=ENDPOINT_SHORT[k]) for k in ENDPOINT_COLORS],
            loc="upper right", fontsize=10, frameon=False)
ax_f.grid(axis="y", color="0.93", lw=0.7, zorder=0)

# ---- G: the clustering strategies on the endpoints ------------------------------------------------------------------
space_key = {v: k for k, v in SETS.items()}
rows_g = []
for key, word in (("retention", "organic"), ("fu", "unbound")):
    for s in SETS:
        rows_g.append((key, s, [r for r in strategies if word in r["endpoint"].lower()
                                and space_key.get(r["space"]) == s]))
ypos = np.arange(len(rows_g))[::-1]
for yp, (key, s, found) in zip(ypos, rows_g):
    for r in found:
        is_design = "design" in r["strategy"].lower()
        ax_g.scatter(num(r["test R2"]), yp, s=110 if is_design else 46, c=[ENDPOINT_COLORS[key]],
                     marker="D" if is_design else "o", edgecolors="black" if is_design else darker(ENDPOINT_COLORS[key]),
                     linewidths=1.2 if is_design else 0.6, alpha=1.0 if is_design else 0.55, zorder=4 if is_design else 3)
    if found:
        values = [num(r["test R2"]) for r in found]
        ax_g.plot([np.nanmin(values), np.nanmax(values)], [yp, yp], color=ENDPOINT_COLORS[key], lw=1.2, alpha=0.5,
                  zorder=2)
ax_g.set_yticks(ypos)
ax_g.set_yticklabels([f"{ENDPOINT_SHORT[key]}\n{SETS[s]} space" for key, s, _ in rows_g], fontsize=10.5)
ax_g.axvline(0, color="0.35", lw=1.0, zorder=1)
ax_g.set_xlabel("Held-out test R² of the local models\n(one per cluster; the pooled model elsewhere)", fontsize=11.5)
ax_g.set_title("G. Does the clustering strategy change\nprediction? Every strategy under evaluation\nin each space "
               "(diamond = the design)", loc="left", fontsize=12, weight="bold")
ax_g.grid(axis="x", color="0.93", lw=0.7, zorder=0)
if not strategies:
    ax_g.text(0.5, 0.5, "strategy_models.json not built yet", transform=ax_g.transAxes, ha="center", va="center")

fig.suptitle("From one unsupervised physicochemical atlas to validated, calibrated predictions of LC elution and "
             "plasma protein binding", fontsize=19, weight="bold", y=0.965)
fig.text(0.5, 0.925, f"{n_list:,} compounds clustered on properties alone; {n_lc} LC-measured on {n_methods} "
         f"methods and {n_fu:,} with a measured fraction unbound train the models; {n_lc_library:,} and "
         f"{n_fu_library:,} unmeasured compounds are predicted with a 95% conformal interval and a verdict of the "
         "applicability domain", ha="center", fontsize=12.5, color="0.25")
rel = f"{FOLDER}/Study overview - one atlas, two endpoints.png"
fig.savefig(ROOT / rel, bbox_inches="tight")
plt.close(fig)
catalogue["overview"] = rel

# =====================================================================================================================
# Figure 2: the geometry of the spaces and what it does to the models
# =====================================================================================================================
# One panel per space on top, three panels below: a grid of 3 x len(SETS) columns lets the top row span 3 each and
# the bottom row len(SETS) each, so both rows fill the width however many spaces there are.
LETTERS = "ABCDEFGHIJ"
fig = plt.figure(figsize=(6 * len(SETS), 13))
gs = GridSpec(2, 3 * len(SETS), figure=fig, left=0.045, right=0.985, top=0.86, bottom=0.08, wspace=0.9, hspace=0.5)
top_row = [fig.add_subplot(gs[0, 3 * i:3 * i + 3]) for i in range(len(SETS))]
bottom_row = [fig.add_subplot(gs[1, len(SETS) * j:len(SETS) * (j + 1)]) for j in range(3)]
d_letter, e_letter, f_letter = LETTERS[len(SETS):len(SETS) + 3]
for ax, s, letter in zip(top_row, SETS, LETTERS):
    space_panel(ax, s, letter)

# ---- D: the two endpoints coupled ------------------------------------------------------------------------------------
y_q = q_sets["pca"]["y"][:, qmeta["targets"].index(PRIMARY)]
apex_by_compound = {}
for cid, v in zip(q_sets["pca"]["compound_id"], y_q):
    if np.isfinite(v):
        apex_by_compound.setdefault(int(cid), []).append(float(v))
apex_by_compound = {c: float(np.median(v)) for c, v in apex_by_compound.items()}
y_f = f_sets["pca"]["y"][:, fmeta["targets"].index("log10 fraction unbound")]
fu_by_compound = {int(c): float(v) for c, v in zip(f_sets["pca"]["compound_id"], y_f) if np.isfinite(v)}
both = sorted(set(apex_by_compound) & set(fu_by_compound))
ax = bottom_row[0]
if both:
    xs = np.array([apex_by_compound[c] for c in both])
    ys = np.array([fu_by_compound[c] for c in both])
    cl_b = np.array([design["pca_cluster"][index[c]] for c in both])
    for c in sorted(np.unique(cl_b)):
        m = cl_b == c
        ax.scatter(xs[m], ys[m], s=42, c=[CLUSTER_COLORS[c - 1]], edgecolors=[darker(CLUSTER_COLORS[c - 1])],
                   linewidths=0.7, zorder=3, label=f"PCA cluster {c}")
    rho, p_value = spearmanr(xs, ys)
    slope, intercept = np.polyfit(xs, ys, 1)
    line = np.array([xs.min(), xs.max()])
    ax.plot(line, slope * line + intercept, color="black", ls="--", lw=1.5, zorder=4)
    ax.text(0.03, 0.05, f"Spearman ρ = {rho:.2f} (p = {p_value:.1e}), n = {len(both)} compounds measured on both\n"
                        f"later elution (higher % organic) goes with stronger binding (lower fu)",
            transform=ax.transAxes, fontsize=11, va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.6"))
    # No legend of its own: the cluster colors are the figure's legend, and a legend here sat on the points.
else:
    ax.text(0.5, 0.5, "no compound has both a retention value and a measured fu", transform=ax.transAxes,
            ha="center", va="center")
ax.set_xlabel("Observed normalized % organic at the apex\n(LC elution, median over the methods)")
ax.set_ylabel("log10 fraction unbound\n(in vitro, median over records)")
ax.set_title(f"{d_letter}. The two endpoints on the compounds that have both,\ncolored by PCA cluster", loc="left",
             fontsize=13, weight="bold")
ax.grid(color="0.93", lw=0.7, zorder=0)

# ---- E: the progression of the algorithms across the geometries ----------------------------------------------------------
STEPS = ["Negative\ncontrol\n(train median)", "Five-property\nbaseline", "Linear\n(PLSR)", "Symbolic\nregression",
         "Nonlinear\n(best of\nSVR, RF, GBM)", "Multi-task\nwindow\n(LC only)"]


def progression(metric, s):
    return [metric(s, "median"), metric(s, "five properties"), metric(s, "PLSR"), metric(s, "Symbolic Regression"),
            float(np.nanmax([metric(s, a) for a in NONLINEAR])), metric(s, "Window")]


ax = bottom_row[1]
x = np.arange(len(STEPS))
lowest = 0.0
for key, metric, ls, marker in (("retention", rt_metric, "-", "s"), ("fu", fu_metric, "--", "^")):
    for s in SETS:
        values = progression(metric, s)
        lowest = min(lowest, float(np.nanmin(values)))
        ax.plot(x, values, color=SET_COLORS[s], ls=ls, marker=marker, ms=8, lw=2.0,
                mec=darker(SET_COLORS[s]), label=f"{ENDPOINT_SHORT[key]}, {SETS[s]}", zorder=3)
ax.axhline(0, color="0.5", lw=1.0, zorder=1)
ax.set_ylim(bottom=max(-1.0, lowest - 0.05))   # a runaway member is not allowed to flatten the rest of the panel
ax.set_xticks(x)
ax.set_xticklabels(STEPS, fontsize=10)
ax.set_ylabel("Held-out test R²")
ax.set_title(f"{e_letter}. The progression of the algorithms across the geometries\n(solid: LC apex; dashed: "
             "plasma fu)", loc="left", fontsize=13, weight="bold")
ax.legend(fontsize=10, frameon=False, ncol=2, loc="lower right")
ax.grid(axis="y", color="0.93", lw=0.7, zorder=0)

# ---- F: interpolation against extrapolation -------------------------------------------------------------------------------
ax = bottom_row[2]
width = 0.8 / (2 * len(SETS))   # two endpoints x every set, one group of bars per x position
groups = ("Interpolation\n(within-cluster cross-validation)", "Extrapolation\n(leave one cluster out)")
drops = []
for j, (key, q2_of, hatch) in enumerate((("retention", rt_q2, ""), ("fu", fu_q2, "//"))):
    for n_, s in enumerate(SETS):
        inter, extra = q2_of(s)
        offset = (j * len(SETS) + n_ - (2 * len(SETS) - 1) / 2) * width
        for g, v in enumerate((inter, extra)):
            ax.bar(g + offset, v, width, color=SET_COLORS[s], alpha=1.0 if g == 0 else 0.55, hatch=hatch,
                   edgecolor=darker(SET_COLORS[s]), lw=0.8, zorder=3)
            bar_label(ax, g + offset, v, f"{v:.2f}", fontsize=8.5)
        if np.isfinite(inter) and np.isfinite(extra) and inter > 0:
            drops.append(1 - extra / inter)
ax.set_xticks(range(len(groups)))
ax.set_xticklabels(groups, fontsize=11)
ax.axhline(0, color="0.35", lw=1.0, zorder=2)
ax.set_ylabel("Cross-validated q²")
ax.set_title(f"{f_letter}. The interpolation-extrapolation gap, both endpoints\n(plain: LC apex; hatched: plasma fu)",
             loc="left", fontsize=13, weight="bold")
# Headroom above the bars: the legend (two columns, the top band) and the summary (the band under it, right) sit
# above the bar labels and not on each other.
top_bar = max((v for v in ax.get_ylim()), default=1.0)
ax.set_ylim(min(0.0, ax.get_ylim()[0]), 2.0 * top_bar)
ax.legend(handles=[Patch(fc=SET_COLORS[s], label=f"{SETS[s]} clusters") for s in SETS]
          + [Patch(fc="0.75", hatch="//", label="plasma fu"), Patch(fc="0.75", label="LC apex")],
          loc="upper left", fontsize=10, frameon=False, ncol=2)
if drops:
    ax.text(0.97, 0.78, f"median drop into an unseen cluster: {np.median(drops):.0%} of q²\n"
                        f"screens {n_fu_library:,} unmeasured fu and {n_lc_library:,} unmeasured LC compounds\n"
                        "with 95% conformal intervals and a domain verdict",
            transform=ax.transAxes, fontsize=10.5, va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.6"))
ax.grid(axis="y", color="0.93", lw=0.7, zorder=0)

fig.suptitle("The geometry of the space sets the clusters, the learner and the limits of extrapolation",
             fontsize=19, weight="bold", y=0.965)
fig.legend(handles=[Line2D([], [], ls="", marker="o", mfc=CLUSTER_COLORS[c - 1], mec="none", ms=8,
                           label=f"Cluster {c}") for c in range(1, max(k_of.values()) + 1)]
           + [Line2D([], [], ls="", marker="o", mfc="none", mec="black", mew=1.0, ms=8,
                     label=f"LC-measured (n = {n_lc})")],
           loc="upper center", bbox_to_anchor=(0.5, 0.925), ncol=max(k_of.values()) + 1, frameon=False, fontsize=11)
rel = f"{FOLDER}/Study geometry - the spaces, coupling, progression, extrapolation.png"
fig.savefig(ROOT / rel, bbox_inches="tight")
plt.close(fig)
catalogue["geometry"] = rel

# =====================================================================================================================
# Figure 3: the same study read on one method - the convex gradient against the method it differs from only there
# =====================================================================================================================
# Every panel of Figure 1 pools the six methods, so the gradient shape is averaged away. This figure repeats the
# reading on a single method and sets it beside the method that shares its column, its length and its gradient time
# and differs only in the shape of the gradient, so each measure answers one question: what does the shape change?
# Nothing is refitted: every panel is read from the saved per-row predictions, the per-row SHAP and the per-method
# results of the run.
convex = next((p for p in rt["sets"]["pca"]["per_method"] if "convex" in p["label"].lower()), None)
twin = None
if convex is not None:
    want = convex["label"].lower().replace("convex", "linear")
    twin = next((p for p in rt["sets"]["pca"]["per_method"]
                 if p["label"].lower() == want and p["method_id"] != convex["method_id"]), None)

if convex is not None:
    pair = [p for p in (convex, twin) if p is not None]
    # The convex method keeps one color across every panel; its twin keeps the other. Neither is a cluster color.
    METHOD_COLORS = {convex["method_id"]: "#7D3C98"}
    if twin is not None:
        METHOD_COLORS[twin["method_id"]] = "#1F6FB2"
    HELD = ("validation", "test")
    ALGOS = [a for a in pmeta["algorithms"]]
    t_index = qmeta["targets"]

    def rows_of(s, method_id, splits=HELD):
        """The rows of one method on one split of one space."""
        want_codes = [qmeta["split_codes"][n] for n in splits]
        return (q_sets[s]["method_id"] == method_id) & np.isin(q_sets[s]["split"], want_codes)

    def observed(s):
        return q_sets[s]["y"][:, t_index.index(PRIMARY)].astype(float)

    def half_of(s):
        y = q_sets[s]["y"].astype(float)
        if HALF_WIDTH in t_index:
            return y[:, t_index.index(HALF_WIDTH)]
        return (y[:, t_index.index(END)] - y[:, t_index.index(START)]) / 2

    def r2_on(pred, obs, mask):
        m = mask & np.isfinite(pred) & np.isfinite(obs)
        if int(m.sum()) < 3:
            return np.nan
        resid = float(np.sum((obs[m] - pred[m]) ** 2))
        total = float(np.sum((obs[m] - obs[m].mean()) ** 2))
        return float(1 - resid / total) if total > 0 else np.nan

    def entry_of(s, method_id):
        """The saved result of one method in one space, for the apex target."""
        for p in rt["sets"][s]["per_method"]:
            if int(p["method_id"]) == method_id:
                return p["targets"].get(PRIMARY)
        return None

    def method_tick(p):
        """A method's label as a tick: the gradient shape onto its own line, so two ticks never meet."""
        return p["label"].replace(", convex gradient", "\nconvex gradient").replace(", linear gradient",
                                                                                    "\nlinear gradient")

    fig = plt.figure(figsize=(27, 12))
    # Panel A carries a four-line title here, which is taller than the three-line titles of the small panels, so the
    # axes start lower than in Figure 1 and the banner above them is split over two lines.
    grid = GridSpec(2, 5, figure=fig, width_ratios=[1.25, 1.25, 1, 1, 1], wspace=0.5, hspace=0.62,
                    left=0.035, right=0.985, top=0.825, bottom=0.08)
    ax_a = fig.add_subplot(grid[:, :2])
    ax_b, ax_c, ax_d = (fig.add_subplot(grid[0, j]) for j in (2, 3, 4))
    ax_e, ax_f, ax_g = (fig.add_subplot(grid[1, j]) for j in (2, 3, 4))

    # ---- A: what this method measured, on the shared atlas ----------------------------------------------------------
    on_method = {}
    for p in pair:
        seen = np.zeros(len(ids), dtype=bool)
        cids = q_sets["pca"]["compound_id"][q_sets["pca"]["method_id"] == p["method_id"]]
        seen[[index[int(c)] for c in np.unique(cids) if int(c) in index]] = True
        on_method[p["method_id"]] = seen
    conv_seen = on_method[convex["method_id"]]
    ax_a.scatter(xy[:, 0], xy[:, 1], s=7, c="0.86", linewidths=0, zorder=1)
    for c in sorted(clusters, key=lambda c: -int(np.sum(cl == c))):
        m = (cl == c) & conv_seen
        ax_a.scatter(xy[m, 0], xy[m, 1], s=46, c=[CLUSTER_COLORS[c - 1]], alpha=0.9,
                     edgecolors=[darker(CLUSTER_COLORS[c - 1])], linewidths=0.7, zorder=3)
    if twin is not None:
        both_seen = conv_seen & on_method[twin["method_id"]]
        ax_a.scatter(xy[both_seen, 0], xy[both_seen, 1], s=120, facecolors="none", edgecolors="black", linewidths=1.0,
                     zorder=4)
    ax_a.set_xlabel(loading_label("PC1", dmeta["pca_explained"][0]))
    ax_a.set_ylabel(loading_label("PC2", dmeta["pca_explained"][1]))
    n_conv = int(conv_seen.sum())
    n_both = int((conv_seen & on_method[twin["method_id"]]).sum()) if twin is not None else 0
    # Four short lines, not two long ones: the one-line form was wider than panel A and ran into panel B's title.
    ax_a.set_title("A. What one method reaches on the shared atlas\n"
                   f"{n_conv} of the {n_lc} LC-measured compounds ({n_conv / n_lc:.0%}, {n_conv / n_list:.1%} of the "
                   f"{n_list:,}-compound atlas)\nwere run on the {convex['label']}; grey = not run on it"
                   + (f"\nringed = also run on the {twin['label']} (n = {n_both})" if twin is not None else ""),
                   loc="left", fontsize=13, weight="bold")
    ax_a.grid(color="0.93", lw=0.7, zorder=0)
    handles_a = [Line2D([], [], ls="", marker="o", mfc=CLUSTER_COLORS[c - 1], mec=darker(CLUSTER_COLORS[c - 1]), ms=8,
                        label=f"C{c}: {regime(c, cl, z, properties)} "
                              f"({int(((cl == c) & conv_seen).sum())} of {int((cl == c).sum()):,} run)")
                 for c in clusters]
    if twin is not None:
        handles_a.append(Line2D([], [], ls="", marker="o", mfc="none", mec="black", mew=1.0, ms=9,
                                label=f"also run on the {twin['label']} (n = {n_both})"))
    ax_a.legend(handles=handles_a, loc="lower left", fontsize=10, ncol=1, frameon=True, framealpha=0.92)

    # ---- B: every algorithm, one method against the other -----------------------------------------------------------
    obs_pca = observed("pca")
    width = 0.8 / max(len(pair), 1)
    for j, p in enumerate(pair):
        mask = rows_of("pca", p["method_id"])
        values = [r2_on(q_pred[f"pca.0.{a}"].astype(float), obs_pca, mask) for a in ALGOS]
        base = r2_on(q_pred["pca.0.control.five properties"].astype(float), obs_pca, mask)
        offset = (j - (len(pair) - 1) / 2) * width
        colour = METHOD_COLORS[p["method_id"]]
        ax_b.bar(np.arange(len(ALGOS)) + offset, values, width, color=colour, edgecolor=darker(colour), lw=0.8,
                 zorder=3, label=f"{method_tick(p)} (n = {int(mask.sum())})")
        if np.isfinite(base):
            ax_b.axhline(base, color=colour, ls="--", lw=1.2, zorder=2)
    ax_b.set_xticks(range(len(ALGOS)))
    # The algorithm names are long next to each other at this width, so they lean and anchor on their right end.
    ax_b.set_xticklabels(ALGOS, fontsize=10, rotation=30, ha="right", rotation_mode="anchor")
    ax_b.axhline(0, color="0.35", lw=1.0, zorder=2)
    ax_b.set_ylabel("R² on the held-out rows\n(validation and test)")
    ax_b.set_ylim(ax_b.get_ylim()[0], 1.55 * max(ax_b.get_ylim()[1], 0.1))   # headroom for the legend
    ax_b.set_title("B. Every algorithm on one method's own\nheld-out rows (dashed = that method's\nfive-property "
                   "baseline)", loc="left", fontsize=12, weight="bold")
    ax_b.legend(fontsize=9.5, frameon=False, loc="upper left")
    ax_b.grid(axis="y", color="0.93", lw=0.7, zorder=0)

    # ---- C: the peak window, method by method -----------------------------------------------------------------------
    width = 0.8 / max(len(pair), 1)
    miss_by_set = {s: [] for s in SETS}
    for j, p in enumerate(pair):
        colour = METHOD_COLORS[p["method_id"]]
        inside, misses = [], []
        for s in SETS:
            obs_s, half_s, pred_s = observed(s), half_of(s), q_pred[f"{s}.0.best"].astype(float)
            m = (rows_of(s, p["method_id"]) & np.isfinite(pred_s) & np.isfinite(obs_s) & np.isfinite(half_s)
                 & (half_s > 0))
            if not m.any():
                inside.append(np.nan)
                misses.append(np.nan)
                continue
            shift = np.abs(pred_s[m] - obs_s[m]) / half_s[m]
            inside.append(float(np.mean(shift <= 1)))
            misses.append(float(np.median(shift)))
        offset = (j - (len(pair) - 1) / 2) * width
        ax_c.bar(np.arange(len(SETS)) + offset, inside, width, color=colour, edgecolor=darker(colour), lw=0.8,
                 zorder=3, label=method_tick(p))
        for n_, (s, v, miss) in enumerate(zip(SETS, inside, misses)):
            if np.isfinite(v):
                ax_c.text(n_ + offset, v + 0.01, f"{v:.0%}", ha="center", va="bottom", fontsize=9, color="0.2")
            if np.isfinite(miss):
                miss_by_set[s].append((colour, miss))
    # The bars are near zero on every method, so the median shift carries the panel: one line per set above the
    # bars, colored by method, rather than a label per bar that would sit on its neighbour.
    for n_, s in enumerate(SETS):
        for k, (colour, miss) in enumerate(miss_by_set[s]):
            ax_c.text(n_, 0.22 + 0.085 * (len(miss_by_set[s]) - 1 - k), f"miss {miss:.0f}", ha="center", va="bottom",
                      fontsize=9.5, color=colour, weight="bold")
    ax_c.set_xticks(range(len(SETS)))
    ax_c.set_xticklabels([set_tick(s) for s in SETS], fontsize=11)
    ax_c.set_ylim(0, 1.0)
    ax_c.set_ylabel("Predicted apex inside the observed peak")
    ax_c.set_title("C. The peak window on one method's rows:\nthe apex inside the observed peak\n(apex ± half-width)",
                   loc="left", fontsize=12, weight="bold")
    ax_c.legend(handles=[Patch(fc=METHOD_COLORS[p["method_id"]], label=method_tick(p)) for p in pair]
                + [Line2D([], [], ls="", label="miss = median |apex shift| of the\nheld-out rows, in half-widths")],
                fontsize=9.5, frameon=False, loc="upper left")
    ax_c.grid(axis="y", color="0.93", lw=0.7, zorder=0)

    # ---- D: extrapolation risk, method by method --------------------------------------------------------------------
    width = 0.8 / (2 * max(len(pair), 1))
    for j, p in enumerate(pair):
        colour = METHOD_COLORS[p["method_id"]]
        for n_, s in enumerate(SETS):
            e = entry_of(s, p["method_id"])
            loco = (e or {}).get("loco", {}).get((e or {}).get("best_algorithm"), {}) if e else {}
            inter, extra = num(loco.get("q2_stratified")), num(loco.get("q2_loco"))
            x0 = n_ + (j - (len(pair) - 1) / 2) * 2 * width
            ax_d.bar(x0 - width / 2, inter, width, color=colour, edgecolor=darker(colour), lw=0.8, zorder=3)
            ax_d.bar(x0 + width / 2, extra, width, color=colour, alpha=0.45, hatch="//", edgecolor=darker(colour),
                     lw=0.8, zorder=3)
            for xb, vb in ((x0 - width / 2, inter), (x0 + width / 2, extra)):
                if np.isfinite(vb):
                    ax_d.text(xb, vb + 0.01, f"{vb:.2f}", ha="center", va="bottom", fontsize=8, color="0.2",
                              rotation=90)
    ax_d.set_xticks(range(len(SETS)))
    ax_d.set_xticklabels([set_tick(s) for s in SETS], fontsize=11)
    ax_d.axhline(0, color="0.35", lw=1.0, zorder=2)
    ax_d.set_ylim(min(0.0, ax_d.get_ylim()[0]), 1.7 * max(ax_d.get_ylim()[1], 0.1))
    ax_d.set_ylabel("Cross-validated q²")
    ax_d.set_title("D. Extrapolation risk on one method:\nwithin-cluster q² (solid) against\nleave-one-cluster-out "
                   "q² (hatched)", loc="left", fontsize=12, weight="bold")
    ax_d.legend(handles=[Patch(fc=METHOD_COLORS[p["method_id"]], label=method_tick(p)) for p in pair]
                + [Patch(fc="0.75", hatch="//", label="leave one cluster out")], loc="upper left", fontsize=9.5,
                frameon=False)
    ax_d.grid(axis="y", color="0.93", lw=0.7, zorder=0)

    # ---- E: the unmeasured library this method can reach -------------------------------------------------------------
    width = 0.8 / max(len(pair), 1)
    for j, p in enumerate(pair):
        colour = METHOD_COLORS[p["method_id"]]
        values = []
        for s in SETS:
            e = entry_of(s, p["method_id"]) or {}
            values.append(num((e.get("applicability", {}).get("prediction_group") or {}).get("fraction_inside")))
        offset = (j - (len(pair) - 1) / 2) * width
        ax_e.bar(np.arange(len(SETS)) + offset, values, width, color=colour, edgecolor=darker(colour), lw=0.8,
                 zorder=3, label=method_tick(p))
        for n_, v in enumerate(values):
            if np.isfinite(v):
                ax_e.text(n_ + offset, v + 0.015, f"{v:.0%}", ha="center", va="bottom", fontsize=9, color="0.2",
                          rotation=90)
    ax_e.set_xticks(range(len(SETS)))
    ax_e.set_xticklabels([set_tick(s) for s in SETS], fontsize=11)
    ax_e.set_ylim(0, 1.45)
    ax_e.set_ylabel("Share of library predictions inside the domain")
    ax_e.set_title(f"E. The {n_lc_library:,} unmeasured compounds\ninside this method's applicability\ndomain",
                   loc="left", fontsize=12, weight="bold")
    ax_e.legend(fontsize=9.5, frameon=False, loc="upper left")
    ax_e.grid(axis="y", color="0.93", lw=0.7, zorder=0)

    # ---- F: robustness, method by method ------------------------------------------------------------------------------
    width = 0.8 / max(len(pair), 1)
    for j, p in enumerate(pair):
        colour = METHOD_COLORS[p["method_id"]]
        offset = (j - (len(pair) - 1) / 2) * width
        for n_, s in enumerate(SETS):
            e = entry_of(s, p["method_id"]) or {}
            y_rand = e.get("y_randomization", {}) or {}
            real, scrambled = num(y_rand.get("q2")), num(y_rand.get("scrambled_max"))
            ax_f.bar(n_ + offset, real, width, color=colour, edgecolor=darker(colour), lw=0.8, zorder=3,
                     label=method_tick(p) if n_ == 0 else None)
            if np.isfinite(scrambled):
                ax_f.plot([n_ + offset - width / 2, n_ + offset + width / 2], [scrambled, scrambled], color="black",
                          lw=1.8, zorder=4)
            if np.isfinite(real):
                ax_f.text(n_ + offset, real + 0.01, f"{real:.2f}", ha="center", va="bottom", fontsize=9, color="0.2",
                          rotation=90)
    ax_f.set_xticks(range(len(SETS)))
    ax_f.set_xticklabels([set_tick(s) for s in SETS], fontsize=11)
    ax_f.axhline(0, color="0.35", lw=1.0, zorder=2)
    # Headroom for the legend: the scrambled-label line pulls the floor far below the bars, so the legend needs more
    # room above them here than in the other panels or it sits on the bar labels.
    ax_f.set_ylim(min(0.0, ax_f.get_ylim()[0]), 2.4 * max(ax_f.get_ylim()[1], 0.1))
    ax_f.set_ylabel("q² (bars: true labels;\nline: the best scrambled run)")
    ax_f.set_title("F. Robustness on one method: the real q²\nagainst the best q² reached with\nscrambled labels",
                   loc="left", fontsize=12, weight="bold")
    ax_f.legend(fontsize=9.5, frameon=False, loc="upper left")
    ax_f.grid(axis="y", color="0.93", lw=0.7, zorder=0)

    # ---- G: what the model reads differently on this method ----------------------------------------------------------
    shap_rows = q_pred["pca.shap"].astype(float)
    features = qmeta["features"]
    shap_mean = {}
    for p in pair:
        m = q_sets["pca"]["method_id"] == p["method_id"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            shap_mean[p["method_id"]] = np.nanmean(np.abs(shap_rows[m]), axis=0) if m.any() else np.full(
                len(features), np.nan)
    top = []
    for p in pair:
        v = shap_mean[p["method_id"]]
        order = np.argsort(np.where(np.isfinite(v), -v, 0.0))
        top += [int(i) for i in order[:6] if np.isfinite(v[i]) and v[i] > 0]
    seen_f, keep = set(), []
    for i in top:
        if i not in seen_f:
            seen_f.add(i)
            keep.append(i)
    keep = sorted(keep, key=lambda i: -num(shap_mean[convex["method_id"]][i]))
    ypos = np.arange(len(keep))[::-1]
    height = 0.8 / max(len(pair), 1)
    for j, p in enumerate(pair):
        colour = METHOD_COLORS[p["method_id"]]
        offset = (j - (len(pair) - 1) / 2) * height
        ax_g.barh(ypos + offset, [num(shap_mean[p["method_id"]][i]) for i in keep], height, color=colour,
                  edgecolor=darker(colour), lw=0.8, zorder=3, label=method_tick(p))
    ax_g.set_yticks(ypos)
    # The descriptor names are long: they are wrapped at the last space before 34 characters so none crosses the panel.
    ax_g.set_yticklabels([features[i] if len(features[i]) <= 34
                          else features[i][:features[i][:34].rfind(" ")] + "\n" + features[i][
                              features[i][:34].rfind(" ") + 1:] for i in keep], fontsize=9)
    ax_g.set_xlabel("Mean |SHAP| over the method's rows\n(normalized % organic, best algorithm of the method)",
                    fontsize=11)
    ax_g.set_title("G. What the model reads on each method:\nthe descriptors that move the predicted\napex most",
                   loc="left", fontsize=12, weight="bold")
    ax_g.legend(fontsize=9.5, frameon=False, loc="lower right")
    ax_g.grid(axis="x", color="0.93", lw=0.7, zorder=0)
    if not keep:
        ax_g.text(0.5, 0.5, "no SHAP rows saved for these methods", transform=ax_g.transAxes, ha="center",
                  va="center")

    fig.suptitle(f"The same study read on one method: the {convex['label']}"
                 + (f" against the {twin['label']}" if twin is not None else ""),
                 fontsize=19, weight="bold", y=0.975)
    fig.text(0.5, 0.925, f"Figure 1 pools the {n_methods} methods, which averages the gradient shape away. Here the "
             f"same measures are read on one method at a time: {convex['label']}, {convex['compounds']['train']} "
             f"train, {convex['compounds']['validation']} validation and {convex['compounds']['test']} test compounds"
             + (f",\nbeside the {twin['label']}, which shares its column, its length and its gradient time and "
                f"differs only in the shape of the gradient" if twin is not None else "")
             + ". Nothing is refitted: every panel is read from the saved predictions of the run.",
             ha="center", va="top", fontsize=12.5, color="0.25")
    rel = f"{FOLDER}/Study overview - one method, the gradient shape.png"
    fig.savefig(ROOT / rel, bbox_inches="tight")
    plt.close(fig)
    catalogue["method_overview"] = rel

(OUT / "figures_study.json").write_text(json.dumps(catalogue, indent=1, sort_keys=True))
print(f"study_figures: {len(catalogue)} figures -> {FOLDER} (figures_study.json); atlas {n_list:,} compounds, "
      f"{n_lc} LC-measured, {n_fu:,} fu-measured; coupling on {len(both)} compounds"
      + (f"; one-method overview on {convex['label']}" if convex is not None else ""))
