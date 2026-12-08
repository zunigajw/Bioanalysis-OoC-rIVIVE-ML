"""Figures of the cluster design and of the model functions: "Figures/Chemometrics/01 Cluster design" and
"02 Model functions".

The cluster design is the same for every endpoint, so its figures are drawn once, from output/clusters.safetensors,
before any model is fitted. 300 dpi.
  01 Cluster design  Scree plot of the physicochemical properties; the loading of every property on PC1-PC3; per
                     cluster set the k-means sweep (elbow and silhouette against the number of clusters) and, for
                     the two manifolds, the BIC of the Gaussian mixture that is their design beside the silhouette
                     of that mixture read in the descriptor space; the Ward dendrogram of the PCA design; and the
                     median of every property inside each cluster, which is what tells the clusters apart. No map
                     of the design alone: the clusters under evaluation are the strategies, each drawn in its own
                     panel of the "clustering strategies" figure (cluster_strategies.py).
  02 Model functions One figure giving each step of the models as an equation, with every symbol named.

Input : output/clusters.safetensors
Output: the two folders above, and output/figures_clusters.json (read by the reports)
Usage : python scripts/chemometric_figures.py <database.db>
"""
import json
import shutil
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np   # noqa: E402
from chemometrics import (ALGORITHM_COLORS, CLUSTER_COLORS, CONTROL_COLORS, FIGURES, MAP_TITLE,  # noqa: E402
                          MATH_STYLE, SET_COLORS, SETS, STYLE, axis_labels, cluster_handles, darker, map3d,
                          shared_folder)
from matplotlib.lines import Line2D   # noqa: E402
from safetensors import safe_open   # noqa: E402
from safetensors.numpy import load_file   # noqa: E402
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage   # noqa: E402

warnings.filterwarnings("ignore")
db = Path(sys.argv[1])
OUT = db.parent
ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / FIGURES
DESIGN, FUNCTIONS = shared_folder("design"), shared_folder("functions")   # relative to the project folder
# Slide-ready: the properties-by-cluster profile takes as many columns as it needs to come out at least as wide as it
# is tall, whatever the size of the clustering block (read from the metadata, never assumed).
PROFILE_PANEL_W, PROFILE_PANEL_H = 4.4, 2.9   # inches per panel
PROFILE_TITLE_H = 0.6                         # inches the suptitle adds above the grid
PROFILE_MIN_COLUMNS = 3                       # never fewer columns than the old fixed layout had
plt.rcParams.update(STYLE)

design = load_file(OUT / "clusters.safetensors")
with safe_open(OUT / "clusters.safetensors", "np") as f:
    info = json.loads(f.metadata()["info"])
properties, labels = info["properties"], info["property_labels"]
k_of, ks = info["n_clusters"], info["kmeans"]["k"]
# Which clustering is each set's design: Ward then k-means in the linear PCA space, the Gaussian mixture (k by BIC)
# on the two manifolds, whose coordinates are not Euclidean measurements of anything. A clusters.safetensors written
# before the manifolds had their own design reads Ward then k-means for every set.
clustering_of = info.get("clustering_of", {s: "Ward then k-means" for s in SETS})
mixture_sets = [s for s in SETS if "mixture" in clustering_of.get(s, "").lower()]
alternative = info.get("alternative_clustering", {})
# Plain z-scores of the raw properties (not the block-scaled matrix the spaces were built on), so the profile bars
# read in standard deviations of each property.
_raw = design["properties_raw"].astype(np.float64)
_sd = np.where(_raw.std(axis=0) > 0, _raw.std(axis=0), 1.0)
z = np.clip((_raw - _raw.mean(axis=0)) / _sd, -info.get("clip_sd", 3.0), info.get("clip_sd", 3.0))
for folder in (DESIGN, FUNCTIONS):
    if (ROOT / folder).exists():
        shutil.rmtree(ROOT / folder)
    (ROOT / folder).mkdir(parents=True)
catalogue = {"clusters": {}, "design": {}}


def save(fig, folder, name):
    rel = f"{folder}/{name}.png"
    fig.savefig(ROOT / rel, bbox_inches="tight")
    plt.close(fig)
    return rel


# ---- scree plot and loadings: what the properties do --------------------------------------------------------------
scree = np.array(info["pca_scree"])
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
n = np.arange(1, len(scree) + 1)
axes[0].bar(n, 100 * scree, color="#5B7FA6", edgecolor=darker("#5B7FA6"), linewidth=1.0, zorder=3)
axes[0].plot(n, 100 * np.cumsum(scree), color="#C62828", lw=2.0, marker="o", ms=5, zorder=4,
             label="Cumulative")
kept = int(info.get("pca_components", 3))   # every component carrying the variance target, not a fixed three
axes[0].axvline(kept + 0.5, color="0.35", ls="--", lw=1.2, zorder=2)
# The note sits inside the panel, its right edge on the axis edge, below the cumulative curve and above the bars;
# anchored on the right it cannot run into the loadings panel.
axes[0].annotate(f"PC1-PC{kept} used\nfor the clusters\n({100 * scree[:kept].sum():.0f}% of the variance)",
                 xy=(kept + 0.5, 95), xytext=(len(scree) + 0.4, 52), fontsize=12, ha="right", va="center",
                 arrowprops=dict(arrowstyle="->", color="0.35", lw=1.0, shrinkB=4))
axes[0].set(xlabel="Principal component", ylabel="Variance explained (%)",
            title="Scree plot of the physicochemical properties", xticks=n, xlim=(0.3, len(scree) + 0.7))
axes[0].legend(frameon=False, loc="upper left")
order = np.argsort(-np.abs([info["pca_loadings"]["PC1"][p] for p in properties]))
y = np.arange(len(properties))[::-1]
width = 0.26
for i, (pc, color) in enumerate(zip(("PC1", "PC2", "PC3"), ("#0D47A1", "#E65100", "#2E7D32"))):
    axes[1].barh(y + (1 - i) * width, [info["pca_loadings"][pc][properties[j]] for j in order], width,
                 color=color, edgecolor=darker(color), linewidth=0.8, label=pc, zorder=3)
axes[1].axvline(0, color="0.35", lw=1.0, zorder=2)
axes[1].set_yticks(y)
axes[1].set_yticklabels([labels[properties[j]] for j in order], fontsize=12)
axes[1].set(xlabel="Loading", title="How each property loads on the components")
axes[1].legend(frameon=False, loc="lower right")
for ax in axes:
    ax.grid(axis="x" if ax is axes[1] else "y", color="0.92", lw=0.8, zorder=0)
fig.tight_layout()
catalogue["design"]["scree"] = save(fig, DESIGN, "Scree plot and property loadings")

# ---- per cluster set: how k was chosen, the dendrogram of the Ward design, the property profile --------------------
for s in SETS:
    k = k_of[s]
    inertia = np.array(info["kmeans"]["inertia"][s])
    sil = np.array([np.nan if v is None else v for v in info["kmeans"]["silhouette"][s]])
    color = SET_COLORS[s]
    gmm = alternative.get(s, {}).get("gmm", {}) if s in mixture_sets else {}
    # The manifolds get a third panel: the BIC that chose their k, and the silhouette of the mixture read in the
    # descriptor space (where the chemistry is) rather than on the embedding, which stretches and compresses
    # distances to keep neighbourhoods and would otherwise flatter its own clusters.
    fig, axes = plt.subplots(1, 3 if gmm else 2, figsize=(17 if gmm else 10.5, 4.2))
    axes[0].plot(ks, inertia / inertia[0], color=color, lw=2.4, zorder=2)
    axes[0].scatter(ks, inertia / inertia[0], s=60, c=[color], edgecolors=[darker(color)], linewidths=0.9, zorder=3)
    if k in ks:
        axes[0].plot(k, inertia[ks.index(k)] / inertia[0], "o", ms=16, mfc="none", mec="black", mew=2, zorder=5)
    axes[0].set(xlabel="Number of clusters k", ylabel="Inertia / inertia at k = 1",
                title="Elbow of the k-means sweep" + ("\n(kept beside the design)" if gmm else "\n(the design)"))
    axes[1].plot(ks, sil, color=color, lw=2.4, zorder=2)
    axes[1].scatter(ks, sil, s=60, c=[color], marker="s", edgecolors=[darker(color)], linewidths=0.9, zorder=3)
    axes[1].axvline(k, color="black", lw=1.4, ls="--")
    axes[1].set(xlabel="Number of clusters k", ylabel="Silhouette in the embedding",
                title="Silhouette of the k-means sweep\n(dashed: the k used)")
    if gmm:
        bic_k = sorted(int(n) for n in gmm["bic_curve"])
        bic = np.array([gmm["bic_curve"][str(n)] for n in bic_k])
        ax = axes[2]
        ax.plot(bic_k, bic / 1e3, color=color, lw=2.4, zorder=2)
        ax.scatter(bic_k, bic / 1e3, s=60, c=[color], marker="D", edgecolors=[darker(color)], linewidths=0.9,
                   zorder=3)
        ax.plot(k, bic[bic_k.index(k)] / 1e3, "o", ms=16, mfc="none", mec="black", mew=2, zorder=5)
        # Three short title lines: a long one crossed the y-labels on both sides of this panel.
        ax.set(xlabel="Number of components k", ylabel="BIC (thousands; lower is better)",
               title="Gaussian mixture: BIC (the design)\ndashed, right axis: silhouette\nin the descriptor space")
        curve = gmm.get("silhouette_original_space_curve")
        if curve:
            twin = ax.twinx()
            twin.plot(bic_k, [curve[str(n)] for n in bic_k], color="0.3", lw=1.6, ls="--", marker="s", ms=5,
                      zorder=2)
            twin.set_ylabel("Silhouette, descriptor space", color="0.3")
            twin.spines["right"].set_visible(True)
            twin.tick_params(axis="y", colors="0.3")
    for ax in axes:
        ax.grid(color="0.92", lw=0.8, zorder=0)
    fig.suptitle(f"{SETS[s]} clusters (k = {k}): {clustering_of[s]}", fontsize=16, weight="bold")
    fig.subplots_adjust(left=0.06, right=0.95 if gmm else 0.98, bottom=0.17, top=0.76, wspace=0.4)
    elbow = save(fig, DESIGN, f"{SETS[s]} - elbow and silhouette" + (" and BIC" if gmm else ""))

    # No map of the design alone: the clusters under evaluation are the strategies, each drawn in its own panel of
    # the "clustering strategies" figure (cluster_strategies.py), so one more map of one of them would only repeat it.
    # The dendrogram is the Ward tree, which is the design only in the PCA space: on a manifold the design is the
    # mixture and a Ward tree of its coordinates would describe a clustering that was not used.
    xyz, cl = design[f"{s}_coordinates"], design[f"{s}_cluster"]
    tree_path = None
    if s not in mixture_sets:
        tree = linkage(xyz.astype(np.float64), "ward")
        ward = fcluster(tree, k, criterion="maxclust")
        color_of = {w: CLUSTER_COLORS[int(np.bincount(cl[ward == w]).argmax()) - 1] for w in np.unique(ward)}
        n_leaves = len(ward)
        node = list(ward) + [0] * (n_leaves - 1)
        for i, (a, b, _, _) in enumerate(tree):
            node[n_leaves + i] = node[int(a)] if node[int(a)] == node[int(b)] else 0
        fig, ax = plt.subplots(figsize=(10, 5.2))
        dendrogram(tree, no_labels=True, ax=ax, link_color_func=lambda i: color_of[node[i]] if node[i] else "0.55")
        ax.axhline((tree[-k, 2] + tree[-k + 1, 2]) / 2, color="0.25", ls="--", lw=1.2)
        ax.set(title=f"Hierarchical clustering dendrogram ({SETS[s]}, Ward), cut at k = {k}", xlabel="Compounds",
               ylabel="Ward linkage distance")
        ax.legend(handles=cluster_handles(range(1, k + 1)), loc="upper right", frameon=False)
        fig.tight_layout()
        tree_path = save(fig, DESIGN, f"{SETS[s]} - dendrogram")

    # What tells the clusters apart: the median of every property inside each cluster, in standardized units.
    ncol = next(c for c in range(min(PROFILE_MIN_COLUMNS, len(properties)), len(properties) + 1)
                if PROFILE_PANEL_W * c >= PROFILE_PANEL_H * np.ceil(len(properties) / c) + PROFILE_TITLE_H)
    nrow = int(np.ceil(len(properties) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(PROFILE_PANEL_W * ncol, PROFILE_PANEL_H * nrow), squeeze=False)
    for ax in axs.ravel()[len(properties):]:
        ax.axis("off")
    for ax, p in zip(axs.ravel(), properties):
        j = properties.index(p)
        for c in range(1, k + 1):
            v = z[cl == c, j]
            if not len(v):   # a cluster can lose every compound to the group-majority rule of clusters.py
                continue
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            ax.bar(c, med, 0.62, color=CLUSTER_COLORS[c - 1], edgecolor=darker(CLUSTER_COLORS[c - 1]),
                   linewidth=0.9, zorder=3)
            ax.plot([c, c], [q1, q3], color=darker(CLUSTER_COLORS[c - 1], 0.45), lw=1.6, zorder=4)
        ax.axhline(0, color="0.35", lw=1.0, zorder=2)
        ax.set_title(labels[p], fontsize=14)
        ax.set_xticks(range(1, k + 1))
        ax.set_xlabel("Cluster")
        ax.set_ylabel("Standardized value")
        ax.grid(axis="y", color="0.92", lw=0.8, zorder=0)
    fig.suptitle(f"What tells the {SETS[s]} clusters apart: median of each property, bars span the quartiles",
                 fontsize=16, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    profile = save(fig, DESIGN, f"{SETS[s]} - properties by cluster")
    catalogue["clusters"][s] = {"elbow": elbow, "profile": profile, "clustering": clustering_of[s],
                                **({"dendrogram": tree_path} if tree_path else {})}

# ---- 02 Model functions: every step as an equation ----------------------------------------------------------------
EQUATIONS = [
    ("Standardize every feature", "#4A4A4A",
     r"$z_{ij} \; = \; \dfrac{x_{ij} \, - \, \bar{x}_j}{s_j}$",
     "$x_{ij}$ feature $j$ of compound $i$;  $\\bar{x}_j$ and $s_j$ its mean and standard deviation over the\n"
     "train compounds. Every feature then has mean 0 and standard deviation 1, so none dominates\n"
     "because of its unit."),
    ("What is predicted", "#4A4A4A",
     r"$y \; = \; \dfrac{\varphi_{out} - \varphi_{initial}}{\varphi_{final} - \varphi_{initial}}$"
     "\n" r"$y \; = \; \log_{10} f_u \,, \qquad f_u = 1 - \mathrm{PPB}/100$",
     "Retention: the organic fraction at the column outlet when the peak apexes, as a fraction of\n"
     "the gradient ($0$ = initial, $1$ = final composition).  Protein binding: the base-ten logarithm of\n"
     "the fraction unbound, $f_u$, converted from the percent bound, PPB."),
    ("MLR  -  linear regression on principal components", ALGORITHM_COLORS["MLR"],
     r"$\hat{y} \; = \; b_0 \, + \, \sum_{k=1}^{K} b_k \, t_k \,, \qquad t_k \; = \; \sum_j z_j \, p_{jk}$",
     "$t_k$ the $k$-th principal component of the standardized features, $p_{jk}$ its loading on feature $j$;\n"
     "$K$ the fewest components holding 95% of the variance, at most 15.  $b_k$ by least squares.\n"
     "The components are uncorrelated, which is what lets a linear fit use 175 features at once."),
    ("PLSR  -  partial least squares regression", ALGORITHM_COLORS["PLSR"],
     r"$Z \; = \; T P^{\top} + E \,, \qquad y \; = \; T q + f$"
     "\n" r"$T \; = \; Z W \quad$ chosen to maximize $\quad \mathrm{cov}(T, y)$",
     "$Z$ the standardized features, $T$ the components, $P$ and $q$ their loadings on the features and\n"
     "on the target, $E$ and $f$ what is left over.  Unlike MLR the components are built to covary\n"
     "with the target, so fewer of them are needed."),
    ("SVR  -  support vector regression, radial basis kernel", ALGORITHM_COLORS["SVR"],
     r"$\hat{y}(z) \; = \; \sum_{i=1}^{n} (\alpha_i - \alpha_i^{*}) \, K(z_i, z) \; + \; b$"
     "\n" r"$K(z_i, z) \; = \; \exp \! \left( -\gamma \, \| z_i - z \|^{2} \right)$",
     "A prediction is a weighted sum over the train compounds, each weighted by how close it is to\n"
     "the new compound. $K$ falls off with distance, at a rate set by $\\gamma$.  Only compounds with\n"
     "$\\alpha_i \\neq \\alpha_i^{*}$ (the support vectors) count; $C$ sets how much error is tolerated."),
    ("RF  -  random forest", ALGORITHM_COLORS["RF"],
     r"$\hat{y}(z) \; = \; \dfrac{1}{B} \sum_{b=1}^{B} T_b(z) \,, \qquad B = 300$",
     "$T_b$ one regression tree, grown on a bootstrap sample of the train compounds and allowed to\n"
     "split on a random share of the features at each node.  Averaging $B$ such trees cancels the\n"
     "variance of any single one."),
    # The two algorithms fitted beside the four of his methodology (chemometrics.EXTRA_ALGORITHMS) and their
    # consensus: they appear in the grid, the metrics and the comparison figures, so the reader needs their
    # functions here too.
    ("GBM  -  gradient-boosted trees", ALGORITHM_COLORS["GBM"],
     r"$\hat{y}(z) \; = \; \bar{y} \, + \, \nu \sum_{m=1}^{M} h_m(z) \,, \qquad M = 300$",
     "$h_m$ one shallow regression tree, fitted to the residuals the $m - 1$ trees before it left behind,\n"
     "each scaled by the learning rate $\\nu$.  Where the forest averages independent trees, boosting\n"
     "adds corrections in sequence, so it fits sharper features and relies on $\\nu$ and $M$ for restraint."),
    ("Symbolic Regression  -  sparse quadratic response surface", ALGORITHM_COLORS["Symbolic Regression"],
     r"$\hat{y} \; = \; b_0 \, + \, \sum_i b_i z_i \, + \, \sum_i b_{ii} z_i^{2} \, + \, \sum_{i<j} b_{ij} z_i z_j$",
     "The one model that can be written down.  Terms enter along a LASSO path, cut at a term count\n"
     "chosen by the same cross-validation as every other setting; the survivors are refitted by least\n"
     "squares, and a square or product always brings its linear terms with it (weak heredity)."),
    ("Consensus  -  the algorithms stacked by non-negative least squares", "#4A4A4A",
     r"$\hat{y}_{cons} \; = \; \sum_{a=1}^{A} w_a \, \hat{y}_a \,, \qquad w \; = \; \arg\min_{w \, \geq \, 0} \| y - "
     r"\hat{Y}_{oof} \, w \|^{2} \,, \qquad \sum_a w_a = 1$",
     "The weights are fitted on the out-of-fold predictions of the train rows alone, so the validation\n"
     "and the test rows choose nothing; held at or above zero, a member that only adds noise is\n"
     "weighted out rather than subtracted (Tropsha 2010; Gramatica 2020)."),
    ("95% prediction interval  -  split conformal", "#4A4A4A",
     r"$\hat{y} \, \pm \, q \,, \qquad q \; = \; Q_{0.95} \! \left( | y_i - \hat{y}_i | \right)_{i \, \in \, "
     r"\mathrm{validation}}$",
     "$q$ the 95th percentile of the absolute errors the model made on the validation compounds,\n"
     "which it never saw while fitting.  Coverage is then counted on the test compounds: the share\n"
     "that fall inside the interval should be about 95%."),
    ("Controls", CONTROL_COLORS["five properties"],
     r"$\hat{y} \; = \; \mathrm{median}(y_{\mathrm{train}}) \qquad \mathrm{and} \qquad \hat{y} \; = \; b_0 + "
     r"\sum_{m=1}^{5} b_m z_m$",
     "Negative: the train median, which uses nothing about the compound; and the five-property fit\n"
     "on shuffled labels.  Positive: the same five-property fit on the true labels (log $P$, weight,\n"
     "rotatable bonds, aromatic rings, polar surface area).  A model must beat all three."),
]
plt.rcParams.update(MATH_STYLE)   # STIX: the maths is set as a textbook sets it, not as code
# Laid out in inches from the height each panel actually needs, so a two-line equation never runs into its note. The
# panels run down two columns of COLUMN_W inches (the first half on the left, the rest on the right) rather than one
# tall stack: the figure goes straight onto a slide, so it must be wider than it is tall.
TITLE_H, EQUATION_H, AFTER_EQUATION, NOTE_H, PANEL_GAP, HEADER = 0.34, 0.52, 0.16, 0.21, 0.40, 0.95
COLUMN_W, COLUMNS = 9.6, 2   # inches per column (the notes are wrapped for this width), number of columns
heights = [TITLE_H + EQUATION_H * (e.count("\n") + 1) + AFTER_EQUATION + NOTE_H * (n.count("\n") + 1) + PANEL_GAP
           for _, _, e, n in EQUATIONS]
per_column = int(np.ceil(len(EQUATIONS) / COLUMNS))
columns = [list(range(start, min(start + per_column, len(EQUATIONS))))
           for start in range(0, len(EQUATIONS), per_column)]
total = HEADER + max(sum(heights[i] for i in col) for col in columns)
fig = plt.figure(figsize=(COLUMN_W * len(columns), total))


def at(inches):
    return 1 - inches / total


def across(c, fraction):
    """Figure x of a position given as a fraction of column c's width."""
    return (c + fraction) / len(columns)


fig.suptitle("The functions the models are built from", fontsize=18, weight="bold", y=at(0.42))
for c, col in enumerate(columns):
    cursor = HEADER
    for i in col:
        title, color, equation, note = EQUATIONS[i]
        fig.text(across(c, 0.035), at(cursor), f"{chr(65 + i)}.  {title}", fontsize=13.5, weight="bold", color=color,
                 va="top")
        cursor += TITLE_H
        fig.text(across(c, 0.5), at(cursor), equation, fontsize=16.5, ha="center", va="top", color="black",
                 linespacing=1.9)
        cursor += EQUATION_H * (equation.count("\n") + 1) + AFTER_EQUATION
        fig.text(across(c, 0.075), at(cursor), note, fontsize=13, va="top", color="#262626", linespacing=1.6)
        cursor += NOTE_H * (note.count("\n") + 1) + PANEL_GAP
        if i != col[-1]:
            y = at(cursor - PANEL_GAP / 2)
            fig.add_artist(Line2D([across(c, 0.035), across(c, 0.965)], [y, y], color="0.86", lw=0.9))
    if c:   # a rule between the columns, from under the heading to the foot of the page
        fig.add_artist(Line2D([across(c, 0), across(c, 0)], [0.02, at(HEADER - 0.25)], color="0.86", lw=0.9))
fig.savefig(ROOT / f"{FUNCTIONS}/Model functions.png", bbox_inches="tight", dpi=300)
plt.close(fig)
catalogue["functions"] = f"{FUNCTIONS}/Model functions.png"

(OUT / "figures_clusters.json").write_text(json.dumps(catalogue, indent=1, sort_keys=True))
print(f"chemometric_figures: {len(list((ROOT / DESIGN).glob('*.png')))} cluster design figures and the model "
      f"functions figure -> {DESIGN}, {FUNCTIONS}, figures_clusters.json")
