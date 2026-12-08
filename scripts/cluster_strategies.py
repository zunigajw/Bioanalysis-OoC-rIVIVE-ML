"""Every clustering strategy of a space, side by side on the same compounds: the figure of cluster_designs.py.

The strategies are the ones that suit each space, computed once by cluster_designs.py and read here, so the figure
and the endpoint comparison (strategy_models.py) show the same partitions. The panels run in one logical order in
every space - the plain methods first, then their permutations, then where the plain methods agree - so the eye can
read across a row and see what each combination changed:

  PCA           Ward | k-means | Ward then k-means (the design) | k-means (50 centres) then Ward | consensus
  t-SNE, UMAP   k-means | HDBSCAN | Gaussian mixture | Leiden then HDBSCAN | HDBSCAN then mixture | consensus

The first panel of every space is the plain technique applied in the ordinary way: Ward in PCA, k-means on the
embedding in a manifold space. Everything after it is a variant, and the plain panel is what says whether the
variants changed anything worth having.

Each panel reports the number of clusters its own technique chose, not one number for the space: a technique that
takes a k picks it by silhouette over cluster_designs.SELECT_K, the design keeps the k clusters.py chose for it, and
the density and graph methods take no k at all. So the panels of one figure can show four, six and eighteen
clusters, and that is the finding rather than a fault.

The direct strategy is not drawn. It is a real strategy and strategy_models.py scores it - no clustering, one model
on the whole space, the global model the others must beat (Park 2020) - but it partitions nothing, so as a panel it
is one flat colour carrying no information. Its result belongs on the endpoint figure, where it is the bar.

Colors are matched to the design's clusters by Hungarian assignment, so the same color means the same compounds
in every panel. Grey is "no cluster": HDBSCAN noise, or a compound the two methods of the consensus disagree about.
The panel count follows the strategies cluster_designs.py wrote, so adding one there adds a column here.
Deterministic: nothing is fitted here.

Input : output/clusters.safetensors (the three axes drawn, the design), output/cluster_designs.safetensors
Output: "Figures/Chemometrics/01 Cluster design/<space> - clustering strategies.png" and the key "strategies"
        ({space: path}) in output/figures_clusters.json
Usage : python scripts/cluster_strategies.py <database.db>
"""
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np   # noqa: E402
from chemometrics import CLUSTER_COLORS, SETS, STYLE, axis_labels, shared_folder   # noqa: E402
from matplotlib.colors import to_hex   # noqa: E402
from matplotlib.lines import Line2D   # noqa: E402

# The design's ten cluster colors first, so a strategy's clusters match the design's where they agree, then twenty
# more for the strategies that find more (HDBSCAN reached eighteen): a palette of ten recycled past the tenth
# cluster gave two clusters one color.
PALETTE = CLUSTER_COLORS + [c for c in (to_hex(plt.get_cmap("tab20")(i)) for i in range(20))
                            if c.upper() not in {x.upper() for x in CLUSTER_COLORS}]
from safetensors import safe_open   # noqa: E402
from safetensors.numpy import load_file   # noqa: E402

warnings.filterwarnings("ignore")
POINT = 5           # marker area (pt^2)
UNASSIGNED = "0.78"
# Not drawn: it partitions nothing, so its panel was one flat colour over every compound. See the docstring.
DIRECT = "Direct (no clustering)"
COUNT_WORD = {2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven", 8: "Eight"}
db = Path(sys.argv[1])
OUT = db.parent
ROOT = Path(__file__).resolve().parent.parent
FOLDER = shared_folder("design")
plt.rcParams.update(STYLE)

design = load_file(OUT / "clusters.safetensors")
with safe_open(OUT / "clusters.safetensors", "np") as f:
    info = json.loads(f.metadata()["info"])
strategies = load_file(OUT / "cluster_designs.safetensors")
with safe_open(OUT / "cluster_designs.safetensors", "np") as f:
    sinfo = json.loads(f.metadata()["info"])
scores = {(r["space"], r["strategy"]): r for r in sinfo["summary"]}
if not np.array_equal(strategies["compound_id"], design["compound_id"]):
    sys.exit("cluster_designs.safetensors and clusters.safetensors list different compounds: rebuild the designs")

(ROOT / FOLDER).mkdir(parents=True, exist_ok=True)
catalogue_path = OUT / "figures_clusters.json"
catalogue = json.loads(catalogue_path.read_text()) if catalogue_path.exists() else {}
catalogue["strategies"] = {}
summary = []
for s, space_name in SETS.items():
    e = design[f"{s}_coordinates"].astype(np.float64)
    k = int(info["n_clusters"][s])
    axes_names = [a.split("  |")[0] for a in axis_labels(s, info["pca_explained"])]
    names = [n for n in sinfo["strategies"][s] if n != DIRECT]
    fig, axes = plt.subplots(2, len(names), figsize=(4.6 * len(names), 9.6))
    for col, name in enumerate(names):
        lab = strategies[f"{s}::{name}"].astype(int)
        score = scores[(space_name, name)]
        unassigned = lab == 0
        for row, (i, j) in enumerate(((0, 1), (0, 2))):
            ax = axes[row, col]
            if unassigned.any():
                ax.scatter(e[unassigned, i], e[unassigned, j], s=POINT, c=UNASSIGNED, edgecolors="none", alpha=0.6,
                           zorder=2)
            for cl in sorted(set(lab[~unassigned].tolist())):
                sel = lab == cl
                ax.scatter(e[sel, i], e[sel, j], s=POINT, c=[PALETTE[(cl - 1) % len(PALETTE)]],
                           edgecolors="none", alpha=0.65, zorder=3)
            ax.set_xlabel(axes_names[i], fontsize=14)
            ax.set_ylabel(axes_names[j], fontsize=14)
            ax.tick_params(labelsize=12)
            ax.grid(color="0.93", lw=0.8, zorder=0)
            if row == 0:
                # Title on its own lines, metrics on their own: the titles of a row used to run into each other
                # because the metric line was the widest text on the figure. Each panel names how its own number of
                # clusters was arrived at, because the techniques of one figure no longer share it.
                how = score.get("k chosen by", "")
                chose = (" (k by silhouette)" if how.startswith("silhouette") else
                         " (the design's k)" if how.startswith("clusters.py") else "")
                detail = (f"{score['clusters']} clusters{chose}"
                          + (f", {score['unassigned compounds']:,} unassigned" if score["unassigned compounds"]
                             else ""))
                sil = "n/a" if score["silhouette"] is None else f"{score['silhouette']:.2f}"
                # The silhouette is computed in the embedding the strategy ran in (the space's coordinates), not
                # in the descriptor space; the design's descriptor-space validity is in clusters.xlsx.
                ax.set_title(f"{space_name} + {name}\n{detail}\nsilhouette in the embedding {sil}\nARI with the "
                             f"design {score['ARI with the design']:.2f}", fontsize=12)
    shown = max([k] + [int(strategies[f"{s}::{n}"].max()) for n in names])
    handles = [Line2D([], [], marker="o", ls="", color=PALETTE[c % len(PALETTE)], markersize=9,
                      label=f"cluster {c + 1}") for c in range(min(shown, len(PALETTE)))]
    handles.append(Line2D([], [], marker="o", ls="", color=UNASSIGNED, markersize=9,
                          label="no cluster (noise, or the two methods disagree)"))
    if shown > len(PALETTE):
        handles.append(Line2D([], [], ls="", label=f"clusters beyond {len(PALETTE)} reuse the colors"))
    legend_rows = (len(handles) + 9) // 10
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 10), frameon=False, fontsize=12,
               bbox_to_anchor=(0.5, 0.0))
    # The design's k is named, not imposed: every technique that takes a k chose its own, and the panels say which.
    fig.suptitle(f"{COUNT_WORD.get(len(names), len(names))} clustering strategies in {space_name} space on the same "
                 f"{len(e):,} compounds, each technique with the number of clusters it chose\n(the design's k is "
                 f"{k}; colors matched to the design's clusters, so one color is one set of compounds across the "
                 "panels)", fontsize=16, weight="bold")
    fig.tight_layout(rect=(0, 0.035 * legend_rows + 0.03, 1, 0.95))
    rel = f"{FOLDER}/{space_name} - clustering strategies.png"
    fig.savefig(ROOT / rel, bbox_inches="tight")
    plt.close(fig)
    catalogue["strategies"][s] = rel
    summary.append(f"{space_name}: " + "; ".join(
        f"{n} {scores[(space_name, n)]['clusters']} clusters, ARI {scores[(space_name, n)]['ARI with the design']:.2f}"
        for n in names))
catalogue_path.write_text(json.dumps(catalogue, indent=1, sort_keys=True))
print("cluster_strategies: " + " | ".join(summary) + f" -> {FOLDER}")
