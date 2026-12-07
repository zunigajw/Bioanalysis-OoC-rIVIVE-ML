"""Post-hoc alignment of the cluster design with the endpoints it never saw: how much of each endpoint the clusters
explain, and how consistent an endpoint is between nearest neighbours in each space. The design is unsupervised;
this script only measures, afterwards, whether grouping by mechanism grouped by activity.

  eta-squared   The share of an endpoint's variance that lies between clusters (one-way ANOVA effect size), per
                cluster set, for log10 fu and for the retention time on each reversed-phase method.
  kNN           Nearest-neighbour endpoint consistency: the Spearman correlation between a compound's endpoint and
                the mean endpoint of its K nearest neighbours in the 3D space (PCA, t-SNE or UMAP coordinates),
                over the compounds that have the endpoint. 1 = neighbours share the endpoint, 0 = no relation.
  silhouette    Of the clusters in their own space.

Input : output/clusters.safetensors; the database (lc_peaks, lc_methods, lc_columns, chembl_adme)
Output: "Figures/Chemometrics/01 Cluster design/Cluster alignment with the endpoints.png" and the keys
        "alignment" and "alignment_table" in output/figures_clusters.json
Usage : python scripts/cluster_alignment.py <database.db>
"""
import json
import sqlite3
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np   # noqa: E402
import pandas as pd   # noqa: E402
from chemometrics import SETS, STYLE, method_labels, shared_folder   # noqa: E402
from safetensors import safe_open   # noqa: E402
from safetensors.numpy import load_file   # noqa: E402
from scipy.stats import spearmanr   # noqa: E402
from sklearn.metrics import silhouette_score   # noqa: E402
from sklearn.neighbors import NearestNeighbors   # noqa: E402

warnings.filterwarnings("ignore")
K = 10              # nearest neighbours
MIN_N = 30          # an endpoint with fewer compounds is not scored
SET_SHADES = {"pca": "#0D47A1", "tsne": "#C62828", "umap": "#2E7D32", "tanimoto": "#B8860B"}
db = Path(sys.argv[1])
OUT = db.parent
ROOT = Path(__file__).resolve().parent.parent
FOLDER = shared_folder("design")
plt.rcParams.update(STYLE)

design = load_file(OUT / "clusters.safetensors")
with safe_open(OUT / "clusters.safetensors", "np") as f:
    info = json.loads(f.metadata()["info"])
ids = design["compound_id"]

con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
methods = pd.read_sql("SELECT m.method_id, m.gradient_table, m.gradient_end_min, m.flow_ml_min, m.gradient_curve, "
                      "m.initial_hold_min, c.stationary_phase, c.length_mm FROM lc_methods m "
                      "JOIN lc_columns c USING (column_id) WHERE m.reversed_phase = 1 ORDER BY m.method_id",
                      con).set_index("method_id")
peaks = pd.read_sql("SELECT compound_id, method_id, rt_min FROM lc_peaks WHERE left_out IS NULL "
                    "AND compound_id IS NOT NULL ORDER BY compound_id, method_id", con)
binding = pd.read_sql("SELECT compound_id, parameter, value, units FROM chembl_adme "
                      "WHERE parameter IN ('Fu','PPB') AND system IN ('in vitro','unspecified') "
                      "AND (relation IS NULL OR relation = '=') AND value IS NOT NULL ORDER BY compound_id", con)
con.close()

labels = method_labels(methods)
rt = peaks.groupby(["compound_id", "method_id"]).rt_min.median().unstack()
fu = pd.Series(np.nan, index=binding.index)
no_unit = binding.units.isna() | binding.units.isin(["", "no units"])
fu[(binding.parameter == "Fu") & no_unit] = binding.value[(binding.parameter == "Fu") & no_unit]
fu[(binding.parameter == "Fu") & (binding.units == "%")] = \
    binding.value[(binding.parameter == "Fu") & (binding.units == "%")] / 100
fu[(binding.parameter == "PPB") & (binding.units == "%")] = \
    1 - binding.value[(binding.parameter == "PPB") & (binding.units == "%")] / 100
binding = binding.assign(fu=fu)
binding = binding[binding.fu.between(0, 1)]
log_fu = np.log10(binding.groupby("compound_id").fu.median().clip(lower=1e-4))
endpoints = {"log10 fu (plasma)": log_fu}
endpoints.update({f"RT {labels[m]}": rt[m] for m in rt.columns if m in labels})


def eta_squared(values, groups):
    grand = values.mean()
    between = sum(((values[groups == g].mean() - grand) ** 2) * (groups == g).sum() for g in np.unique(groups))
    total = ((values - grand) ** 2).sum()
    return float(between / total) if total > 0 else float("nan")


def knn_consistency(coords, values):
    nn = NearestNeighbors(n_neighbors=min(K + 1, len(values))).fit(coords)
    _, idx = nn.kneighbors(coords)
    neighbours = values[idx[:, 1:]].mean(axis=1)
    return float(spearmanr(values, neighbours).statistic)


rows = []
for s in SETS:
    coords = design[f"{s}_coordinates"].astype(np.float64)
    cl = design[f"{s}_cluster"].astype(int)
    sil = float(silhouette_score(coords, cl))
    for name, series in endpoints.items():
        v = series.reindex(ids)
        mask = v.notna().to_numpy()
        if mask.sum() < MIN_N:
            continue
        vals = v.to_numpy(dtype=float)[mask]
        rows.append({"set": SETS[s], "endpoint": name, "compounds": int(mask.sum()),
                     "eta_squared": eta_squared(vals, cl[mask]), "knn_consistency": knn_consistency(coords[mask], vals),
                     "silhouette": sil})
table = pd.DataFrame(rows)

# ---- the figure: landscape, two panels (eta-squared, kNN consistency), endpoints along x, one bar per set ----------
names = list(dict.fromkeys(table.endpoint))
fig, axes = plt.subplots(1, 2, figsize=(19, 7.8))


def tick(name):
    """One line per factor of the method label, so neighbouring labels never run into each other."""
    if not name.startswith("RT "):
        return name
    return "RT\n" + "\n".join(part.strip() for part in name[3:].split(","))
width = 0.8 / len(SETS)
x = np.arange(len(names))
for ax, metric, title in zip(axes, ("eta_squared", "knn_consistency"),
                             ("Share of the endpoint's variance between clusters (eta-squared)",
                              f"Nearest-neighbour consistency (Spearman r with the mean of {K} neighbours)")):
    for i, s in enumerate(SETS):
        part = table[table.set == SETS[s]].set_index("endpoint").reindex(names)
        ax.bar(x + (i - (len(SETS) - 1) / 2) * width, part[metric].to_numpy(), width, color=SET_SHADES[s],
               label=f"{SETS[s]} (silhouette in the embedding {part.silhouette.iloc[0]:.2f})", zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([tick(n) for n in names], fontsize=12, linespacing=1.15)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1)
    ax.set_ylabel({"eta_squared": "Eta-squared", "knn_consistency": "kNN consistency (Spearman r)"}[metric])
    ax.set_title(title, fontsize=14)
    ax.grid(axis="y", color="0.93", lw=0.8, zorder=0)
axes[0].legend(frameon=False, fontsize=12, loc="upper right")
fig.suptitle("How well the unsupervised clusters follow the endpoints they never saw", fontsize=16, weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.95))
(ROOT / FOLDER).mkdir(parents=True, exist_ok=True)
rel = f"{FOLDER}/Cluster alignment with the endpoints.png"
fig.savefig(ROOT / rel, bbox_inches="tight")
plt.close(fig)

catalogue_path = OUT / "figures_clusters.json"
catalogue = json.loads(catalogue_path.read_text()) if catalogue_path.exists() else {}
catalogue["alignment"] = rel
catalogue["alignment_table"] = [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows]
catalogue_path.write_text(json.dumps(catalogue, indent=1, sort_keys=True))
pd.set_option("display.width", 200)
print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print(f"cluster_alignment: {len(names)} endpoints x {len(SETS)} sets -> {rel}")
