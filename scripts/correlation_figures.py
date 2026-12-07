"""The correlation section: "Figures/Chemometrics/03 Correlation".

How the properties relate to each endpoint, and how the endpoints relate to each other. The figures carry no
interpretation; they are what the interpretation is read from.

  Heatmap   Retention on each reversed-phase method, protein binding, and the key properties (the physicochemical
            set and the clustering block), every pair against every pair. Pearson r on the compounds that have both
            of the pair (the count is printed with the figure, because retention and binding overlap on few
            compounds). This is the only heatmap in the project.
  Scatter   Every property against each endpoint, colored by cluster, with the rank correlation and the number of
            compounds in the panel: one figure per property group (physicochemical, ionization, conformer shape) and
            one for the structural counts, so no panel is smaller than a slide can show.
  Bars      The signed rank correlation of every property and count with each endpoint, side by side, so the two
            endpoints can be compared property by property.

The properties are the registry's (chemometrics.PROPERTIES: the RDKit physicochemical set, the ionization state at
blood pH and in the mobile phase, the conformer shape and its spread); the structural counts (chemometrics.STRUCTURAL)
are drawn in their own group, because they say what a molecule is built of rather than a property it has.

Input : the database (rdkit_descriptors, lc_peaks, lc_methods, lc_columns, chembl_adme), output/clusters.safetensors,
        output/ionization.safetensors
Output: "Figures/Chemometrics/03 Correlation" and output/figures_correlation.json
Usage : python scripts/correlation_figures.py <database.db>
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
import pandas as pd   # noqa: E402
from chemometrics import (CLUSTER_COLORS, FLEX_4D, IONIZATION, PHYSICOCHEMICAL, SETS, SHAPE_3D, STRUCTURAL,  # noqa: E402
                          STYLE, darker, label, method_labels, shared_folder)
from matplotlib.colors import LinearSegmentedColormap, Normalize   # noqa: E402
from models import database   # noqa: E402
from safetensors import safe_open   # noqa: E402
from safetensors.numpy import load_file   # noqa: E402
from scipy.cluster.hierarchy import leaves_list, linkage   # noqa: E402
from scipy.spatial.distance import squareform   # noqa: E402
from scipy.stats import spearmanr   # noqa: E402

warnings.filterwarnings("ignore")
# The groups the scatter figures are drawn in. The ionization indicators (anion / cation / zwitterion / uncharged at
# pH 7.4) are 0 or 1 and have no scatter; they stay in the bars.
GROUPS = {"physicochemical properties": list(PHYSICOCHEMICAL),
          "ionization properties": [k for k in IONIZATION if not k.startswith("Is ")],
          "conformer shape and its spread": list(SHAPE_3D) + list(FLEX_4D),
          "structural counts": list(STRUCTURAL)}
INDICATORS = [k for k in IONIZATION if k.startswith("Is ")]
SCATTER_SET = "pca"        # the cluster set whose colors the scatter panels carry
MIN_PAIR = 10              # a correlation is left blank below this many compounds
BINDING = "Protein binding (% bound)"
db = Path(sys.argv[1])
OUT = db.parent
ROOT = Path(__file__).resolve().parent.parent
FOLDER = shared_folder("correlation")
plt.rcParams.update(STYLE)

design = load_file(OUT / "clusters.safetensors")
with safe_open(OUT / "clusters.safetensors", "np") as f:
    dinfo = json.loads(f.metadata()["info"])
ids = design["compound_id"]
cluster = pd.Series(design[f"{SCATTER_SET}_cluster"], index=ids)
ion = load_file(OUT / "ionization.safetensors")
with safe_open(OUT / "ionization.safetensors", "np") as f:
    ion_features = json.loads(f.metadata()["info"])["features"]
ionization = pd.DataFrame(ion["features"], index=ion["compound_id"], columns=ion_features)

with database(db) as con:
    descriptors = pd.read_sql("SELECT compound_id, descriptor, value FROM rdkit_descriptors ORDER BY compound_id, "
                              "descriptor", con).pivot(index="compound_id", columns="descriptor", values="value")
    methods = pd.read_sql("SELECT m.method_id, m.method, m.gradient_table, m.gradient_end_min, m.flow_ml_min, "
                          "m.gradient_curve, m.initial_hold_min, c.stationary_phase, c.length_mm "
                          "FROM lc_methods m JOIN lc_columns c USING (column_id) "
                          "WHERE m.reversed_phase = 1 ORDER BY m.method_id", con).set_index("method_id")
    peaks = pd.read_sql("SELECT compound_id, method_id, rt_min FROM lc_peaks WHERE left_out IS NULL "
                        "AND compound_id IS NOT NULL ORDER BY compound_id, method_id", con)
    binding = pd.read_sql("SELECT compound_id, parameter, value, units FROM chembl_adme "
                          "WHERE parameter IN ('Fu','PPB') AND system IN ('in vitro','unspecified') "
                          "AND (relation IS NULL OR relation = '=') AND value IS NOT NULL ORDER BY compound_id", con)

# ---- the table every figure is read from: one row per compound -----------------------------------------------------
short = {m: f"RT {name}" for m, name in method_labels(methods).items()}   # "RT BiP 150 mm, 20 min"
rt = peaks.groupby(["compound_id", "method_id"]).rt_min.median().unstack()
rt = rt.reindex(columns=sorted(short)).rename(columns=short)

fu = pd.Series(np.nan, index=binding.index)
no_unit = binding.units.isna() | binding.units.isin(["", "no units"])
fu[(binding.parameter == "Fu") & no_unit] = binding.value[(binding.parameter == "Fu") & no_unit]
fu[(binding.parameter == "Fu") & (binding.units == "%")] = \
    binding.value[(binding.parameter == "Fu") & (binding.units == "%")] / 100
fu[(binding.parameter == "PPB") & (binding.units == "%")] = \
    1 - binding.value[(binding.parameter == "PPB") & (binding.units == "%")] / 100
binding = binding.assign(fu=fu)
binding = binding[binding.fu.between(0, 1)]
bound = (100 * (1 - binding.groupby("compound_id").fu.median())).rename(BINDING)

# Every property and count, by its readable name: the RDKit ones from the descriptor table, the ionization ones from
# ionization.py's file. A name the tables do not carry (a descriptor the build left out) is dropped, not invented.
source = descriptors.join(ionization, how="outer")
present = [k for group in GROUPS.values() for k in group if k in source.columns] + \
          [k for k in INDICATORS if k in source.columns]
props = source.reindex(columns=present).rename(columns={k: label(k) for k in present})
GROUP_COLUMNS = {g: [label(k) for k in keys if k in source.columns] for g, keys in GROUPS.items()}
property_columns = [c for cols in GROUP_COLUMNS.values() for c in cols] + [label(k) for k in INDICATORS
                                                                            if k in source.columns]
table = pd.concat([rt, bound, props], axis=1).reindex(index=ids)
table = table.replace([np.inf, -np.inf], np.nan)
rt_columns = list(rt.columns)
endpoints = rt_columns + [BINDING]

if (ROOT / FOLDER).exists():
    shutil.rmtree(ROOT / FOLDER)
(ROOT / FOLDER).mkdir(parents=True)
catalogue = {}


def save(fig, name):
    rel = f"{FOLDER}/{name}.png"
    fig.savefig(ROOT / rel, bbox_inches="tight")
    plt.close(fig)
    return rel


def rank_correlation(p, column):
    """Spearman's rank correlation of a property with an endpoint on the compounds carrying both, or NaN."""
    both = table[[p, column]].dropna()
    if len(both) >= MIN_PAIR and both[p].std() > 0 and both[column].std() > 0:
        return float(spearmanr(both[p], both[column]).statistic), len(both)
    return np.nan, len(both)


# ---- the heatmap ---------------------------------------------------------------------------------------------------
# The physicochemical set (less the two surface/volume terms, which track molecular weight almost exactly) and the
# clustering block, so the heatmap stays readable: every other property is in the bars and the scatter figures.
heat_props = [c for c in GROUP_COLUMNS["physicochemical properties"]
              if c not in (label("LabuteASA"), label("MolMR"))]
heat_props += [c for c in dinfo.get("property_columns", []) if c in table.columns and c not in heat_props]
heat_order = endpoints + heat_props
r = pd.DataFrame(np.nan, index=heat_order, columns=heat_order, dtype=float)
n = pd.DataFrame(0, index=heat_order, columns=heat_order, dtype=int)
for a in heat_order:
    for b in heat_order:
        # The diagonal is selected as one column, not two: table[[a, a]] gives two columns of the same name, and
        # both[a] would then be a DataFrame whose .std() cannot be tested as one number.
        both = table[[a]].dropna() if a == b else table[[a, b]].dropna()
        n.at[a, b] = len(both)
        if len(both) >= MIN_PAIR and both[a].std() > 0 and both[b].std() > 0:
            r.at[a, b] = 1.0 if a == b else float(np.corrcoef(both[a], both[b])[0, 1])
# The properties block is ordered by hierarchical clustering (average linkage on 1 - r), so properties that move
# together sit next to each other; the endpoints block stays first in its own order.
sub = r.loc[heat_props, heat_props].fillna(0).to_numpy()
dist = 1 - (sub + sub.T) / 2
np.fill_diagonal(dist, 0)
heat_props = [heat_props[i] for i in leaves_list(linkage(squareform(dist, checks=False), "average"))]
heat_order = endpoints + heat_props
r = r.loc[heat_order, heat_order]
n = n.loc[heat_order, heat_order]
cmap = LinearSegmentedColormap.from_list("corr", ['#240046', '#4A148C', '#3949AB', '#00897B', '#F57C00', '#D84315'])
# Readable on a slide: the cells are small and the type is large, so the names and the values are read at a glance
# and the figure does not grow with every property. The title is one line; what the counts mean is in the caption.
CELL = 0.62
fig, ax = plt.subplots(figsize=(CELL * len(heat_order) + 5.5, CELL * len(heat_order) + 2.2))
im = ax.imshow(r.to_numpy(), cmap=cmap, norm=Normalize(vmin=-0.50, vmax=0.95))
for i in range(len(heat_order)):
    for j in range(len(heat_order)):
        v = r.iat[i, j]
        if np.isnan(v):
            ax.text(j, i, "-", ha="center", va="center", fontsize=11, color="0.85")
            continue
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=10.5, color="#1A1A1A" if v >= 0.58 else "white")
ax.set_xticks(range(len(heat_order)))
ax.set_yticks(range(len(heat_order)))
ax.set_xticklabels(heat_order, rotation=40, ha="right", rotation_mode="anchor", fontsize=15)
ax.set_yticklabels(heat_order, fontsize=15)
ax.tick_params(which="minor", length=0)
boundary = len(endpoints) - 0.5
ax.axvline(boundary, color="#FF9800", lw=2.5)
ax.axhline(boundary, color="#FF9800", lw=2.5)
for side in ("top", "right"):
    ax.spines[side].set_visible(True)
bar = fig.colorbar(im, ax=ax, fraction=0.030, pad=0.015)
bar.set_label("Pearson r", fontsize=15)
bar.ax.tick_params(labelsize=13)
pairs = n.to_numpy()[np.triu_indices(len(heat_order), 1)]
rt_binding = n.loc[rt_columns, BINDING]
ax.set_title("Correlation of retention, protein binding and the key properties (Pearson r on the compounds "
             "carrying both of a pair)", fontsize=17, weight="bold", pad=14)
fig.text(0.5, 0.005, f"Retention against binding rests on {rt_binding.min()} to {rt_binding.max()} compounds; "
                     f"a property against binding on up to {int(pairs.max()):,}; the orange lines separate the "
                     "endpoints from the properties", ha="center", va="bottom", fontsize=13, color="0.3")
fig.tight_layout(rect=(0, 0.02, 1, 1))
catalogue["heatmap"] = save(fig, "Correlation heatmap - retention, protein binding and key properties")

# ---- every property against each endpoint, one figure per group ------------------------------------------------------
best_method = rt.notna().sum().idxmax()
PANELS = {BINDING: ("Protein binding (% bound)", "Protein binding", "binding"),
          best_method: (best_method[3:], f"Retention, {best_method[3:]}", "retention")}
catalogue["scatter"] = {}
for column, (ylabel, title, key) in PANELS.items():
    catalogue["scatter"][key] = {}
    for group, columns in GROUP_COLUMNS.items():
        if not columns:
            continue
        ncol = 6 if len(columns) > 15 else 5   # landscape: a slide takes the whole grid at once
        nrow = int(np.ceil(len(columns) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(3.9 * ncol, 3.4 * nrow + 0.8), squeeze=False)
        for ax in axes.ravel()[len(columns):]:
            ax.axis("off")
        for ax, p in zip(axes.ravel(), columns):
            both = table[[p, column]].dropna()
            cl = cluster.reindex(both.index)
            for c in sorted(cl.dropna().unique()):
                sel = cl == c
                ax.scatter(both[p][sel], both[column][sel], s=6, c=[CLUSTER_COLORS[int(c) - 1]], edgecolors="none",
                           alpha=0.75, zorder=3)
            rho, count = rank_correlation(p, column)
            if np.isfinite(rho):
                fit = np.polyfit(both[p], both[column], 1)
                xs = np.linspace(both[p].min(), both[p].max(), 50)
                ax.plot(xs, np.polyval(fit, xs), color="0.15", lw=1.6, zorder=4)
                ax.set_title(f"{p}\nSpearman r = {rho:.2f},  n = {count:,}", fontsize=12)
            else:
                ax.set_title(f"{p}\n(too few compounds)", fontsize=12)
            # The property's name is in the panel title, so no axis label repeats it: twelve long names under
            # twelve panels ran into each other. The endpoint is named once, for the whole grid.
            ax.tick_params(labelsize=11)
            ax.grid(color="0.93", lw=0.8, zorder=0)
        fig.supylabel(ylabel, fontsize=15)
        fig.suptitle(f"{title} against the {group}, colored by {SETS[SCATTER_SET]} cluster", fontsize=17,
                     weight="bold")
        fig.tight_layout(rect=(0.015, 0, 1, 0.965), h_pad=1.6)
        catalogue["scatter"][key][group] = save(fig, f"{title} against the {group}")
    # The physicochemical figure keeps the key the report always read.
    catalogue[f"scatter_{key}"] = catalogue["scatter"][key]["physicochemical properties"]

# ---- the two endpoints side by side, property by property ------------------------------------------------------------
# Landscape, the properties in columns of at most ROWS and the legend along the bottom, so the figure drops onto a
# slide whole; every property and count is here, grouped as above, the groups separated by a rule.
compare = [(BINDING, "#6A1B9A")] + [(m, "#00838F") for m in rt_columns]
rho = pd.DataFrame(np.nan, index=property_columns, columns=[c for c, _ in compare], dtype=float)
for column, _ in compare:
    for p in property_columns:
        rho.at[p, column] = rank_correlation(p, column)[0]
ordered = [(g, c) for g, cols in GROUP_COLUMNS.items() for c in cols] + \
          [("ionization indicators", label(k)) for k in INDICATORS if k in source.columns]
ROWS = 17
chunks = [ordered[i:i + ROWS] for i in range(0, len(ordered), ROWS)]
fig, axes = plt.subplots(1, len(chunks), figsize=(6.6 * len(chunks), 0.62 * ROWS + 2.6))
height = 0.80 / len(compare)
for ax, chunk in zip(np.atleast_1d(axes), chunks):
    names_ = [c for _, c in chunk]
    y = np.arange(len(names_))[::-1]
    for i, (column, color) in enumerate(compare):
        shade = color if i == 0 else plt.cm.viridis(0.12 + 0.72 * (i - 1) / max(1, len(rt_columns) - 1))
        ax.barh(y + (len(compare) / 2 - i - 0.5) * height, rho.loc[names_, column].to_numpy(), height, color=shade,
                edgecolor=darker(shade), linewidth=0.6, label=column, zorder=3)
    # A rule between the groups, and the group's name beside the rule.
    for k in range(1, len(chunk)):
        if chunk[k][0] != chunk[k - 1][0]:
            ax.axhline(y[k] + 0.5, color="0.4", lw=1.0, zorder=2)
    for g in dict.fromkeys(gg for gg, _ in chunk):
        first = next(k for k, (gg, _) in enumerate(chunk) if gg == g)
        ax.text(0.99, y[first] + 0.42, g, transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=10,
                color="0.35", style="italic")
    ax.axvline(0, color="0.2", lw=1.2, zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels(names_, fontsize=11.5)
    ax.set_ylim(-0.6, len(names_) - 0.4 + 0.5)
    ax.set_xlim(-1, 1)
    ax.grid(axis="x", color="0.93", lw=0.8, zorder=0)
# One x label under the row, not one per column: repeated, the last ran off the right-hand edge of the page.
fig.supxlabel("Spearman rank correlation with the endpoint", fontsize=13, y=0.055)
handles, names_ = np.atleast_1d(axes)[0].get_legend_handles_labels()
fig.legend(handles, names_, loc="lower center", ncol=4, frameon=False, fontsize=12, bbox_to_anchor=(0.5, 0.0))
fig.suptitle("Which properties move with protein binding, and which move with retention on each method",
             fontsize=17, weight="bold")
fig.tight_layout(rect=(0, 0.095, 0.995, 0.965), w_pad=2.5)
catalogue["bars"] = save(fig, "Property correlation with each endpoint")

(OUT / "figures_correlation.json").write_text(json.dumps(catalogue, indent=1, sort_keys=True))
print(f"correlation_figures: {len(heat_order)} variables in the heatmap ({len(rt_columns)} methods, 1 endpoint, "
      f"{len(heat_props)} properties); {len(property_columns)} properties and counts in the bars and the scatter "
      f"figures; retention and binding overlap on {rt_binding.max()} compounds -> {FOLDER}, figures_correlation.json")
