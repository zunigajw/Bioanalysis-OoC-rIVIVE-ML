"""QSRR model inputs: database + the cluster design -> one row file per cluster set (PCA, t-SNE, UMAP), split inside
each method and each cluster.

One row per compound and reversed-phase method: the median over its injections, with the lowest and highest
injection kept for the error bars. Peaks that chromatography.py left out (column left_out) are not used. An
isotope-labelled internal standard is its parent compound (chromatography.py gives it the parent's compound_id),
so its peaks are the parent's injections.
  x : method covariates (column, flow, gradient, additive, t0, t_D, t_G F/V0, k*), the run conditions (system
      pressure, median of the injections, and its ratio to the method median), then the model features of clusters.py
      (RDKit descriptors: physicochemical properties and structural modifiers)
  y : normalized % organic at the peak start, apex and end = (% organic at the column outlet - initial % organic) /
      (final - initial % organic) of the method's gradient (0 = initial, 1 = final composition); peak width (min);
      RT (min) and % organic at the column outlet at the apex as measured
The clusters are not made here. clusters.py designs them once from physicochemical properties alone, seeing no
endpoint, and this script reads output/clusters.safetensors, so these models and the fraction unbound models group
the compounds identically. Every compound clusters.py clustered is in the design, with or without retention data;
compounds without usable retention data (never measured, or every peak left out by chromatography.py) form the
prediction group, which the models predict. Split, for every set: inside each method and each cluster, whole compound
groups (InChIKey skeleton: stereoisomers and salts together) go to test, then validation, in the order of SHA-256 of
"<SEED>:<skeleton>", until each holds its share of that cluster's compounds on that method (rounded half up; a block
large enough to split gives at least one compound to each of validation and test); a block of fewer than
MIN_SPLIT_ROWS rows stays wholly in train. The shares are chemometrics.SPLIT - 70/15/15, the external 15% following
Tropsha's three-set workflow. Missing pressures are filled with medians.

Input : output/clusters.safetensors, tables lc_methods, lc_columns, lc_peaks, lc_data_files
Output: output/qsrr_pca.safetensors, qsrr_tsne.safetensors, qsrr_umap.safetensors (rows; split 0 train,
        1 validation, 2 test), output/qsrr_compounds.safetensors (which compounds the models fit and why the others
        do not) and output/qsrr_tensors.xlsx
Usage : python scripts/qsrr_tensors.py <database.db>
"""
import hashlib
import json
import math
import sqlite3
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from chemometrics import MIN_SPLIT_ROWS, RT_RANGE_MAX, SETS, SPLIT, SPLIT_CODE
from safetensors import safe_open
from safetensors.numpy import load_file, save_file

warnings.filterwarnings("ignore")

SEED = 42
TARGETS = {"organic_norm_start": "normalized % organic, peak start",
           "organic_norm_apex": "normalized % organic, peak apex",
           "organic_norm_half_width": "normalized % organic, peak half-width",
           "organic_norm_end": "normalized % organic, peak end", "peak_width_min": "Peak width (min)",
           "rt_min": "RT (min)", "organic_outlet_apex_pct": "% organic at column outlet, peak apex"}
ADDITIVE_BASE = "0.1% formic acid"   # the other additives are 0/1 columns against it
CLIP_TOLERANCE = 1e-6   # a normalized composition this close to 0 or 1 is censored, not measured: see below
db = Path(sys.argv[1])
design = load_file(db.parent / "clusters.safetensors")
with safe_open(db.parent / "clusters.safetensors", "np") as f:
    dinfo = json.loads(f.metadata()["info"])
ids = design["compound_id"]
names = pd.Series(dinfo["names"], index=ids)
group = pd.Series(design["group"], index=ids)
cluster = {s: pd.Series(design[f"{s}_cluster"], index=ids) for s in SETS}
descriptor_names = dinfo["features"]
compound_x = pd.DataFrame(design["x"], index=ids, columns=descriptor_names)

con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
methods = pd.read_sql("SELECT m.*, c.length_mm, c.inner_diameter_mm, c.particle_um, c.particle_type, "
                      "c.total_porosity, c.stationary_phase FROM lc_methods m JOIN lc_columns c USING (column_id) "
                      "WHERE m.reversed_phase = 1 ORDER BY m.method_id", con).set_index("method_id")
peaks = pd.read_sql("SELECT p.*, d.pressure_mean_psi FROM lc_peaks p LEFT JOIN lc_data_files d USING (data_file) "
                    "WHERE p.left_out IS NULL ORDER BY p.data_file, p.analyte", con)
left_out = pd.read_sql("SELECT compound_id, left_out FROM lc_peaks WHERE left_out IS NOT NULL "
                       "AND compound_id IS NOT NULL ORDER BY compound_id, data_file, analyte", con)
skeletons = pd.read_sql("SELECT compound_id, inchikey FROM compounds WHERE parse_ok = 1 ORDER BY compound_id",
                        con).set_index("compound_id").inchikey.str[:14]
con.close()
skeleton = skeletons.reindex(ids)
peaks = peaks[peaks.method_id.isin(methods.index) & peaks.compound_id.isin(ids)].copy()
peaks["pressure_ratio"] = peaks.pressure_mean_psi / peaks.method_id.map(methods.pressure_median_psi)
initial, final = peaks.method_id.map(methods.initial_organic_pct), peaks.method_id.map(methods.final_organic_pct)
for point in ("start", "apex", "end"):
    peaks[f"organic_norm_{point}"] = (peaks[f"organic_outlet_{point}_pct"] - initial) / (final - initial)
# ---- censored injections: the two ends of the gradient ---------------------------------------------------------------
# A normalized composition of exactly 0 means the analyte came off during the initial hold - at or before the void
# volume, so it never partitioned into the stationary phase - and exactly 1 means it came off during the final hold,
# after the gradient had finished climbing. Neither is a measurement of where a compound elutes: both are the
# experiment reporting that elution happened outside the window it can resolve, and the true value lies somewhere
# beyond the edge. Fitting a continuous regression to a stack of identical 0s and 1s teaches it to predict the
# edges, which is why these fits flatten. The value is masked rather than the row dropped: a void-volume injection
# still measured a peak width and a retention time, and those targets have no censoring at all (0 rows at either
# end), so they keep every injection. qsrr_model.py selects per target on a finite y, so a masked value simply
# removes that row from that target's fit. The masked count is reported and the rows are listed in the workbook.
censored = {}
for point in ("start", "apex", "end"):
    column = f"organic_norm_{point}"
    at_void = peaks[column] <= CLIP_TOLERANCE
    at_hold = peaks[column] >= 1 - CLIP_TOLERANCE
    censored[column] = {"void volume (normalized composition 0)": int(at_void.sum()),
                        "final hold (normalized composition 1)": int(at_hold.sum())}
    peaks.loc[at_void | at_hold, column] = np.nan
# The peak as one object: its apex and its half-width in the same unit, so that apex ± half-width is the window the
# peak occupies on the gradient and the half-width is the shift a prediction can make and still land inside the peak.
# qsrr_model.py fits the apex and the half-width; start and end are not fitted separately, they are the window's edges.
peaks["organic_norm_half_width"] = (peaks.organic_norm_end - peaks.organic_norm_start) / 2
peaks_censored = peaks[[f"organic_norm_{p}" for p in ("start", "apex", "end")]].isna().any(axis=1)
print("censored injections masked (the target only; peak width and retention time keep every injection): "
      + "; ".join(f"{TARGETS[c]} {v['void volume (normalized composition 0)']} at the void volume, "
                  f"{v['final hold (normalized composition 1)']} in the final hold" for c, v in censored.items()))

# ---- rows: compound x method ----------------------------------------------------------------------------------------
by = peaks.groupby(["compound_id", "method_id"])
rows = pd.concat([by[list(TARGETS)].median(), by[list(TARGETS)].min().add_suffix(" low"),
                  by[list(TARGETS)].max().add_suffix(" high"), by[list(TARGETS)].std().add_suffix(" sd"),
                  by.size().rename("n_injections"),
                  by.pressure_mean_psi.median().rename("pressure_psi"),
                  by.pressure_ratio.median().rename("pressure_ratio")], axis=1).reset_index()
# A compound-method whose repeated injections spread more than chemometrics.RT_RANGE_MAX in retention time is not
# modelled: such a spread is not measurement noise, it is something the method record does not account for, so the
# row is filtered out rather than averaged. Its compound goes to the prediction group if no other method keeps it.
spread = rows["rt_min high"] - rows["rt_min low"]
unstable = rows[spread > RT_RANGE_MAX]
rows = rows[~(spread > RT_RANGE_MAX)].reset_index(drop=True)
modelled = set(rows.compound_id)
unstable_only = set(unstable.compound_id) - modelled
first_reason = left_out.assign(reason=left_out.left_out.str.replace(r" on .*", "", regex=True)) \
    .groupby("compound_id").reason.agg(lambda r: r.value_counts().index[0])
compound_status = pd.Series(["model: retention data used" if c in modelled else
                             f"prediction group: retention range above {RT_RANGE_MAX:g} min between repeated "
                             "injections" if c in unstable_only else
                             f"prediction group: {first_reason[c]}" if c in first_reason.index else
                             "prediction group: no retention data" for c in ids], index=ids)
print(f"qsrr_tensors: {len(unstable)} compound-method rows left out, retention range above {RT_RANGE_MAX:g} min "
      f"between repeated injections ({len(unstable_only)} compounds moved to the prediction group)")


def rank(key):
    return hashlib.sha256(f"{SEED}:{key}".encode()).hexdigest()


def half_up(v):
    return int(math.floor(v + 0.5))


def split_rows(c):
    """Train / validation / test of every row: inside each method and each cluster, whole compound groups."""
    out = pd.Series("train", index=rows.index)
    clusters_of_rows = rows.compound_id.map(c)
    for (_, _), part in rows.groupby([rows.method_id, clusters_of_rows]):
        if len(part) < MIN_SPLIT_ROWS:
            continue
        sk = part.compound_id.map(skeleton)
        size = sk.value_counts()
        # Both held sets get at least one group where there is one to spare: the external set exists to be read
        # once at the end, and a block that contributes none to it contributes nothing to that reading.
        target = {s: max(1, half_up(SPLIT[s] * len(part))) for s in ("test", "validation")}
        count, chosen = {"test": 0, "validation": 0}, {}
        for g in sorted(size.index, key=rank):
            for s in ("test", "validation"):
                if count[s] + size[g] <= target[s]:
                    chosen[g], count[s] = s, count[s] + size[g]
                    break
        # A block whose groups are all larger than its target count would hold nothing back at all. Each held set
        # that the pass above left empty takes the smallest group still in train, as long as a group stays in train.
        for s in ("test", "validation"):
            if count[s] == 0:
                spare = [g for g in sorted(size.index, key=rank) if g not in chosen]
                if len(spare) > 1:
                    g = min(spare, key=lambda k: (size[k], rank(k)))
                    chosen[g], count[s] = s, size[g]
        out[part.index] = sk.map(chosen).fillna("train").to_numpy()
    return out


splits = {s: split_rows(cluster[s]) for s in SETS}

# ---- features -------------------------------------------------------------------------------------------------------
m = methods.loc[rows.method_id].reset_index()   # aligned with rows
covariates = pd.DataFrame({
    "method: column length (mm)": m.length_mm, "method: column inner diameter (mm)": m.inner_diameter_mm,
    "method: particle size (um)": m.particle_um,
    "method: superficially porous particles": (m.particle_type == "superficially porous").astype(float),
    "method: total porosity": m.total_porosity, "method: void volume V0 (mL)": m.void_volume_ml,
    "method: flow rate (mL/min)": m.flow_ml_min, "method: void time t0 (min)": m.void_time_min,
    "method: dwell time tD (min)": m.dwell_time_min, "method: gradient time tG (min)": m.gradient_time_min,
    "method: initial % organic": m.initial_organic_pct, "method: final % organic": m.final_organic_pct,
    "method: change in organic fraction": m.delta_phi, "method: initial hold end (min)": m.initial_hold_min,
    "method: gradient volume tG F/V0": m.gradient_volume_cv, "method: gradient retention factor k*": m.k_star,
    "method: column temperature (C)": m.column_temperature_c,
    "method: Biphenyl phase": (m.stationary_phase == "Biphenyl").astype(float),
    "method: gradient curve 5 (convex)": (m.gradient_curve == "5").astype(float),
    "method: gradient curve 7 (concave)": (m.gradient_curve == "7").astype(float),
    **{f"method: additive {a}": (m.additive == a).astype(float)
       for a in sorted(methods.additive.unique()) if a != ADDITIVE_BASE},
})
# Kept out of the feature matrix on purpose: the system pressure of the run and its ratio to the method median.
# They are not method settings, they are an outcome of the run - backpressure on the day, which drifts with the
# column's history. Because a model here is fitted within one method, every controlled method covariate is constant
# inside it and is dropped by the variance filter, which left the run pressure as the only non-molecular feature
# with any variance at all: that is why it reached the SHAP tables of all three UMAP clusters on the C18 10 min
# method. What a model explains should be structure, so the features it sees are physicochemical. The pressures
# stay in the row sheet as a diagnostic.
covariates = covariates.fillna(covariates.median())
kept_covariates = [c for c in covariates if covariates[c].nunique() > 1]
features = kept_covariates + descriptor_names
x = np.hstack([covariates[kept_covariates].to_numpy(np.float32),
               compound_x.loc[rows.compound_id].to_numpy(np.float32)]).astype(np.float32)
y = rows[list(TARGETS)].to_numpy(np.float32)
y_low = rows[[f"{t} low" for t in TARGETS]].to_numpy(np.float32)
y_high = rows[[f"{t} high" for t in TARGETS]].to_numpy(np.float32)
y_sd = rows[[f"{t} sd" for t in TARGETS]].to_numpy(np.float32)   # standard deviation over injections; NaN for one

# ---- files ----------------------------------------------------------------------------------------------------------
meta = {**dinfo, "features": features,
        "feature_kinds": ["method"] * len(kept_covariates) + dinfo["feature_kinds"],
        "descriptors": descriptor_names, "targets": list(TARGETS.values()), "target_columns": list(TARGETS),
        "split": SPLIT, "split_codes": SPLIT_CODE, "split_within": "each method and each cluster",
        "endpoint": "retention on a reversed-phase gradient method"}
meta.pop("names", None)
common = {"x": x, "y": y, "y_low": y_low, "y_high": y_high, "y_sd": y_sd, "y_mask": ~np.isnan(y),
          "n_injections": rows.n_injections.to_numpy(np.int64), "compound_id": rows.compound_id.to_numpy(np.int64),
          "method_id": rows.method_id.to_numpy(np.int64), "group": rows.compound_id.map(group).to_numpy(np.int64)}
for s in SETS:
    # safetensors scrambles arrays that are not C-contiguous, and a frame of several columns comes out of pandas in
    # Fortran order: every array is made contiguous here and the file is read back below.
    payload = {**common, "cluster": rows.compound_id.map(cluster[s]).to_numpy(np.int64),
               "split": splits[s].map(SPLIT_CODE).to_numpy(np.int64)}
    save_file({k: np.ascontiguousarray(v) for k, v in payload.items()},
              db.parent / f"qsrr_{s}.safetensors", metadata={"info": json.dumps({**meta, "set": s}, sort_keys=True)})
    _back = load_file(db.parent / f"qsrr_{s}.safetensors")
    if not np.allclose(_back["y"], y, equal_nan=True) or not np.allclose(_back["x"], x, equal_nan=True):
        sys.exit(f"qsrr_{s}.safetensors does not read back as written: the array layout was scrambled")
save_file({"compound_id": ids.astype(np.int64),
           "in_model": np.array([c in modelled for c in ids], dtype=np.int64)},
          db.parent / "qsrr_compounds.safetensors",
          metadata={"info": json.dumps({"status": compound_status.tolist(), "names": dinfo["names"],
                                        "endpoint": meta["endpoint"]}, sort_keys=True)})

row_sheet = rows.assign(name=rows.compound_id.map(names), method=rows.method_id.map(methods.method),
                        **{f"{SETS[s]} cluster": rows.compound_id.map(cluster[s]) for s in SETS},
                        **{f"{SETS[s]} split": splits[s] for s in SETS}).rename(columns=TARGETS)
counts = []
for s in SETS:
    t = pd.DataFrame({"method_id": rows.method_id, "cluster": rows.compound_id.map(cluster[s]), "split": splits[s]})
    c = t.pivot_table(index=["method_id", "cluster"], columns="split", aggfunc="size", fill_value=0) \
        .reindex(columns=list(SPLIT), fill_value=0).reset_index()
    c.insert(0, "set", SETS[s])
    counts.append(c)
counts = pd.concat(counts, ignore_index=True)
counts.insert(2, "method", counts.method_id.map(methods.method))
counts["compounds"] = counts[list(SPLIT)].sum(axis=1)
per_compound = pd.DataFrame({"compound_id": ids, "name": names.to_numpy(), "status": compound_status.to_numpy(),
                             "InChIKey skeleton": skeleton.to_numpy(), "group": group.to_numpy(),
                             **{f"{SETS[s]} cluster": cluster[s].to_numpy() for s in SETS},
                             "methods with retention data": rows.groupby("compound_id").size().reindex(ids)
                             .fillna(0).astype(int).to_numpy()})
feature_sheet = pd.DataFrame([{"feature": f, "kind": "method", "status": "kept"} for f in kept_covariates]
                             + [{"feature": c, "kind": "method", "status": "dropped: constant"}
                                for c in covariates if c not in kept_covariates]
                             + [{"feature": n, "kind": k, "status": "kept"}
                                for n, k in zip(descriptor_names, dinfo["feature_kinds"])])
settings = pd.DataFrame(
    [["Rows", "compound x reversed-phase method; median over the injections (an isotope-labelled internal standard "
      "is its parent compound)"],
     ["Targets", "; ".join(TARGETS.values())],
     ["Normalized % organic", "(% organic at the column outlet - initial %) / (final % - initial %) of the gradient"],
     ["Features", f"{len(kept_covariates)} method covariates + {len(descriptor_names)} compound features from "
      f"clusters.py ({dinfo['feature_kinds'].count('physicochemical property')} physicochemical properties, "
      f"{dinfo['feature_kinds'].count('structural modifier')} structural modifiers)"],
     ["Clusters", "designed once by clusters.py from physicochemical properties alone, with no endpoint: "
      + "; ".join(f"{SETS[s]} {dinfo['n_clusters'][s]}" for s in SETS) + " (output/clusters.xlsx)"],
     ["Split", ", ".join(f"{s} {f:.0%}" for s, f in SPLIT.items())
      + " of each cluster's compounds on each method, for every cluster set (rounded half up; at least one "
        f"validation and one test compound where the block has {MIN_SPLIT_ROWS} rows or more, otherwise the block "
        "stays in train). Test is the external evaluation set: it chooses nothing and is read once at the end, at "
        "the 15% Tropsha (Mol. Inf. 2010) sets as the floor for it"],
     ["Groups", "InChIKey skeleton; a group is never in two splits of one method"], ["Seed", SEED]],
    columns=["Item", "Value"])
with pd.ExcelWriter(db.parent / "qsrr_tensors.xlsx") as xl:
    for sheet, df in {"Compounds": per_compound, "Split counts": counts, "Rows": row_sheet,
                      "Features": feature_sheet, "Source": settings}.items():
        df.to_excel(xl, sheet_name=sheet, index=False)
print(f"qsrr_tensors: {len(modelled)} of {len(ids)} clustered compounds have retention data, "
      f"{len(ids) - len(modelled)} in the prediction group; {len(rows)} rows ({len(modelled)} compounds x "
      f"{rows.method_id.nunique()} methods); clusters from clusters.safetensors (k {dinfo['n_clusters']}); "
      "rows train/validation/test per set "
      + "; ".join(f"{SETS[s]} {splits[s].value_counts().reindex(list(SPLIT)).fillna(0).astype(int).tolist()}"
                  for s in SETS)
      + f"; x {x.shape[1]} features -> qsrr_pca/tsne/umap/compounds.safetensors, qsrr_tensors.xlsx")
