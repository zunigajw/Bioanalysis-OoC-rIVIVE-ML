"""Fraction unbound model inputs: database + the cluster design -> one row file per cluster set (PCA, t-SNE, UMAP),
split inside each cluster.

One row per compound with an in vitro fraction unbound in plasma (values of assays whose format ChEMBL does not give
are counted as in vitro): the median over its records, with the lowest and highest kept for the error bars. A plasma
protein binding record (PPB, % bound) is read as fu = 1 - PPB / 100, which is how most of the compounds get a value.
Values outside 0 to 1 cannot be right and are left out with the reason, and so is a fraction unbound reported as 0:
that is a censored value (bound beyond the assay's floor), not a measurement, and read as a small number it put a
wall of compounds at one value of the log target. fu = 1 is fully unbound.
  x : the model features of clusters.py (RDKit descriptors: physicochemical properties and structural modifiers)
  y : log10 of the fraction unbound (the models' target) and the fraction unbound as measured
The clusters are not made here. clusters.py designs them once from physicochemical properties alone, seeing no
endpoint, and this script reads output/clusters.safetensors, so the retention models and these models group the
compounds identically. Every compound clusters.py clustered is in the design, with or without a value; compounds
without an in vitro value form the prediction group, which the models predict.
Split, for every set: inside each cluster, whole compound groups (InChIKey skeleton: stereoisomers and salts
together) go to test, then validation, in the order of SHA-256 of "<SEED>:<skeleton>", until each holds its share of
that cluster's compounds (rounded half up; a cluster large enough to split gives at least one compound to each of
validation and test; a cluster of fewer than MIN_SPLIT_ROWS rows stays wholly in train). The shares are
chemometrics.SPLIT - 70/15/15, the external 15% following Tropsha's three-set workflow.

Input : output/clusters.safetensors, table chembl_adme
Output: output/fu_pca.safetensors, fu_tsne.safetensors, fu_umap.safetensors (rows; split 0 train, 1 validation,
        2 test), output/fu_compounds.safetensors (which compounds the models fit and why the others do not) and
        output/fu_tensors.xlsx
Usage : python scripts/fu_tensors.py <database.db>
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
from chemometrics import MIN_SPLIT_ROWS, SETS, SPLIT, SPLIT_CODE
from safetensors import safe_open
from safetensors.numpy import load_file, save_file

warnings.filterwarnings("ignore")

SEED = 42
SYSTEMS = ("in vitro", "unspecified")   # a value whose assay format ChEMBL does not give is counted as in vitro
FLOOR = 0.005   # fraction unbound a PPB printed as 100% stands for: PPB >= 99.5%, the precision it was reported at
FU_ZERO = ("fraction unbound reported as 0, or PPB at or above 100: the assay's floor printed without the floor. "
           "Kept as a left bound (censor -1) at the smallest fraction unbound measured in this set, not as a "
           "measurement of zero")
# A compound whose own published measurements disagree by more than this is not modelled. The endpoint carries real
# assay noise - the pooled within-compound standard deviation of these records is about 0.48 log10 units, which is
# the floor no model can beat - but 15% of the repeatedly measured compounds disagree by more than a whole log
# unit, and that is not noise a structure can explain: it is two laboratories measuring different things. Those
# compounds leave the model and join the prediction group, the same rule qsrr_tensors.py applies to injections that
# spread more than RT_RANGE_MAX.
SPREAD_MAX = 1.0           # log10 units
TARGETS = {"log10_fu": "log10 fraction unbound", "fu": "Fraction unbound"}
db = Path(sys.argv[1])
design = load_file(db.parent / "clusters.safetensors")
with safe_open(db.parent / "clusters.safetensors", "np") as f:
    dinfo = json.loads(f.metadata()["info"])
ids = design["compound_id"]
names = pd.Series(dinfo["names"], index=ids)
group = pd.Series(design["group"], index=ids)
cluster = {s: pd.Series(design[f"{s}_cluster"], index=ids) for s in SETS}
features = dinfo["features"]
compound_x = pd.DataFrame(design["x"], index=ids, columns=features)

con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
records = pd.read_sql("SELECT compound_id, activity_id, parameter, relation, value, units, system, assay_format, "
                      "sample_tissue, assay_description, assay_chembl_id, document_chembl_id FROM chembl_adme "
                      "WHERE parameter IN ('Fu', 'PPB') ORDER BY compound_id, activity_id", con)
skeletons = pd.read_sql("SELECT compound_id, inchikey FROM compounds WHERE parse_ok = 1 ORDER BY compound_id",
                        con).set_index("compound_id").inchikey.str[:14]
con.close()
skeleton = skeletons.reindex(ids)

# ---- fraction unbound of every record: Fu as reported, PPB as 1 - PPB / 100 -----------------------------------------
records = records[records.compound_id.isin(ids)].copy()
fu = pd.Series(np.nan, index=records.index)
is_fu, is_ppb = records.parameter == "Fu", records.parameter == "PPB"
no_unit = records.units.isna() | records.units.isin(["", "no units"])
fu[is_fu & no_unit] = records.value[is_fu & no_unit]
fu[is_fu & (records.units == "%")] = records.value[is_fu & (records.units == "%")] / 100
fu[is_ppb & (records.units == "%")] = 1 - records.value[is_ppb & (records.units == "%")] / 100
records["fu"] = fu

# ---- censored records: a bound the assay could not see past, not a measurement ---------------------------------------
# ChEMBL prints a relation beside the value when the assay could not resolve it. "<" or "<=" on Fu, and ">" or ">="
# on PPB (which flips, because fu = 1 - PPB / 100), both say the same thing: the true fraction unbound lies at or
# below the number printed. The other two directions say it lies at or above it. A fraction unbound reported as 0,
# and a PPB of 100 or more, are that statement made with the assay's floor left out.
#
# Read as if measured, each one puts a value nobody observed into the target. Dropped, the most strongly bound
# compounds leave the model altogether, which is the end of the range this endpoint is about. They are kept here as
# what they are: the row carries the bound in y and its direction in `censor` (-1 the value is at or below y, 0
# measured, +1 at or above), and fu_model.py fits them with a Tobit likelihood, which reads a bound as a bound.
LEFT, RIGHT, MEASURED = -1, 1, 0
RELATIONS = (None, "=", "<", "<=", ">", ">=")
censor = pd.Series(MEASURED, index=records.index, dtype=int)
censor[is_fu & records.relation.isin(["<", "<="])] = LEFT
censor[is_fu & records.relation.isin([">", ">="])] = RIGHT
censor[is_ppb & records.relation.isin([">", ">="])] = LEFT      # bound at least this much -> unbound at most that
censor[is_ppb & records.relation.isin(["<", "<="])] = RIGHT
records["censor"] = censor

reason = pd.Series(None, index=records.index, dtype=object)
reason[~records.system.isin(SYSTEMS)] = "in vivo value"
reason[~records.relation.isin(RELATIONS) & reason.isna()] = "relation not readable: " + records.relation.fillna("")
# The endpoint is binding in human plasma, so the matrix has to be plasma. ChEMBL files other matrices under the
# same two parameters, and they were being pooled into the target: 81 rows of liver, 51 of blood, 46 of occipital
# cortex, 29 of intestine and 8 of kidney, plus an assay measuring the unbound fraction in HEK293 cell homogenate.
# Binding in brain tissue or a cell homogenate is a different quantity from binding in plasma, and mixing them puts
# spread into the target that no structure can explain. A record with no tissue recorded is kept: those descriptions
# read "plasma protein binding in human", and the matrix filter below catches the ones that do not.
PLASMA_TISSUES = ("Plasma", "Serum", "Blood")
OTHER_MATRIX = (r"microsom|cell homogenate|HEK293|hepatocyte|cortex|\bbrain\b|ALBUMAX|immobilized|"
                r"intestin|kidney|\bliver\b|S9 fraction")
reason[records.sample_tissue.notna() & ~records.sample_tissue.isin(PLASMA_TISSUES) & reason.isna()] = \
    "not a plasma matrix: " + records.sample_tissue.fillna("")
reason[records.assay_description.str.contains(OTHER_MATRIX, case=False, na=False, regex=True) & reason.isna()] = \
    "not a plasma matrix by the assay description"
# A purified protein is not plasma either. These assays report affinity for human serum albumin on its own, which
# is a different measurement from the unbound fraction in whole plasma - and the records show it: compounds
# measured more than once in the single-protein format disagree by a median of 0.293 log10 units against 0.033 for
# the cell-free plasma assays, nine times the spread.
reason[records.assay_format.eq("single protein format") & reason.isna()] = \
    "purified protein, not plasma (single protein format)"
reason[records.value.isna() & reason.isna()] = "no value reported"
reason[records.fu.isna() & reason.isna()] = "unit not usable: " + records.units.fillna("(none)")
reason[records.fu.gt(1) & reason.isna()] = "fraction unbound above 1"
# A fraction unbound of zero, or a PPB of 100 or more, is the assay's floor printed without the floor. What the
# record actually says is that binding was complete to the precision it was reported at: a PPB printed as 100% is
# PPB >= 99.5%, so the fraction unbound is at or below 0.005. That is the bound used, and it is deliberately not
# the smallest value measured in the set (3.6e-07, which is far below anything plasma binding resolves): a bound
# that extreme is a claim the record does not make, and under a Tobit likelihood it would drag the fit down with
# it. FLOOR is written into the tensor so the model and the report both name the same number.
at_floor = reason.isna() & records.fu.le(0)
records.loc[at_floor, "censor"] = LEFT
records.loc[at_floor, "fu"] = FLOOR
records["left_out"] = reason
used = records[records.left_out.isna()].copy()

# ---- rows: one per distinct structure --------------------------------------------------------------------------------
# One row per InChIKey skeleton, not per compound_id. The descriptors cannot see stereochemistry or a counter-ion,
# so propranolol, dexpropranolol and levopropranolol are a single feature row carrying three different measured
# values; 168 other skeletons here are in the same position, 193 rows in all. A model scored on telling those apart
# is being scored on noise it cannot touch, and this dataset does not resolve enantiomers in the first place. So a
# structure is one row: the median over every record of every compound sharing its skeleton, carried by the lowest
# compound_id. Collapsing on the full InChIKey instead, which is the stricter reading, is a no-op here - all 8,173
# modelled compounds already have distinct full keys, so the skeleton is where the duplication actually is.
used["skeleton"] = used.compound_id.map(skeleton)
representative = used.groupby("skeleton").compound_id.min()
used["structure_id"] = used.skeleton.map(representative)
# A measurement outranks a bound. Where a structure has even one measured record, its bounds are set aside: the
# measurement is the stronger statement whether or not they agree. A structure with nothing but bounds keeps them
# and is modelled as censored, unless its bounds point both ways, which says nothing and leaves the structure out.
measured_structure = used.censor.eq(MEASURED).groupby(used.structure_id).any()
counts = used.censor.eq(MEASURED) | ~used.structure_id.map(measured_structure)
ways = used[counts].groupby("structure_id").censor.nunique()
contradictory = set(ways[ways > 1].index)
counts &= ~used.structure_id.isin(contradictory)
records.loc[records.compound_id.isin(used.compound_id[used.structure_id.isin(contradictory)]), "left_out"] = \
    "bounds that point both ways and no measurement"
kept = used[counts]
by = kept.groupby("structure_id").fu
rows = pd.DataFrame({"fu": by.median(), "fu low": by.min(), "fu high": by.max(), "fu sd": by.std(),
                     "n_records": by.size(), "censor": kept.groupby("structure_id").censor.max(),
                     "compounds collapsed": kept.groupby("structure_id").compound_id.nunique()}) \
    .reset_index().rename(columns={"structure_id": "compound_id"})
rows["log10_fu"] = np.log10(rows.fu)
rows["log10_fu low"] = np.log10(rows["fu low"])
rows["log10_fu high"] = np.log10(rows["fu high"])
rows["log10_fu sd"] = kept.assign(l=np.log10(kept.fu)).groupby("structure_id").l.std().to_numpy()
rows["records from Fu"] = kept[kept.parameter == "Fu"].groupby("structure_id").size().reindex(rows.compound_id) \
    .fillna(0).astype(int).to_numpy()
rows["records from PPB"] = kept[kept.parameter == "PPB"].groupby("structure_id").size().reindex(rows.compound_id) \
    .fillna(0).astype(int).to_numpy()
# Which compound went into which structure, for the compounds that are no longer a row of their own.
into = kept[["compound_id", "structure_id"]].drop_duplicates().set_index("compound_id").structure_id
collapsed_into = into[into.index.to_numpy() != into.to_numpy()]
print(f"{len(rows)} structures from {kept.compound_id.nunique()} compounds with a usable record: "
      f"{len(collapsed_into)} collapsed into another compound sharing its InChIKey skeleton (stereoisomers and "
      f"salts, which the descriptors do not distinguish); on the full InChIKey nothing collapses")

# ---- compounds whose own measurements disagree too much to model ----------------------------------------------------
spread = (rows["log10_fu high"] - rows["log10_fu low"]).to_numpy()
# Only measured rows are judged on spread: a censored row's records are bounds, and bounds that sit apart are not
# measurements disagreeing, they are assays that stopped at different places.
too_wide = (spread > SPREAD_MAX) & rows.censor.eq(MEASURED).to_numpy()
noise_floor = float(np.sqrt(np.nansum((rows.n_records - 1) * rows["log10_fu sd"].fillna(0.0) ** 2)
                            / max(1, int((rows.n_records - 1).sum()))))
repeated = int((rows.n_records > 1).sum())
print(f"{int(too_wide.sum())} of {repeated} repeatedly measured compounds spread more than {SPREAD_MAX:g} log10 "
      f"units and are left out; pooled within-compound sd {noise_floor:.3f} log10 units, the floor no model can beat")
wide_ids = set(rows.compound_id[too_wide])
rows = rows[~too_wide].reset_index(drop=True)
records.loc[records.compound_id.isin(wide_ids), "left_out"] = \
    f"measurements spread more than {SPREAD_MAX:g} log10 units"

modelled = set(rows.compound_id)
first_reason = records[records.left_out.notna()].assign(
    reason=records.left_out[records.left_out.notna()].str.replace(r" \(relation.*", "", regex=True)) \
    .groupby("compound_id").reason.agg(lambda r: r.value_counts().index[0])
# One status per reason, not per compound: "collapsed into compound 4117" was a different string for every
# stereoisomer and salt, and the report was listing two pages of them. Which compound it collapsed into is a
# column of the Compounds sheet.
compound_status = pd.Series(["model: in vitro value used" if c in modelled else
                             "prediction group: collapsed into another compound sharing its InChIKey skeleton "
                             "(a stereoisomer or salt the descriptors cannot tell apart)"
                             if c in collapsed_into.index else
                             f"prediction group: {first_reason[c]}" if c in first_reason.index else
                             "prediction group: no value" for c in ids], index=ids)


def rank(key):
    return hashlib.sha256(f"{SEED}:{key}".encode()).hexdigest()


def half_up(v):
    return int(math.floor(v + 0.5))


def split_rows(c):
    """Train / validation / test of every row: inside each cluster, whole compound groups."""
    out = pd.Series("train", index=rows.index)
    clusters_of_rows = rows.compound_id.map(c)
    for _, part in rows.groupby(clusters_of_rows):
        if len(part) < MIN_SPLIT_ROWS:
            continue
        sk = part.compound_id.map(skeleton)
        size = sk.value_counts()
        # Both held sets get at least one group where there is one to spare: the external set exists to be read
        # once at the end, and a cluster that contributes none to it contributes nothing to that reading.
        target_n = {s: max(1, half_up(SPLIT[s] * len(part))) for s in ("test", "validation")}
        count, chosen = {"test": 0, "validation": 0}, {}
        for g in sorted(size.index, key=rank):
            for s in ("test", "validation"):
                if count[s] + size[g] <= target_n[s]:
                    chosen[g], count[s] = s, count[s] + size[g]
                    break
        out[part.index] = sk.map(chosen).fillna("train").to_numpy()
    return out


splits = {s: split_rows(cluster[s]) for s in SETS}

# ---- files ----------------------------------------------------------------------------------------------------------
x = compound_x.loc[rows.compound_id].to_numpy(np.float32)
y = rows[list(TARGETS)].to_numpy(np.float32)
y_low = rows[[f"{t} low" for t in TARGETS]].to_numpy(np.float32)
y_high = rows[[f"{t} high" for t in TARGETS]].to_numpy(np.float32)
y_sd = rows[[f"{t} sd" for t in TARGETS]].to_numpy(np.float32)   # standard deviation over records; NaN for one
meta = {**dinfo, "targets": list(TARGETS.values()), "target_columns": list(TARGETS), "split": SPLIT,
        "split_codes": SPLIT_CODE, "split_within": "each cluster", "systems": list(SYSTEMS), "fu_zero": FU_ZERO,
        "endpoint": "fraction unbound in plasma, measured in vitro",
        # The record-selection rule, declared rather than left implicit. fu_check.py reads this and rebuilds the
        # target from the database through its own code: the rule is shared, the implementation is not, so the
        # check still catches a tensor that does not follow the rule it claims to.
        "record_rule": {"plasma_tissues": list(PLASMA_TISSUES), "other_matrix_pattern": OTHER_MATRIX,
                        "excluded_assay_formats": ["single protein format"],
                        "spread_max_log10": SPREAD_MAX,
                        "censoring": "a relation on the record ('<', '<=' on Fu; '>', '>=' on PPB, which flips) is "
                                     "kept as a bound in censor (-1 at or below y, 0 measured, +1 at or above). A "
                                     "measurement outranks a bound within a structure; a structure whose bounds "
                                     "point both ways and that has no measurement is left out",
                        "floor_fu": FLOOR, "floor_log10_fu": float(np.log10(FLOOR)),
                        "censored_rows": {"left": int((rows.censor == LEFT).sum()),
                                          "right": int((rows.censor == RIGHT).sum()),
                                          "measured": int((rows.censor == MEASURED).sum())},
                        "collapsed_on": "InChIKey skeleton (first 14 characters): one row per structure, the "
                                        "median of every record of every compound sharing it",
                        "structures": int(len(rows)),
                        "compounds_collapsed": int(len(collapsed_into)),
                        "compounds_left_out_for_spread": int(too_wide.sum())}}
meta.pop("names", None)
common = {"x": x, "y": y, "y_low": y_low, "y_high": y_high, "y_sd": y_sd, "y_mask": ~np.isnan(y),
          # -1 the value is at or below y, 0 measured, +1 at or above: what fu_model.py fits with a Tobit
          # likelihood, and what any other reader needs to know before treating y as a measurement.
          "censor": rows.censor.to_numpy(np.int64),
          "n_records": rows.n_records.to_numpy(np.int64), "compound_id": rows.compound_id.to_numpy(np.int64),
          "group": rows.compound_id.map(group).to_numpy(np.int64)}
for s in SETS:
    # safetensors scrambles arrays that are not C-contiguous, and a frame of several columns comes out of pandas in
    # Fortran order: every array is made contiguous here and the file is read back below.
    payload = {**common, "cluster": rows.compound_id.map(cluster[s]).to_numpy(np.int64),
               "split": splits[s].map(SPLIT_CODE).to_numpy(np.int64)}
    save_file({k: np.ascontiguousarray(v) for k, v in payload.items()},
              db.parent / f"fu_{s}.safetensors", metadata={"info": json.dumps({**meta, "set": s}, sort_keys=True)})
    _back = load_file(db.parent / f"fu_{s}.safetensors")
    if not np.allclose(_back["y"], y, equal_nan=True) or not np.allclose(_back["x"], x, equal_nan=True):
        sys.exit(f"fu_{s}.safetensors does not read back as written: the array layout was scrambled")
save_file({"compound_id": ids.astype(np.int64),
           "in_model": np.array([c in modelled for c in ids], dtype=np.int64)},
          db.parent / "fu_compounds.safetensors",
          metadata={"info": json.dumps({"status": compound_status.tolist(), "names": dinfo["names"],
                                        "endpoint": meta["endpoint"]}, sort_keys=True)})

row_sheet = rows.assign(name=rows.compound_id.map(names),
                        **{f"{SETS[s]} cluster": rows.compound_id.map(cluster[s]) for s in SETS},
                        **{f"{SETS[s]} split": splits[s] for s in SETS})
counts = []
for s in SETS:
    t = pd.DataFrame({"cluster": rows.compound_id.map(cluster[s]), "split": splits[s]})
    c = t.pivot_table(index="cluster", columns="split", aggfunc="size", fill_value=0) \
        .reindex(columns=list(SPLIT), fill_value=0).reset_index()
    c.insert(0, "set", SETS[s])
    counts.append(c)
counts = pd.concat(counts, ignore_index=True)
counts["compounds"] = counts[list(SPLIT)].sum(axis=1)
per_compound = pd.DataFrame({"compound_id": ids, "name": names.to_numpy(), "status": compound_status.to_numpy(),
                             "collapsed into compound": pd.Series(np.asarray(ids)).map(collapsed_into).to_numpy(),
                             "InChIKey skeleton": skeleton.to_numpy(), "group": group.to_numpy(),
                             **{f"{SETS[s]} cluster": cluster[s].to_numpy() for s in SETS},
                             "in vitro records": rows.set_index("compound_id").n_records.reindex(ids)
                             .fillna(0).astype(int).to_numpy()})
left_sheet = records[records.left_out.notna()].assign(compound=lambda t: t.compound_id.map(names)) \
    .groupby(["left_out", "parameter"]).agg(records=("value", "size"),
                                            compounds=("compound_id", "nunique")).reset_index()
settings = pd.DataFrame(
    [["Rows", "one per compound with an in vitro fraction unbound; median over its records"],
     ["Systems used", " and ".join(SYSTEMS) + " (a value whose assay format ChEMBL does not give is in vitro)"],
     ["Fraction unbound", "Fu as reported; PPB (% bound) as fu = 1 - PPB / 100"],
     ["Targets", "; ".join(TARGETS.values())],
     ["Left out", "in vivo values, censored values (<, >, and a fraction unbound reported as 0), records without a "
                  "value, units that cannot be read, values outside 0 to 1 (sheet Left out)"],
     ["Features", f"{len(features)} from clusters.py "
      f"({dinfo['feature_kinds'].count('physicochemical property')} physicochemical properties, "
      f"{dinfo['feature_kinds'].count('structural modifier')} structural modifiers)"],
     ["Clusters", "designed once by clusters.py from physicochemical properties alone, with no endpoint: "
      + "; ".join(f"{SETS[s]} {dinfo['n_clusters'][s]}" for s in SETS) + " (output/clusters.xlsx)"],
     ["Split", ", ".join(f"{s} {f:.0%}" for s, f in SPLIT.items())
      + " of each cluster's compounds, for every cluster set (rounded half up; at least one validation and one test "
        f"compound where the cluster has {MIN_SPLIT_ROWS} rows or more, otherwise it stays in train). Test is the "
        "external evaluation set: it chooses nothing and is read once at the end, at the 15% Tropsha "
        "(Mol. Inf. 2010) sets as the floor for it"],
     ["Groups", "InChIKey skeleton; a group is never in two splits"], ["Seed", SEED]],
    columns=["Item", "Value"])
MAX_SHEET_CELLS = 500_000   # a larger table is written as CSV next to the workbook
workbook = db.parent / "fu_tensors.xlsx"
for old in workbook.parent.glob(f"{workbook.stem} - *.csv"):
    old.unlink()
large = []
with pd.ExcelWriter(workbook) as xl:
    for sheet, df in {"Compounds": per_compound, "Split counts": counts, "Rows": row_sheet,
                      "Left out": left_sheet, "Source": settings}.items():
        if df.size > MAX_SHEET_CELLS:
            df.to_csv(workbook.with_name(f"{workbook.stem} - {sheet}.csv"), index=False)
            large.append({"table": sheet, "file": f"{workbook.stem} - {sheet}.csv", "rows": len(df),
                          "columns": df.shape[1]})
        else:
            df.to_excel(xl, sheet_name=sheet, index=False)
    if large:
        pd.DataFrame(large).to_excel(xl, sheet_name="Large tables", index=False)
print(f"fu_tensors: {len(modelled)} of {len(ids)} clustered compounds have an in vitro value, "
      f"{len(ids) - len(modelled)} in the prediction group; {int(used.parameter.eq('Fu').sum())} Fu and "
      f"{int(used.parameter.eq('PPB').sum())} PPB records used, {int(records.left_out.notna().sum())} left out; "
      f"clusters from clusters.safetensors (k {dinfo['n_clusters']}); compounds train/validation/test per set "
      + "; ".join(f"{SETS[s]} {splits[s].value_counts().reindex(list(SPLIT)).fillna(0).astype(int).tolist()}"
                  for s in SETS)
      + f"; x {x.shape[1]} features -> {', '.join(f'fu_{s}' for s in SETS)}, fu_compounds.safetensors, "
        "fu_tensors.xlsx")
