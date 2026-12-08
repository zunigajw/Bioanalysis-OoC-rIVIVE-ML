"""Checks on the chromatography tables and the QSRR tensors: equations, % organic, screening, split, folds, every
compound of the list clustered, rebuild.

Every check runs twice: on the real data, where it must pass, and on a copy broken on purpose (the negative control),
where it must fail. A check that cannot fail on the broken copy is reported as a failure too.

Input : output/ooc_drug_ml.db, output/qsrr_pca.safetensors, qsrr_tsne.safetensors, qsrr_umap.safetensors,
        qsrr_compounds.safetensors
Output: output/qsrr_check.xlsx
Usage : python scripts/qsrr_check.py <database.db>
"""
import hashlib
import json
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from chemometrics import MIN_SPLIT_ROWS, RT_RANGE_MAX, SETS
from sklearn.model_selection import GroupKFold, KFold
from torch.utils.data import Subset, TensorDataset

db = Path(sys.argv[1])
out = db.parent
data = {s: {k: v.numpy() for k, v in load_file(out / f"qsrr_{s}.safetensors").items()} for s in SETS}
with safe_open(out / "qsrr_pca.safetensors", "pt") as f:
    info = json.loads(f.metadata()["info"])
con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
methods = pd.read_sql("SELECT m.*, c.length_mm, c.inner_diameter_mm, c.total_porosity, c.particle_type "
                      "FROM lc_methods m JOIN lc_columns c USING (column_id)", con).set_index("method_id")
peaks = pd.read_sql("SELECT * FROM lc_peaks ORDER BY data_file, analyte", con)
con.close()
results = []


def check(name, test_fn, real, broken, how_broken):
    """Pass = the real data pass AND the broken copy fails."""
    ok, detail = test_fn(*real)
    caught, broken_detail = test_fn(*broken)
    passed = ok and not caught
    results.append({"check": name, "result": "PASS" if passed else "FAIL", "real data": detail,
                    "negative control": how_broken, "negative control result": "caught" if not caught
                    else "NOT caught", "negative control detail": broken_detail})
    print(f"  {'PASS' if passed else 'FAIL'}  {name}: {detail} | negative control ({how_broken}): "
          f"{'caught' if not caught else 'NOT caught'}, {broken_detail}")


# ---- equations ---------------------------------------------------------------------------------------------------------
def t0_ok(m, porosity):
    v0 = np.pi * (m.inner_diameter_mm / 20) ** 2 * m.length_mm / 10 * porosity
    err = np.abs(v0 / m.flow_ml_min - m.void_time_min).max()
    return err < 1e-9, f"largest |t0 - pi (d/2)^2 L epsilon / F| = {err:.2g} min over {len(m)} methods"


swapped = methods.particle_type.map({"fully porous": 0.52, "superficially porous": 0.68})
check("Void time t0 = pi (d/2)^2 L epsilon / F for every method", t0_ok, (methods, methods.total_porosity),
      (methods, swapped), "porosities of the two particle types swapped")


def k_ok(p, with_dwell):
    m = methods.loc[p.method_id]
    k = (p.rt_min.to_numpy() - m.void_time_min.to_numpy() - with_dwell * m.dwell_time_min.to_numpy()) \
        / m.void_time_min.to_numpy()
    err = np.nanmax(np.abs(k - p.k_app.to_numpy()))
    return err < 1e-9, f"largest |k_app - (RT - t0 - tD) / t0| = {err:.2g} over {len(p)} peaks"


check("k_app = (RT - t0 - tD) / t0 for every peak", k_ok, (peaks, 1), (peaks, 0), "dwell time left out")


# ---- % organic from the gradient table ----------------------------------------------------------------------------------
def organic(steps, t, shapes):
    if t <= steps[0][0]:
        return steps[0][1]
    for (t0_, v0_, _), (t1_, v1_, c) in zip(steps, steps[1:]):
        if t <= t1_:
            x = (t - t0_) / (t1_ - t0_) if t1_ > t0_ else 1.0
            return v0_ + shapes[c](x) * (v1_ - v0_)
    return steps[-1][1]


def programmed_ok(shapes):
    rows = peaks.dropna(subset=["organic_at_rt_peaks_pct"])
    steps = {i: [(0.0 if t.lower().startswith("init") else float(t), float(v), c) for t, v, c in
                  re.findall(r"([\w.]+) / ([\d.]+) \(([^)]+)\)", g)] for i, g in methods.gradient_table.items()}
    calc = np.array([organic(steps[i], t, shapes) for i, t in zip(rows.method_id, rows.rt_min)])
    err = np.abs(calc - rows.organic_at_rt_peaks_pct.to_numpy()).max()
    return err < 0.01, f"largest difference from '% Organic at RT' in Peaks.xlsx {err:.3g} % over {len(rows)} peaks"


waters = {"6": lambda x: x, "5": lambda x: 1 - (1 - x) ** 2, "7": lambda x: x ** 2}
linear = {"6": lambda x: x, "5": lambda x: x, "7": lambda x: x}
check("% organic at the apex, as programmed, reproduces Peaks.xlsx (Waters curves 5, 6, 7)", programmed_ok,
      (waters,), (linear,), "curves 5 and 7 read as linear")


def late_ok(p, column):
    rp = p[p.method_id.map(methods.reversed_phase) == 1]
    late = rp[rp.elution_segment == "return and re-equilibration"]   # apexes leaving during the return
    top = late.method_id.map(methods[["initial_organic_pct", "final_organic_pct"]].max(axis=1))
    wrong = int((np.abs(late[column] - top) > 1e-9).sum())
    return wrong == 0, f"{len(late)} apexes leaving during the return, {wrong} not at the highest % organic"


as_programmed = peaks.assign(organic_outlet_apex_pct=peaks.organic_programmed_apex_pct)
check("Apex leaving the column during the return to initial conditions: outlet % organic = highest of the program",
      late_ok, (peaks, "organic_outlet_apex_pct"), (as_programmed, "organic_outlet_apex_pct"),
      "programmed % organic used instead")


# ---- screening ------------------------------------------------------------------------------------------------------------
def rows_from(p):
    """Medians of the rows the models see: a compound-method whose injections spread more than RT_RANGE_MAX is out."""
    by = p.groupby(["compound_id", "method_id"]).rt_min
    return by.median()[by.max() - by.min() <= RT_RANGE_MAX]


def screened_ok(p):
    ref = rows_from(p)
    d = data["pca"]
    tensor = pd.Series(d["y"][:, info["targets"].index("RT (min)")],
                       index=pd.MultiIndex.from_arrays([d["compound_id"], d["method_id"]]))
    both = ref.reindex(tensor.index)
    same = len(ref) == len(tensor) and np.allclose(both.to_numpy(), tensor.to_numpy(), atol=1e-4)
    return same, f"{len(tensor)} tensor rows against {len(ref)} medians of the peaks kept"


# ---- censoring: nothing modelled may sit on either edge of the gradient ---------------------------------------------
# qsrr_tensors.py masks a normalized composition of 0 (eluted in the initial hold, at or before the void volume) and
# of 1 (eluted in the final hold): both say elution happened outside the window the gradient can resolve, so neither
# is a measurement of retention. This confirms none survived into the targets. The negative control puts the clipped
# values back, which must fail.
def no_censored(y, targets):
    on_edge = 0
    for name in ("normalized % organic, peak start", "normalized % organic, peak apex",
                 "normalized % organic, peak end"):
        v = y[:, targets.index(name)]
        v = v[np.isfinite(v)]
        on_edge += int(((v <= 1e-6) | (v >= 1 - 1e-6)).sum())
    finite = int(np.isfinite(y[:, targets.index("normalized % organic, peak apex")]).sum())
    return on_edge == 0, (f"{on_edge} modelled normalized compositions on a gradient edge; "
                          f"{finite} rows carry an apex value")


_y = data["pca"]["y"]
_clipped = _y.copy()
for _name in ("normalized % organic, peak start", "normalized % organic, peak apex",
              "normalized % organic, peak end"):
    _j = info["targets"].index(_name)
    _clipped[np.isnan(_clipped[:, _j]), _j] = 1.0
check("No modelled normalized composition sits at the void volume or in the final hold (censored, not measured)",
      no_censored, (_y, info["targets"]), (_clipped, info["targets"]), "censored injections put back at 1.0")

rp_ids = methods.index[methods.reversed_phase == 1]
kept = peaks[peaks.left_out.isna()]
with_spe = peaks[(peaks.left_out.isna() | peaks.left_out.fillna("").str.startswith("SPE Screening Mix"))
                 & peaks.method_id.isin(rp_ids) & peaks.compound_id.notna()]
check("Tensor RT = median of the peaks kept (SPE-mix peaks of compounds with their own injection, and peaks before "
      "1 min, left out)", screened_ok, (kept,), (with_spe,), "SPE Screening Mix peaks put back")


def no_early(p):
    n = int((p.rt_min < 1.0).sum())
    return n == 0, f"{n} peaks before 1 min used"


early_back = peaks[(peaks.left_out.isna() | (peaks.left_out.fillna("") == "peak before 1 min"))]
check("No peak before 1 min used (the compound keeps its later peaks)", no_early, (kept,), (early_back,),
      "peaks before 1 min put back")

SPE_OUT = "SPE Screening Mix injection (own injection on this method)"
# Every reason chromatography.py is designed to write, and nothing else. A peak left out for a reason outside
# this set is an exclusion nobody asked for, which is what this check exists to catch, so the set is deliberately
# closed rather than permissive. It is kept in step with chromatography.py by hand: that script runs its pipeline
# at import, so its constants cannot be imported here.
#
# Three of these were missing and the check had been failing on 208 peaks that the pipeline removes on purpose:
# the off-ramp segments (GRADIENT_ONLY, chromatography.py), the duplicate-injection-group rule, and the compounds
# rejected on review (REJECTED_REASON). The data was right and the list had simply not grown with the pipeline.
ALLOWED = {SPE_OUT, "peak before 1 min", "no structure in the compound list",
           "compound rejected on review"}                            # chromatography.REJECTED_REASON
# Two reasons end in a value, so they are matched on their stem: the elution segment the apex left the column in
# ("initial hold", "final hold", "return and re-equilibration"), and the group a duplicate injection lost to.
ALLOWED_STEM = ("left the column ", "another group of this compound's injections")


def permitted(reason):
    return reason in ALLOWED or str(reason).startswith(ALLOWED_STEM)


def only_allowed(p):
    other = p[p.left_out.notna() & ~p.left_out.map(permitted)]
    should = p[p.left_out.isna() & (p.rt_min < 1.0)]
    spe = p.flag.fillna("").str.contains("SPE Screening Mix")
    own = set(zip(p.compound_id[~spe & p.compound_id.notna()], p.method_id[~spe & p.compound_id.notna()]))
    used_spe, out_spe = p[spe & p.left_out.isna()], p[p.left_out == SPE_OUT]
    wrong = sum((c, k) in own for c, k in zip(used_spe.compound_id, used_spe.method_id)) \
        + sum((c, k) not in own for c, k in zip(out_spe.compound_id, out_spe.method_id))
    return len(other) + len(should) + wrong == 0, (
        f"{int(p.left_out.notna().sum())} peaks left out; {len(other)} for another reason; {len(should)} before 1 min "
        f"not left out; {wrong} SPE mix peaks against the own-injection rule ({len(used_spe)} used, {len(out_spe)} out)")


extra_out = peaks.copy()
extra_out.loc[extra_out.left_out.isna().idxmax(), "left_out"] = "not detected: peak at the injection front"
check("A peak is left out only for a reason the pipeline is designed to write: before 1 min, an apex that left "
      "the column off the gradient ramp, an SPE Screening Mix peak of a compound with its own injection on the "
      "method, a duplicate injection group that lost to a fuller one, a compound rejected on review, or an "
      "analyte with no structure", only_allowed, (peaks,), (extra_out,),
      "one used peak marked as not detected")

# ---- split and folds (every cluster set) -----------------------------------------------------------------------------------
TRAIN, VAL, TEST = (info["split_codes"][s] for s in ("train", "validation", "test"))


def groups_apart(sets):
    n = 0
    for d in sets.values():
        t = pd.DataFrame({"m": d["method_id"], "g": d["group"], "s": d["split"]})
        n += int((t.groupby(["m", "g"]).s.nunique() > 1).sum())
    return n == 0, f"{n} method x compound-group pairs in more than one split"


moved = {s: dict(v) for s, v in data.items()}
first_test = int(np.flatnonzero(data["pca"]["split"] == TEST)[0])
same_group = np.flatnonzero((data["pca"]["method_id"] == data["pca"]["method_id"][first_test])
                            & (data["pca"]["split"] == TRAIN))[0]
moved["pca"] = {**data["pca"], "group": data["pca"]["group"].copy()}
moved["pca"]["group"][same_group] = data["pca"]["group"][first_test]
check("No compound group in two splits of one method, for every cluster set", groups_apart, (data,), (moved,),
      "one train compound given the group of a test compound")


def shares_ok(sets):
    worst, empty = 0.0, 0
    for d in sets.values():
        t = pd.DataFrame({"m": d["method_id"], "c": d["cluster"], "s": d["split"]})
        for _, part in t.groupby(["m", "c"]):
            if len(part) < MIN_SPLIT_ROWS:    # the rule of qsrr_tensors.py: a smaller block stays wholly in train
                continue
            n_val, n_test = int((part.s == VAL).sum()), int((part.s == TEST).sum())
            empty += n_val == 0
            worst = max(worst, abs(n_val - max(1, info["split"]["validation"] * len(part))),
                        abs(n_test - info["split"]["test"] * len(part)))
    return worst <= 1.5 and empty == 0, (f"largest difference from the target count {worst:.2f} compounds; "
                                         f"{empty} blocks of {MIN_SPLIT_ROWS} rows or more without validation")


emptied = {s: dict(v) for s, v in data.items()}
emptied["pca"] = {**data["pca"], "split": np.where(data["pca"]["split"] == VAL, TRAIN, data["pca"]["split"])}
check("Every method and cluster split 70 / 15 / 15 (within rounding), at least one validation compound, every set",
      shares_ok, (data,), (emptied,), "validation compounds of the PCA set moved to train")


def folds_ok(splitter):
    train = data["pca"]["split"] == TRAIN
    g = data["pca"]["group"][train]
    ds = TensorDataset(torch.from_numpy(data["pca"]["x"][train]), torch.from_numpy(g))
    folds = [(Subset(ds, tr), Subset(ds, te)) for tr, te in splitter.split(g, groups=g)]
    shared = sum(len(set(g[fit.indices]) & set(g[val.indices])) for fit, val in folds)
    once = np.bincount(np.concatenate([val.indices for _, val in folds]), minlength=len(g))
    return shared == 0 and bool((once == 1).all()), (f"{len(folds)} folds, {shared} groups in both fit and validation, "
                                                     f"every train row validated once: {bool((once == 1).all())}")


n_groups = len(np.unique(data["pca"]["group"][data["pca"]["split"] == TRAIN]))
check("Leave-one-group-out folds (GroupKFold, one fold per group) + Subset: no group in both parts of a fold",
      folds_ok, (GroupKFold(n_groups),), (KFold(10, shuffle=True, random_state=42),), "rows split without groups")


def same_folds(other):
    g = data["pca"]["group"][data["pca"]["split"] == TRAIN]
    a = [te.tolist() for _, te in GroupKFold(len(np.unique(g))).split(g, groups=g)]
    b = [te.tolist() for _, te in other.split(g, groups=g)]
    return a == b, f"{'identical' if a == b else 'different'} folds"


check("Leave-one-group-out folds are the same every run", same_folds, (GroupKFold(n_groups),),
      (KFold(n_groups, shuffle=True, random_state=43),), "shuffled folds")

# ---- every compound of the list in the cluster maps ---------------------------------------------------------------------
PER_COMPOUND = ["compound_id", "in_model"]
comp = {k: v.numpy() for k, v in load_file(out / "qsrr_compounds.safetensors").items() if k in PER_COMPOUND}
# The clusters live in the design file shared by every endpoint (clusters.safetensors), joined here by compound id.
design = {k: v.numpy() for k, v in load_file(out / "clusters.safetensors").items()
          if k == "compound_id" or k.endswith("_cluster")}
for s in SETS:
    comp[f"{s}_cluster"] = pd.Series(design[f"{s}_cluster"], index=design["compound_id"]) \
        .reindex(comp["compound_id"]).fillna(0).to_numpy(np.int64)
con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
listed = pd.read_sql("SELECT compound_id FROM compounds WHERE parse_ok = 1", con)
listed = set(listed.compound_id.tolist())   # every compound of the list belongs in the maps
con.close()
modelled = set(data["pca"]["compound_id"].tolist())


def all_clustered(c):
    missing = len(listed - set(c["compound_id"].tolist()))
    no_cluster = sum(int((c[f"{s}_cluster"] < 1).sum()) for s in SETS)
    wrong = sum((cid in modelled) != bool(used) for cid, used in zip(c["compound_id"].tolist(), c["in_model"].tolist()))
    return missing == 0 and no_cluster == 0 and wrong == 0, (
        f"{len(c['compound_id'])} of {len(listed)} compounds of the list clustered ({int(c['in_model'].sum())} with "
        f"retention data, {int((c['in_model'] == 0).sum())} prediction group); {missing} missing, {no_cluster} without "
        f"a cluster, {wrong} marked wrongly")


first_new = int(np.flatnonzero(comp["in_model"] == 0)[0])
dropped = {k: np.delete(v, first_new) for k, v in comp.items()}
check("Every compound of the list (but those set aside in qsrr_tensors.py) is in the cluster maps of every set; "
      "retention data or prediction group marked right",
      all_clustered, (comp,), (dropped,), "one prediction-group compound removed")

# ---- rebuild ------------------------------------------------------------------------------------------------------------
FILES = [f"qsrr_{s}.safetensors" for s in SETS] + ["qsrr_compounds.safetensors"]
with tempfile.TemporaryDirectory() as tmp:
    shutil.copy(db, Path(tmp) / db.name)
    shutil.copy(out / "clusters.safetensors", Path(tmp) / "clusters.safetensors")   # the shared cluster design
    subprocess.run([sys.executable, str(Path(__file__).with_name("qsrr_tensors.py")), str(Path(tmp) / db.name)],
                   check=True, stdout=subprocess.DEVNULL)
    rebuilt = {f: hashlib.sha256((Path(tmp) / f).read_bytes()).hexdigest() for f in FILES}
original = {f: hashlib.sha256((out / f).read_bytes()).hexdigest() for f in FILES}
changed = bytearray((out / FILES[0]).read_bytes())
changed[-1] ^= 1
flipped = {**original, FILES[0]: hashlib.sha256(bytes(changed)).hexdigest()}


def same_bytes(a, b):
    return a == b, "; ".join(f"{f} {a[f][:12]} vs {b[f][:12]}" for f in FILES)


check("Rebuilding the QSRR tensors from the same database gives byte-identical files", same_bytes, (original, rebuilt),
      (flipped, rebuilt), "one byte of qsrr_pca.safetensors changed")

with pd.ExcelWriter(out / "qsrr_check.xlsx") as xl:
    pd.DataFrame(results).to_excel(xl, sheet_name="Checks", index=False)
failed = sum(r["result"] == "FAIL" for r in results)
caught = sum(r["negative control result"] == "caught" for r in results)
print(f"qsrr_check: {len(results) - failed}/{len(results)} passed, {caught}/{len(results)} negative controls caught "
      f"-> qsrr_check.xlsx")
sys.exit(1 if failed else 0)
