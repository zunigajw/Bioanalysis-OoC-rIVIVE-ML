"""Checks on the fraction unbound model inputs: conversion, screening, split, folds, clustering, rebuild.

Every check runs twice: on the real data, where it must pass, and on a copy broken on purpose (the negative control),
where it must fail. A check that cannot fail on the broken copy is reported as a failure too.

Input : output/ooc_drug_ml.db, output/fu_pca.safetensors, fu_tsne.safetensors, fu_umap.safetensors,
        fu_compounds.safetensors
Output: output/fu_check.xlsx
Usage : python scripts/fu_check.py <database.db>
"""
import hashlib
import json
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
from chemometrics import SETS
from sklearn.model_selection import GroupKFold, KFold
from torch.utils.data import Subset, TensorDataset

db = Path(sys.argv[1])
out = db.parent
data = {s: {k: v.numpy() for k, v in load_file(out / f"fu_{s}.safetensors").items()} for s in SETS}
with safe_open(out / "fu_pca.safetensors", "pt") as f:
    info = json.loads(f.metadata()["info"])
comp = {k: v.numpy() for k, v in load_file(out / "fu_compounds.safetensors").items()}
# The clusters live in the design file shared by every endpoint (clusters.safetensors), joined here by compound id.
design = {k: v.numpy() for k, v in load_file(out / "clusters.safetensors").items()
          if k == "compound_id" or k.endswith("_cluster")}
for s in SETS:
    comp[f"{s}_cluster"] = pd.Series(design[f"{s}_cluster"], index=design["compound_id"]) \
        .reindex(comp["compound_id"]).fillna(0).to_numpy(np.int64)
con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
records = pd.read_sql("SELECT compound_id, parameter, relation, value, units, system, assay_format, "
                      "sample_tissue, assay_description FROM chembl_adme "
                      "WHERE parameter IN ('Fu', 'PPB')", con)
listed = pd.read_sql("SELECT compound_id, inchikey FROM compounds WHERE parse_ok = 1", con)
con.close()
skeleton = listed.set_index("compound_id").inchikey.str[:14]
listed = set(listed.compound_id)   # every compound of the list belongs in the maps
SYSTEMS = set(info["systems"])
# The record-selection rule is read from the tensor's own metadata, not copied here. fu_tensors.py declares which
# matrices and assay formats count as plasma, how far a compound's own replicates may spread, and that a structure
# is one row; this file rebuilds the target from the database under that declared rule with its own code. Sharing
# the rule and not the implementation is the point: the check still fails if the tensor does not follow it, which
# is what the negative controls below demonstrate.
RULE = info["record_rule"]
j_log, j_fu = info["targets"].index("log10 fraction unbound"), info["targets"].index("Fraction unbound")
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


# ---- the fraction unbound of every record ----------------------------------------------------------------------------
def converted(r):
    """Fraction unbound of one record: Fu as reported, PPB (% bound) as 1 - PPB / 100; None when the unit is not read."""
    if r.parameter == "Fu":
        return r.value if r.units in (None, "", "no units") else r.value / 100 if r.units == "%" else None
    return 1 - r.value / 100 if r.units == "%" else None


LEFT, RIGHT, MEASURED = -1, 1, 0
FLOOR = RULE["floor_fu"]


def censored(r):
    """Which way a record's relation points, read from the printed value: -1 the fraction unbound is at or below it,
    0 measured, +1 at or above. PPB flips, because fu = 1 - PPB / 100: a record saying the compound is at least 99%
    bound says the unbound fraction is at most 0.01."""
    if r.relation in (None, "=") or pd.isna(r.relation):
        return MEASURED
    at_most = r.relation in ("<", "<=")
    return (LEFT if at_most else RIGHT) if r.parameter == "Fu" else (RIGHT if at_most else LEFT)


usable = records[records.system.isin(SYSTEMS)
                 & records.relation.isin([None, "=", "<", "<=", ">", ">="]) & records.value.notna()].copy()
# The matrix has to be human plasma, serum or blood, and the assay has to be plasma rather than a purified protein
# or another tissue: the same three screens fu_tensors.py declares in its metadata.
tissue_ok = usable.sample_tissue.isna() | usable.sample_tissue.isin(RULE["plasma_tissues"])
matrix_ok = ~usable.assay_description.fillna("").str.contains(RULE["other_matrix_pattern"], case=False, regex=True)
format_ok = ~usable.assay_format.isin(RULE["excluded_assay_formats"])
usable = usable[tissue_ok & matrix_ok & format_ok]
usable["fu"] = [converted(r) for r in usable.itertuples()]
usable["censor"] = [censored(r) for r in usable.itertuples()]
usable = usable[usable.fu.notna() & (usable.fu <= 1)]
# A value at or below zero is the assay's floor printed without it: a left bound at the declared floor, not a
# measurement of zero (info["fu_zero"], RULE["floor_fu"]).
at_floor = usable.fu <= 0
usable.loc[at_floor, "censor"] = LEFT
usable.loc[at_floor, "fu"] = FLOOR


def structures(reference):
    """The reference records collapsed the way the tensor is: one row per InChIKey skeleton, carried by the lowest
    compound_id, and a structure whose own replicates spread more than the declared limit is left out."""
    r = reference.copy()
    r["skeleton"] = r.compound_id.map(skeleton)
    r["structure_id"] = r.skeleton.map(r.groupby("skeleton").compound_id.min())
    # A measurement outranks a bound; a structure with only bounds keeps them unless they point both ways.
    has_measured = r.censor.eq(MEASURED).groupby(r.structure_id).any()
    keep = r.censor.eq(MEASURED) | ~r.structure_id.map(has_measured)
    ways = r[keep].groupby("structure_id").censor.nunique()
    keep &= ~r.structure_id.isin(set(ways[ways > 1].index))
    r = r[keep]
    by = r.groupby("structure_id").fu
    frame = pd.DataFrame({"fu": by.median(), "low": by.min(), "high": by.max(),
                          "censor": r.groupby("structure_id").censor.max()})
    spread = np.log10(frame.high) - np.log10(frame.low)
    # Spread is a disagreement between measurements; bounds that stop at different places are not that.
    return frame.fu[(spread <= RULE["spread_max_log10"]) | frame.censor.ne(MEASURED)]


def rows_match(reference):
    d = data["pca"]
    tensor = pd.Series(d["y"][:, j_fu], index=d["compound_id"])
    ref = structures(reference).reindex(tensor.index)
    same = len(ref.dropna()) == len(tensor) and np.allclose(ref.to_numpy(), tensor.to_numpy(), atol=1e-6)
    return same, (f"{len(tensor)} structures against {len(structures(reference))} medians of the records used, "
                  f"collapsed on the InChIKey skeleton")


with_invivo = pd.concat([usable, records[(records.system == "in vivo") & records.value.notna()]
                        .assign(fu=lambda t: [converted(r) for r in t.itertuples()], censor=MEASURED)
                        .dropna(subset=["fu"])])
check("Tensor fraction unbound = median of the in vitro records (PPB read as 1 - PPB / 100)", rows_match,
      (usable,), (with_invivo,), "in vivo records put back")


def censoring_matches(d):
    """Every row says which it is, and the counts are the ones the tensor declares: a bound read as a measurement
    is the error this catches, and it is the one that silently moves the whole target."""
    c = d["censor"]
    declared = RULE["censored_rows"]
    found = {"left": int((c == LEFT).sum()), "measured": int((c == MEASURED).sum()),
             "right": int((c == RIGHT).sum())}
    ok = found == declared and bool(np.isin(c, (LEFT, MEASURED, RIGHT)).all())
    return ok, (f"{found['measured']} measured, {found['left']} at or below their value, {found['right']} at or "
                f"above, against the declared {declared}")


miscounted = {**data["pca"], "censor": data["pca"]["censor"].copy()}
miscounted["censor"][np.flatnonzero(miscounted["censor"] == LEFT)[0]] = MEASURED
check("Censored rows are carried as bounds, not as measurements", censoring_matches,
      (data["pca"],), (miscounted,), "one bound relabelled as a measurement")


def target_is_log(d):
    bad = int((np.abs(d["y"][:, j_log] - np.log10(d["y"][:, j_fu])) > 1e-5).sum())
    return bad == 0, f"{bad} of {len(d['y'])} compounds whose target is not log10 of the fraction unbound"


wrong_log = {**data["pca"], "y": data["pca"]["y"].copy()}
wrong_log["y"][0, j_log] += 0.5
check("The target is log10 of the fraction unbound", target_is_log, (data["pca"],), (wrong_log,),
      "one target raised by 0.5")


def inside_range(d):
    fu = d["y"][:, j_fu]
    bad = int(((fu <= 0) | (fu > 1 + 1e-9)).sum())
    return bad == 0, f"{bad} of {len(fu)} compounds outside (0, 1] (lowest {fu.min():.4g}, " \
                     f"highest {fu.max():.4g})"


impossible = {**data["pca"], "y": data["pca"]["y"].copy()}
impossible["y"][0, j_fu] = 1.5
check("Every fraction unbound used is above 0 and at most 1", inside_range,
      (data["pca"],), (impossible,), "one fraction unbound set to 1.5")

# ---- split and folds (every cluster set) -----------------------------------------------------------------------------
TRAIN, VAL, TEST = (info["split_codes"][s] for s in ("train", "validation", "test"))


def groups_apart(sets):
    n = 0
    for d in sets.values():
        t = pd.DataFrame({"g": d["group"], "s": d["split"]})
        n += int((t.groupby("g").s.nunique() > 1).sum())
    return n == 0, f"{n} compound groups in more than one split"


moved = {s: dict(v) for s, v in data.items()}
first_test = int(np.flatnonzero(data["pca"]["split"] == TEST)[0])
same_group = int(np.flatnonzero(data["pca"]["split"] == TRAIN)[0])
moved["pca"] = {**data["pca"], "group": data["pca"]["group"].copy()}
moved["pca"]["group"][same_group] = data["pca"]["group"][first_test]
check("No compound group in two splits, for every cluster set", groups_apart, (data,), (moved,),
      "one train compound given the group of a test compound")


def shares_ok(sets):
    worst, empty = 0.0, 0
    for d in sets.values():
        t = pd.DataFrame({"c": d["cluster"], "s": d["split"]})
        for _, part in t.groupby("c"):
            if len(part) <= 2:
                continue
            n_val, n_test = int((part.s == VAL).sum()), int((part.s == TEST).sum())
            empty += n_val == 0
            worst = max(worst, abs(n_val - max(1, info["split"]["validation"] * len(part))) / max(1, len(part)),
                        abs(n_test - info["split"]["test"] * len(part)) / max(1, len(part)))
    return worst <= 0.02 and empty == 0, (f"largest difference from the target share {worst:.3%} of a cluster; "
                                          f"{empty} clusters (more than 2 compounds) without validation")


emptied = {s: dict(v) for s, v in data.items()}
emptied["pca"] = {**data["pca"], "split": np.where(data["pca"]["split"] == VAL, TRAIN, data["pca"]["split"])}
check("Every cluster split 70 / 15 / 15 (within rounding), at least one validation compound, every set",
      shares_ok, (data,), (emptied,), "validation compounds of the PCA set moved to train")


def folds_ok(splitter, pair_rows=False):
    """pair_rows gives every two consecutive train compounds one group: since the collapse to one row per InChIKey
    skeleton no group spans two rows, so a splitter that ignores groups could never be caught splitting one, and a
    negative control that cannot fail proves nothing."""
    train = data["pca"]["split"] == TRAIN
    g = data["pca"]["group"][train].copy()
    if pair_rows:
        g[1::2] = g[0::2][:len(g[1::2])]
    ds = TensorDataset(torch.from_numpy(data["pca"]["x"][train]), torch.from_numpy(g))
    folds = [(Subset(ds, tr), Subset(ds, te)) for tr, te in splitter.split(g, groups=g)]
    shared = sum(len(set(g[fit.indices]) & set(g[val.indices])) for fit, val in folds)
    once = np.bincount(np.concatenate([val.indices for _, val in folds]), minlength=len(g))
    return shared == 0 and bool((once == 1).all()), (f"{len(folds)} folds, {shared} groups in both fit and "
                                                     f"validation, every train compound validated once: "
                                                     f"{bool((once == 1).all())}")


check("Cross-validation folds (GroupKFold) + Subset: no compound group in both parts of a fold", folds_ok,
      (GroupKFold(5),), (KFold(5, shuffle=True, random_state=42), True),
      "two compounds per group, split without groups")

# ---- every compound of the list in the cluster maps ------------------------------------------------------------------
modelled = set(data["pca"]["compound_id"].tolist())


def all_clustered(c):
    missing = len(listed - set(c["compound_id"].tolist()))
    no_cluster = sum(int((c[f"{s}_cluster"] < 1).sum()) for s in SETS)
    wrong = sum((cid in modelled) != bool(used) for cid, used in zip(c["compound_id"].tolist(), c["in_model"].tolist()))
    return missing == 0 and no_cluster == 0 and wrong == 0, (
        f"{len(c['compound_id'])} of {len(listed)} compounds of the list clustered ({int(c['in_model'].sum())} with "
        f"an in vitro value, {int((c['in_model'] == 0).sum())} prediction group); {missing} missing, {no_cluster} "
        f"without a cluster, {wrong} marked wrongly")


first_new = int(np.flatnonzero(comp["in_model"] == 0)[0])
dropped = {k: np.delete(v, first_new) for k, v in comp.items() if k != "x_median"}
check("Every compound of the list (but those set aside in fu_tensors.py) is in the cluster maps of every set; "
      "measured or prediction group marked right", all_clustered, (comp,), (dropped,),
      "one prediction-group compound removed")

# ---- rebuild ----------------------------------------------------------------------------------------------------------
FILES = [f"fu_{s}.safetensors" for s in SETS] + ["fu_compounds.safetensors"]
with tempfile.TemporaryDirectory() as tmp:
    shutil.copy(db, Path(tmp) / db.name)
    shutil.copy(out / "clusters.safetensors", Path(tmp) / "clusters.safetensors")   # the shared cluster design
    subprocess.run([sys.executable, str(Path(__file__).with_name("fu_tensors.py")), str(Path(tmp) / db.name)],
                   check=True, stdout=subprocess.DEVNULL)
    rebuilt = {f: hashlib.sha256((Path(tmp) / f).read_bytes()).hexdigest() for f in FILES}
original = {f: hashlib.sha256((out / f).read_bytes()).hexdigest() for f in FILES}
changed = bytearray((out / FILES[0]).read_bytes())
changed[-1] ^= 1
flipped = {**original, FILES[0]: hashlib.sha256(bytes(changed)).hexdigest()}


def same_bytes(a, b):
    return a == b, "; ".join(f"{f} {a[f][:12]} vs {b[f][:12]}" for f in FILES)


check("Rebuilding the model inputs from the same database gives byte-identical files", same_bytes,
      (original, rebuilt), (flipped, rebuilt), "one byte of fu_pca.safetensors changed")

with pd.ExcelWriter(out / "fu_check.xlsx") as xl:
    pd.DataFrame(results).to_excel(xl, sheet_name="Checks", index=False)
failed = sum(r["result"] == "FAIL" for r in results)
caught = sum(r["negative control result"] == "caught" for r in results)
print(f"fu_check: {len(results) - failed}/{len(results)} passed, {caught}/{len(results)} negative controls caught "
      "-> fu_check.xlsx")
sys.exit(1 if failed else 0)
