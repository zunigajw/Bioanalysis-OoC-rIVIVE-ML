"""Model inputs: database -> train and eval tensors (safetensors), split by scaffold group so nothing leaks.

One sample = one compound whose SMILES RDKit could read.
  x : the RDKit descriptors (alphabetical), then the Morgan fingerprint bits
  y : every ADME parameter in the database, one column per parameter, system (in vivo / in vitro / unspecified)
      and unit, plus the ICE fraction unbound; NaN where there is no value, y_mask = True where there is one.
Protein binding is on one scale, the fraction unbound in plasma (fu): ICE fu and ChEMBL Fu as reported (all 0-1),
ChEMBL PPB (% bound) as fu = 1 - PPB / 100. F and Fa are fractions too (% / 100). Every other unit is converted to
one unit per column with the factors in UNITS; units that need a body weight (mL/min vs mL/min/kg) stay in their
own column. Exact values only (relation '=' or none given); censored values (<, >, ~) are left out and counted.
A compound with several values in one column gets their median.
Groups: Bemis-Murcko scaffold of the largest fragment, without stereochemistry; scaffolds that share an InChIKey
skeleton (first block) are merged, so duplicates, salts and stereoisomers stay together. Whole groups go to train
or eval, and the train groups are dealt into N_FOLDS cross-validation folds. The group order comes from SHA-256 of
"<SEED>:<scaffold>", so the same database always gives the same files, byte for byte.
Missing descriptor values are filled with the median of the TRAIN compounds only (tensor x_median in train).

Input : tables compounds, rdkit_descriptors, morgan_fingerprints, chembl_adme, ice_fraction_unbound, sources
Output: data/inputs/train.safetensors, data/inputs/eval.safetensors, and output/tensors.xlsx
        (the model inputs are the deliverable of the ETL, so they sit in data/inputs; output/ holds what the
        models and the reports produce afterwards)
Usage : python scripts/tensors.py <database.db> [folder for the safetensors, default data/inputs]
"""
import hashlib
import json
import sqlite3
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from safetensors.numpy import load_file, save_file

RDLogger.DisableLog("rdApp.*")
SEED = 42
EVAL_FRACTION = 0.20
N_FOLDS = 5
ICE = {"fu httk human [fraction]": "httk, Human Plasma Fraction Unbound",          # measured
       "fu httk rat [fraction]": "httk, Rat Plasma Fraction Unbound",              # measured
       "fu OPERA human, predicted [fraction]": "OPERA, Human Plasma Fraction Unbound"}   # QSAR prediction
UNITS = {   # unit as ChEMBL reports it -> (unit of the column, multiply by)
    "hr": ("h", 1), "ng.hr.mL-1": ("ng*h/mL", 1), "nM": ("nM", 1), "nmol/mg": ("nmol/mg", 1),
    "%": ("%", 1), "%ID": ("%", 1),
    "mL.min-1.kg-1": ("mL/min/kg", 1), "mL.min-1.g-1": ("mL/min/g", 1),
    "uL.min-1.(10^6cells)-1": ("uL/min/10^6 cells", 1), "ml/(min.mg)": ("mL/min/mg", 1),
    "uL/min/pmol": ("uL/min/pmol", 1), "nL/pmol/min": ("uL/min/pmol", 1e-3),
    "ml/min": ("mL/min", 1), "uL/min": ("mL/min", 1e-3), "L/hr": ("mL/min", 1000 / 60),
    "L/hr/1.73 m2": ("mL/min/1.73 m2", 1000 / 60),
    "L.kg-1": ("L/kg", 1), "l": ("L", 1), "L/1.73 m2": ("L/1.73 m2", 1),
    "ucm/s": ("10^-6 cm/s", 1), "10^-6 cm/s": ("10^-6 cm/s", 1), "10'-6 cm/s": ("10^-6 cm/s", 1),
    "nm/s": ("10^-6 cm/s", 0.1), "10^-5cm/s": ("10^-6 cm/s", 10), "10'-5 cm/s": ("10^-6 cm/s", 10),
    "10'-5cm/s": ("10^-6 cm/s", 10), "10'-4 cm/s": ("10^-6 cm/s", 100), "cm s-1": ("10^-6 cm/s", 1e6),
    "pmol/min": ("pmol/min", 1), "pmol/hr": ("pmol/min", 1 / 60), "nmol/min": ("pmol/min", 1000),
    "pmol/min/mg": ("pmol/min/mg", 1), "nmol/min/mg": ("pmol/min/mg", 1000), "pmol/min/U": ("pmol/min/U", 1)}
LEFT_OUT = {("AUC", "ug ml-1"): "a concentration unit, not an AUC unit",
            ("CL", "%"): "percent is not a clearance unit",
            ("Papp", "cm/s * 10E6"): "power of ten unclear; some records are % mass balance",
            ("Papp", "10'6cm/s"): "power of ten unclear", ("Papp", "10^6cm/s"): "power of ten unclear"}
SYSTEMS = ["in vivo", "in vitro", "unspecified"]
GROUPS = ["Absorption", "Distribution", "Metabolism", "Excretion"]
db = Path(sys.argv[1])
# Where the model inputs go: data/inputs of the project, or a folder given as the second argument. check.py passes
# a temporary folder so that it can rebuild from a copy of the database and compare the bytes without touching the
# real files.
INPUTS = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent.parent / "data" / "inputs"
con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)

compounds = pd.read_sql("SELECT compound_id, name, canonical_smiles, inchikey FROM compounds "
                        "WHERE parse_ok = 1 ORDER BY compound_id", con)
descriptors = pd.read_sql("SELECT compound_id, descriptor, value FROM rdkit_descriptors "
                          "ORDER BY compound_id, descriptor", con)
descriptors = descriptors.pivot(index="compound_id", columns="descriptor", values="value")
descriptors = descriptors.reindex(index=compounds.compound_id, columns=sorted(descriptors.columns))
bits = pd.read_sql("SELECT compound_id, n_bits, bitstring FROM morgan_fingerprints ORDER BY compound_id", con)
bits = bits.set_index("compound_id").reindex(compounds.compound_id)
n_bits = int(bits.n_bits.iloc[0])
fingerprints = np.array([[c == "1" for c in s] for s in bits.bitstring], dtype=np.float32)
fu = pd.read_sql("SELECT compound_id, assay, match_method, value FROM ice_fraction_unbound "
                 "WHERE endpoint = 'Fu' AND value IS NOT NULL ORDER BY compound_id, assay, match_method, value", con)
adme = pd.read_sql("SELECT compound_id, activity_id, adme_group, parameter, system, relation, value, units "
                   "FROM chembl_adme ORDER BY compound_id, activity_id", con)
sources = pd.read_sql("SELECT source, version FROM sources ORDER BY source", con)
con.close()


def largest_fragment(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return max(Chem.GetMolFrags(mol, asMols=True), key=lambda m: (m.GetNumHeavyAtoms(), Chem.MolToSmiles(m)))


parents = [largest_fragment(s) for s in compounds.canonical_smiles]
mw = dict(zip(compounds.compound_id, (Descriptors.MolWt(m) for m in parents)))


# Targets from ChEMBL: each value on its column's unit, or the reason it is left out.
def convert(r):
    """(label, unit, value) for one chembl_adme row, or (None, reason, None)."""
    if r.value is None or np.isnan(r.value):
        return None, "no value", None
    if r.relation not in (None, "="):
        return None, f"censored value ({r.relation})", None
    if (r.parameter, r.units) in LEFT_OUT:
        return None, LEFT_OUT[(r.parameter, r.units)], None
    if r.parameter == "PPB" and r.units == "%":
        return "fu from PPB", "fraction", 1 - r.value / 100
    if r.parameter in ("Fu", "Fa") and r.units is None:
        return r.parameter.lower() if r.parameter == "Fu" else r.parameter, "fraction", r.value
    if r.parameter in ("F", "Fa") and r.units == "%":
        return r.parameter, "fraction", r.value / 100
    if r.parameter == "Cmax" and r.units == "ug.mL-1":   # ug/mL -> nM with the parent molecular weight
        return r.parameter, "nM", r.value * 1e6 / mw[r.compound_id]
    if r.units in UNITS:
        unit, factor = UNITS[r.units]
        return r.parameter, unit, r.value * factor
    return None, "unit not in the conversion table" if r.units else "no unit reported", None


HOW = {("PPB", "%"): "fu = 1 - PPB / 100", ("F", "%"): "/ 100", ("Fa", "%"): "/ 100", ("Fu", None): "as reported",
       ("Fa", None): "as reported", ("Cmax", "ug.mL-1"): "x 1e6 / molecular weight"}
rows, columns = [], {}
for r in adme.itertuples(index=False):
    label, unit, value = convert(r)
    # A fraction must be 0-1 after the conversion. A value outside it (a fraction unbound of 99 reported without a
    # unit, a % bound above 100) was recorded on a scale the record does not state, so it is left out with the
    # reason rather than guessed at: the audit rule is instrument-recorded settings, never an inferred unit.
    if label is not None and unit == "fraction" and not 0 <= value <= 1:
        label, unit = None, f"fraction outside 0-1 after conversion ({r.parameter} {r.value:g} {r.units or 'no unit'})"
    if label is None:
        rows.append({**r._asdict(), "column": None, "reason": unit, "converted": None})
        continue
    name = f"{label} {r.system} [{unit}]"
    binding = r.parameter in ("Fu", "PPB")
    columns[name] = (0 if binding else 1, 0 if binding else GROUPS.index(r.adme_group), r.parameter.lower(),
                     label, SYSTEMS.index(r.system), unit)
    rows.append({**r._asdict(), "column": name, "reason": None, "converted": value})
records = pd.DataFrame(rows)
used = records[records.column.notna()]
chembl = used.groupby(["compound_id", "column"]).converted.median().unstack()
chembl = chembl.reindex(index=compounds.compound_id, columns=sorted(columns, key=columns.get))
# ICE: per compound and assay, the median of the exact-InChIKey records, else of the same-skeleton records.
fu = fu[fu.groupby(["compound_id", "assay"]).match_method.transform(lambda m: m == m.min())]   # 'inchikey' first
fu = fu.groupby(["compound_id", "assay"]).value.median().unstack().reindex(index=compounds.compound_id)
ice = pd.DataFrame({name: fu[a] if a in fu else np.nan for name, a in ICE.items()}, index=compounds.compound_id)
targets = pd.concat([ice, chembl], axis=1)
y = targets.to_numpy(np.float64)

# Groups: scaffold of the largest fragment, then merge scaffolds that share an InChIKey skeleton.
compounds["scaffold"] = [MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False) or "(acyclic)"
                         for m in parents]
root = {s: s for s in compounds.scaffold}


def find(s):
    while root[s] != s:
        s = root[s]
    return s


for _, same in compounds.groupby(compounds.inchikey.str[:14], sort=True):
    first, *rest = sorted({find(s) for s in same.scaffold})
    for s in rest:
        root[s] = first
compounds["group_scaffold"] = [find(s) for s in compounds.scaffold]
labels = sorted(compounds.group_scaffold.unique())
compounds["group"] = compounds.group_scaffold.map({s: i for i, s in enumerate(labels)})
size = compounds.group.value_counts().to_dict()


def rank(group):
    return hashlib.sha256(f"{SEED}:{labels[group]}".encode()).hexdigest()


# Eval: whole groups in seeded order, each added only if eval stays at or under EVAL_FRACTION of the compounds.
target, n_eval, eval_groups = round(EVAL_FRACTION * len(compounds)), 0, set()
for g in sorted(size, key=rank):
    if n_eval + size[g] <= target:
        eval_groups.add(g)
        n_eval += size[g]
# Folds: train groups from largest to smallest, each to the fold that has the fewest compounds so far.
fold_of, fold_n = {}, [0] * N_FOLDS
for g in sorted(set(size) - eval_groups, key=lambda g: (-size[g], rank(g))):
    k = fold_n.index(min(fold_n))
    fold_of[g] = k
    fold_n[k] += size[g]
compounds["split"] = np.where(compounds.group.isin(eval_groups), "eval", "train")
compounds["fold"] = compounds.group.map(fold_of).fillna(-1).astype(int)

# Features: float32; a descriptor that is missing (or too large for float32) is filled with the train median.
with np.errstate(over="ignore"):
    raw = descriptors.to_numpy(dtype=np.float64).astype(np.float32)
raw[~np.isfinite(raw)] = np.nan
train = (compounds.split == "train").to_numpy()
with warnings.catch_warnings():   # a descriptor missing for every train compound gets 0
    warnings.simplefilter("ignore", RuntimeWarning)
    median = np.nan_to_num(np.nanmedian(raw[train], axis=0), nan=0.0).astype(np.float32)
missing = np.isnan(raw)
x = np.hstack([np.where(missing, median, raw), fingerprints]).astype(np.float32)
compounds["n_descriptors_filled"] = missing.sum(axis=1)

# Metadata as ONE key holding sorted JSON: safetensors writes several keys in a random order, which would make
# the same tensors give different bytes on every run. Names are lists, so their order is kept.
features = list(descriptors.columns) + [f"morgan_{i}" for i in range(n_bits)]
info = {"features": features, "targets": list(targets.columns), "seed": SEED, "eval_fraction": EVAL_FRACTION,
        "n_folds": N_FOLDS, "sources": dict(zip(sources.source, sources.version)),
        "groups": "Bemis-Murcko scaffold of the largest fragment, no stereochemistry; merged by InChIKey skeleton"}
for split in ("train", "eval"):
    keep = (compounds.split == split).to_numpy()
    tensors = {"x": x[keep], "y": y[keep].astype(np.float32), "y_mask": ~np.isnan(y[keep]),
               "compound_id": compounds.compound_id.to_numpy(np.int64)[keep],
               "group": compounds.group.to_numpy(np.int64)[keep], "fold": compounds.fold.to_numpy(np.int64)[keep]}
    if split == "train":
        tensors["x_median"] = median
    INPUTS.mkdir(parents=True, exist_ok=True)
    # safetensors scrambles arrays that are not C-contiguous, and a frame of several columns comes out of pandas in
    # Fortran order: every array is made contiguous here and the file is read back.
    save_file({k: np.ascontiguousarray(v) for k, v in tensors.items()}, INPUTS / f"{split}.safetensors",
              metadata={"info": json.dumps({**info, "split": split}, sort_keys=True)})
    _back = load_file(INPUTS / f"{split}.safetensors")
    for _key, _value in tensors.items():
        if not np.allclose(_back[_key], _value, equal_nan=True):
            sys.exit(f"{split}.safetensors does not read back as written ({_key}): the array layout was scrambled")

# Spreadsheet: split per compound with every target, the targets and their units, what was left out, settings.
split_sheet = compounds[["compound_id", "name", "inchikey", "split", "fold", "group", "group_scaffold",
                         "n_descriptors_filled"]].merge(targets.reset_index(), on="compound_id")
summary = []
for name in targets.columns:
    have = targets[name].notna().to_numpy()
    if name in ICE:
        source, reported = f"ICE: {ICE[name]}", "fraction unbound, as reported"
    else:
        part = used[used.column == name].fillna({"units": ""})
        source = f"ChEMBL: {part.parameter.iloc[0]}"
        reported = "; ".join(f"{u or '(no unit)'} {HOW.get((p, u or None)) or 'x ' + format(UNITS[u][1], 'g')} "
                             f"({n} values)" for (p, u), n in part.groupby(["parameter", "units"]).size().items())
    summary.append({"column": name, "source": source, "units as reported -> conversion": reported,
                    "values used": len(used[used.column == name]) if name not in ICE else int(have.sum()),
                    "compounds": int(have.sum()), "train compounds": int((have & train).sum()),
                    "eval compounds": int((have & ~train).sum())})
left_out = (records[records.column.isna()].fillna({"units": "(no unit)", "relation": "(none)"})
            .groupby(["parameter", "system", "units", "relation", "reason"]).size().rename("values").reset_index())
settings = pd.DataFrame(
    [["Samples", "one per compound whose SMILES RDKit could read"],
     ["x", f"{len(descriptors.columns)} RDKit descriptors (alphabetical) + {n_bits} Morgan bits"],
     ["y", f"{targets.shape[1]} columns (sheet Targets); NaN where no value, y_mask = True where there is one"],
     ["Protein binding", "fraction unbound: ICE fu and ChEMBL Fu as reported; ChEMBL PPB as fu = 1 - PPB / 100"],
     ["Values used", "relation '=' or none given; censored values (<, >, ~) left out (sheet Left out)"],
     ["Several values", "median per compound and column"],
     ["Groups", "Bemis-Murcko scaffold of the largest fragment, no stereochemistry; merged by InChIKey skeleton"],
     ["Split", f"whole groups; eval up to {EVAL_FRACTION:.0%} of compounds; {N_FOLDS} folds inside train"],
     ["Seed", f"{SEED} (group order = SHA-256 of '<seed>:<scaffold>')"],
     ["Missing descriptors", "filled with the train median (tensor x_median)"],
     ["Load", "safetensors.torch.load_file('data/inputs/train.safetensors')"]], columns=["Item", "Value"])
with pd.ExcelWriter(db.parent / "tensors.xlsx") as xl:
    for sheet, df in {"Split": split_sheet, "Targets": pd.DataFrame(summary), "Left out": left_out,
                      "Source": settings}.items():
        df.to_excel(xl, sheet_name=sheet, index=False)

binding = [c for c in targets.columns if c.startswith("fu ")]
print(f"tensors: {len(compounds)} compounds in {len(labels)} scaffold groups -> train {int(train.sum())} "
      f"({len(size) - len(eval_groups)} groups, folds {fold_n}), eval {n_eval} ({len(eval_groups)} groups); "
      f"x {x.shape[1]} features; y {targets.shape[1]} columns ({len(binding)} fraction unbound), "
      f"{len(used)} of {len(records)} ChEMBL ADME values used -> train/eval.safetensors, tensors.xlsx")
