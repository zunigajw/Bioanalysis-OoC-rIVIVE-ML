"""Clinical fraction unbound in special populations: an independent check, and an empirical bound on fu.

Why this stage exists. The binding endpoint of this project is measured in human plasma in vitro, one number per
compound. Two things it cannot tell us are supplied here by an outside, clinical dataset.

The first is a bound. The same drug measured in a reference population and in renal impairment, hepatic impairment,
the elderly, children or inflammatory disease does not give the same fraction unbound, and the difference is
physiology rather than assay noise: albumin falls in renal and hepatic disease, alpha-1-acid glycoprotein rises in
inflammation, and a drug bound to one of them moves accordingly. The ratio of the two measurements is therefore an
empirical statement of how far fu can move for real patients, which is the right scale against which to read a
model's prediction interval. A model whose interval is narrower than the clinical spread of the same drug is
claiming a precision the quantity does not have.

The second is a label that the project has had no way to check. Kratochwil (Biochem. Pharmacol. 2002) separates
plasma protein binding into albumin binding, which dominates for acids, and alpha-1-acid glycoprotein binding,
which dominates for bases; the whole reason ionization.py exists is that this distinction is invisible to neutral
descriptors. This dataset names the major binding protein for each drug. Those names are independent of anything
computed here, so they test the charge classes ionization.py assigns: if the acids it finds are not the drugs
clinicians assign to albumin, then its chemistry is wrong, and this stage says so in a table rather than leaving
it to be assumed.

Source: Al-Qassabi J, Tan SPF, Phonboon P, Galetin A, Rostami-Hodjegan A, Scotcher D, "Facing the facts of altered
plasma protein binding: do current models correctly predict changes in fraction unbound in special populations?",
supplementary database, University of Manchester, DOI 10.48420/25243138.v1 (CC BY 4.0). Twelve sheets, one per
special population and binding protein, each row a drug with its fu in a reference population, the subgroup, its fu
in that subgroup, and the PMID or DOI it came from. No endpoint of this project is used to build any of it.

Compounds are matched to the project by name, normalized to letters and digits only. A clinical name that matches
nothing is reported rather than dropped silently, so the match rate is visible.

Input : data/manchester_clinical_fu.xlsx, output/ionization.safetensors, tables compounds
Output: output/clinical_fu.safetensors (per compound: reference fu, clinical bounds, binding protein) and
        output/clinical_fu.xlsx
Usage : python scripts/clinical_fu.py <database.db>
"""
import json
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from safetensors import safe_open
from safetensors.numpy import load_file, save_file

WORKBOOK = "manchester_clinical_fu.xlsx"
SKIP_SHEETS = ("Information", "Summary")
COLUMNS = {"Major Binding Protein": "protein", "Drug": "drug",
           "fu in reference population": "fu_reference",
           "Special population subgroup": "subgroup",
           "fu in special population": "fu_special",
           "Reference (PMID, DOI or website)": "source"}
# What ionization.py should be saying about a drug that clinicians assign to each protein. The rule is not
# symmetric, and writing it as "albumin takes the acids" would be wrong: albumin binds acids at its warfarin site
# and neutral lipophiles at its diazepam site, so an uncharged drug belongs there too. Alpha-1-acid glycoprotein is
# the discriminating one - it is a carrier for bases, and an anion has no business being assigned to it. "Both"
# makes no prediction and is left out of the score.
EXPECTED = {"HSA": ("anion", "neutral", "zwitterion"), "AAG": ("cation",)}


def normalize(name):
    """A drug name reduced to the letters and digits of its first component, for matching across two sources."""
    if not isinstance(name, str):
        return ""
    bare = re.split(r"[;,/(]", name)[0]
    return re.sub(r"[^a-z0-9]", "", bare.lower())


db = Path(sys.argv[1])
out = db.parent
workbook = db.parent.parent / "data" / WORKBOOK
if not workbook.exists():
    sys.exit(f"{workbook} is missing: the clinical database is not in the project")

book = pd.ExcelFile(workbook)
frames = []
for sheet in book.sheet_names:
    if sheet in SKIP_SHEETS:
        continue
    part = book.parse(sheet)
    missing = [c for c in COLUMNS if c not in part.columns]
    if missing:
        sys.exit(f"sheet '{sheet}' of {WORKBOOK} has no column {missing}: the workbook layout has changed")
    part = part[list(COLUMNS)].rename(columns=COLUMNS)
    part["population"] = re.sub(r"^\d+_", "", sheet).rsplit("_", 1)[0]
    frames.append(part)
records = pd.concat(frames, ignore_index=True)
records["protein"] = records.protein.astype(str).str.strip().str.upper().replace({"BOTH": "Both"})
records["protein"] = records.protein.where(records.protein.isin(["HSA", "AAG"]), "Both")
for column in ("fu_reference", "fu_special"):
    records[column] = pd.to_numeric(records[column], errors="coerce")
records = records[records.fu_reference.between(1e-5, 1) & records.fu_special.between(1e-5, 1)].copy()
records["key"] = records.drug.map(normalize)
records = records[records.key != ""]
# The clinical shift of one record: how far the special population moved from the reference, as a fold change.
records["fold_change"] = records.fu_special / records.fu_reference

con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
compounds = pd.read_sql("SELECT compound_id, name FROM compounds WHERE parse_ok = 1 ORDER BY compound_id", con)
con.close()
compounds["key"] = compounds.name.map(normalize)
lookup = compounds[compounds.key != ""].drop_duplicates("key").set_index("key").compound_id

records["compound_id"] = records.key.map(lookup)
matched = records[records.compound_id.notna()].copy()
matched["compound_id"] = matched.compound_id.astype(np.int64)
unmatched = sorted(set(records.drug[records.compound_id.isna()]))

# ---- one row per compound: the reference value, the clinical bounds, and the protein -------------------------------
by = matched.groupby("compound_id")
rows = pd.DataFrame({
    "fu reference": by.fu_reference.median(),
    "fu clinical low": by.apply(lambda p: min(p.fu_reference.min(), p.fu_special.min()), include_groups=False),
    "fu clinical high": by.apply(lambda p: max(p.fu_reference.max(), p.fu_special.max()), include_groups=False),
    "largest fold change": by.fold_change.apply(lambda v: max(v.max(), 1 / v.min()) if (v > 0).all() else np.nan),
    "records": by.size(),
    "populations": by.population.nunique(),
    "binding protein": by.protein.agg(lambda v: v.mode().iat[0] if len(v.mode()) else "Both"),
}).reset_index()
rows["clinical spread (log10)"] = np.log10(rows["fu clinical high"] / rows["fu clinical low"])

# ---- the independent check on the charge classes ionization.py assigns ---------------------------------------------
ion_file = out / "ionization.safetensors"
check = pd.DataFrame()
agreement = None
if ion_file.exists():
    with safe_open(ion_file, "np") as f:
        ion_info = json.loads(f.metadata()["info"])
    ion = load_file(ion_file)
    ion_frame = pd.DataFrame(ion["features"], index=ion["compound_id"], columns=ion_info["features"])
    classes = pd.Series(np.select(
        [ion_frame["Is anion"] == 1, ion_frame["Is cation"] == 1, ion_frame["Is zwitterion"] == 1],
        ["anion", "cation", "zwitterion"], default="neutral"), index=ion_frame.index)
    rows["charge class at pH 7.4"] = rows.compound_id.map(classes)
    call = rows[rows["binding protein"].isin(EXPECTED) & rows["charge class at pH 7.4"].notna()]
    if len(call):
        right = pd.Series([row["charge class at pH 7.4"] in EXPECTED[row["binding protein"]]
                           for _, row in call.iterrows()], index=call.index)
        agreement = float(right.mean())
        check = pd.crosstab(call["binding protein"], call["charge class at pH 7.4"])
        agp = call[call["binding protein"] == "AAG"]
        anions = call[call["charge class at pH 7.4"] == "anion"]
        agp_cations = float((agp["charge class at pH 7.4"] == "cation").mean()) if len(agp) else np.nan
        anion_albumin = float((anions["binding protein"] == "HSA").mean()) if len(anions) else np.nan
        print(f"charge class against the clinical binding protein, {len(call)} drugs: {agreement:.0%} fall in the "
              f"class their carrier predicts")
        print(f"  alpha-1-acid glycoprotein drugs that are cations: {agp_cations:.0%} of {len(agp)}")
        print(f"  anions assigned to albumin rather than to alpha-1-acid glycoprotein: {anion_albumin:.0%} of "
              f"{len(anions)}")
        print(check.to_string())

spread = rows["clinical spread (log10)"]
print(f"{len(records)} clinical records on {records.key.nunique()} drugs; {len(rows)} matched to this project "
      f"({len(unmatched)} names unmatched)")
print(f"clinical spread of fu, log10 units: median {spread.median():.3f}, 75% {spread.quantile(0.75):.3f}, "
      f"90% {spread.quantile(0.90):.3f}, largest {spread.max():.3f}")
print(f"  for comparison the within-compound assay spread of the modelled records is about 0.48 log10 units: a "
      f"prediction interval narrower than either is claiming more than the quantity supports")

meta = {"source": "Al-Qassabi et al., University of Manchester, DOI 10.48420/25243138.v1 (CC BY 4.0)",
        "workbook": WORKBOOK, "records": int(len(records)), "drugs": int(records.key.nunique()),
        "matched_compounds": int(len(rows)), "unmatched_names": unmatched,
        "populations": sorted(records.population.unique()),
        "columns": [c for c in rows.columns if c != "compound_id"],
        "charge_class_agreement": agreement,
        "expected": EXPECTED,
        "fitted_on": "nothing: this is an outside clinical dataset, used as a bound and as a check"}
numeric = [c for c in rows.columns if c not in ("compound_id", "binding protein", "charge class at pH 7.4")]
tensors = {"compound_id": rows.compound_id.to_numpy(np.int64),
           "values": rows[numeric].to_numpy(np.float32)}
meta["value_columns"] = numeric
save_file({k: np.ascontiguousarray(v) for k, v in tensors.items()}, out / "clinical_fu.safetensors",
          metadata={"info": json.dumps(meta, sort_keys=True)})
back = load_file(out / "clinical_fu.safetensors")
if not np.allclose(back["values"], rows[numeric].to_numpy(np.float32), equal_nan=True):
    sys.exit("clinical_fu.safetensors does not read back as written: the array layout was scrambled")

summary = pd.DataFrame(
    [["Source", "Al-Qassabi et al., Manchester, DOI 10.48420/25243138.v1 (CC BY 4.0)"],
     ["Records", f"{len(records)} drug-subgroup pairs over {records.key.nunique()} drugs"],
     ["Populations", ", ".join(sorted(records.population.unique()))],
     ["Matched to this project", f"{len(rows)} compounds by normalized name; {len(unmatched)} names unmatched"],
     ["Clinical spread of fu", f"median {spread.median():.2f} log10 units, 90th percentile "
                               f"{spread.quantile(0.90):.2f}, largest {spread.max():.2f}"],
     ["Binding protein check", "n/a" if agreement is None else
      f"{agreement:.0%} of drugs whose carrier is named fall in the charge class that carrier predicts "
      f"(albumin: anion, uncharged or zwitterion; alpha-1-acid glycoprotein: cation)"],
     ["Endpoint read", "none: an outside clinical dataset, used as a bound and as a check"]],
    columns=["Item", "Value"])
with pd.ExcelWriter(out / "clinical_fu.xlsx") as xl:
    summary.to_excel(xl, sheet_name="Source", index=False)
    rows.to_excel(xl, sheet_name="Compounds", index=False)
    matched.to_excel(xl, sheet_name="Records", index=False)
    if len(check):
        check.to_excel(xl, sheet_name="Protein against charge")
    pd.DataFrame({"unmatched clinical name": unmatched}).to_excel(xl, sheet_name="Unmatched", index=False)
print(f"clinical_fu: {len(rows)} compounds with a clinical fu bound -> clinical_fu.safetensors, clinical_fu.xlsx")
