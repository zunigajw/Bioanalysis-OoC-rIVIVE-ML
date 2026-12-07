"""QSRR working spreadsheet: every analyte in Peaks.xlsx, every compound of the full analyte list and every ChEMBL
compound with a plasma protein binding (PPB) or fraction unbound (Fu) record of an assay on human material, each linked
to one compound of the compound list and its structure.

An isotope-labelled internal standard (name ending in -d<n> or -13C<n>) is the same compound as its parent.
A name is first written plainly (typographic primes and mathematical letters as plain characters, spaces collapsed)
and corrected where it is misspelled (SPELLING). A name that is already in the compound list (same name, a listed
spelling of it, or the same InChIKey) uses that row. Any other name is searched in PubChem (SEARCH gives the name
searched when the name itself is not a PubChem synonym); the largest fragment, uncharged, is kept and added to the end
of the compound list, so the compound IDs already in use do not change. Names already in the working spreadsheet are
not searched again and keep their compound links, so later runs need PubChem only for new names. A compound added from
PubChem is searched again when its search name in SEARCH changes; its structure in the compound list is then replaced
(same row, same compound ID).

Input : data/Peaks.xlsx; data/QSRR Experimental Checklist Audit.xlsx (sheet Analyte List, the full
        analyte list); data/compound_list.csv; PubChem PUG REST (replies cached in output/cache)
Output: data/QSRR Working Spreadsheet.xlsx (Analytes, Full list, Not found, Source); new compounds appended
        to data/compound_list.csv
Usage : python scripts/qsrr_working_spreadsheet.py
"""
import csv
import hashlib
import io
import json
import re
import sys
import time
import unicodedata
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parent.parent
PEAKS = ROOT / "data" / "Peaks.xlsx"
FULL_LIST = ROOT / "data" / "QSRR Experimental Checklist Audit.xlsx"
FULL_LIST_SHEET, FULL_LIST_COLUMN = "Analyte List", "Compound"
SUITABILITY = "Method Suitability: HILIC, RP, Both, GC"
NOT_COMPOUNDS = {"X"}   # placeholder entries of the full list
MW_MAX = 1200.0         # small molecules only: a compound of this weight or more is left out of the compound list
TOO_HEAVY = f"not a small molecule: MW >= {MW_MAX:.0f}"
COMPOUND_LIST = ROOT / "data" / "compound_list.csv"
WORKING = ROOT / "data" / "QSRR Working Spreadsheet.xlsx"
CACHE = ROOT / "output" / "cache" / "pubchem"
API = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{}/property/SMILES,InChIKey,Title/JSON"
LABELLED = re.compile(r"-(d\d+|13C\d+)$")
SPELLING = {   # name as written -> the same compound's name in compound_list.csv (or its correct spelling)
    "2S-3S-Hydroxybupropion": "Hydroxybupropion,2S,3S-", "3-Acetamidophenol": "Acetominodophenol,3-",
    "6-Alpha-Naloxol": "Naloxol, 6-alpha-", "Alpha-Hydroxymidazolam": "Hydroxymidazolam, Alpha",
    "Benzyl Butyl Phthalate": "Benzylbutyl Phthalate", "Benzylpenicillin": "Penicillin G",
    "DEHP": "Di(2-ethylhexyl) phthalate (DEHP)", "Flibanserin": "Fibanserin", "Fluridone": "Fluridon",
    "Hydroxychloroquine": "Hydrochloroquine", "Imazamox": "Imazomox", "Lumefantrine": "Lumfantrine",
    # full analyte list
    "Atorvastatin, Hydroxy-4": "Hydroxy-4-Atorvastatin",
    "Atorvastatin, Hydroxy-4 Lactone": "Hydroxy-4-Atorvastatin Lactone",
    "Benzylpenicillin (Penicillin G)": "Penicillin G", "Bupropion, Hydroxy": "Hydroxybupropion",
    "Bupropion,2S,3S-Hydroxy": "Hydroxybupropion,2S,3S-", "Chloroquine, Hydro": "Hydrochloroquine",
    "Dehydroartemisinin": "Dihydroartemisinin", "dehp Di(2-ethylhexyl) phthalate (DEHP)":
    "Di(2-ethylhexyl) phthalate (DEHP)", "Diclofenac, Hydroxy": "Hydroxydiclofenac",
    "Dis(2-ethyl)hexyl adipate": "Bis(2-ethyl)hexyl adipate", "Fentanyl Metabolite, Norfentanyl": "Norfentanyl",
    "Fluoxetine Metabolite, Norfluoxetine": "Norfluoxetine", "Hydroxy-4-benzoate": "Hydroxy 4-Benzoate",
    "Ketoglutaric Acid,alpha": "Ketoglutonic Acid-alpha", "Lysine, L": "Lysine",
    "Mathanesulfonic acid": "Methanesulfonic acid", "Meloxicam, Hydroxy-5": "Hydroxy-5 Meloxicam",
    "Methyl(3)-1-phenyl-2-Pyrazoline-5-one": "3-Methyl-1-phenyl-2-pyrazolin-5-one",
    "3-Methylphenyl-2-pyrazoline-5-one": "3-Methyl-1-phenyl-2-pyrazolin-5-one",
    "methyl-B-Cyclodextrin": "Methyl-beta-cyclodextrin", "Midazolam,Hydroxy Alpha": "Hydroxymidazolam, Alpha",
    "Naloxone-3-β-D-glucuronide": "Naloxone-3-beta-D-glucuronide", "Omeprazole, Hydroxy-4": "Hydroxy-5 Omeprazole",
    "Pantaprazole": "Pantoprazole", "Pioglitazone, Hydroxy": "Hydroxy Pioglitazone", "Pregablin": "Pregabalin",
    "Rose Bengal Lactose": "Rose Bengal Lactone", "Strychaine": "Strychnine",
    "tert-Buthyl Pitavastatin": "tert-Butyl Pitavastatin", "Terrfenadine Metabolite, Fexofenadine": "Fexofenadine",
    "Tolbutamide, Hydroxy-4": "Hydroxy-4 Tolbutamide", "Valine, L": "Valine", "Valsartan (Diovan)": "Valsartan"}
SEARCH = {     # name -> name searched in PubChem when the name itself is not a PubChem synonym
    "(+)-JWH-018N-4 Hydroxypentyl": "JWH-018 N-(4-hydroxypentyl) metabolite",
    "(+)-MDA (HCl)*": "3,4-Methylenedioxyamphetamine",
    "6PPD": "N-(1,3-Dimethylbutyl)-N'-phenyl-p-phenylenediamine",
    "Benzamide SB-431542": "SB-431542", "Citrate tribasic": "citric acid", "Estradiol-Beta": "estradiol",
    "Hydroxy 4-Benzoate": "4-hydroxybenzoic acid", "Hydroxy Pioglitazone": "hydroxypioglitazone",
    "Hydroxy-4 Tolbutamide": "4-hydroxytolbutamide", "Hydroxy-4-Atorvastatin": "p-hydroxyatorvastatin",
    "Hydroxy-4-Atorvastatin Lactone": "4-hydroxy atorvastatin lactone",
    "Hydroxy-5 Meloxicam": "5-hydroxymethyl meloxicam", "Hydroxy-5 Omeprazole": "5-hydroxyomeprazole",
    "Inositol, Myo": "myo-inositol", "Ketoglutonic Acid-alpha": "alpha-ketoglutaric acid",
    "Mesitoyl Chloride": "2,4,6-trimethylbenzoyl chloride", "Methyl Behenate": "methyl docosanoate",
    "Methyl Eicosenoate": "methyl cis-11-eicosenoate", "Methyl cis-13-docosenoate": "methyl erucate",
    "Methyl-4-hydroxybenzoate": "methylparaben", "Morphine Glucuronide": "morphine-3-glucuronide",
    "Naloxone-3-beta-D-glucuronide": "naloxone 3-glucuronide", "Naphth-1-ol": "1-naphthol",
    "Norketamine (HCl)*": "norketamine", "Phenyl methyl sulfonyl fluoride": "phenylmethanesulfonyl fluoride",
    "Propyl-4-hydroxybenzoate": "propylparaben", "Sudan Black": "Sudan Black B",
    "Tert-butyl 2+3-methoxy-4-phenol": "2-tert-butyl-4-methoxyphenol",   # main isomer of butylated hydroxyanisole
    "Zidovudine Gucuronide": "zidovudine glucuronide", "cAMP": "cyclic AMP",
    "n-Butyl-4-hydroxybenzoate": "butylparaben", "Dodecyl Benzene Sulfonic Acid": "4-dodecylbenzenesulfonic acid",
    # full analyte list
    "B-Hydroxy-isovaleric Acid": "3-hydroxyisovaleric acid",
    "Butylated hydroxytoluene": "2,6-di-tert-butyl-4-methylphenol",
    "Camptothecin, 7-ethyl-10-hydroxy": "SN-38", "CiS-ACPD (191.18)": "cis-ACPD", "Cysteine, L": "L-cysteine",
    "D-AP5 (197.13)": "D-AP5", "Dextrorphan, N-desmethyl": "(+)-3-hydroxymorphinan",
    "Dianisidine (3,3-Dimethoxybenzidine)": "o-dianisidine", "Ethyl-4-hydroxy-benzoate": "ethylparaben",
    "Glycerol Phosphate": "glycerol 3-phosphate", "Ivermectin": "ivermectin B1a",   # main component of ivermectin
    "Laduviglusib (CHIR99021)": "CHIR-99021", "Methyl Prednisone": "methylprednisone",
    "Muricholic acid, β-": "beta-muricholic acid"}
LINK = ["Compound", "Structure source", "PubChem CID", "PubChem name searched", "PubChem title"]
COLUMNS = ["Analyte", "Labelled internal standard", *LINK[:1], "Compound ID", *LINK[1:], "SMILES", "InChIKey", "Peaks"]
LIST_COLUMNS = ["Name in the list", SUITABILITY, "Compound", "Compound ID", *LINK[1:], "SMILES", "InChIKey",
                "Peaks of the compound"]
FROM_PUBCHEM = "PubChem (largest fragment, uncharged)"
CHEMBL_API = "https://www.ebi.ac.uk/chembl/api/data"
PROTEIN_BINDING = ("PPB", "Fu")   # ChEMBL standard types: plasma protein binding (% bound), fraction unbound
HUMAN_TAX_ID = "9606"             # records of assays on human material only
CHEMBL_CACHE = ROOT / "output" / "cache" / "chembl_protein_binding"
FROM_CHEMBL = "ChEMBL (largest fragment, uncharged)"
PB_COLUMNS = ["ChEMBL ID", "ChEMBL name", "Compound", "Compound ID", "Structure source", "PPB records (human)",
              "Fu records (human)", "SMILES", "InChIKey"]
largest, uncharger = rdMolStandardize.LargestFragmentChooser(), rdMolStandardize.Uncharger()


def clean(name):
    """Name written plainly: compatibility characters as plain ones, primes as apostrophes, spaces collapsed."""
    text = unicodedata.normalize("NFKC", str(name)).replace("′", "'").replace("’", "'")
    return re.sub(r"\s+", " ", text).strip()


def key(name):
    return clean(name).lower()


def inchikey(smiles):
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return Chem.MolToInchiKey(mol) if mol else None


def too_heavy(smiles):
    """True for a compound outside the project's applicability domain: small molecules only, MW < MW_MAX.
    His rule 20261206, after the ChEMBL protein-binding pull brought in peptides up to MW 6189 (enfuvirtide,
    exenatide, liraglutide) and the glycopeptide antibiotics. It also covers the three he had named by hand
    (methyl-beta-cyclodextrin 1303, vitamin B12 1272, vancomycin 1449), so no separate list is needed."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return mol is not None and Descriptors.MolWt(mol) >= MW_MAX


def parent_structure(smiles):
    """Largest fragment, uncharged where a neutral form exists (salts and counter-ions removed)."""
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(uncharger.uncharge(largest.choose(mol))) if mol else None


def pubchem(name):
    """First PubChem record for a name, or None; replies are cached, so a name is asked for once."""
    path = CACHE / (hashlib.sha1(name.encode()).hexdigest() + ".json")
    if path.exists():
        return json.loads(path.read_text())["record"]
    url = API.format(urllib.parse.quote(name, safe=""))
    for wait in (2, 5, 10, 20, 40):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code in (200, 404):
                break
            print(f"    PubChem HTTP {r.status_code}, retrying in {wait} s")
        except requests.RequestException as e:
            print(f"    PubChem {type(e).__name__}, retrying in {wait} s")
        time.sleep(wait)
    else:
        sys.exit(f"PubChem request failed: {name}")
    record = r.json()["PropertyTable"]["Properties"][0] if r.status_code == 200 else None
    path.parent.mkdir(parents=True, exist_ok=True)
    utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    path.write_text(json.dumps({"retrieved_utc": utc, "name": name, "record": record}))
    time.sleep(0.25)   # PubChem allows 5 requests per second
    return record


def chembl(endpoint, params):
    """ChEMBL web services reply; cached, so a request is made once."""
    path = CHEMBL_CACHE / (hashlib.sha1(json.dumps([endpoint, params], sort_keys=True).encode()).hexdigest() + ".json")
    if path.exists():
        return json.loads(path.read_text())["reply"]
    for wait in (2, 5, 10, 20, 40, 80):
        try:
            r = requests.get(f"{CHEMBL_API}/{endpoint}.json", params=params, timeout=180)
            if r.status_code == 200:
                break
            print(f"    ChEMBL HTTP {r.status_code}, retrying in {wait} s")
        except requests.RequestException as e:
            print(f"    ChEMBL {type(e).__name__}, retrying in {wait} s")
        time.sleep(wait)
    else:
        sys.exit(f"ChEMBL request failed: {endpoint} {params}")
    path.parent.mkdir(parents=True, exist_ok=True)
    utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    path.write_text(json.dumps({"retrieved_utc": utc, "endpoint": endpoint, "params": params, "reply": r.json()}))
    return r.json()


def protein_binding_compounds():
    """Every ChEMBL molecule with a plasma protein binding (PPB) or fraction unbound (Fu) record from an assay on
    human material, with its name, structure and the number of records of each kind, in ChEMBL ID order."""
    records = []
    for kind in PROTEIN_BINDING:
        offset, total = 0, 1
        while offset < total:
            page = chembl("activity", {"standard_type": kind, "limit": 1000, "offset": offset,
                                       "only": "molecule_chembl_id,assay_chembl_id,standard_type,canonical_smiles,"
                                               "molecule_pref_name"})
            records += page["activities"]
            total, offset = page["page_meta"]["total_count"], offset + 1000
    assays = sorted({r["assay_chembl_id"] for r in records})
    taxon = {}
    for i in range(0, len(assays), 200):
        page = chembl("assay", {"assay_chembl_id__in": ",".join(assays[i:i + 200]), "limit": 1000,
                                "only": "assay_chembl_id,assay_tax_id"})
        taxon.update({a["assay_chembl_id"]: str(a["assay_tax_id"]) for a in page["assays"]})
    molecules = {}
    for r in records:
        if taxon.get(r["assay_chembl_id"]) != HUMAN_TAX_ID or r["standard_type"] not in PROTEIN_BINDING:
            continue
        m = molecules.setdefault(r["molecule_chembl_id"], {"chembl_id": r["molecule_chembl_id"], "smiles": None,
                                                           "name": r.get("molecule_pref_name"), "PPB": 0, "Fu": 0})
        m[r["standard_type"]] += 1
        m["smiles"] = m["smiles"] or r.get("canonical_smiles")
        m["name"] = m["name"] or r.get("molecule_pref_name")
    print(f"  ChEMBL: {len(records)} PPB and Fu records of {len(assays)} assays; {len(molecules)} molecules with a "
          "human record")
    return [molecules[c] for c in sorted(molecules, key=lambda c: int(c.replace("CHEMBL", "")))]


def list_name(chembl_name, chembl_id):
    """ChEMBL preferred name in sentence case (code names such as SB-431542 kept as they are), else the ChEMBL ID."""
    if not chembl_name:
        return chembl_id
    return chembl_name if re.search(r"[A-Z]{2,}-?\d", chembl_name) else chembl_name.capitalize()


def kept_sheet(sheet, index):
    """Links of an earlier run of this script, by name as written (empty on the first run)."""
    try:
        old = pd.read_excel(WORKING, sheet_name=sheet, dtype={"PubChem CID": "Int64"})
    except (FileNotFoundError, ValueError):
        return {}
    return {clean(n): r for n, r in old.drop_duplicates(index).set_index(index).iterrows()}


raw = COMPOUND_LIST.read_bytes()
EOL = b"\r\n" if b"\r\n" in raw else b"\n"
listed = pd.read_csv(io.BytesIO(raw), dtype=str)
names = [str(n).strip() for n in listed.Compound]
smiles = [str(s).strip() for s in listed.SMILES]
n_listed = len(names)
by_name = {key(n): i for i, n in reversed(list(enumerate(names)))}
by_inchikey = {}
for i, s in enumerate(smiles):
    ik = inchikey(s)
    if ik:
        by_inchikey.setdefault(ik, i)
added, replaced, left_out_heavy = [], {}, []


def resolve(written, old):
    """Compound of one name: kept from the last run, a listed name, or PubChem (added to the list when new)."""
    name = SPELLING.get(written, written)
    searched = [n for n in dict.fromkeys((SEARCH.get(name), name)) if n]
    out = {}
    if old is not None and pd.notna(old["Compound"]):
        same_search = clean(str(old["PubChem name searched"])) == clean(" / ".join(searched))
        if old["Structure source"] != FROM_PUBCHEM or same_search:
            return {c: old[c] for c in LINK}
    elif key(name) in by_name:
        return {"Compound": names[by_name[key(name)]], "Structure source": "compound_list.csv"}
    record = next((r for r in map(pubchem, searched) if r), None)
    out["PubChem name searched"] = " / ".join(searched)
    if record is None:
        return out | {"Structure source": "not found in PubChem"}
    structure = parent_structure(record["SMILES"])
    ik = inchikey(structure)
    out |= {"PubChem CID": int(record["CID"]), "PubChem title": record.get("Title")}
    if ik is None:
        return out | {"Structure source": "PubChem structure not read by RDKit"}
    if ik not in by_inchikey and too_heavy(structure):
        left_out_heavy.append(name)
        return out | {"Structure source": TOO_HEAVY}   # a name in his own list: the row stays, with no compound
    if old is not None and pd.notna(old["Compound"]) and ik not in by_inchikey:   # search name changed
        i = by_name[key(old["Compound"])]
        replaced[i] = structure
        smiles[i] = structure
        by_inchikey[ik] = i
        return out | {"Compound": names[i], "Structure source": FROM_PUBCHEM}
    if ik in by_inchikey:
        return out | {"Compound": names[by_inchikey[ik]], "Structure source": "compound_list.csv (same InChIKey)"}
    names.append(name)
    smiles.append(structure)
    by_name[key(name)] = by_inchikey[ik] = len(names) - 1
    added.append((name, structure))
    return out | {"Compound": name, "Structure source": FROM_PUBCHEM}


def described(row):
    """Compound ID, SMILES and InChIKey of a linked compound."""
    i = by_name.get(key(row["Compound"])) if isinstance(row.get("Compound"), str) else None
    return {} if i is None else {"Compound ID": i + 1, "SMILES": smiles[i], "InChIKey": inchikey(smiles[i])}


# ---- analytes of Peaks.xlsx ----------------------------------------------------------------------------------------------
peaks = pd.read_excel(PEAKS)
counts = peaks.Analyte.value_counts()
kept = kept_sheet("Analytes", "Analyte")
rows = []
for analyte in sorted(counts.index):
    parent = clean(LABELLED.sub("", analyte))
    row = {"Analyte": analyte, "Labelled internal standard": "Yes" if parent != clean(analyte) else "No"}
    row.update(resolve(parent, kept.get(clean(analyte))))
    row.update(described(row))
    row["Peaks"] = int(counts[analyte])
    rows.append(row)
table = pd.DataFrame(rows, columns=COLUMNS).astype({"Compound ID": "Int64", "PubChem CID": "Int64"})
peaks_of = table.dropna(subset=["Compound ID"]).groupby("Compound ID").Peaks.sum().to_dict()

# ---- full analyte list ---------------------------------------------------------------------------------------------------
full = pd.read_excel(FULL_LIST, sheet_name=FULL_LIST_SHEET, dtype=str)
full = full[full[FULL_LIST_COLUMN].notna() & ~full[FULL_LIST_COLUMN].map(clean).isin(NOT_COMPOUNDS)]
kept = kept_sheet("Full list", "Name in the list")
rows = []
for written, suitability in zip(full[FULL_LIST_COLUMN], full[SUITABILITY]):
    row = {"Name in the list": written, SUITABILITY: suitability}
    row.update(resolve(clean(written), kept.get(clean(written))))
    row.update(described(row))
    row["Peaks of the compound"] = int(peaks_of.get(row.get("Compound ID"), 0))
    rows.append(row)
full_table = pd.DataFrame(rows, columns=LIST_COLUMNS).astype({"Compound ID": "Int64", "PubChem CID": "Int64"})

# ---- ChEMBL: every compound with a human plasma protein binding (PPB) or fraction unbound (Fu) record ----------------
rows = []
for m in protein_binding_compounds():
    structure = parent_structure(m["smiles"]) if m["smiles"] else None
    ik = inchikey(structure) if structure else None
    row = {"ChEMBL ID": m["chembl_id"], "ChEMBL name": m["name"], "PPB records (human)": m["PPB"],
           "Fu records (human)": m["Fu"]}
    if ik is None:
        row["Structure source"] = "ChEMBL structure not read by RDKit" if m["smiles"] else "no structure in ChEMBL"
    elif ik in by_inchikey:
        row.update({"Compound": names[by_inchikey[ik]], "Structure source": "compound_list.csv (same InChIKey)"})
    elif too_heavy(structure):
        left_out_heavy.append(list_name(m["name"], m["chembl_id"]))
        continue        # outside the applicability domain: no row at all, so there is nothing to explain later
    else:
        name = list_name(m["name"], m["chembl_id"])
        if key(name) in by_name:
            name = f"{name} ({m['chembl_id']})"
        names.append(name)
        smiles.append(structure)
        by_name[key(name)] = by_inchikey[ik] = len(names) - 1
        added.append((name, structure))
        row.update({"Compound": name, "Structure source": FROM_CHEMBL})
    row.update(described(row))
    rows.append(row)
pb_table = pd.DataFrame(rows, columns=PB_COLUMNS).astype({"Compound ID": "Int64"})

# ---- compound list: corrected structures in place, new compounds at the end ----------------------------------------------
if added or replaced:   # same encoding and line endings as the file; other rows are not touched
    lines = raw.split(EOL)
    if len(lines) != n_listed + 2 or lines[-1] != b"":
        sys.exit("compound_list.csv: expected one line per compound and a final line ending")
    for i, structure in replaced.items():
        buffer = io.StringIO()
        csv.writer(buffer, lineterminator="").writerow([names[i], structure])
        lines[i + 1] = buffer.getvalue().encode("utf-8")
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator=EOL.decode()).writerows(added)
    COMPOUND_LIST.write_bytes(EOL.join(lines) + buffer.getvalue().encode("utf-8"))

missing =pd.concat([table[table.Compound.isna()].assign(Source="Peaks.xlsx").rename(columns={"Analyte": "Name"}),
                     full_table[full_table.Compound.isna()].assign(Source="Full analyte list")
                     .rename(columns={"Name in the list": "Name"})])[["Source", "Name", "PubChem name searched"]]
retrieved = sorted(json.loads(p.read_text())["retrieved_utc"] for p in CACHE.glob("*.json")) if CACHE.exists() else []
source = pd.DataFrame(
    [["Analytes", f"{len(table)} names in Peaks.xlsx; {int((table['Labelled internal standard'] == 'Yes').sum())} "
                  "isotope-labelled internal standards linked to their parent compound"],
     ["Full list", f"{len(full_table)} names in {FULL_LIST.name}, sheet {FULL_LIST_SHEET} "
                   f"({full_table.Compound.nunique()} compounds)"],
     ["ChEMBL protein binding", f"{len(pb_table)} ChEMBL molecules with a PPB or Fu record of an assay on human "
                                "material (assay tax ID 9606) -> "
                                f"{pb_table.Compound.nunique()} compounds (sheet ChEMBL protein binding)"],
     ["Compounds", f"{len(names)} in compound_list.csv; Compound ID = row in compound_list.csv"],
     ["Applicability domain", f"small molecules only: MW < {MW_MAX:.0f}; a heavier structure never enters the "
                              f"compound list. {len(left_out_heavy)} were turned away on this run"],
     ["Same compound", "same name, a spelling listed in the code, or the same InChIKey as a compound_list.csv row"],
     ["PubChem", "PUG REST, first record for the name; largest fragment, uncharged"],
     ["First PubChem search (UTC)", retrieved[0] if retrieved else "none"],
     ["Not found", f"{len(missing)} names without a structure (sheet Not found); left out of the compound list "
                   "until a structure is added"]], columns=["Item", "Value"])
with pd.ExcelWriter(WORKING) as xl:
    table.to_excel(xl, sheet_name="Analytes", index=False)
    full_table.to_excel(xl, sheet_name="Full list", index=False)
    pb_table.to_excel(xl, sheet_name="ChEMBL protein binding", index=False)
    missing.to_excel(xl, sheet_name="Not found", index=False)
    source.to_excel(xl, sheet_name="Source", index=False)
print(f"qsrr_working_spreadsheet: {len(table)} analytes, {len(full_table)} names of the full list and "
      f"{len(pb_table)} ChEMBL protein-binding molecules -> "
      f"{len(names)} compounds in compound_list.csv ({len(added)} added, {len(replaced)} structures corrected, "
      f"{len(left_out_heavy)} left out with MW >= {MW_MAX:.0f}); "
      f"{len(missing)} names without a structure -> QSRR Working Spreadsheet.xlsx")
