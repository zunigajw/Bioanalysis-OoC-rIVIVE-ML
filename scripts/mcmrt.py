"""MCMRT: an external retention database, put into the same feature space and the same target as his own rows.

Zhang et al. 2024, "Generic and accurate prediction of retention times in liquid chromatography by post-projection
calibration", Communications Chemistry 7:54 (doi 10.1038/s42004-024-01135-0). 343 molecules, 30 chromatographic
methods, 10,073 retention times, released with the paper. Source file: Supplementary Data 1-14.xlsx from
github.com/Yanzi-Zhang-oss/Post-projection-calibration-of-retention-time-across-liquid-chromatography-setups,
kept in data/ so a build is reproducible without the network.

Why it is here. The retention models reach a test R2 near 0.4 on 696 rows; the limit is how much a descriptor set
can say about retention, not how the methods are encoded. MCMRT adds 9,983 usable retention times of 340 molecules
measured on 30 methods, which is an order of magnitude more retention behaviour than this study measured, over
chemistry this study does not cover. It is used for pretraining: a model fitted on MCMRT alone predicts a baseline
retention for every compound here, and the study's own models are then fitted on top of that baseline.

What is matched to his pipeline, so the two sets of rows are comparable at all:
  target      normalized % organic at the column outlet when the apex elutes, (outlet - initial) / (final -
              initial), read from each MCMRT method's own gradient programme at t - t0 - tD, exactly as
              chromatography.py and qsrr_tensors.py define it for this study.
  features    the same model features clusters.py selected, rebuilt from MCMRT structures with the same RDKit
              functions (rdkit_features.features and .ensemble, same conformer cache), plus the same method
              covariates qsrr_tensors.py builds, with one added: MCMRT runs acetonitrile on some methods and this
              study runs methanol on all of them, so the solvent is a covariate here and a constant there.
  rule        MW < MW_MAX (his rule 20261206) drops Vitamin B12, Vancomycin and Iodixanol.

What is assumed, and is not measured: MCMRT records no dwell volume for its instruments, so DWELL_VOLUME_ML is
assumed for all of them. Halving or doubling it moves the target by a median of 0.011 to 0.023 on a 0-to-1 scale,
against a model RMSE near 0.20, so it is small - but it is an assumption, and it is written into the output.

Compounds this study also measured are dropped from MCMRT before anything is fitted (OVERLAP_OUT): a pretrained
baseline that has seen a compound's retention, even on other instruments, is no longer external to the test rows
that compound sits in.

Input : data/<SOURCE>, output/clusters.safetensors, output/ooc_drug_ml.db
Output: output/mcmrt.safetensors (rows, features, target) and output/mcmrt.xlsx
Usage : python scripts/mcmrt.py <database.db>
"""
import json
import os
import re
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ionization import FEATURES as ION_FEATURES
from ionization import row_for as ion_row_for
from rdkit import Chem
from rdkit.Chem import MACCSkeys
from rdkit_features import NAMES, NAMES_3D, ensembles, features, number
from safetensors import safe_open
from safetensors.numpy import load_file, save_file

SOURCE = "MCMRT Supplementary Data 1-14.xlsx"
MW_MAX = 1200.0            # his rule 20261206: small molecules only
DWELL_VOLUME_ML = 0.10     # assumed; MCMRT records no dwell volume (see the note above)
POROSITY_FULL = 0.68       # every MCMRT column is a fully porous particle
S_LSS = 4.0                # the same single solvent-strength value chromatography.py uses, for k*
OVERLAP_OUT = True         # drop molecules this study also measured, so the baseline stays external
FRONT = 1e-6               # a target at or below this came off during the initial hold: not retained, not used
CHECK_COMPOUNDS = 12       # how many of his compounds are rebuilt to prove the feature space matches
CHECK_TOLERANCE = 1e-3     # relative gap allowed before the rebuild is called a mismatch
MACCS_BITS = 167           # the key set ionization.py uses, so "MACCS key 8" means the same bit in both
CHEMBERTA_MODEL = "seyonec/ChemBERTa-zinc-base-v1"     # as chemberta.py
CHEMBERTA_TOKENS, CHEMBERTA_BATCH = 128, 64
CHEMBERTA_OFFLINE = os.environ.get("CHEMBERTA_OFFLINE", "") not in ("", "0")

_started = time.perf_counter()


def step(message):
    """Every stage of this script reports when it finished. It embeds conformers, runs a transformer and rebuilds
    312 features for hundreds of structures, so a silent run gives no way to tell slow from stuck."""
    print(f"mcmrt [{time.perf_counter() - _started:6.1f}s] {message}", flush=True)


db = Path(sys.argv[1])
root = db.parent.parent
book = pd.ExcelFile(root / "data" / SOURCE)
step(f"opened {SOURCE}")

# ---- the 30 methods ------------------------------------------------------------------------------------------------
# Sheet 2 gives three columns per method - time, flow, % B - with the column, its dimensions and the mobile phases
# above them. Everything the method covariates need is derived here from those, the same way chromatography.py
# derives them for this study's methods.
raw = book.parse("2", header=None)
step(f"parsed sheet 2 -> {raw.shape}")
methods, col = {}, 1
while col < raw.shape[1]:
    name = raw.iat[0, col]
    if pd.isna(name):
        col += 1
        continue
    block, programme = raw.iloc[:, col:col + 3], []
    for r in range(13, raw.shape[0]):
        t, f, b = block.iat[r, 0], block.iat[r, 1], block.iat[r, 2]
        if pd.notna(t) and pd.notna(b):
            programme.append((float(t), float(f) if pd.notna(f) else np.nan, float(b)))
    nums = [float(x) for x in re.findall(r"[\d.]+", str(raw.iat[7, col]))]
    length, inner = (max(nums[0], nums[1]), min(nums[0], nums[1])) if len(nums) >= 2 else (np.nan, np.nan)
    flow = float(np.nanmedian([f for _, f, _ in programme]))
    v0 = np.pi * (inner / 2 / 10) ** 2 * (length / 10) * POROSITY_FULL
    initial, final = programme[0][2], max(b for _, _, b in programme)
    hold = max([t for t, _, b in programme if b == initial and t == programme[0][0]] or [0.0])
    for t, _, b in programme[1:]:
        if b == initial:
            hold = t
        else:
            break
    rise = [t for t, _, b in programme if b == final]
    mobile_b = " ".join(str(raw.iat[11, col]).split())
    methods[str(name).strip()] = {
        "method": str(name).strip(), "lc_method_name": str(raw.iat[1, col]).strip(),
        "column": " ".join(str(raw.iat[6, col]).split()), "length_mm": length, "inner_diameter_mm": inner,
        "particle_um": nums[2] if len(nums) >= 3 else np.nan, "flow_ml_min": flow, "void_volume_ml": v0,
        "void_time_min": v0 / flow, "dwell_time_min": DWELL_VOLUME_ML / flow,
        "initial_organic_pct": initial, "final_organic_pct": final, "initial_hold_min": hold,
        "gradient_time_min": (min(rise) if rise else np.nan) - hold,
        "column_temperature_c": float(raw.iat[9, col]), "mobile_a": " ".join(str(raw.iat[10, col]).split()),
        "mobile_b": mobile_b, "acetonitrile": float("cetonitrile" in mobile_b), "programme": programme}
    col += 3                      # a method occupies three columns: time, flow, % B
step(f"method loop done -> {len(methods)} methods")
for m in methods.values():
    m["delta_phi"] = (m["final_organic_pct"] - m["initial_organic_pct"]) / 100.0
    m["gradient_volume_cv"] = m["gradient_time_min"] * m["flow_ml_min"] / m["void_volume_ml"]
    m["k_star"] = m["gradient_volume_cv"] / (m["delta_phi"] * S_LSS)


def outlet_normalized(method, rt):
    """Normalized % organic at the column outlet when a peak at rt elutes: his definition, MCMRT's programme."""
    m = methods[method]
    times = np.array([q[0] for q in m["programme"]])
    bs = np.array([q[2] for q in m["programme"]])
    t = rt - m["void_time_min"] - m["dwell_time_min"]
    back = [times[i] for i in range(1, len(bs)) if bs[i] < bs[i - 1]]
    if back and t > back[0]:
        b = m["final_organic_pct"]        # left the column after the programme began returning: the highest reached
    else:
        b = float(np.interp(t, times, bs))
    return (b - m["initial_organic_pct"]) / (m["final_organic_pct"] - m["initial_organic_pct"])


# ---- the molecules and their retention times -----------------------------------------------------------------------
mol = book.parse("1", header=0)
step(f"parsed sheet 1 -> {mol.shape}")
mol.columns = [str(c).replace("\n", " ").strip() for c in mol.columns]
mol = mol.rename(columns={"Compound  Name": "name", "Molecular Weight": "mw", "NIM Number/old": "number"})
heavy = sorted(mol.name[mol.mw >= MW_MAX].astype(str).str.strip())
mol = mol[mol.mw < MW_MAX].copy()
mol["smiles"] = mol.SMILES.astype(str).str.strip()

rt = book.parse("3", header=0)
rt.columns = [str(c).replace("\n", " ").strip() for c in rt.columns]
rt = rt[rt.Number.notna() & rt.Number.isin(mol.number)]
cms = [c for c in rt.columns if c.startswith("CM ")]
step(f"parsed {len(methods)} methods, {len(mol)} molecules under MW {MW_MAX:.0f}, {len(cms)} retention columns")

# ---- the same features his own rows carry ----------------------------------------------------------------------
with safe_open(db.parent / "clusters.safetensors", "np") as f:
    dinfo = json.loads(f.metadata()["info"])
descriptor_names = dinfo["features"]
rdkit_name = dinfo["rdkit_names"]      # display name -> RDKit name, as clusters.py recorded it
chemberta_axes = []                    # filled once, the first time a ChemBERTa component is needed


def descriptor_frame(smiles_list, cache):
    """Every RDKit descriptor of a list of structures, 2D and the conformer ensemble, as rdkit_features computes
    them - the same functions and the same conformer cache, so a value here means what it means there."""
    done = []
    for i, s in enumerate(smiles_list, 1):
        done.append(features(s))
        if i % 50 == 0 or i == len(smiles_list):
            step(f"  2D descriptors {i}/{len(smiles_list)}")
    shape = ensembles(smiles_list, cache)
    rows = []
    for (canonical, key, values, _, _), row_3d in zip(done, shape):
        if values is None:
            rows.append({})
            continue
        rows.append({**values, **{n: number(v) for n, v in zip(NAMES_3D, row_3d)}})
    out = pd.DataFrame(rows, columns=NAMES + NAMES_3D)
    out["inchikey"] = [k for _, k, _, _, _ in done]
    # The canonical form travels with the row because ChemBERTa reads the string, not the molecule: chemberta.py
    # embeds compounds.canonical_smiles, so embedding the SMILES as written would give a different vector for
    # every structure whose input string was not already canonical.
    out["canonical"] = [c if c else s for (c, _, _, _, _), s in zip(done, smiles_list)]
    return out


def ionization_frame(smiles_list):
    """The ionization descriptors: charge at pH 7.4 and in the mobile phase, logD, the strongest pKa values and
    the acid and base group counts. ionization.py writes these into the same descriptor table RDKit writes to, so
    they are model features like any other; they are taken from its own row_for, not reimplemented, so a value
    here is computed by the code that computed his."""
    return pd.DataFrame([ion_row_for(s)[0] for s in smiles_list], columns=list(ION_FEATURES))


def maccs_frame(smiles_list):
    """The MACCS keys, named as ionization.py names them, so "MACCS key 8" is bit 8 of RDKit's key set."""
    bits = np.zeros((len(smiles_list), MACCS_BITS), dtype=np.float64)
    for i, s in enumerate(smiles_list):
        m = Chem.MolFromSmiles(s)
        if m is not None:
            bits[i] = np.array(MACCSkeys.GenMACCSKeys(m), dtype=np.float64)[:MACCS_BITS]
    return pd.DataFrame(bits, columns=[f"MACCS key {i}" for i in range(MACCS_BITS)])


def chemberta_embedding(smiles_list):
    """The ChemBERTa embedding of a list of SMILES: the same model, tokenizer, length and pooling chemberta.py
    uses (mean over the non-padding tokens of the last hidden state). It is written out here rather than imported
    because chemberta.py runs its whole pipeline on import; that it is faithful is not assumed but checked below,
    by re-embedding compounds of his whose embedding is already stored."""
    from transformers import AutoModel, AutoTokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained(CHEMBERTA_MODEL, local_files_only=CHEMBERTA_OFFLINE)
        model = AutoModel.from_pretrained(CHEMBERTA_MODEL, local_files_only=CHEMBERTA_OFFLINE)
    except Exception as e:
        raise SystemExit(f"mcmrt: {CHEMBERTA_MODEL} could not be loaded ({type(e).__name__}: {e}). "
                         "With CHEMBERTA_OFFLINE=1 only the local Hugging Face cache is read.")
    model.eval()
    out = np.zeros((len(smiles_list), int(model.config.hidden_size)), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(smiles_list), CHEMBERTA_BATCH):
            batch = smiles_list[start:start + CHEMBERTA_BATCH]
            tokens = tokenizer(batch, padding="max_length", truncation=True, max_length=CHEMBERTA_TOKENS,
                               return_tensors="pt")
            state = model(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1).to(state.dtype)
            out[start:start + len(batch)] = ((state * mask).sum(1) / mask.sum(1).clamp(min=1)).numpy()
    return out


def chemberta_loadings():
    """The PCA that turned the embeddings into the components the models read. chemberta.py keeps the embeddings
    and the scores but not the axes, so the axes are recovered from the two by least squares and then checked
    against the stored scores. Recovering them this way rather than taking a fresh SVD avoids the sign ambiguity
    of singular vectors, which would silently flip half the components."""
    cb = load_file(db.parent / "chemberta.safetensors")
    centred = cb["embedding"].astype(np.float64) - cb["embedding_mean"].astype(np.float64)
    scores = cb["components"].astype(np.float64)
    axes, *_ = np.linalg.lstsq(centred, scores, rcond=None)
    worst = float(np.abs(centred @ axes - scores).max())
    print(f"mcmrt: recovered the {axes.shape[1]} ChemBERTa axes from the stored embedding; they reproduce the "
          f"stored components to {worst:.2e}", flush=True)
    if worst > 1e-2:
        raise SystemExit("mcmrt: the ChemBERTa axes could not be recovered; MCMRT components would not line up")
    return cb["embedding_mean"].astype(np.float64), axes


def model_features(smiles_list, cache):
    """Every model feature clusters.py selected, rebuilt for a list of structures, in its order and on its scale.
    A feature named "log10(1 + X)" is that transform of descriptor X; a MACCS key is its bit; a ChemBERTa
    component is the embedding projected on the stored axis; every other name is the RDKit descriptor itself,
    under the display name clusters.py gave it."""
    wide = descriptor_frame(smiles_list, cache)
    keys = maccs_frame(smiles_list)
    ions = ionization_frame(smiles_list)
    want_cb = [f for f in descriptor_names if f.startswith("ChemBERTa component")]
    if want_cb:
        if not chemberta_axes:
            chemberta_axes.extend(chemberta_loadings())
        centre, axes = chemberta_axes
        scores = (chemberta_embedding(list(wide["canonical"])).astype(np.float64) - centre) @ axes
        cb = pd.DataFrame(scores, columns=[f"ChemBERTa component {i + 1}" for i in range(scores.shape[1])])
    else:
        cb = pd.DataFrame(index=range(len(smiles_list)))
    have = pd.concat([wide.drop(columns=["inchikey", "canonical"]), ions, keys, cb], axis=1)
    have = have.loc[:, ~have.columns.duplicated()]
    out = pd.DataFrame(index=range(len(smiles_list)), columns=descriptor_names, dtype=np.float64)
    for f in descriptor_names:
        logged = f.startswith("log10(1 + ") and f.endswith(")")
        bare = f[len("log10(1 + "):-1] if logged else f
        column = rdkit_name.get(bare, bare)
        if column not in have.columns:
            raise SystemExit(f"mcmrt: model feature {f!r} maps to {column!r}, which nothing here computes")
        v = pd.to_numeric(have[column], errors="coerce")
        out[f] = np.log10(1.0 + v) if logged else v
    return out


cache = db.parent / "cache" / "conformers.npz"
mol = mol.reset_index(drop=True)
mol["inchikey"] = [Chem.MolToInchiKey(m) if m is not None else None
                   for m in (Chem.MolFromSmiles(s) for s in mol.smiles)]
mol["skeleton"] = mol.inchikey.str[:14]
step("InChIKeys of the MCMRT molecules")

# ---- the self-check: rebuild this study's own features and compare with what clusters.py stored ------------------
# If this reconstruction of the feature space is wrong, every MCMRT row is in a different space from his rows and
# the pretrained baseline is noise. So it is checked against the stored matrix before anything is written.
con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
own = pd.read_sql("SELECT compound_id, name, smiles_input, inchikey FROM compounds WHERE parse_ok = 1", con)
con.close()
with safe_open(db.parent / "clusters.safetensors", "np") as f:
    stored_ids = f.get_tensor("compound_id")
    stored_x = f.get_tensor("x")
check_ids = list(stored_ids[:CHECK_COMPOUNDS])
check = own[own.compound_id.isin(check_ids)].set_index("compound_id").loc[check_ids]
step(f"read the stored design: {stored_x.shape[0]} compounds x {stored_x.shape[1]} features; "
     f"rebuilding {len(check)} of them to check the feature space")
rebuilt = model_features(list(check.smiles_input.astype(str).str.strip()), cache)
want = pd.DataFrame(stored_x[:CHECK_COMPOUNDS], columns=descriptor_names).astype(np.float64)
diff = (rebuilt.to_numpy(np.float64) - want.to_numpy(np.float64))
finite = np.isfinite(diff)
worst = float(np.nanmax(np.abs(diff[finite]))) if finite.any() else np.nan
scale = np.nanmax(np.abs(want.to_numpy(np.float64)[finite])) if finite.any() else 1.0
step(f"feature-space check on {CHECK_COMPOUNDS} of his compounds x {len(descriptor_names)} features: "
     f"largest absolute difference {worst:.3e} (values reach {scale:.3e})")
if not np.isfinite(worst) or worst > CHECK_TOLERANCE * max(1.0, scale):
    gap = pd.Series(np.nanmax(np.abs(np.where(finite, diff, np.nan)), axis=0), index=descriptor_names)
    size = pd.Series(np.nanmax(np.abs(want.to_numpy(np.float64)), axis=0), index=descriptor_names)
    off = gap[gap > CHECK_TOLERANCE * size.clip(lower=1.0)].sort_values(ascending=False)
    print(f"\nmcmrt: {len(off)} of {len(descriptor_names)} features do not match. The worst of them, with the "
          f"first compound's rebuilt and stored value:", flush=True)
    for name in off.index[:20]:
        j = descriptor_names.index(name)
        print(f"   {name[:52]:<52} rebuilt {rebuilt.iloc[0, j]:>14.5g}   stored {want.iloc[0, j]:>14.5g}"
              f"   worst gap {off[name]:.4g}")
    raise SystemExit("\nmcmrt: the rebuilt feature space does not match output/clusters.safetensors; "
                     "MCMRT rows would not be comparable with his rows, so nothing is written")

# ---- drop the molecules this study measured --------------------------------------------------------------------
con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
measured = pd.read_sql("SELECT DISTINCT c.inchikey FROM lc_peaks p JOIN compounds c "
                       "ON c.compound_id = p.compound_id WHERE p.left_out IS NULL", con).inchikey.dropna()
con.close()
shared = set(measured.str[:14])
overlap = sorted(mol.name[mol.skeleton.isin(shared)].astype(str).str.strip())
if OVERLAP_OUT:
    mol = mol[~mol.skeleton.isin(shared)].reset_index(drop=True)

step(f"{len(overlap)} molecules dropped as also measured here; computing features for {len(mol)} MCMRT structures")
x_compound = model_features(list(mol.smiles), cache)
step("MCMRT features built")

# ---- rows: one per molecule and method ------------------------------------------------------------------------
keep = set(mol.number)
records = []
for _, r in rt.iterrows():
    if r.Number not in keep:
        continue
    for c in cms:
        v = pd.to_numeric(r[c], errors="coerce")
        if pd.notna(v):
            records.append((r.Number, c.split()[0] + " " + c.split()[1], float(v)))
rows = pd.DataFrame(records, columns=["number", "method", "rt_min"])
rows["y"] = [outlet_normalized(m, t) for m, t in zip(rows.method, rows.rt_min)]
before = len(rows)
rows = rows[rows.y > FRONT].reset_index(drop=True)          # unretained: came off during the initial hold
position = {n: i for i, n in enumerate(mol.number)}
rows["row"] = rows.number.map(position)

covariate_names = [
    "method: column length (mm)", "method: column inner diameter (mm)", "method: particle size (um)",
    "method: superficially porous particles", "method: total porosity", "method: void volume V0 (mL)",
    "method: flow rate (mL/min)", "method: void time t0 (min)", "method: dwell time tD (min)",
    "method: gradient time tG (min)", "method: initial % organic", "method: final % organic",
    "method: change in organic fraction", "method: initial hold end (min)",
    "method: gradient volume tG F/V0", "method: gradient retention factor k*",
    "method: column temperature (C)", "method: Biphenyl phase", "method: gradient curve 5 (convex)",
    "method: gradient curve 7 (concave)", "method: acetonitrile as the organic solvent"]


def covariates_of(method):
    m = methods[method]
    return [m["length_mm"], m["inner_diameter_mm"], m["particle_um"], 0.0, POROSITY_FULL, m["void_volume_ml"],
            m["flow_ml_min"], m["void_time_min"], m["dwell_time_min"], m["gradient_time_min"],
            m["initial_organic_pct"], m["final_organic_pct"], m["delta_phi"], m["initial_hold_min"],
            m["gradient_volume_cv"], m["k_star"], m["column_temperature_c"], 0.0, 0.0, 0.0, m["acetonitrile"]]


cov = np.array([covariates_of(m) for m in rows.method], dtype=np.float32)
x = np.hstack([cov, x_compound.to_numpy(np.float32)[rows.row.to_numpy()]]).astype(np.float32)
y = rows.y.to_numpy(np.float32)
if not np.isfinite(x).all():
    bad = np.array(covariate_names + descriptor_names)[~np.isfinite(x).all(axis=0)]
    print(f"mcmrt: {len(bad)} features hold a non-finite value and are filled with the column median: "
          f"{list(bad)[:6]}", flush=True)
    x = np.where(np.isfinite(x), x, np.nanmedian(np.where(np.isfinite(x), x, np.nan), axis=0))

used_methods = sorted(rows.method.unique())   # sheet 2 also describes CM 03p, the online method, which sheet 3
#                                               gives no retention times for, so it contributes no rows
info = {"source": SOURCE,
        "reference": "Zhang et al. 2024, Communications Chemistry 7:54, doi 10.1038/s42004-024-01135-0",
        "molecules": int(len(mol)), "methods": len(used_methods), "methods_described": len(methods),
        "method_names": used_methods, "rows": int(len(rows)),
        "features": covariate_names + descriptor_names,
        "feature_kinds": ["method"] * len(covariate_names) + dinfo["feature_kinds"],
        "target": "normalized % organic, peak apex",
        "dwell_volume_ml_assumed": DWELL_VOLUME_ML, "mw_max": MW_MAX,
        "dropped_over_mw": heavy, "dropped_measured_here": overlap if OVERLAP_OUT else [],
        "dropped_unretained_rows": int(before - len(rows))}
save_file({"x": x, "y": y, "row_molecule": rows.row.to_numpy(np.int32),
           "rt_min": rows.rt_min.to_numpy(np.float32)},
          db.parent / "mcmrt.safetensors", metadata={"info": json.dumps(info)})

summary = pd.DataFrame([
    ["Source", SOURCE], ["Reference", info["reference"]],
    ["Molecules kept", f"{len(mol)} (MW < {MW_MAX:.0f}; {len(heavy)} over: {', '.join(heavy)})"],
    ["Also measured here, dropped", f"{len(overlap)}: {', '.join(overlap)}" if overlap else "none"],
    ["Methods", f"{len(used_methods)} with retention times ({len(methods)} described in the workbook; "
                f"CM 03p, the online method, has none)"],
    ["Retention times used", len(rows)],
    ["Unretained rows dropped", before - len(rows)],
    ["Target", "normalized % organic at the column outlet, peak apex (0 = initial, 1 = final composition)"],
    ["Target range", f"{y.min():.3f} to {y.max():.3f}, median {np.median(y):.3f}"],
    ["Features", f"{len(covariate_names)} method covariates + {len(descriptor_names)} compound features"],
    ["Dwell volume", f"{DWELL_VOLUME_ML} mL assumed for every MCMRT instrument (not recorded by MCMRT)"],
], columns=["", ""])
method_sheet = pd.DataFrame(methods).T.drop(columns=["programme"])
with pd.ExcelWriter(db.parent / "mcmrt.xlsx") as writer:
    summary.to_excel(writer, sheet_name="Summary", index=False, header=False)
    method_sheet.to_excel(writer, sheet_name="Methods", index=False)
    rows.head(20000).to_excel(writer, sheet_name="Rows", index=False)

print(f"mcmrt: {len(mol)} molecules x {len(used_methods)} methods -> {len(rows)} rows, "
      f"{x.shape[1]} features; target {y.min():.3f} to {y.max():.3f} (median {np.median(y):.3f}) "
      f"-> mcmrt.safetensors, mcmrt.xlsx")
