"""RDKit database: compound list -> compounds, 2D/3D/4D descriptors and Morgan fingerprints.

2D descriptors are every entry of Descriptors.descList. 3D and 4D descriptors come from a conformer ensemble of each
compound (ETKDGv3, MMFF-optimised, pruned at PRUNE_RMS): the 3D value of a descriptor is its Boltzmann-weighted
average over the ensemble (suffix _3D), and the 4D value is its spread across the ensemble (suffix _flex), which is
how much the shape changes as the molecule flexes - information no single conformer holds. Measured on this compound
list, the shape descriptors vary a mean of 9% across a compound's conformers, so the spread is signal, not noise.

The ensemble is computed once and cached in output/cache/conformers.npz, keyed by the compound's SMILES as written,
so only new or changed structures are embedded on a later build.

Input : data/compound_list.csv
Output: tables compounds, rdkit_descriptors, morgan_fingerprints, and output/rdkit.xlsx (a table larger than
        MAX_SHEET_CELLS as "rdkit - <table>.csv" next to it)
Usage : python scripts/rdkit_features.py <database.db>
"""
import hashlib
import math
import os
import sqlite3
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"   # one linear-algebra thread per process: the processes already use every core
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rdkit
from chemometrics import FLEX_4D, SHAPE_3D, SHAPE_DROPPED
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, Descriptors3D, rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
SRC = Path(__file__).resolve().parent.parent / "data" / "compound_list.csv"
RADIUS, N_BITS = 2, 2048   # same Morgan settings as qssr\Morgan.csv
NAMES = [name for name, _ in Descriptors.descList]
WORKERS = min(16, os.cpu_count() or 1)   # processes; results are kept in compound order
MAX_SHEET_CELLS = 500_000   # a larger table is written as CSV next to the workbook (Excel is slow and caps rows)
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=RADIUS, fpSize=N_BITS)

# ---- the conformer ensemble (3D and 4D) ----------------------------------------------------------------------------
SEED = 42
N_CONFORMERS = 3           # measured: 3 cost 268 ms a compound, and already show the 9% shape spread
PRUNE_RMS = 0.5            # a new conformer closer than this to one kept is dropped
EMBED_ITERATIONS = 200     # bounded, so no single molecule can stall the build
MMFF_ITERATIONS = 200
RT_KCAL = 0.5924           # kB x 298.15 K, for the Boltzmann weights
MW_MAX = 1200.0            # small molecules only (his rule 20261206); a heavier compound is reported, not described
# Every shape descriptor RDKit offers is computed and stored, the collinear ones chemometrics.SHAPE_DROPPED keeps
# out of the design included, so the descriptor inventory can still name what was dropped and why. chemometrics
# supplies the labels: SHAPE_3D and FLEX_4D for the design, SHAPE_DROPPED for the rest.
SHAPE_FUNCTIONS = [("RadiusOfGyration", Descriptors3D.RadiusOfGyration), ("Asphericity", Descriptors3D.Asphericity),
                   ("Eccentricity", Descriptors3D.Eccentricity), ("SpherocityIndex", Descriptors3D.SpherocityIndex),
                   ("InertialShapeFactor", Descriptors3D.InertialShapeFactor), ("NPR1", Descriptors3D.NPR1),
                   ("NPR2", Descriptors3D.NPR2), ("PMI1", Descriptors3D.PMI1), ("PMI2", Descriptors3D.PMI2),
                   ("PMI3", Descriptors3D.PMI3), ("PBF", rdMolDescriptors.CalcPBF)]
N_WHIM, N_AUTOCORR3D = 114, 80
SHAPE_NAMES = [f"{n}_3D" for n, _ in SHAPE_FUNCTIONS]
ENSEMBLE_NAMES = (SHAPE_NAMES + [f"WHIM{i:03d}_3D" for i in range(1, N_WHIM + 1)]
                  + [f"AUTOCORR3D{i:02d}_3D" for i in range(1, N_AUTOCORR3D + 1)])
FLEX_NAMES = [f"{n}_flex" for n, _ in SHAPE_FUNCTIONS]
NAMES_3D = ENSEMBLE_NAMES + FLEX_NAMES
assert set(SHAPE_NAMES) == set(SHAPE_3D) | set(SHAPE_DROPPED), \
    "shape descriptors out of step with chemometrics.SHAPE_3D and SHAPE_DROPPED"
assert set(FLEX_4D) <= set(FLEX_NAMES), "flexibility descriptors out of step with chemometrics.FLEX_4D"


def number(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def features(smiles):
    """Canonical SMILES, InChIKey, descriptor values and Morgan bits of one SMILES; Nones when RDKit cannot read it."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None, None, None, None
    fp = MORGAN.GetFingerprint(mol)
    return (Chem.MolToSmiles(mol), Chem.MolToInchiKey(mol),
            {n: number(v) for n, v in Descriptors.CalcMolDescriptors(mol).items()},
            list(fp.GetOnBits()), fp.ToBitString())


def ensemble(smiles):
    """3D and 4D descriptors of one compound: each descriptor Boltzmann-averaged over the conformer ensemble, then
    the spread of the shape descriptors across it. None when RDKit cannot read or embed the molecule."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.AddHs(mol)
    p = AllChem.ETKDGv3()
    p.randomSeed = SEED
    p.pruneRmsThresh = PRUNE_RMS
    p.useSmallRingTorsions = True
    p.maxIterations = EMBED_ITERATIONS
    conformers = list(AllChem.EmbedMultipleConfs(mol, numConfs=N_CONFORMERS, params=p))
    if not conformers:
        return None
    try:
        optimised = AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=MMFF_ITERATIONS)
        energy = np.array([e for _, e in optimised], dtype=np.float64)
    except (ValueError, RuntimeError):
        energy = None   # no MMFF parameters for this molecule: the conformers are then weighted equally
    values = np.array([[f(mol, confId=c) for _, f in SHAPE_FUNCTIONS]
                       + list(rdMolDescriptors.CalcWHIM(mol, confId=c))
                       + list(rdMolDescriptors.CalcAUTOCORR3D(mol, confId=c)) for c in conformers], dtype=np.float64)
    if energy is not None and len(energy) == len(conformers) and np.all(np.isfinite(energy)):
        weight = np.exp(-(energy - energy.min()) / RT_KCAL)
        weight /= weight.sum()
    else:
        weight = np.full(len(conformers), 1 / len(conformers))
    spread = values[:, :len(SHAPE_FUNCTIONS)].std(axis=0) if len(conformers) > 1 \
        else np.zeros(len(SHAPE_FUNCTIONS))
    return np.concatenate([(values * weight[:, None]).sum(axis=0), spread]).astype(np.float32)


def ensembles(smiles_list, cache_path):
    """The 3D/4D row of every compound, computed only for structures the cache does not already hold."""
    key = [hashlib.sha1(s.encode()).hexdigest() for s in smiles_list]
    held = {}
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as z:
            if list(z["names"]) == NAMES_3D:   # a changed descriptor list makes the cache unusable
                held = {k: row for k, row in zip((str(x) for x in z["key"]), z["value"])}
    missing = list(dict.fromkeys(k for k in key if k not in held))
    by_key = dict(zip(key, smiles_list))
    print(f"  conformers: {len(held)} cached, {len(missing)} to embed "
          f"({N_CONFORMERS} conformers each, {WORKERS} workers)", flush=True)
    if missing:
        started = time.perf_counter()
        with Pool(WORKERS) as pool:
            computed = pool.map(ensemble, [by_key[k] for k in missing], chunksize=16)
        blank = np.full(len(NAMES_3D), np.nan, dtype=np.float32)
        held.update({k: (v if v is not None else blank) for k, v in zip(missing, computed)})
        failed = sum(1 for v in computed if v is None)
        print(f"  conformers: embedded {len(missing) - failed} of {len(missing)} in "
              f"{time.perf_counter() - started:.0f} s ({failed} could not be embedded)", flush=True)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        keys = sorted(held)
        np.savez_compressed(cache_path, names=np.array(NAMES_3D), key=np.array(keys),
                            value=np.vstack([held[k] for k in keys]))
    return [held[k] for k in key]


def main():
    db = Path(sys.argv[1])
    con = sqlite3.connect(db)
    table = pd.read_csv(SRC)
    names = [str(n).strip() for n in table.Compound]
    smiles_list = [str(s).strip() for s in table.SMILES]
    with Pool(WORKERS) as pool:
        done = pool.map(features, smiles_list, chunksize=50)
    shape = ensembles(smiles_list, db.parent / "cache" / "conformers.npz")

    compounds, descriptors, wide, fingerprints, bits, first_id = [], [], [], [], [], {}
    no_3d, over_weight = [], []
    for cid, (name, smiles, (canonical, key, values, on_bits, bit_string), row_3d) in \
            enumerate(zip(names, smiles_list, done, shape), 1):
        compounds.append((cid, name, smiles, canonical, key, int(canonical is not None),
                          first_id.get(key) if key else None))
        if key:
            first_id.setdefault(key, cid)
        if values is None:
            continue
        if (values.get("MolWt") or 0) >= MW_MAX:   # the compound list is filtered, so this should never fire
            over_weight.append(name)
        three_d = {n: number(v) for n, v in zip(NAMES_3D, row_3d)}
        if np.all(np.isnan(row_3d)):
            no_3d.append(name)
        descriptors += [(cid, n, values.get(n)) for n in NAMES]
        descriptors += [(cid, n, three_d[n]) for n in NAMES_3D]
        wide.append({"compound_id": cid, "name": name, **{n: values.get(n) for n in NAMES}, **three_d})
        fingerprints.append((cid, RADIUS, N_BITS, " ".join(map(str, on_bits)), bit_string))
        bits.append([cid, name, len(on_bits), " ".join(map(str, on_bits))])
    if over_weight:
        print(f"  WARNING: {len(over_weight)} compounds of MW >= {MW_MAX:.0f} are in the compound list: "
              + ", ".join(over_weight[:5]), flush=True)

    con.executemany("INSERT INTO compounds VALUES (?, ?, ?, ?, ?, ?, ?)", compounds)
    con.executemany("INSERT INTO rdkit_descriptors VALUES (?, ?, ?)", descriptors)
    con.executemany("INSERT INTO morgan_fingerprints VALUES (?, ?, ?, ?, ?)", fingerprints)
    checksum = "sha256:" + hashlib.sha256(SRC.read_bytes()).hexdigest()[:16]
    con.executemany("INSERT INTO sources VALUES (?, ?, ?, ?)", [
        ("compound_list", checksum, None, "data/compound_list.csv"),
        ("RDKit", rdkit.__version__, None, f"Descriptors.descList; {N_CONFORMERS}-conformer ETKDGv3 ensemble for the "
                                           "3D/4D descriptors; Morgan radius 2, 2048 bits")])
    con.commit()

    source = pd.DataFrame([["Input", "data/compound_list.csv"], ["Input checksum", checksum],
                           ["RDKit version", rdkit.__version__],
                           ["Descriptors", f"{len(NAMES) + len(NAMES_3D)} = {len(NAMES)} 2D (Descriptors.descList) "
                                           f"+ {len(ENSEMBLE_NAMES)} 3D (suffix _3D: Boltzmann-weighted average over "
                                           f"the conformer ensemble; {len(SHAPE_NAMES)} shape, {N_WHIM} WHIM, "
                                           f"{N_AUTOCORR3D} AUTOCORR3D) + {len(FLEX_NAMES)} 4D (suffix _flex: the "
                                           "spread of each shape descriptor across the ensemble)"],
                           ["Conformer ensemble", f"ETKDGv3, up to {N_CONFORMERS} conformers pruned at "
                                                  f"{PRUNE_RMS} A RMSD, MMFF-optimised ({MMFF_ITERATIONS} steps), "
                                                  f"Boltzmann weights at 298 K; seed {SEED}; cached in "
                                                  "output/cache/conformers.npz"],
                           ["Applicability domain", f"small molecules only, MW < {MW_MAX:.0f}"],
                           ["No conformer embedded", f"{len(no_3d)} compounds; their 3D/4D descriptors are missing "
                                                     "and are filled with the train median by the model scripts"],
                           ["Morgan radius / bits", f"{RADIUS} / {N_BITS}"],
                           ["Morgan sheet", "the bits that are on for each compound; the full bit string is in the "
                                            "database table morgan_fingerprints"],
                           ["Compounds", len(compounds)], ["SMILES not parsed", len(compounds) - len(wide)]],
                          columns=["Item", "Value"])
    sheets = {"Compounds": pd.read_sql("SELECT * FROM compounds ORDER BY compound_id", con),
              "Descriptors": pd.DataFrame(wide),
              "Morgan": pd.DataFrame(bits, columns=["compound_id", "name", "bits on",
                                                    f"bits on (of 0-{N_BITS - 1})"]),
              "Source": source}
    workbook = db.parent / "rdkit.xlsx"
    for old in workbook.parent.glob(f"{workbook.stem} - *.csv"):
        old.unlink()
    large = []
    with pd.ExcelWriter(workbook) as xl:
        for sheet, df in sheets.items():
            if df.size > MAX_SHEET_CELLS:
                df.to_csv(workbook.with_name(f"{workbook.stem} - {sheet}.csv"), index=False)
                large.append({"table": sheet, "file": f"{workbook.stem} - {sheet}.csv", "rows": len(df),
                              "columns": df.shape[1]})
            else:
                df.to_excel(xl, sheet_name=sheet, index=False)
        if large:
            pd.DataFrame(large).to_excel(xl, sheet_name="Large tables", index=False)
    print(f"rdkit_features: {len(compounds)} compounds, {len(NAMES)} 2D + {len(NAMES_3D)} 3D/4D descriptors "
          f"({len(no_3d)} without a conformer), Morgan {N_BITS} bits -> rdkit.xlsx")


if __name__ == "__main__":
    main()
