"""Checks on the train and eval tensors: no compound or scaffold group in both, folds, units, rebuild, loading.

Every check runs twice: on the real files, where it must pass, and on a copy broken on purpose (the negative
control), where it must fail. A check that cannot fail on the broken copy is reported as a failure too.

Input : output/ooc_drug_ml.db, data/inputs/train.safetensors, data/inputs/eval.safetensors, output/tensors.xlsx
Output: output/check.xlsx
Usage : python scripts/check.py <database.db>
"""
import hashlib
import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch.utils.data import DataLoader, TensorDataset

np.seterr(over="ignore")                                    # same float32 conversion as tensors.py
warnings.filterwarnings("ignore", category=RuntimeWarning)  # median of a descriptor missing in every compound
db = Path(sys.argv[1])
out = db.parent
INPUTS = Path(__file__).resolve().parent.parent / "data" / "inputs"   # where tensors.py puts the model inputs
train, test = load_file(INPUTS / "train.safetensors"), load_file(INPUTS / "eval.safetensors")
with safe_open(INPUTS / "train.safetensors", "pt") as f:
    info = json.loads(f.metadata()["info"])
features, targets, n_folds = info["features"], info["targets"], info["n_folds"]
split_sheet = pd.read_excel(out / "tensors.xlsx", sheet_name="Split").set_index("compound_id")
con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
inchikey = pd.read_sql("SELECT compound_id, inchikey FROM compounds ORDER BY compound_id", con) \
    .set_index("compound_id").inchikey
descriptors = pd.read_sql("SELECT compound_id, descriptor, value FROM rdkit_descriptors "
                          "ORDER BY compound_id, descriptor", con).pivot(index="compound_id", columns="descriptor",
                                                                         values="value")
con.close()
results = []


def check(name, test_fn, real, broken, how_broken):
    """Pass = the real files pass AND the broken copy fails."""
    ok, detail = test_fn(*real)
    caught, broken_detail = test_fn(*broken)
    passed = ok and not caught
    results.append({"check": name, "result": "PASS" if passed else "FAIL", "real files": detail,
                    "negative control": how_broken, "negative control result": "caught" if not caught
                    else "NOT caught", "negative control detail": broken_detail})
    print(f"  {'PASS' if passed else 'FAIL'}  {name}: {detail} | negative control ({how_broken}): "
          f"{'caught' if not caught else 'NOT caught'}, {broken_detail}")


def copy(t):
    return {k: v.clone() for k, v in t.items()}


def shared(a, b):
    return set(a) & set(b)


# A row split of the same compounds (seeded shuffle, same eval size): the leakage checks must catch it.
order = torch.randperm(len(train["x"]) + len(test["x"]), generator=torch.Generator().manual_seed(0))
both = {k: torch.cat([train[k], test[k]]) for k in ("x", "y", "compound_id", "group", "fold")}
row_train = {k: v[order[len(test["x"]):]] for k, v in both.items()}
row_eval = {k: v[order[:len(test["x"])]] for k, v in both.items()}


def names_fit(tr, names):
    ok = tr["x"].shape[1] == len(features) and tr["y"].shape[1] == len(names) and tr["x"].dtype == torch.float32
    return ok, f"x {tuple(tr['x'].shape)}, y {tuple(tr['y'].shape)}, {len(names)} target names"


check("Files load with safetensors.torch.load_file; one name per x and y column", names_fit,
      (train, targets), (train, targets[:-1]), "last target name removed")


def labels_match(names):
    ok = all(np.allclose(t["y"][:, j].numpy(), split_sheet.loc[t["compound_id"].tolist(), name].to_numpy(np.float32),
                         equal_nan=True) for t in (train, test) for j, name in enumerate(names))
    return ok, f"{len(names)} y columns compared with sheet Split of tensors.xlsx"


check("Each y column holds the values named for it", labels_match, (targets,), (targets[::-1],),
      "target names in reverse order")


def no_shared(key):
    def test_fn(tr, ev):
        n = len(shared(tr[key].tolist(), ev[key].tolist()))
        return n == 0, f"{n} shared"
    return test_fn


moved = copy(train)
moved["compound_id"][0] = test["compound_id"][0]
check("No compound in both train and eval", no_shared("compound_id"), (train, test), (moved, test),
      "one eval compound also put in train")
check("No scaffold group in both train and eval", no_shared("group"), (train, test), (row_train, row_eval),
      "same compounds split by row, not by group")


def no_skeleton(tr, ev):
    n = len(shared({inchikey[c][:14] for c in tr["compound_id"].tolist()},
                   {inchikey[c][:14] for c in ev["compound_id"].tolist()}))
    return n == 0, f"{n} InChIKey skeletons shared"


check("No molecule (InChIKey skeleton: any stereochemistry or salt) in both", no_skeleton, (train, test),
      (moved, test), "one eval compound also put in train")


def no_same_row(tr, ev):
    rows = [{hashlib.sha256(r.numpy().tobytes()).hexdigest() for r in t["x"]} for t in (tr, ev)]
    n = len(rows[0] & rows[1])
    return n == 0, f"{n} identical feature rows shared"


copied = copy(train)
copied["x"][0] = test["x"][0]
check("No identical feature row in both", no_same_row, (train, test), (copied, test),
      "one eval feature row copied into train")


def folds_ok(tr, ev):
    fold_of = {}
    for g, k in zip(tr["group"].tolist(), tr["fold"].tolist()):
        fold_of.setdefault(g, set()).add(k)
    counts = [int((tr["fold"] == k).sum()) for k in range(n_folds)]
    ok = (all(len(k) == 1 for k in fold_of.values()) and sorted(set(tr["fold"].tolist())) == list(range(n_folds))
          and bool((ev["fold"] == -1).all()))
    return ok, f"compounds per fold {counts}"


split_group = copy(train)
member = next(i for i, g in enumerate(train["group"].tolist()) if (train["group"] == g).sum() > 1)
split_group["fold"][member] = (split_group["fold"][member] + 1) % n_folds
check("Each train group sits in exactly one cross-validation fold; eval has none", folds_ok, (train, test),
      (split_group, test), "one compound of a group moved to another fold")

fractions = [j for j, name in enumerate(targets) if name.endswith("[fraction]")]


def fractions_ok(tr, ev):
    values = torch.cat([tr["y"][:, fractions], ev["y"][:, fractions]])
    values = values[~torch.isnan(values)]
    ok = bool(((values >= 0) & (values <= 1)).all())
    return ok, f"{len(fractions)} fraction columns, {len(values)} values, range {values.min():.4g}-{values.max():.4g}"


above = copy(train)
row, col = map(int, torch.nonzero(~torch.isnan(above["y"][:, fractions]))[0])
above["y"][row, fractions[col]] = 1.5
check("Protein binding (fu) and other fractions (F, Fa) are all between 0 and 1", fractions_ok, (train, test),
      (above, test), "one fraction set to 1.5")


def medians_from(ids):
    raw = descriptors.reindex(index=ids, columns=features[:len(train["x_median"])]).to_numpy(np.float64)
    raw = raw.astype(np.float32)
    raw[~np.isfinite(raw)] = np.nan
    return np.nan_to_num(np.nanmedian(raw, axis=0), nan=0.0).astype(np.float32)


def fill_ok(ids):
    same = np.array_equal(medians_from(ids), train["x_median"].numpy())
    return same, f"{len(train['x_median'])} descriptor medians from {len(ids)} compounds"


check("Missing descriptors are filled with medians of the train compounds only", fill_ok,
      (train["compound_id"].tolist(),), (both["compound_id"].tolist(),), "medians from train + eval")

# Rebuild from a copy of the same database in a new folder; the files must be byte-identical.
FILES = ["train.safetensors", "eval.safetensors"]
with tempfile.TemporaryDirectory() as tmp:
    shutil.copy(db, Path(tmp) / db.name)
    subprocess.run([sys.executable, str(Path(__file__).with_name("tensors.py")), str(Path(tmp) / db.name), tmp],
                   check=True, stdout=subprocess.DEVNULL)
    rebuilt = {f: hashlib.sha256((Path(tmp) / f).read_bytes()).hexdigest() for f in FILES}
original = {f: hashlib.sha256((INPUTS / f).read_bytes()).hexdigest() for f in FILES}
changed = bytearray((INPUTS / FILES[0]).read_bytes())
changed[-1] ^= 1
flipped = {**original, FILES[0]: hashlib.sha256(bytes(changed)).hexdigest()}


def same_bytes(a, b):
    return a == b, "; ".join(f"{f} {a[f][:12]} vs {b[f][:12]}" for f in FILES)


check("Rebuilding from the same database gives byte-identical files", same_bytes, (original, rebuilt),
      (flipped, rebuilt), "one byte of train.safetensors changed")


def loads(tr, ev, expected):
    seen = []
    for k in range(n_folds):
        fit = tr["fold"] != k
        data = TensorDataset(tr["x"][fit], tr["y"][fit], tr["y_mask"][fit])
        seen.append(sum(len(b[0]) for b in DataLoader(data, batch_size=32, shuffle=True,
                                                        generator=torch.Generator().manual_seed(42))))
    seen.append(sum(len(b[0]) for b in DataLoader(TensorDataset(ev["x"], ev["y"], ev["y_mask"]), batch_size=32)))
    return seen == expected, f"compounds per pass {seen}"


expected = [int((train["fold"] != k).sum()) for k in range(n_folds)] + [len(test["x"])]
short = {k: v[:-1] for k, v in test.items()}
check("TensorDataset + DataLoader give every compound once per fold and in eval", loads, (train, test, expected),
      (train, short, expected), "last eval compound removed")

with pd.ExcelWriter(out / "check.xlsx") as xl:
    pd.DataFrame(results).to_excel(xl, sheet_name="Checks", index=False)
failed = sum(r["result"] == "FAIL" for r in results)
caught = sum(r["negative control result"] == "caught" for r in results)
print(f"check: {len(results) - failed}/{len(results)} passed, {caught}/{len(results)} negative controls caught "
      f"-> check.xlsx")
sys.exit(1 if failed else 0)
