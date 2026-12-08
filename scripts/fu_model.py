"""Fraction unbound models for every cluster set (chemometrics.SETS: PCA, t-SNE, UMAP, Tanimoto t-SNE) ->
fu_results.json, predictions, and each set's algorithm grid the moment its models are in.

Every cluster set has its own split (70 / 15 / 15 inside each cluster of the design) and so its own models: x = the RDKit
descriptors, y = log10 of the fraction unbound in plasma measured in vitro. Algorithms (models.py): MLR on the principal
components of the standardized features that cover MLR_VARIANCE of the variance (at most MLR_MAX_COMPONENTS), PLSR,
SVR (radial basis kernel), RF, GBM and the symbolic regression. Hyperparameters: cross-validation on the train
compounds, whole compound groups left out at a time (GroupKFold with as many folds as groups when there are at most
LOOCV_MAX of them, which is leave one group out, otherwise N_FOLDS folds; folds built from a TensorDataset with
Subset); the setting with the lowest RMSE of the out-of-fold predictions is refitted on all train compounds (random
forest scored with N_TREES_CV trees, refitted with N_TREES). Metrics R2, RMSE and MAE on train, validation and test,
and per cluster; the fold error is 10^(median |log10 error|), the factor by which a typical prediction is out. The
best algorithm has the lowest out-of-fold RMSE on the train compounds. 95% prediction interval: prediction +/- the
conformal quantile of the absolute validation residuals; its coverage is counted on test. SHAP per cluster for the
best algorithm (models.shap_values), and one model of its own per cluster large enough to carry one.

The pool hands each result back as it finishes; once every algorithm of a set's grid is in (models.GRIDS: six, the
Window model being retention's alone), its approved grid is drawn into Figures/Protein-Binding
(plots.algorithm_grid, the function fu_figures.py uses; it keeps the file).

Prediction group: every compound of the list without an in vitro value is predicted by the models of each cluster set.

Input : output/fu_<set>.safetensors for every set, fu_compounds.safetensors; table compounds
Output: output/fu_results.json; output/fu_predictions.safetensors (every prediction, read by fu_figures.py);
        output/fu_predictions.xlsx (every compound with its measured value, each algorithm's prediction, the best
        algorithm's error and whether it falls inside the 95% interval; and the prediction group of each set)
Usage : python scripts/fu_model.py <database.db>
"""
import itertools
import json
import math
import sys
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from applicability import Domain, accuracy_inside, coverage
from chemometrics import (ALL_ALGORITHMS, CONTROL_PROPERTIES, CONTROLS, ENDPOINTS, OECD_PRINCIPLES, SETS, VIF_CLEAN,
                          endpoint_folder, label, measured_only)
from equation import complexity
from joblib import Parallel, delayed
from models import GRIDS, LEARNING_FRACTIONS, MIN_GROUPS, N_TREES, N_TREES_CV, PI_LEVEL, SEED, SELECT_FOLDS, SPLITS
from models import (TOP_FEATURES, WORKERS, consensus_weights, database, grid, interval, make, pick_best, predict,
                    select_score, weighted_consensus)
from models import metrics as plain_metrics
from models import shap_values, tidy, training_curve, watch, watch_curve, write_workbook
from plots import GRID_SUFFIX, algorithm_grid
from selection import choose_size, select, vif
from validation import (criteria, dataset_size, endpoint_quality, friedman, gap, leave_one_cluster_out, q2,
                        y_randomization)
from safetensors import safe_open
from safetensors.numpy import load_file as load_numpy
from safetensors.numpy import save_file
from safetensors.torch import load_file
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Subset, TensorDataset

warnings.filterwarnings("ignore")

N_FOLDS, LOOCV_MAX = 5, 60   # leave one compound group out when there are at most LOOCV_MAX of them, else N_FOLDS folds
metrics = partial(plain_metrics, fold_error=True)   # a log10 target: the fold error is reported with every metric
ENDPOINT = ENDPOINTS["protein_binding"]
PRIMARY = ENDPOINT["quantity"]   # "log10 fraction unbound": one definition, in chemometrics
db = Path(sys.argv[1])
OUT = db.parent
ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / endpoint_folder("protein_binding")

sets = {s: {k: v.numpy() for k, v in load_file(OUT / f"fu_{s}.safetensors").items()} for s in SETS}
comp = {k: v.numpy() for k, v in load_file(OUT / "fu_compounds.safetensors").items()}
design = load_numpy(OUT / "clusters.safetensors")
with safe_open(OUT / "fu_pca.safetensors", "pt") as f:
    info = json.loads(f.metadata()["info"])
with safe_open(OUT / "fu_compounds.safetensors", "np") as f:
    comp_info = json.loads(f.metadata()["info"])
features = info["features"]
FEATURE_KIND = dict(zip(info["features"], info["feature_kinds"]))
# The positive control is the same five-property linear model as the retention models use, on the same five
# descriptors, so the two endpoints are held to one baseline. Its columns come from the mapping clusters.py wrote
# (RDKit name -> the feature column it became) rather than from rebuilding the readable name here, so a renamed or
# filtered column cannot quietly leave a "five-property" control fitted on three.
control_columns = info.get("control_columns", {p: label(p) for p in CONTROL_PROPERTIES})
control_names = [control_columns[p] for p in CONTROL_PROPERTIES if p in control_columns]
control_cols = [features.index(n) for n in control_names if n in features]
missing_controls = [p for p in CONTROL_PROPERTIES
                    if p not in control_columns or control_columns[p] not in features]
print(f"positive control: {len(control_cols)} of {len(CONTROL_PROPERTIES)} properties in the model features"
      + (f" - MISSING {', '.join(missing_controls)}, so the control is fitted on the rest"
         if missing_controls else " (" + ", ".join(control_names) + ")"), flush=True)
j_target = info["targets"].index(PRIMARY)
code = {c: s for s, c in info["split_codes"].items()}
rows = {k: sets["pca"][k]
        for k in ("x", "y", "y_low", "y_high", "y_sd", "n_records", "compound_id", "group", "censor")}
cluster = {s: sets[s]["cluster"] for s in SETS}
split = {s: np.array([code[c] for c in sets[s]["split"]]) for s in SETS}
# The censored rows are set aside (chemometrics.measured_only): every algorithm below fits least squares, which
# reads y as a measurement, and a bound read that way is a number nobody observed. They stay whole in the tensor
# and are fitted as bounds by tobit.py, the one stage that can read them - no model below ever sees them.
measured = rows["censor"] == 0
n_bounds = int((~measured).sum())
rows = measured_only(rows)
cluster = {s: c[measured] for s, c in cluster.items()}
split = {s: v[measured] for s, v in split.items()}
n_rows = len(rows["compound_id"])
print(f"{n_rows} measured compounds fitted; {n_bounds} censored rows set aside for tobit.py", flush=True)
with database(db) as con:
    compound_name = pd.read_sql("SELECT compound_id, name FROM compounds", con).set_index("compound_id").name
x_all, y_all = rows["x"], rows["y"][:, j_target]
new = np.flatnonzero(comp["in_model"] == 0)   # prediction group: compounds without an in vitro value
x_new = design["x"][new]
# This run's grids replace the last run's.
FIG.mkdir(parents=True, exist_ok=True)
for s in SETS:
    (FIG / f"{SETS[s]}{GRID_SUFFIX}").unlink(missing_ok=True)


def selection_for(s):
    """Feature reduction for one cluster set, on its train compounds only. Done once per set rather than per
    algorithm, so every algorithm is compared on the same features."""
    tr = np.flatnonzero(split[s] == "train")
    varying = np.flatnonzero(x_all[tr].std(axis=0) > 0)
    varying_names = [features[c] for c in varying]
    x_varying, y_tr, g = x_all[np.ix_(tr, varying)], y_all[tr], rows["group"][tr]
    n_features, size_error, how_often = choose_size(x_varying, y_tr, g, varying_names, FEATURE_KIND, select_score,
                                                    max_folds=SELECT_FOLDS)
    cols = varying[select(x_varying, y_tr, varying_names, FEATURE_KIND, n_features)]
    chosen = [features[c] for c in cols]
    inflation = vif(x_all[np.ix_(tr, cols)])
    print(f"[{SETS[s]}] features {len(varying)} offered -> {len(cols)} kept (max VIF {inflation.max():.2f}); "
          + ", ".join(chosen), flush=True)
    return cols, {"n_features": int(len(cols)), "n_offered": int(len(varying)), "features": chosen,
                  "kinds": [FEATURE_KIND.get(n, "unknown") for n in chosen],
                  "vif": [float(f"{v:.3g}") for v in inflation], "max_vif": float(f"{inflation.max():.3g}"),
                  "vif_clean": bool(inflation.max() < VIF_CLEAN),
                  "rmse_by_count": {str(k): round(v, 5) for k, v in size_error.items()},
                  # How often each feature survived selection across the folds: a feature the folds disagree
                  # about was chosen by their noise, not by the endpoint.
                  "selection_frequency": how_often,
                  "stable_features": [n for n in chosen if how_often.get(n, 0) >= 0.8]}, \
        (varying, varying_names, n_features)


SELECTED = {s: selection_for(s) for s in SETS}   # (columns, the record for results.json, the offered pool)


def fit_task(s, algorithm):
    """One cluster set and algorithm: hyperparameters by cross-validation, then the model on all train compounds."""
    warnings.simplefilter("ignore")
    idx = {p: np.flatnonzero(split[s] == p) for p in SPLITS}
    tr = idx["train"]
    cols = SELECTED[s][0]
    x_tr, y_tr, g = x_all[np.ix_(tr, cols)], y_all[tr], rows["group"][tr]
    ds = TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr), torch.from_numpy(g))
    n_groups = len(np.unique(g))
    n_folds = n_groups if n_groups <= LOOCV_MAX else N_FOLDS
    folds = [(Subset(ds, fit), Subset(ds, val)) for fit, val in GroupKFold(n_folds).split(g, groups=g)] \
        if n_groups >= 4 else []
    n_fit = min(len(fit) for fit, _ in folds) if folds else len(tr)
    settings = grid(algorithm, len(cols), n_fit)
    # The folds run for every algorithm, a one-setting grid included: its out-of-fold predictions are what the
    # consensus weights are fitted on and what q2 and the Williams plot read.
    if folds:
        scores = []
        for n_, p in enumerate(settings, 1):
            oof = np.empty(len(tr))
            for fit, val in folds:
                model = make(algorithm, p, N_TREES_CV).fit(ds.tensors[0][fit.indices].numpy(),
                                                           ds.tensors[1][fit.indices].numpy())
                oof[val.indices] = predict(model, ds.tensors[0][val.indices].numpy())
            rmse = float(math.sqrt(np.mean((y_tr - oof) ** 2)))
            scores.append((rmse, p, oof.copy()))
            print(f"[{SETS[s]} | {algorithm}] step {n_} of {len(settings)}, {n_folds} folds, {p}: "
                  f"out-of-fold RMSE {rmse:.4f}", flush=True)
        cv_rmse, best, oof_best = min(scores, key=lambda v: v[0])
        print(f"[{SETS[s]} | {algorithm}] chosen {best}: out-of-fold RMSE {cv_rmse:.4f}", flush=True)
    else:
        cv_rmse, best, oof_best = None, settings[0], None
    # The one fit of this algorithm that is reported, and so the one followed while it trains: the fits above are the
    # cross-validation folds, settings x folds of them in each of a dozen workers.
    with watch(SETS[s]):
        model = make(algorithm, best).fit(x_tr, y_tr)
    val_idx, curve = idx["validation"], []
    held = (x_all[np.ix_(val_idx, cols)], y_all[val_idx]) if len(val_idx) else None
    step_curve = training_curve(algorithm, model, x_tr, y_tr, held)
    watch_curve(SETS[s], algorithm, step_curve)
    # Learning curve: the chosen setting refitted on a growing share of the train compounds, scored on validation.
    order = np.random.default_rng(SEED).permutation(len(tr))
    for frac in LEARNING_FRACTIONS:
        n_take = max(5, int(round(frac * len(tr))))
        take = np.sort(order[:n_take])
        # PLSR cannot take more components than the subsample has rows: cap the chosen setting per share.
        setting = {k: (min(v, max(1, min(n_take, x_tr.shape[1]))) if k == "n_components" else v)
                   for k, v in best.items()}
        fitted = model if frac == 1.0 else make(algorithm, setting, N_TREES_CV).fit(x_tr[take], y_tr[take])
        train_rmse = float(math.sqrt(np.mean((y_tr[take] - predict(fitted, x_tr[take])) ** 2)))
        val_rmse = float(math.sqrt(np.mean((y_all[val_idx] - predict(fitted, x_all[np.ix_(val_idx, cols)])) ** 2))) \
            if len(val_idx) else None
        curve.append({"fraction": frac, "compounds": int(n_take), "train_rmse": train_rmse,
                      "validation_rmse": val_rmse})
        print(f"[{SETS[s]} | {algorithm}] learning curve {frac:.0%} of train ({n_take} compounds): train RMSE "
              f"{train_rmse:.3f}, validation RMSE " + ("n/a" if val_rmse is None else f"{val_rmse:.3f}"), flush=True)
    pred = np.full(n_rows, np.nan)
    for p_ in SPLITS:
        if len(idx[p_]):
            pred[idx[p_]] = predict(model, x_all[np.ix_(idx[p_], cols)])
    m = {p_: metrics(y_all[idx[p_]], pred[idx[p_]]) for p_ in SPLITS}
    per_cluster = {p_: {str(int(c)): metrics(y_all[idx[p_]][cluster[s][idx[p_]] == c],
                                             pred[idx[p_]][cluster[s][idx[p_]] == c])
                        for c in sorted(np.unique(cluster[s]))} for p_ in SPLITS}
    if algorithm == "MLR":
        best = {**best, "components": int(model.regressor_["pcs"].k_)}
    # The equation is the one algorithm that can be written down, so it is written down: every term, its
    # coefficient, and the mean and sd needed to apply it by hand (OECD principles 2 and 5).
    written = model.regressor_["model"].report(SELECTED[s][1]["features"]) if algorithm == "Symbolic Regression" else None
    if written is not None:
        print(f"[{SETS[s]} | Symbolic Regression] {written['n_terms']} terms ({written['terms_by_kind']}); "
              f"{written['formula'][:160]}", flush=True)
    # q2 from the out-of-fold predictions of the chosen setting, and the acceptability criteria on the two held-out
    # sets. Validation chooses nothing; test is read once (Tropsha, Mol. Inf. 2010).
    q2_train = q2(y_tr, oof_best) if oof_best is not None else None
    return {"set": s, "algorithm": algorithm, "params": best, "cv_rmse": cv_rmse, "folds": len(folds),
            "complexity": complexity(model, algorithm), "equation": written,
            "cross_validation": "leave one compound group out" if n_folds == n_groups else f"{n_folds} folds",
            "metrics": m, "per_cluster": per_cluster, "pred": pred, "learning_curve": curve,
            "training_curve": step_curve,
            "new": predict(model, x_new[:, cols]) if len(new) else np.array([]),
            "q2": q2_train, "out_of_fold": oof_best,
            "acceptability": {p_: criteria(y_all[idx[p_]], pred[idx[p_]], q2_train, train_observed=y_tr)
                              for p_ in ("validation", "test")},
            "balance": {p_: gap(m["train"], m[p_], q2_train) for p_ in ("validation", "test")},
            "model": model, "cols": cols, "x_train": x_tr}


def control_task(s):
    """The controls of one cluster set, on the same split as the models.

    Negative controls: the train median, which knows nothing of the compound, and the five-property linear model
    fitted on shuffled train labels, which has the right features but no true relationship left in them. Either one
    scoring near zero is what a real model has to beat. Positive control: the same five-property linear model fitted
    on the true labels (lipophilicity, molecular weight, rotatable bonds, aromatic rings, polar surface area) - a
    published baseline that is known to carry signal, so a model below it is not earning its features.
    """
    warnings.simplefilter("ignore")
    idx = {p: np.flatnonzero(split[s] == p) for p in SPLITS}
    tr = idx["train"]
    xf = x_all[:, control_cols]
    rng = np.random.default_rng(SEED)
    out = {}
    for name in CONTROLS:
        if name == "median":
            model = DummyRegressor(strategy="median").fit(xf[tr], y_all[tr])
        else:
            labels = rng.permutation(y_all[tr]) if name == "shuffled" else y_all[tr]
            model = Pipeline([("scale", StandardScaler()), ("model", LinearRegression())]).fit(xf[tr], labels)
        pred = np.full(n_rows, np.nan)
        for p_ in SPLITS:
            if len(idx[p_]):
                pred[idx[p_]] = predict(model, xf[idx[p_]])
        m = {p_: metrics(y_all[idx[p_]], pred[idx[p_]]) for p_ in SPLITS}
        out[name] = {"label": CONTROLS[name], "metrics": m, "pred": pred,
                     "new": predict(model, x_new[:, control_cols]) if len(new) else np.array([])}
        r2 = "n/a" if m["test"]["R2"] is None else f"{m['test']['R2']:.3f}"
        print(f"[{SETS[s]} | control] {CONTROLS[name]}: test R2 {r2}, test RMSE {m['test']['RMSE']:.3f}", flush=True)
    return {"set": s, "controls": out}


# ---- independent models, one per cluster ---------------------------------------------------------------------------
# Everything above fits one model per algorithm on all of a set's train compounds. The per-cluster numbers it
# reports are slices of that single model's prediction vector, and its SHAP table is computed once for the whole set
# and then partitioned by cluster - which is why every cluster came back with the same descriptors in the same
# order. It was one feature ranking printed k times, not k rankings that happened to agree.
#
# The models below are the other thing entirely. Each cluster is treated as its own regression problem: its own
# feature selection on its own train compounds, its own hyperparameters, its own choice of algorithm and its own
# SHAP. That is the only way the question can be answered. If the clusters are genuinely different binding regimes,
# these models should beat the pooled model on their own compounds and should disagree about which descriptors
# matter. If they do not, the clustering is decoration, and this comparison is what says so.
MIN_CLUSTER_TRAIN = 40      # train compounds a cluster needs before it is given a model of its own
CLUSTER_SHAP_TOP = 8        # features reported for each cluster's own model


def cluster_task(s, c):
    """One cluster of one set as a self-contained modelling problem: selection, every algorithm, then SHAP."""
    warnings.simplefilter("ignore")
    mine = cluster[s] == c
    rows_of = np.flatnonzero(mine)
    idx = {p: np.flatnonzero(mine & (split[s] == p)) for p in SPLITS}
    tr = idx["train"]
    if len(tr) < MIN_CLUSTER_TRAIN:
        return {"set": s, "cluster": int(c), "fitted": False, "best": None, "algorithms": {}, "shap": None,
                "why_not": f"{len(tr)} train compounds, fewer than the {MIN_CLUSTER_TRAIN} a model of its own needs",
                "compounds": {p: int(len(idx[p])) for p in SPLITS}}
    # Selection on this cluster's train compounds alone. A cluster that inherits the set's features cannot show
    # that it needs different ones, so the whole exercise would answer itself.
    varying = np.flatnonzero(x_all[tr].std(axis=0) > 0)
    varying_names = [features[j] for j in varying]
    x_offered, y_tr, g = x_all[np.ix_(tr, varying)], y_all[tr], rows["group"][tr]
    n_features, _, how_often = choose_size(x_offered, y_tr, g, varying_names, FEATURE_KIND, select_score,
                                           max_folds=SELECT_FOLDS)
    cols = varying[select(x_offered, y_tr, varying_names, FEATURE_KIND, n_features)]
    chosen = [features[j] for j in cols]
    x_tr, x_mine = x_all[np.ix_(tr, cols)], x_all[np.ix_(rows_of, cols)]
    n_groups = len(np.unique(g))
    if n_groups < MIN_GROUPS:
        # Nothing could be cross-validated, so no setting could be chosen: the cluster keeps the pooled model and
        # says why, rather than carrying a model fitted on the first setting of each grid and validated by nothing.
        return {"set": s, "cluster": int(c), "fitted": False, "best": None,
                "why_not": f"fewer than {MIN_GROUPS} compound groups ({n_groups}): nothing to cross-validate",
                "compounds": {p: int(len(idx[p])) for p in SPLITS}, "algorithms": {}, "shap": None}
    n_folds = n_groups if n_groups <= LOOCV_MAX else min(N_FOLDS, n_groups)
    folds = list(GroupKFold(n_folds).split(g, groups=g))
    out, fitted = {}, {}
    for a in GRIDS:
        settings = grid(a, len(cols), min((len(fit) for fit, _ in folds), default=len(tr)))
        if folds and len(settings) > 1:
            scored = []
            for p in settings:
                oof = np.empty(len(tr))
                for fit, held in folds:
                    oof[held] = predict(make(a, p, N_TREES_CV).fit(x_tr[fit], y_tr[fit]), x_tr[held])
                scored.append((float(math.sqrt(np.mean((y_tr - oof) ** 2))), p, oof.copy()))
            cv_rmse, best_params, oof_best = min(scored, key=lambda v: v[0])
        else:
            cv_rmse, best_params, oof_best = None, settings[0], None
        model = make(a, best_params).fit(x_tr, y_tr)
        out[a] = {"params": best_params, "cv_rmse": cv_rmse,
                  "metrics": {p: metrics(y_all[idx[p]], predict(model, x_all[np.ix_(idx[p], cols)]))
                              if len(idx[p]) else metrics(np.array([]), np.array([])) for p in SPLITS},
                  "q2": q2(y_tr, oof_best) if oof_best is not None else None}
        fitted[a] = model
    # The cluster's best model is chosen on the tuning folds, not on the validation rows it is then reported on.
    best_name = pick_best(list(out), lambda a: out[a]["cv_rmse"], lambda a: out[a]["metrics"]["validation"]["RMSE"])
    # SHAP of this cluster's own best model, on this cluster's own compounds, against its own features.
    picked, values = shap_values(best_name, fitted[best_name], x_mine, x_tr, np.zeros(len(rows_of)))
    strength = np.abs(values).mean(axis=0)
    seen = x_mine[picked]
    shap_top = []
    for j in np.argsort(strength)[::-1][:CLUSTER_SHAP_TOP]:
        with np.errstate(invalid="ignore"):
            slope = float(np.nan_to_num(np.corrcoef(values[:, j], seen[:, j])[0, 1]))
        shap_top.append({"feature": chosen[j], "mean_abs_shap": float(strength[j]),
                         "direction": "raises the endpoint" if slope > 0 else "lowers the endpoint"})
    validation_rmse = out[best_name]["metrics"]["validation"]["RMSE"]
    print(f"[{SETS[s]} | cluster {int(c)} alone] {len(tr)} train compounds, {len(cols)} of {len(varying)} features, "
          f"best {best_name}, validation RMSE "
          + ("n/a" if validation_rmse is None else f"{validation_rmse:.3f}")
          + f"; leads with {shap_top[0]['feature'] if shap_top else 'nothing'}", flush=True)
    return {"set": s, "cluster": int(c), "fitted": True, "best": best_name, "why_not": None,
            "compounds": {p: int(len(idx[p])) for p in SPLITS},
            "n_features": int(len(cols)), "n_offered": int(len(varying)), "features": chosen,
            "stable_features": [n for n in chosen if how_often.get(n, 0) >= 0.8],
            "algorithms": out, "shap": {"algorithm": best_name, "top": shap_top}}


def set_figure(s, fits):
    """The grid of one set, every algorithm fitted for this endpoint in its own column, drawn the moment they are
    all in: the function fu_figures.py uses, into the file fu_figures.py keeps."""
    y_low, y_high, n_rec = rows["y_low"][:, j_target], rows["y_high"][:, j_target], rows["n_records"]
    data = {}
    for p_ in SPLITS:
        sel = split[s] == p_
        data[p_] = (y_all[sel], {a: fits[a]["pred"][sel] for a in ALL_ALGORITHMS}, y_low[sel], y_high[sel],
                    n_rec[sel], cluster[s][sel])
    path = FIG / f"{SETS[s]}{GRID_SUFFIX}"
    algorithm_grid(path, f"{SETS[s]} clusters: {PRIMARY}, all compounds together", data,
                   lambda a, p_: fits[a]["metrics"][p_], f"Measured {PRIMARY}", f"Predicted {PRIMARY}",
                   axis=ENDPOINT["axis"], point=14, bar_width=0.6, bar_alpha=0.5, bars="Lowest to highest record",
                   none="compounds", spines=True, algorithms=ALL_ALGORITHMS)
    print(f"[{SETS[s]}] figure -> {path.relative_to(ROOT).as_posix()}", flush=True)


# One dispatch for everything, largest job first. Three separate Parallel calls in a row put a barrier after each:
# the pooled fits had to all finish before the first cluster fit could start, and inside each batch the cores sat
# idle while the one slow job on the slowest core finished. One pool with the long jobs at the front keeps every
# worker busy until the queue is empty. Results come back as they finish; a set's grid is drawn as soon as every
# algorithm of the grid is in, and the results are then read by name, so nothing depends on the order of arrival.
COST = {"RF": 5, "GBM": 5, "SVR": 4, "Symbolic Regression": 3, "PLSR": 1, "MLR": 1}
jobs = [(COST[a] * 10_000, fit_task, (s, a)) for s in SETS for a in GRIDS]
jobs += [(int((cluster[s] == c).sum()) * len(GRIDS), cluster_task, (s, int(c)))
         for s in SETS for c in sorted(np.unique(cluster[s]))]
jobs += [(1, control_task, (s,)) for s in SETS]
jobs.sort(key=lambda job: -job[0])
by_set, cluster_models, controls = {s: {} for s in SETS}, {s: {} for s in SETS}, {}
with Parallel(n_jobs=WORKERS, return_as="generator_unordered") as pool:
    for o in pool(delayed(fn)(*args) for _, fn, args in jobs):
        if "algorithm" in o:
            by_set[o["set"]][o["algorithm"]] = o
            if all(a in by_set[o["set"]] for a in ALL_ALGORITHMS):
                set_figure(o["set"], by_set[o["set"]])
        elif "cluster" in o:
            cluster_models[o["set"]][o["cluster"]] = o
        else:
            controls[o["set"]] = o["controls"]
cluster_models = {s: dict(sorted(cluster_models[s].items())) for s in SETS}

results = {"settings": {"seed": SEED, "cross_validation": f"leave one compound group out when at most {LOOCV_MAX} "
                                                          f"groups, otherwise {N_FOLDS} folds",
                        "q2_meaning": "tuning q2: the cross-validated R2 of the out-of-fold predictions of the "
                                      "setting that won the grid search on those same folds. It is the quantity "
                                      "Tropsha's criteria test and it is optimistic by the amount the search was "
                                      "free to pick, so the generalization claim rests on the untouched test set "
                                      "and on the leave-one-cluster-out q2, not on this number",
                        "split": info["split"], "split_within": info["split_within"], "n_trees": N_TREES,
                        "n_trees_cv": N_TREES_CV, "prediction_interval": PI_LEVEL, "grids": GRIDS,
                        "target": PRIMARY, "systems": info["systems"], "fu_zero": info.get("fu_zero"),
                        "mlr": f"OLS on principal components covering {0.95:.0%} of the variance, at most 15",
                        "best_algorithm": "the algorithm with the lowest out-of-fold RMSE on the train compounds "
                                          "(the tuning quantity); the validation compounds choose nothing",
                        "controls": {"positive": "linear regression on " + ", ".join(CONTROL_PROPERTIES)
                                                 + ", fitted on the true train labels",
                                     "negative": "the train median, and the same five-property linear regression "
                                                 "fitted on shuffled train labels",
                                     "properties": CONTROL_PROPERTIES},
                        "learning_curve": LEARNING_FRACTIONS,
                        "selection": {s: SELECTED[s][1] for s in SETS},
                        **{m: info[m] for m in ("tsne", "umap", "tanimoto") if m in info},
                        "correlation_limit": info["correlation_limit"]},
           "clusters": {"k": info["n_clusters"], "elbow": info["elbow"], "kmeans_k": info["kmeans"]["k"],
                        "inertia": info["kmeans"]["inertia"], "descriptors": info["properties"],
                        "property_labels": info["property_labels"], "design": info["design"],
                        "clustering": info.get("clustering"), "clustering_of": info.get("clustering_of"),
                        "loadings": info["pca_loadings"],
                        # The k-means sweep's silhouette at the design's k, in the embedding; None where the design's
                        # k (BIC, on a manifold) was not in the sweep.
                        "silhouette": {s: (info["kmeans"]["silhouette"][s][info["kmeans"]["k"].index(
                            info["n_clusters"][s])] if info["n_clusters"][s] in info["kmeans"]["k"] else None)
                            for s in SETS},
                        "pca_explained": info["pca_explained"],
                        "agreement_ari": {f"{SETS[a]} vs {SETS[b]}": float(adjusted_rand_score(
                            design[f"{a}_cluster"], design[f"{b}_cluster"]))
                            for a, b in itertools.combinations(SETS, 2)},
                        "sizes": {s: {int(c): int((design[f"{s}_cluster"] == c).sum())
                                      for c in range(1, info["n_clusters"][s] + 1)} for s in SETS},
                        "model_and_prediction": {
                            s: {int(c): {"model": int(((design[f"{s}_cluster"] == c)
                                                       & (comp["in_model"] == 1)).sum()),
                                         "prediction": int(((design[f"{s}_cluster"] == c)
                                                            & (comp["in_model"] == 0)).sum())}
                                for c in range(1, info["n_clusters"][s] + 1)} for s in SETS}},
           "sets": {}}

# ---- every set: metrics, prediction interval, SHAP per cluster -----------------------------------------------------
sheets, saved, shap_full = {}, {}, {}
names_all, status_all = comp_info["names"], comp_info["status"]
for s in SETS:
    algorithms = []
    for a in GRIDS:
        o = by_set[s][a]
        q = interval(np.abs(y_all - o["pred"])[split[s] == "validation"])
        test = split[s] == "test"
        covered = float(np.mean(np.abs(y_all - o["pred"])[test] <= q)) if q is not None and test.any() else None
        algorithms.append({"name": a, "params": o["params"], "cv_rmse": o["cv_rmse"], "folds": o["folds"],
                           "cross_validation": o["cross_validation"], "metrics": o["metrics"],
                           "per_cluster": o["per_cluster"], "prediction_interval_half_width": q,
                           "test_coverage": covered, "learning_curve": o["learning_curve"],
                           "training_curve": o["training_curve"],
                           "q2": o["q2"], "acceptability": o["acceptability"], "balance": o["balance"],
                           "complexity": o["complexity"], "equation": o["equation"]})
        saved[f"{s}.{a}"] = o["pred"].astype(np.float32)
        saved[f"{s}.new.{a}"] = o["new"].astype(np.float32)
    for name, c in controls[s].items():
        saved[f"{s}.control.{name}"] = c["pred"].astype(np.float32)
        saved[f"{s}.new.control.{name}"] = c["new"].astype(np.float32)
    # The best algorithm of a set is the one with the lowest out-of-fold RMSE on the train compounds - the tuning
    # quantity - and not the one with the lowest validation RMSE: a winner picked on the rows it is then reported
    # on reports high. Chosen here, the validation and the test compounds both see the choice for the first time.
    best_name = pick_best(algorithms, lambda e: e["cv_rmse"], lambda e: e["metrics"]["validation"]["RMSE"])["name"]
    best = by_set[s][best_name]
    # Consensus: the algorithms' predictions combined with non-negative least-squares weights (stacking), as for
    # retention. Tropsha's aquatic-toxicity comparison found the consensus beat every individual model on accuracy
    # and on coverage, and Gramatica reports the same; every algorithm here is fitted on the same selected features,
    # so the domain is common to all of them. The weights are fitted on the out-of-fold predictions of the train
    # compounds, so the validation and the test compounds choose nothing; non-negative, so a member that only adds
    # noise is weighted to zero rather than subtracted.
    tr_rows = np.flatnonzero(split[s] == "train")
    members_oof = np.vstack([by_set[s][a]["out_of_fold"] if by_set[s][a]["out_of_fold"] is not None
                             else np.full(len(tr_rows), np.nan) for a in GRIDS])
    weights = consensus_weights(members_oof, y_all[tr_rows])
    consensus = weighted_consensus(np.vstack([by_set[s][a]["pred"] for a in GRIDS]), weights)
    consensus_new = weighted_consensus(np.vstack([by_set[s][a]["new"] for a in GRIDS]), weights) if len(new) \
        else np.array([])
    print(f"[{SETS[s]}] consensus weights (NNLS on the out-of-fold train predictions): "
          + ", ".join(f"{a} {w:.2f}" for a, w in zip(GRIDS, weights)), flush=True)
    saved[f"{s}.consensus"], saved[f"{s}.new.consensus"] = consensus.astype(np.float32), \
        consensus_new.astype(np.float32)
    q2_members = [e["q2"] for e in algorithms if e["q2"] is not None]
    consensus_q2 = float(np.median(q2_members)) if q2_members else None
    algorithms.append({"name": "Consensus",
                       "params": {"members": list(GRIDS),
                                  "weights": {a: round(float(w), 4) for a, w in zip(GRIDS, weights)}},
                       "cv_rmse": None, "folds": None,
                       "cross_validation": "non-negative least-squares weights of the algorithms above, fitted on "
                                           "their out-of-fold predictions of the train compounds",
                       "metrics": {p_: metrics(y_all[split[s] == p_], consensus[split[s] == p_]) for p_ in SPLITS},
                       "per_cluster": {p_: {str(int(c)): metrics(y_all[(split[s] == p_) & (cluster[s] == c)],
                                                                 consensus[(split[s] == p_) & (cluster[s] == c)])
                                            for c in sorted(np.unique(cluster[s]))} for p_ in SPLITS},
                       "prediction_interval_half_width": None, "test_coverage": None, "learning_curve": [],
                       "training_curve": None,
                       "q2": consensus_q2, "complexity": complexity(None, "Consensus"), "equation": None,
                       "acceptability": {p_: criteria(y_all[split[s] == p_], consensus[split[s] == p_], consensus_q2,
                                                      train_observed=y_all[split[s] == "train"])
                                         for p_ in ("validation", "test")},
                       "balance": {p_: gap(metrics(y_all[split[s] == "train"], consensus[split[s] == "train"]),
                                           metrics(y_all[split[s] == p_], consensus[split[s] == p_]), consensus_q2)
                                   for p_ in ("validation", "test")}})
    # ---- applicability domain (OECD principle 3) -------------------------------------------------------------
    # One domain per set: every algorithm shares the set's selected features. The Williams plot takes its residuals
    # from the best algorithm's out-of-fold predictions, not its fitted ones (Gramatica).
    tr = np.flatnonzero(split[s] == "train")
    cols = best["cols"]
    train_residual = y_all[tr] - (best["out_of_fold"] if best["out_of_fold"] is not None
                                  else predict(best["model"], x_all[np.ix_(tr, cols)]))
    domain = Domain(x_all[np.ix_(tr, cols)], train_residual=train_residual, train_y=y_all[tr])
    x_cols = x_all[:, cols]
    h, distance = domain.leverage(x_cols), domain.neighbour_distance(x_cols)
    standardized = domain.standardized_residual(y_all, best["pred"])
    beyond = domain.out_of_range(x_cols)
    verdict = domain.verdict(h, standardized, beyond, distance)
    saved[f"{s}.leverage"], saved[f"{s}.standardized_residual"] = h.astype(np.float32), \
        standardized.astype(np.float32)
    saved[f"{s}.neighbour_distance"] = distance.astype(np.float32)
    applicability = {**domain.describe(SELECTED[s][1]["features"]), "algorithm": best_name,
                     "coverage": {p_: coverage(verdict[split[s] == p_]) for p_ in SPLITS},
                     "accuracy": accuracy_inside(y_all, best["pred"], verdict),
                     "trade_off": domain.trade_off(h, distance, y_all, best["pred"], standardized, beyond)}
    new_verdict = np.array([], dtype=object)
    if len(new):
        h_new, distance_new = domain.leverage(x_new[:, cols]), domain.neighbour_distance(x_new[:, cols])
        new_verdict = domain.verdict(h_new, None, domain.out_of_range(x_new[:, cols]), distance_new)
        new_insubria = domain.insubria(best["new"], h_new)
        saved[f"{s}.new.leverage"] = h_new.astype(np.float32)
        applicability |= {"prediction_group": coverage(new_verdict),
                          "prediction_group_insubria": coverage(new_insubria)}
    print(f"[{SETS[s]}] domain h* {domain.h_star:.3f}, neighbour cutoff {domain.distance_cutoff():.3f}; inside: "
          + ", ".join(f"{p_} {applicability['coverage'][p_]['inside']}/{applicability['coverage'][p_]['n']}"
                      for p_ in SPLITS), flush=True)
    # ---- Y-randomization (OECD principle 4: robustness) ------------------------------------------------------
    varying, varying_names, n_features = SELECTED[s][2]

    def fit_predict(x_fit, y_fit, x_held, _a=best_name, _p=best["params"]):
        picked = select(x_fit, y_fit, varying_names, FEATURE_KIND, n_features)
        return predict(make(_a, _p, N_TREES_CV).fit(x_fit[:, picked], y_fit), x_held[:, picked])

    scrambled = y_randomization(fit_predict, x_all[np.ix_(tr, varying)], y_all[tr],
                                rows["group"][tr]) | {"algorithm": best_name}
    # ---- leave one cluster out: extrapolation against interpolation ------------------------------------------
    # Same features as the stratified folds, so the two differ only in how the folds are formed.
    loco = {}
    for a in GRIDS:
        def fit_loco(x_fit, y_fit, x_held, _a=a, _p=by_set[s][a]["params"]):
            return predict(make(_a, _p, N_TREES_CV).fit(x_fit, y_fit), x_held)

        loco[a] = leave_one_cluster_out(fit_loco, x_all[np.ix_(tr, cols)], y_all[tr], cluster[s][tr])
        loco[a]["q2_stratified"] = by_set[s][a]["q2"]
    print(f"[{SETS[s]}] LOCO q2 against stratified q2: "
          + ", ".join(f"{a} " + ("n/a" if loco[a]["q2_loco"] is None else f"{loco[a]['q2_loco']:.3f}") + "/"
                      + ("n/a" if loco[a]["q2_stratified"] is None else f"{loco[a]['q2_stratified']:.3f}")
                      for a in GRIDS), flush=True)
    print(f"[{SETS[s]} | {best_name}] Y-randomization: real q2 "
          + ("n/a" if scrambled.get("q2") is None else f"{scrambled['q2']:.3f}") + ", scrambled max "
          + ("n/a" if scrambled.get("scrambled_max") is None else f"{scrambled['scrambled_max']:.3f}"), flush=True)
    results["sets"][s] = {"name": SETS[s], "best_algorithm": best_name, "algorithms": algorithms,
                          "controls": {n: {"label": c["label"], "metrics": c["metrics"]}
                                       for n, c in controls[s].items()},
                          "compounds": {p: int((split[s] == p).sum()) for p in SPLITS},
                          "split_sizes": dataset_size(*(int((split[s] == p).sum()) for p in SPLITS)),
                          "endpoint_quality": endpoint_quality(y_all, float(np.nanmedian(rows["y_sd"][:, j_target]))),
                          "applicability": applicability, "y_randomization": scrambled, "loco": loco,
                          "friedman": friedman({a: [e["per_cluster"]["validation"][str(int(c))]["RMSE"]
                                                    for c in sorted(np.unique(cluster[s]))]
                                                for a, e in ((x["name"], x) for x in algorithms) if a in GRIDS}),
                          "measurement_sd_median": float(np.nanmedian(rows["y_sd"][:, j_target])),
                          "repeated": int((rows["n_records"] > 1).sum())}
    picked, values = shap_values(best_name, best["model"], x_all[:, best["cols"]], best["x_train"], cluster[s])
    top = {}
    for c in sorted(np.unique(cluster[s][picked])):
        sel = cluster[s][picked] == c
        mean_abs = np.abs(values[sel]).mean(axis=0)
        order = np.argsort(mean_abs)[::-1][:TOP_FEATURES]
        top[str(int(c))] = {"n": int(sel.sum()), "features": [[features[best["cols"][i]], float(mean_abs[i])]
                                                              for i in order]}
    results["sets"][s]["shap"] = {"algorithm": best_name, "rows_explained": int(len(picked)), "top_by_cluster": top}
    # Where a cluster has a model of its own, that model's own SHAP replaces the slice of the pooled model's table.
    # The figures read top_by_cluster, so this is what makes them show k rankings from k models instead of one
    # ranking printed k times. A cluster too small to fit keeps the pooled slice, and the table records which is
    # which, so nothing silently claims to be a per-cluster result when it is not.
    own = {}
    for c, o in cluster_models[s].items():
        key = str(int(c))
        if o["fitted"] and o["shap"]:
            top[key] = {"n": o["compounds"]["train"], "model": "this cluster's own",
                        "algorithm": o["best"], "n_features": o["n_features"],
                        "features": [[e["feature"], e["mean_abs_shap"]] for e in o["shap"]["top"]]}
            own[key] = o["best"]
        elif key in top:
            top[key]["model"] = f"pooled model, because {o['why_not']}"
    results["sets"][s]["shap"]["models_per_cluster"] = own
    results["sets"][s]["cluster_models"] = {str(int(c)): o for c, o in cluster_models[s].items()}
    full = np.full((n_rows, len(features)), np.nan, dtype=np.float32)
    full[picked] = 0.0
    full[np.ix_(picked, best["cols"])] = values
    shap_full[s] = full
    saved[f"{s}.shap"] = full

    q_best = next(e for e in algorithms if e["name"] == best_name)["prediction_interval_half_width"]
    sheet = pd.DataFrame({"compound": compound_name.reindex(rows["compound_id"]).to_numpy(),
                          "compound_id": rows["compound_id"], "split": split[s], "cluster": cluster[s],
                          "records": rows["n_records"], "fu measured": rows["y"][:, info["targets"].index(
                              "Fraction unbound")], "lowest record": rows["y_low"][:, j_target],
                          "highest record": rows["y_high"][:, j_target], "log10 fu measured": y_all,
                          **{f"log10 fu predicted {a}": by_set[s][a]["pred"] for a in GRIDS},
                          "log10 fu predicted Consensus": consensus,
                          **{f"log10 fu predicted ({CONTROLS[n]})": c["pred"] for n, c in controls[s].items()},
                          "best algorithm": best_name, "leverage h": h, "standardized residual": standardized,
                          "distance to nearest train": distance, "applicability": verdict})
    sheet["best - measured (log10)"] = by_set[s][best_name]["pred"] - y_all
    sheet["consensus - measured (log10)"] = consensus - y_all
    sheet["fu predicted (best)"] = 10 ** by_set[s][best_name]["pred"]
    sheet["fold error (best)"] = 10 ** sheet["best - measured (log10)"].abs()
    sheet["inside 95% interval"] = (sheet["best - measured (log10)"].abs() <= q_best) if q_best is not None else None
    sheets[f"{SETS[s]} compounds"] = sheet.reindex(sheet["best - measured (log10)"].abs()
                                                   .sort_values(ascending=False).index)
    group_sheet = pd.DataFrame({"compound": [names_all[i] for i in new], "compound_id": comp["compound_id"][new],
                                "status": [status_all[i] for i in new],
                                f"{SETS[s]} cluster": design[f"{s}_cluster"][new],
                                "algorithm": best_name,
                                "log10 fu predicted": by_set[s][best_name]["new"],
                                "fu predicted": 10 ** by_set[s][best_name]["new"],
                                **{f"log10 fu predicted {a}": by_set[s][a]["new"] for a in GRIDS},
                                "log10 fu predicted Consensus": consensus_new,
                                "leverage h": domain.leverage(x_new[:, cols]),
                                "applicability": new_verdict,
                                "applicability (Insubria)": domain.insubria(by_set[s][best_name]["new"],
                                                                            domain.leverage(x_new[:, cols]))})
    if q_best is not None:
        group_sheet["95% interval low (fu)"] = 10 ** (group_sheet["log10 fu predicted"] - q_best)
        group_sheet["95% interval high (fu)"] = (10 ** (group_sheet["log10 fu predicted"] + q_best)).clip(upper=1.0)
    sheets[f"{SETS[s]} prediction group"] = group_sheet
    best_m = next(e for e in algorithms if e["name"] == best_name)["metrics"]
    print(f"{SETS[s]} clusters, best {best_name}: validation R2 {best_m['validation']['R2']:.3g}, RMSE "
          f"{best_m['validation']['RMSE']:.3g} log10 units (fold error {best_m['validation']['fold_error']:.2g}); "
          f"test R2 {best_m['test']['R2']:.3g}, RMSE {best_m['test']['RMSE']:.3g}")
    print(f"    held-out test R2 against the controls: {best_name} {best_m['test']['R2']:.3f}"
          + "".join(f" | {CONTROLS[n]} "
                    + ("n/a" if c["metrics"]["test"]["R2"] is None else f"{c['metrics']['test']['R2']:.3f}")
                    for n, c in controls[s].items()))

results["prediction_group"] = {"compounds": int(len(new)),
                               "by_status": pd.Series([status_all[i] for i in new]).value_counts().to_dict()}
# The five OECD principles, each with the outputs of this build that evidence it (chemometrics.OECD_PRINCIPLES).
results["oecd"] = OECD_PRINCIPLES
results["data"] = {"compounds_modelled": n_rows, "compounds_clustered": int(len(comp["compound_id"])),
                   "features": len(features), "records_median": float(np.median(rows["n_records"])),
                   "fu_median": float(np.median(10 ** y_all))}

(OUT / "fu_results.json").write_text(json.dumps(tidy(results), indent=1, sort_keys=True))
saved["new_compound_id"] = comp["compound_id"][new].astype(np.int64)
save_file(saved, OUT / "fu_predictions.safetensors",
          metadata={"info": json.dumps({"target": PRIMARY, "algorithms": list(GRIDS), "sets": list(SETS),
                                        "key": "<set>.<algorithm>, <set>.new.<algorithm>, <set>.shap"},
                                       sort_keys=True)})
write_workbook(OUT / "fu_predictions.xlsx", sheets)
print(f"fu_model: {len(SETS)} cluster sets x {len(GRIDS)} algorithms on {n_rows} compounds, {len(new)} in the "
      "prediction group -> fu_results.json, fu_predictions.safetensors, fu_predictions.xlsx; grids under "
      "Figures/Protein-Binding")
