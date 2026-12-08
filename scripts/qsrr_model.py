"""QSRR models for every cluster set (chemometrics.SETS: PCA, t-SNE, UMAP, Tanimoto t-SNE), each method fitted
separately -> results.json, predictions, and each method's figure the moment its models are in.

Every cluster set has its own split (70/15/15 inside each method and each of its clusters, the external 15% read once
at the end: Tropsha's three-set workflow, see chemometrics.SPLIT) and so its own models: for each method, on its own
compounds, x = RDKit descriptors and the run's system pressure (method covariates are constant inside a method and
drop out), y = the normalized % organic at the peak apex ((% organic at the column outlet - initial %) / (final % -
initial %) of the method's gradient). The apex is the one target. The observed peak (apex +/- its half-width, the
same unit) is not predicted: it is the acceptance test, a predicted apex being right when it falls inside the
observed peak, and the Window model's training signal, a network trained on the band loss against the observed peak
and reporting the apex (models.WindowNet).
Algorithms (models.py): MLR on the principal components of the standardized features that cover MLR_VARIANCE of the
variance (at most MLR_MAX_COMPONENTS), PLSR, SVR (radial basis kernel), RF, GBM, the symbolic regression and Window.
Hyperparameters: a setting is chosen on TUNE_FOLDS grouped folds of the method's train rows, and the chosen setting is
then validated one compound group left out at a time (GroupKFold with as many folds as groups, folds built from a
TensorDataset with Subset), which is the q2 reported; the chosen setting is refitted on all train rows of the method
(random forest scored with N_TREES_CV trees, refitted with N_TREES). A method with fewer than MIN_GROUPS train compound
groups is not fitted, and the reason is written where the model would have been.
Metrics R2, RMSE and MAE for each method and pooled over all methods, on train, validation and test. The best
algorithm of a method has the lowest out-of-fold RMSE on its train rows (the tuning quantity), never the lowest
validation RMSE. 95% prediction interval per algorithm: prediction +/- the conformal quantile of the absolute
validation residuals of all methods; its coverage is counted on test.
Validation to the OECD principles (chemometrics.OECD_PRINCIPLES), with the arithmetic in validation.py and
applicability.py: q2 from the out-of-fold predictions of the chosen setting; the acceptability criteria of Golbraikh
and Tropsha on validation and on test, each with its verdict; Y-randomization of the best algorithm of each method
with the feature selection repeated on the permuted labels; leave one cluster out; and an applicability domain per
method - leverage against its train design matrix with h* = 3(p+1)/n, standardized residuals, and the train range of
every selected feature - giving each row of every split and each prediction-group compound a leverage, a residual and
a verdict, with the coverage reported beside the accuracy inside and outside the domain. SHAP per cluster for the
best algorithm of each method (models.shap_values); the mean absolute SHAP of the ten most influential features of
each cluster is kept.

The pool hands each method's result back as it finishes (joblib's unordered generator), and the method's
seven-column algorithm grid is drawn at once into "Figures/RT/<set> clusters/Each method" (plots.algorithm_grid, the
same function qsrr_figures.py uses; it keeps these files rather than drawing them again).

Input : output/qsrr_<set>.safetensors for every set, qsrr_compounds.safetensors; tables compounds, lc_methods,
        lc_columns, lc_common_scale, lc_peaks
Prediction group: every compound of the list without usable retention data is predicted by each method's models
(the method's median pressure); its apex % organic is converted to a retention time through the method's gradient
program (Waters curves inverted) plus t0 and t_D.
Output: output/results.json; output/qsrr_predictions.safetensors (every prediction, read by qsrr_figures.py);
        output/qsrr_predictions.xlsx (every row of every set: observed with its lowest and highest injection, each
        algorithm's prediction from its method's models, the best algorithm's error, inside the 95% interval, inside
        the observed peak); the per-method grids under Figures/RT
Usage : python scripts/qsrr_model.py <database.db>
"""
import itertools
import json
import math
import re
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from applicability import Domain, accuracy_inside, coverage
from chemometrics import (QSRR_ALGORITHMS, CONTROL_PROPERTIES, CONTROLS, OECD_PRINCIPLES, SETS, VIF_CLEAN,
                          endpoint_folder, label, method_labels)
from equation import complexity
from joblib import Parallel, delayed
from models import GRIDS_QSRR as GRIDS
from models import (LEARNING_FRACTIONS, MIN_GROUPS, MISSING, N_TREES, N_TREES_CV, PI_LEVEL, SEED, SELECT_FOLDS, SPLITS,
                    TOP_FEATURES, WORKERS, consensus_weights, database, grid, interval, make, metrics, pick_best,
                    select_score, shap_values, tidy, training_curve, watch, watch_curve, weighted_consensus,
                    write_workbook)
from models import predict as unclipped
from plots import GRID_SUFFIX, algorithm_grid, method_file_name
from selection import choose_size, select, vif
from validation import (CCC_MIN, Q2_MIN, Q2F_MIN, R2_MIN, Y_RANDOM_RUNS, criteria, dataset_size, endpoint_quality,
                        friedman, gap, leave_one_cluster_out, q2, y_randomization)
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

TUNE_FOLDS = 5   # grouped folds that choose a setting; the chosen setting is then validated one group out at a time
LOW, HIGH = 0.0, 1.0   # the physical range of the target: a fraction of the gradient
PRIMARY = "normalized % organic, peak apex"
# The observed half-width is read, never predicted: apex +/- half-width is the observed peak, and a predicted apex
# is right when it falls inside it. It is also the band the Window model is trained against.
HALF_WIDTH = "normalized % organic, peak half-width"
TARGETS = {PRIMARY: "Normalized % organic, peak apex"}
SHORT = {PRIMARY: "% organic apex"}
UNITS = {PRIMARY: "fraction of the gradient"}
TI = 0   # the target index in the saved keys (<set>.<target index>.<algorithm>): the apex is the one target
db = Path(sys.argv[1])
OUT = db.parent
ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / endpoint_folder("retention")

sets = {s: {k: v.numpy() for k, v in load_file(OUT / f"qsrr_{s}.safetensors").items()} for s in SETS}
comp = {k: v.numpy() for k, v in load_file(OUT / "qsrr_compounds.safetensors").items()}
design = load_numpy(OUT / "clusters.safetensors")
with safe_open(OUT / "qsrr_pca.safetensors", "pt") as f:
    info = json.loads(f.metadata()["info"])
features = info["features"]
FEATURE_KIND = dict(zip(info["descriptors"], info["feature_kinds"]))
# The positive control is the five-property linear model: lipophilicity, molecular weight, rotatable bonds, aromatic
# rings and polar surface area, fitted by ordinary least squares. Its columns come from the mapping clusters.py wrote
# (RDKit name -> the feature column it became), not from rebuilding the readable name here: a column renamed by the
# log transform, or a property the correlation filter had taken away, would otherwise drop out of the control in
# silence and leave a "five-property" baseline fitted on three. clusters.py now also keeps all five whatever the
# filter says, so anything missing here is missing from the database itself and has to be said out loud.
control_columns = info.get("control_columns", {p: label(p) for p in CONTROL_PROPERTIES})
control_names = [control_columns[p] for p in CONTROL_PROPERTIES if p in control_columns]
control_cols = [features.index(n) for n in control_names if n in features]
missing_controls = [p for p in CONTROL_PROPERTIES
                    if p not in control_columns or control_columns[p] not in features]
print(f"positive control: {len(control_cols)} of {len(CONTROL_PROPERTIES)} properties in the model features"
      + (f" - MISSING {', '.join(missing_controls)}, so the control is fitted on the rest"
         if missing_controls else " (" + ", ".join(control_names) + ")"), flush=True)
J, J_HALF = info["targets"].index(PRIMARY), info["targets"].index(HALF_WIDTH)
code = {c: s for s, c in info["split_codes"].items()}
rows = {k: sets["pca"][k] for k in ("x", "y", "y_low", "y_high", "y_sd", "n_injections", "compound_id", "method_id",
                                    "group")}
cluster = {s: sets[s]["cluster"] for s in SETS}
split = {s: np.array([code[c] for c in sets[s]["split"]]) for s in SETS}
n_rows = len(rows["compound_id"])
with database(db) as con:
    compound_name = pd.read_sql("SELECT compound_id, name FROM compounds", con).set_index("compound_id").name
    method_name = pd.read_sql("SELECT method_id, method FROM lc_methods", con).set_index("method_id").method
    # The label a chromatographer reads: phase, column length, run time ("BiP 150 mm, 20 min"); the database name
    # stays beside it for traceability.
    method_label = pd.Series(method_labels(pd.read_sql(
        "SELECT m.method_id, m.gradient_table, m.gradient_end_min, m.flow_ml_min, m.gradient_curve, "
        "m.initial_hold_min, c.stationary_phase, c.length_mm FROM lc_methods m JOIN lc_columns c USING (column_id)",
        con)))
    programs = pd.read_sql("SELECT method_id, gradient_table, void_time_min, dwell_time_min, initial_organic_pct, "
                           "final_organic_pct FROM lc_methods", con).set_index("method_id")
# The per-method grids of this run replace the last run's: the folder is emptied before the first method comes back.
for s in SETS:
    shutil.rmtree(FIG / f"{SETS[s]} clusters" / "Each method", ignore_errors=True)
    (FIG / f"{SETS[s]} clusters" / "Each method").mkdir(parents=True, exist_ok=True)


def predict(model, x):
    """A prediction clipped to the gradient: a composition outside it is not a composition."""
    return unclipped(model, x, (LOW, HIGH))


def gradient_steps(table):
    """[(time min, % organic, curve)] from the inlet gradient table text."""
    found = re.findall(r"([\w.]+) / ([\d.]+) \(([^)]+)\)", table)
    return [(0.0 if t.lower().startswith("init") else float(t), float(v), c) for t, v, c in found]


def time_at(steps, phi):
    """Time when the programmed % organic reaches phi on the rising ramp (Waters curves 5, 6, 7 inverted)."""
    if phi <= steps[0][1]:
        return None, "at or below the initial composition: elutes before the ramp, RT not given"
    for (t0_, v0_, _), (t1_, v1_, c) in zip(steps, steps[1:]):
        if v1_ > v0_ and v0_ <= phi <= v1_:
            f = (phi - v0_) / (v1_ - v0_)
            x = {"5": 1 - math.sqrt(max(0.0, 1 - f)), "7": math.sqrt(f)}.get(c, f)
            return t0_ + x * (t1_ - t0_), "on the gradient"
    return None, "above the final composition: elutes after the ramp, RT not given"


def window_scores(obs_apex, obs_half, p_apex, mask):
    """How the predicted apex sits against the observed peak (apex +/- half-width on the normalized gradient), on the
    rows `mask`.

    inside          share of rows whose predicted apex falls inside the observed peak: |shift| <= observed half-width.
                    A prediction that lands anywhere in the peak puts the compound in the right place on the
                    chromatogram, so this is the acceptance test.
    shift_median    the median |predicted apex - observed apex| in observed half-widths (1 = the edge of the peak).
    """
    m = mask & np.isfinite(obs_apex) & np.isfinite(obs_half) & np.isfinite(p_apex) & (obs_half > 0)
    n = int(m.sum())
    if n == 0:
        return {"n": 0, "inside": None, "shift_median": None}
    shift = np.abs(p_apex[m] - obs_apex[m]) / obs_half[m]
    return {"n": n, "inside": float(np.mean(shift <= 1.0)), "shift_median": float(np.median(shift))}


x_all = rows["x"]
with safe_open(OUT / "qsrr_compounds.safetensors", "np") as f:
    comp_info = json.loads(f.metadata()["info"])
new = np.flatnonzero(comp["in_model"] == 0)   # prediction group: compounds without usable retention data
PRESSURE = features.index("run: system pressure (psi)") if "run: system pressure (psi)" in features else None
RATIO = features.index("run: pressure / method median") if "run: pressure / method median" in features else None


def prediction_rows(method_id):
    """x of every prediction-group compound on one method: the method's covariates, its median pressure, ratio 1."""
    in_method = np.flatnonzero(rows["method_id"] == method_id)
    covariates = x_all[in_method[0], :len(features) - design["x"].shape[1]].copy()
    if PRESSURE is not None:
        covariates[PRESSURE] = np.median(x_all[in_method, PRESSURE])
    if RATIO is not None:
        covariates[RATIO] = 1.0
    return np.hstack([np.tile(covariates, (len(new), 1)), design["x"][new]]).astype(np.float32)


def fit_task(s, method_id):
    """Every algorithm for one cluster set and method, with the controls, the learning curve, the applicability
    domain, Y-randomization, leave one cluster out and SHAP per cluster."""
    warnings.simplefilter("ignore")
    has = (rows["method_id"] == method_id) & ~np.isnan(rows["y"][:, J])
    idx = {p: np.flatnonzero(has & (split[s] == p)) for p in SPLITS}
    tr = idx["train"]
    out = {"set": s, "method_id": int(method_id), "rows": np.concatenate(list(idx.values())), "train_rows": tr,
           "pred": {}, "oof": {}, "control_pred": {}, "learning_curve": {}, "training_curve": {}, "best": None,
           "shap": None,
           "shap_values": None, "new": {}, "domain_rows": None, "new_domain": None}
    if len(tr) < 2:
        out["result"] = {"fitted": False, "reason": "fewer than 2 train rows"}
        return out
    # Feature reduction, on this method's train rows and nothing else. The count is chosen by grouped
    # cross-validation with the selection repeated inside every fold, so no validation or test row can influence
    # which features the model sees; the features themselves are then chosen once on all train rows at that count.
    # Exact range in float64: a float32 column of one repeated value (1.7, 0.65 ...) has a std of 1e-7, not 0, which
    # let every method covariate (constant inside a method) through as "varying" and, being ALWAYS_KEEP, into every
    # model. Inside one method the pressure ratio is the pressure divided by a constant, so it is left out here too.
    varying = np.flatnonzero(np.ptp(x_all[tr].astype(np.float64), axis=0) > 0)
    if PRESSURE is not None and RATIO is not None and PRESSURE in varying:
        varying = varying[varying != RATIO]
    varying_names = [features[c] for c in varying]
    x_varying, y_tr, g = x_all[np.ix_(tr, varying)], rows["y"][tr, J], rows["group"][tr]
    n_features, size_error, how_often = choose_size(x_varying, y_tr, g, varying_names, FEATURE_KIND, select_score,
                                                    max_folds=SELECT_FOLDS)
    cols = varying[select(x_varying, y_tr, varying_names, FEATURE_KIND, n_features)]
    chosen_names = [features[c] for c in cols]
    inflation = vif(x_all[np.ix_(tr, cols)])
    selected = {"n_features": int(len(cols)), "n_offered": int(len(varying)),
                "features": chosen_names, "kinds": [FEATURE_KIND.get(n, "method covariate") for n in chosen_names],
                "vif": [float(f"{v:.3g}") for v in inflation], "max_vif": float(f"{inflation.max():.3g}"),
                "vif_clean": bool(inflation.max() < VIF_CLEAN),
                "rmse_by_count": {str(k): round(v, 5) for k, v in size_error.items()},
                # How often each feature survived selection across the folds: a feature the folds disagree about
                # was chosen by their noise, not by the endpoint.
                "selection_frequency": how_often,
                "stable_features": [n for n in chosen_names if how_often.get(n, 0) >= 0.8]}
    out["selected"] = selected
    print(f"[{SETS[s]} | M{method_id:02d}] features {len(varying)} offered -> {len(cols)} kept "
          f"(max VIF {inflation.max():.2f}); "
          + ", ".join(chosen_names[:6]) + (" ..." if len(chosen_names) > 6 else ""), flush=True)
    x_tr = x_all[np.ix_(tr, cols)]
    ds = TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr), torch.from_numpy(g))
    # The Window model is trained against the observed peak, so every fit of it needs the observed half-width of the
    # same rows. The validation helpers hand back row subsets by value (x_fit, y_fit), not by index, so the rows are
    # recognized by their feature values: one key per train row on the selected columns (the folds, the learning
    # curve, LOCO) and one on the varying columns (y-randomization, which selects its own features inside every fold).
    y_half = rows["y"][tr, J_HALF]
    y_half = np.where(np.isfinite(y_half), y_half, MISSING)
    # The replicate spread of the apex (the SD over the row's injections) weights the row inside the Window loss: a
    # row with one injection has none and takes the median weight.
    y_spread = rows["y_sd"][tr, J]
    y_spread = np.where(np.isfinite(y_spread), y_spread, MISSING)
    key_cols = {x_tr[i].tobytes(): i for i in range(len(tr))}
    key_varying = {x_varying[i].tobytes(): i for i in range(len(tr))}

    def band_of(x_key, y_fit, keyed):
        """The three-column target of the Window model for the rows x_key: the apex as given (scrambled labels stay
        scrambled), the observed half-width of the same row and its replicate spread, MISSING where the row has
        none."""
        pos = np.array([keyed.get(np.asarray(r).tobytes(), -1) for r in x_key], dtype=int)
        half = np.where(pos >= 0, y_half[np.maximum(pos, 0)], MISSING)
        spread = np.where(pos >= 0, y_spread[np.maximum(pos, 0)], MISSING)
        return np.column_stack([np.where(np.isfinite(y_fit), y_fit, MISSING), half, spread])

    def fit_model(algorithm, p, x_fit, y_fit, keyed=key_cols, trees=N_TREES, x_key=None):
        """One fitted model: the Window model on the apex and the observed band, every other algorithm on y_fit."""
        if algorithm != "Window":
            return make(algorithm, p, trees).fit(x_fit, y_fit)
        return make(algorithm, p, trees).fit(x_fit, band_of(x_fit if x_key is None else x_key, y_fit, keyed))

    n_groups = len(np.unique(g))
    # Too few compound groups to cross-validate means no setting can be chosen and no q2 exists; fitting the first
    # setting of each grid anyway, and sending its fitted residuals to the Williams plot, reports a model nothing
    # validated. Such a method is declined, and the reason is written where the model would have been.
    if n_groups < MIN_GROUPS:
        out["result"] = {"fitted": False, "reason": f"fewer than {MIN_GROUPS} compound groups ({n_groups}): no "
                                                    "cross-validation is possible, so no setting could be chosen"}
        return out
    # Leave one compound group out: the folds of the reported q2. A setting is chosen on TUNE_FOLDS grouped folds
    # first, and only the chosen setting is validated group by group, so the reported q2 is not read off the folds
    # that picked the setting, and a grid costs settings x TUNE_FOLDS + n_groups fits rather than settings x n_groups.
    folds = [(Subset(ds, fit), Subset(ds, val)) for fit, val in GroupKFold(n_groups).split(g, groups=g)]
    tune = folds if n_groups <= TUNE_FOLDS else \
        [(Subset(ds, fit), Subset(ds, val)) for fit, val in GroupKFold(TUNE_FOLDS).split(g, groups=g)]
    n_fit = min(len(fit) for fit, _ in folds + tune)

    def oof_of(algorithm, p, on):
        """RMSE and out-of-fold predictions of one setting over the folds `on`."""
        oof = np.empty(len(tr))
        for fit, val in on:
            model = fit_model(algorithm, p, ds.tensors[0][fit.indices].numpy(), ds.tensors[1][fit.indices].numpy(),
                              trees=N_TREES_CV)
            oof[val.indices] = predict(model, ds.tensors[0][val.indices].numpy())
        return float(math.sqrt(np.mean((y_tr - oof) ** 2))), oof

    algorithms, models, chosen, out_of_fold = [], {}, {}, {}
    x_new = prediction_rows(method_id)[:, cols] if len(new) else None
    for algorithm in GRIDS:
        settings = grid(algorithm, len(cols), n_fit, GRIDS)
        best = min(settings, key=lambda p: oof_of(algorithm, p, tune)[0]) if len(settings) > 1 else settings[0]
        cv_rmse, oof_best = oof_of(algorithm, best, folds)
        # The one fit of this algorithm that is reported, and so the one followed while it trains: the fits inside
        # oof_of are the cross-validation folds, and there are settings x folds of them in each of a dozen workers.
        label = f"{SETS[s]} | M{method_id:02d}"
        with watch(label):
            model = fit_model(algorithm, best, x_tr, y_tr)
        models[algorithm], chosen[algorithm] = model, dict(best)
        print(f"[{label} | {algorithm}] {len(settings)} settings, {len(folds)} folds, "
              f"{len(tr)} train rows; chosen {best}, out-of-fold RMSE {cv_rmse:.4f}", flush=True)
        held = (x_all[np.ix_(idx["validation"], cols)], rows["y"][idx["validation"], J]) \
            if len(idx["validation"]) else None
        out["training_curve"][algorithm] = step_curve = training_curve(algorithm, model, x_tr, y_tr, held,
                                                                       (LOW, HIGH))
        watch_curve(label, algorithm, step_curve)
        m, p_all = {}, {}
        for p_ in SPLITS:
            p_all[p_] = predict(model, x_all[np.ix_(idx[p_], cols)]) if len(idx[p_]) else np.array([])
            m[p_] = metrics(rows["y"][idx[p_], J], p_all[p_])
        out["pred"][algorithm] = np.concatenate([p_all[p_] for p_ in SPLITS])
        if x_new is not None:
            out["new"][algorithm] = predict(model, x_new)
        if algorithm == "MLR":
            best = {**best, "components": int(model.regressor_["pcs"].k_)}
        # The equation is the one algorithm that can be written down, so it is written down: every term, its
        # coefficient, and the mean and sd needed to apply it by hand (OECD principles 2 and 5).
        written = model.regressor_["model"].report(chosen_names) if algorithm == "Symbolic Regression" else None
        if written is not None:
            print(f"[{SETS[s]} | M{method_id:02d} | Symbolic Regression] {written['n_terms']} terms "
                  f"({written['terms_by_kind']}); {written['formula'][:160]}", flush=True)
        # q2 is the cross-validated R2 of the out-of-fold predictions of the chosen setting - the quantity Tropsha's
        # criteria test, and the one his "Beware of q2!" warns is not on its own evidence of predictive power. The
        # acceptability criteria are therefore evaluated on validation and on test, which fitted nothing.
        q2_train = q2(y_tr, oof_best)
        out_of_fold[algorithm] = out["oof"][algorithm] = oof_best
        algorithms.append({"name": algorithm, "params": best, "cv_rmse": cv_rmse, "folds": len(folds), "metrics": m,
                           "q2": q2_train, "complexity": complexity(model, algorithm), "equation": written,
                           "acceptability": {p_: criteria(rows["y"][idx[p_], J], p_all[p_], q2_train,
                                                          train_observed=y_tr) for p_ in ("validation", "test")},
                           "balance": {p_: gap(m["train"], m[p_], q2_train) for p_ in ("validation", "test")}})
    # Controls on the same rows. Negative: the method's train median, which knows nothing of the compound, and the
    # five-property linear model fitted on shuffled train labels, which keeps the features but loses the relationship.
    # Positive: the same five-property model (lipophilicity, molecular weight, rotatable bonds, aromatic rings, polar
    # surface area) fitted on the true labels, a published baseline that is known to carry signal.
    rng = np.random.default_rng(SEED)
    xf = x_all[:, control_cols]
    for name in CONTROLS:
        if name == "median":
            c_model = DummyRegressor(strategy="median").fit(xf[tr], y_tr)
        else:
            labels = rng.permutation(y_tr) if name == "shuffled" else y_tr
            c_model = Pipeline([("scale", StandardScaler()), ("model", LinearRegression())]).fit(xf[tr], labels)
        out["control_pred"][name] = np.concatenate([predict(c_model, xf[idx[p_]]) if len(idx[p_]) else np.array([])
                                                    for p_ in SPLITS])
    # Learning curve: the chosen setting refitted on a growing share of the method's train rows.
    order = np.random.default_rng(SEED).permutation(len(tr))
    val = idx["validation"]
    for algorithm in GRIDS:
        curve = []
        for frac in LEARNING_FRACTIONS:
            n_take = min(len(tr), max(5, int(round(frac * len(tr)))))
            take = np.sort(order[:n_take])
            # PLSR cannot take more components than the subsample has rows: cap the chosen setting per share.
            setting = {k: (min(v, max(1, min(n_take, x_tr.shape[1]))) if k == "n_components" else v)
                       for k, v in chosen[algorithm].items()}
            fitted = models[algorithm] if n_take == len(tr) else \
                fit_model(algorithm, setting, x_tr[take], y_tr[take], trees=N_TREES_CV)
            val_rmse = float(math.sqrt(np.mean((rows["y"][val, J] - predict(fitted, x_all[np.ix_(val, cols)])) ** 2))) \
                if len(val) else None
            curve.append({"fraction": frac, "rows": int(n_take),
                          "train_rmse": float(math.sqrt(np.mean((y_tr[take] - predict(fitted, x_tr[take])) ** 2))),
                          "validation_rmse": val_rmse})
        out["learning_curve"][algorithm] = curve
        print(f"[{SETS[s]} | M{method_id:02d} | {algorithm}] learning curve, validation RMSE: "
              + ", ".join(f"{c['fraction']:.0%} of train "
                          + ("n/a" if c["validation_rmse"] is None else f"{c['validation_rmse']:.3f}")
                          for c in curve), flush=True)
    best_alg = pick_best(algorithms, lambda a: a["cv_rmse"], lambda a: a["metrics"]["validation"]["RMSE"])
    out["best"] = best_alg["name"]
    out["result"] = {"fitted": True, "best_algorithm": best_alg["name"], "n_features": int(len(cols)),
                     "selection": selected, "algorithms": algorithms,
                     "split_sizes": dataset_size(len(tr), len(idx["validation"]), len(idx["test"]))}
    # ---- applicability domain (OECD principle 3) --------------------------------------------------------------
    # The domain is a property of the train rows and the features selected from them, so it is the same for every
    # algorithm of this method; the standardized residuals that give the Williams plot its vertical axis come from
    # the best algorithm, which is the one reported.
    all_idx = out["rows"]
    x_rows = x_all[np.ix_(all_idx, cols)]
    row_split = np.concatenate([np.full(len(idx[p_]), p_) for p_ in SPLITS])
    best_model = models[best_alg["name"]]
    # Gramatica plots CROSS-VALIDATED standardized residuals, not fitted ones: a train compound the model was
    # fitted to has a flattered residual, and flattering the residuals is the one thing a Williams plot must not do.
    # The out-of-fold predictions of the chosen setting are already to hand, so this costs nothing.
    train_residual = y_tr - out_of_fold[best_alg["name"]]
    domain = Domain(x_tr, train_residual=train_residual, train_y=y_tr)
    h, distance = domain.leverage(x_rows), domain.neighbour_distance(x_rows)
    observed, best_pred = rows["y"][all_idx, J], out["pred"][best_alg["name"]]
    standardized = domain.standardized_residual(observed, best_pred)
    beyond = domain.out_of_range(x_rows)
    verdict = domain.verdict(h, standardized, beyond, distance)
    out["domain_rows"] = (all_idx, h.astype(np.float32), standardized.astype(np.float32), verdict,
                          distance.astype(np.float32))
    out["result"]["applicability"] = {
        **domain.describe(chosen_names), "algorithm": best_alg["name"],
        "coverage": {p_: coverage(verdict[row_split == p_]) for p_ in SPLITS},
        "accuracy": accuracy_inside(observed, best_pred, verdict),
        "trade_off": domain.trade_off(h, distance, observed, best_pred, standardized, beyond)}
    if x_new is not None:
        h_new, distance_new = domain.leverage(x_new), domain.neighbour_distance(x_new)
        # No measurement, so no residual: the Insubria graph's two tests are all that can be asked of these.
        verdict_new = domain.verdict(h_new, None, domain.out_of_range(x_new), distance_new)
        insubria_new = domain.insubria(out["new"].get(best_alg["name"], np.full(len(x_new), np.nan)), h_new)
        out["new_domain"] = (h_new.astype(np.float32), verdict_new, insubria_new)
        out["result"]["applicability"]["prediction_group"] = coverage(verdict_new)
        out["result"]["applicability"]["prediction_group_insubria"] = coverage(insubria_new)
    print(f"[{SETS[s]} | M{method_id:02d}] domain h* {domain.h_star:.3f}; inside: "
          + ", ".join(f"{p_} {out['result']['applicability']['coverage'][p_]['inside']}"
                      f"/{out['result']['applicability']['coverage'][p_]['n']}" for p_ in SPLITS), flush=True)
    # ---- Y-randomization (OECD principle 4: robustness) -----------------------------------------------------
    # The whole procedure is repeated on permuted labels, the feature selection included: a scrambled run that is
    # handed the real model's features has already been told something about the labels. The feature count stays
    # at the one the real run chose, so that the two differ only in the labels.
    alg, params = best_alg["name"], chosen[best_alg["name"]]

    def fit_predict(x_fit, y_fit, x_held):
        picked = select(x_fit, y_fit, varying_names, FEATURE_KIND, n_features)
        return predict(fit_model(alg, params, x_fit[:, picked], y_fit, keyed=key_varying, trees=N_TREES_CV,
                                 x_key=x_fit), x_held[:, picked])

    out["result"]["y_randomization"] = y_randomization(fit_predict, x_varying, y_tr, g) | {"algorithm": alg}
    scrambled = out["result"]["y_randomization"]
    # ---- leave one cluster out: extrapolation against interpolation --------------------------------------
    # Every algorithm, on the features the method already selected, so LOCO and the stratified folds differ only
    # in how the folds are formed. q2 above is the interpolation figure; q2_loco is the extrapolation one.
    clusters_tr = cluster[s][tr]
    if len(np.unique(clusters_tr)) > 1:
        loco = {}
        for a_ in GRIDS:
            def fit_loco(x_fit, y_fit, x_held, _a=a_, _p=chosen[a_]):
                return predict(fit_model(_a, _p, x_fit, y_fit, trees=N_TREES_CV), x_held)

            loco[a_] = leave_one_cluster_out(fit_loco, x_tr, y_tr, clusters_tr)
            loco[a_]["q2_stratified"] = next(e["q2"] for e in algorithms if e["name"] == a_)
        out["result"]["loco"] = loco
        print(f"[{SETS[s]} | M{method_id:02d}] LOCO q2: "
              + ", ".join(f"{a_} " + ("n/a" if loco[a_]["q2_loco"] is None else f"{loco[a_]['q2_loco']:.3f}")
                          for a_ in GRIDS), flush=True)
    print(f"[{SETS[s]} | M{method_id:02d} | {alg}] Y-randomization: real q2 "
          + ("n/a" if scrambled.get("q2") is None else f"{scrambled['q2']:.3f}") + ", scrambled max "
          + ("n/a" if scrambled.get("scrambled_max") is None else f"{scrambled['scrambled_max']:.3f}"), flush=True)
    picked, values = shap_values(best_alg["name"], best_model, x_rows, x_tr, cluster[s][all_idx])
    top = {}
    for c in sorted(np.unique(cluster[s][all_idx][picked])):
        sel = cluster[s][all_idx][picked] == c
        mean_abs = np.abs(values[sel]).mean(axis=0)
        order = np.argsort(mean_abs)[::-1][:TOP_FEATURES]
        top[str(int(c))] = {"n": int(sel.sum()), "features": [[features[cols[i]], float(mean_abs[i])]
                                                              for i in order]}
    out["shap"] = {"algorithm": best_alg["name"], "rows_explained": int(len(picked)), "top_by_cluster": top}
    out["shap_values"] = (all_idx[picked], cols, np.asarray(values, dtype=np.float32))
    return out


def method_figure(out):
    """The grid of one method, every algorithm fitted for retention in its own column, drawn the moment its models
    are in: plots.algorithm_grid, the function qsrr_figures.py uses, into the file qsrr_figures.py keeps."""
    s, res = out["set"], out["result"]
    if not res.get("fitted"):
        return
    idx, where = out["rows"], split[s][out["rows"]]
    data = {}
    for p_ in SPLITS:
        sel = where == p_
        data[p_] = (rows["y"][idx[sel], J], {a: out["pred"][a][sel] for a in QSRR_ALGORITHMS},
                    rows["y_low"][idx[sel], J],
                    rows["y_high"][idx[sel], J], rows["n_injections"][idx[sel]], cluster[s][idx[sel]])
    algs = {a["name"]: a for a in res["algorithms"]}
    shown = method_label[out["method_id"]]
    path = FIG / f"{SETS[s]} clusters" / "Each method" / f"{method_file_name(out['method_id'], shown)}{GRID_SUFFIX}"
    algorithm_grid(path, f"{shown}\n{SETS[s]} clusters: normalized % organic at the peak apex "
                         f"(best: {res['best_algorithm']})", data, lambda a, p_: algs[a]["metrics"][p_],
                   "Observed normalized % organic", "Predicted normalized % organic",
                   algorithms=QSRR_ALGORITHMS)
    print(f"[{SETS[s]} | M{out['method_id']:02d}] figure -> {path.relative_to(ROOT).as_posix()}", flush=True)


method_ids = sorted(int(m) for m in np.unique(rows["method_id"]))
tasks = [(s, m) for s in SETS for m in method_ids]
# Largest method first, so the slow jobs start at once instead of being picked up last and holding the pool open.
tasks.sort(key=lambda task: -int(((rows["method_id"] == task[1]) & ~np.isnan(rows["y"][:, J])).sum()))
# The pool hands each result back as soon as it is done (not in task order), and the method's figure is drawn then;
# the outputs are put back in set-and-method order afterwards, so everything written is independent of timing.
outputs = []
with Parallel(n_jobs=WORKERS, return_as="generator_unordered") as pool:
    for out in pool(delayed(fit_task)(*task) for task in tasks):
        outputs.append(out)
        method_figure(out)
outputs.sort(key=lambda o: (list(SETS).index(o["set"]), o["method_id"]))

pred = {s: {a: np.full(n_rows, np.nan) for a in GRIDS} for s in SETS}
control_pred = {s: {n: np.full(n_rows, np.nan) for n in CONTROLS} for s in SETS}
curves = {s: {a: [] for a in GRIDS} for s in SETS}
# The step-by-step history of the two algorithms trained in steps, one entry per method, pooled below as the median
# over the methods at each step: Window over its epochs, GBM over its trees.
step_curves = {s: {a: [] for a in GRIDS} for s in SETS}
best_of_row = {s: np.full(n_rows, None, dtype=object) for s in SETS}
# Williams plot, per row: leverage against the method's train design matrix, standardized residual of the best
# algorithm, and the verdict of the applicability domain.
leverage_of = {s: np.full(n_rows, np.nan) for s in SETS}
residual_of = {s: np.full(n_rows, np.nan) for s in SETS}
distance_of = {s: np.full(n_rows, np.nan) for s in SETS}
domain_of = {s: np.full(n_rows, "not fitted", dtype=object) for s in SETS}
per_method = {s: {} for s in SETS}
# The out-of-fold prediction of every algorithm on every train row (NaN elsewhere): what the consensus weights are
# fitted on, pooled over the methods of a set.
oof_pred = {s: {a: np.full(n_rows, np.nan) for a in GRIDS} for s in SETS}
for out in outputs:
    s, method_id = out["set"], out["method_id"]
    # "targets" keeps the apex under its key: the report and the study figures read per_method[].targets[apex].
    entry = per_method[s][method_id] = {
        "method_id": method_id, "method": method_name[method_id], "label": method_label[method_id],
        "targets": {PRIMARY: out["result"]},
        "compounds": {p: int(len(np.unique(rows["compound_id"][(rows["method_id"] == method_id) & (split[s] == p)])))
                      for p in SPLITS}}
    for a, values in out["pred"].items():
        pred[s][a][out["rows"]] = values
    for a, values in out["oof"].items():
        oof_pred[s][a][out["train_rows"]] = values
    for name, values in out["control_pred"].items():
        control_pred[s][name][out["rows"]] = values
    for a, c in out["learning_curve"].items():
        curves[s][a].append(c)
    for a, c in out["training_curve"].items():
        if c:
            step_curves[s][a].append(c)
    if out["best"]:
        best_of_row[s][out["rows"]] = out["best"]
    if out["domain_rows"] is not None:
        r_, h_, sr_, v_, d_ = out["domain_rows"]
        leverage_of[s][r_], residual_of[s][r_], domain_of[s][r_], distance_of[s][r_] = h_, sr_, v_, d_
    if out["shap"]:
        entry["shap"] = out["shap"]
# SHAP of every explained row on the full feature list (0 for a feature constant on the row's method; NaN = not explained)
shap_full = {s: np.full((n_rows, len(features)), np.nan, dtype=np.float32) for s in SETS}
for out in outputs:
    if out["shap_values"] is not None:
        r_, c_, v_ = out["shap_values"]
        shap_full[out["set"]][r_] = 0.0
        shap_full[out["set"]][np.ix_(r_, c_)] = v_
m_index = {m: i for i, m in enumerate(method_ids)}
new_pred = {s: {a: np.full((len(method_ids), len(new)), np.nan) for a in GRIDS} for s in SETS}
new_best = {s: np.full((len(method_ids), len(new)), np.nan) for s in SETS}
# Applicability of every prediction-group compound on every method. No observation, so only the leverage half of the
# domain can be tested.
new_leverage = {s: np.full((len(method_ids), len(new)), np.nan) for s in SETS}
new_domain = {s: np.full((len(method_ids), len(new)), "not fitted", dtype=object) for s in SETS}
new_insubria = {s: np.full((len(method_ids), len(new)), "not fitted", dtype=object) for s in SETS}
for out in outputs:
    i = m_index[out["method_id"]]
    if out["new"]:
        for a, values in out["new"].items():
            new_pred[out["set"]][a][i] = values
        new_best[out["set"]][i] = out["new"][out["best"]]
    if out["new_domain"] is not None:
        new_leverage[out["set"]][i], new_domain[out["set"]][i], new_insubria[out["set"]][i] = out["new_domain"]

results = {"settings": {"seed": SEED, "split": info["split"],
                        "cross_validation": f"settings chosen on {TUNE_FOLDS} grouped folds; the chosen setting "
                                            "validated leaving one compound group out, which is the q2 reported",
                        "q2_meaning": "tuning q2: the leave-one-compound-group-out R2 of the setting that won the "
                                      "grid search. The search ran on other folds, so the number is not read off "
                                      "the folds that picked the setting, but the setting was still chosen on these "
                                      "train rows, so the generalization claim rests on the untouched test set and "
                                      "on the leave-one-cluster-out q2, not on this number",
                        "targets": {"fitted": list(TARGETS), "primary": PRIMARY,
                                    "acceptance": "the observed peak, apex +/- half-width on the normalized "
                                                  "gradient, is not predicted: a predicted apex is right when it "
                                                  "falls inside it (sets.<set>.targets[apex].window), and the "
                                                  "Window model is trained against it as a band"},
                        "split_within": info["split_within"], "n_trees": N_TREES, "n_trees_cv": N_TREES_CV,
                        "mlr": f"OLS on principal components covering {0.95:.0%} of the variance, at most 15",
                        "prediction_interval": PI_LEVEL, "grids": GRIDS,
                        "fitting": "each method separately, for each cluster set",
                        "prediction_range": [LOW, HIGH],
                        "prediction_range_meaning": "every prediction is clipped to the physical range of the "
                                                    "target (a fraction of the gradient) before it is scored or "
                                                    "saved",
                        "best_of_method": "the algorithm with the lowest out-of-fold RMSE on the method's train "
                                          "rows (the tuning quantity); the validation rows choose nothing",
                        "consensus": "the algorithms' predictions combined with non-negative least-squares weights "
                                     "(scipy.optimize.nnls) fitted per set on the out-of-fold predictions of the "
                                     "train rows, pooled over the methods, and normalized to sum to one "
                                     "(sets.<set>.targets[apex].consensus_weights)",
                        "window_model": "Window: one network (two hidden layers, SiLU; the width chosen on the "
                                        "tuning folds) trained against the observed peak as a band and reporting "
                                        "the apex (a sigmoid on the gradient). Its loss is the 2-Wasserstein "
                                        "distance between the observed and the predicted band, both read as "
                                        "Gaussian profiles on the normalized gradient with the half-width as 2 "
                                        "sigma (closed form sqrt(d^2 + (sigma_hat - sigma)^2), each term in units "
                                        "of its own train spread), each row weighted by the inverse of its "
                                        "replicate injection spread (floored, normalized to a mean of one; a row "
                                        "with one injection takes the median weight); the band's width head exists "
                                        "only inside the loss and nothing of it is reported. Adam, 800 epochs, "
                                        "weight decay 0.05",
                        "controls": {"positive": "linear regression on " + ", ".join(CONTROL_PROPERTIES)
                                                 + ", fitted on the true train labels",
                                     "negative": "the method's train median, and the same five-property linear "
                                                 "regression fitted on shuffled train labels",
                                     "properties": CONTROL_PROPERTIES},
                        "learning_curve": LEARNING_FRACTIONS,
                        "validation": {"criteria": "Golbraikh & Tropsha, as restated in Tropsha, Mol. Inf. 2010, 29, "
                                                   f"476-488: q2 > {Q2_MIN}, R2 > {R2_MIN} (squared correlation of "
                                                   "observed and predicted), regression through the origin with "
                                                   "slope 0.85-1.15 and (R2 - R0_2)/R2 < 0.1, and "
                                                   f"|R0_2 - R0_2'| < 0.3; CCC > {CCC_MIN}, Q2F > {Q2F_MIN}",
                                       "q2": "cross-validated R2 of the out-of-fold predictions, leave one compound "
                                             "group out, on the train rows of each method",
                                       "y_randomization": f"{Y_RANDOM_RUNS} label permutations per method, the "
                                                          "feature selection repeated on each",
                                       "applicability_domain": "leverage against the method's train design matrix "
                                                               "with h* = 3(p+1)/n, standardized residuals beyond 3, "
                                                               "and the train range of every selected feature"},
                        **{m: info[m] for m in ("tsne", "umap", "tanimoto") if m in info},
                        "correlation_limit": info["correlation_limit"]},
           "clusters": {"k": info["n_clusters"], "elbow": info["elbow"], "kmeans_k": info["kmeans"]["k"],
                        "inertia": info["kmeans"]["inertia"], "descriptors": info["properties"],
                        "property_labels": info["property_labels"], "design": info["design"],
                        "clustering": info.get("clustering"), "clustering_of": info.get("clustering_of"),
                        "original_space_scores": info.get("original_space_scores"),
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
                                      for c in range(1, info["n_clusters"][s] + 1)} for s in SETS}},
           "sets": {}}

# ---- pooled over all methods, for every set: metrics, interval, the acceptance test, predictions ------------------
prediction_sheets, saved = {}, {}
obs, obs_half = rows["y"][:, J], rows["y"][:, J_HALF]
for s in SETS:
    entry_set = {"name": SETS[s], "targets": [], "per_method": [per_method[s][m] for m in sorted(per_method[s])],
                 "rows": {p: int((split[s] == p).sum()) for p in SPLITS}}
    done = ~np.isnan(pred[s]["RF"])
    entry = {"name": TARGETS[PRIMARY], "key": PRIMARY, "short": SHORT[PRIMARY], "units": UNITS[PRIMARY],
             "rows": {p: int((done & (split[s] == p)).sum()) for p in SPLITS},
             "methods_fitted": int(len(np.unique(rows["method_id"][done]))),
             "measurement_sd_median": float(np.nanmedian(rows["y_sd"][done, J])),
             "repeated_rows": int(((rows["n_injections"] > 1) & done).sum()), "algorithms": []}
    best_pred = np.array([pred[s][b][i] if b else np.nan for i, b in enumerate(best_of_row[s])])
    # Consensus: the algorithms' predictions combined with non-negative least-squares weights (stacking). Tropsha
    # calls the consensus "the most significant single result" of the aquatic-toxicity comparison - it beat every
    # individual model on both accuracy and coverage - and Gramatica reaches the same conclusion independently. His
    # consensus averages only the models whose domain covers the compound; here every algorithm of a method is
    # fitted on the same selected features and therefore shares one domain, so the domain gate falls on the row
    # rather than on the members. The weights are fitted once per set on the out-of-fold predictions of the train
    # rows, pooled over the methods, so the validation and the test rows choose nothing; non-negative, so a member
    # that only adds noise is weighted to zero rather than subtracted, and the composite stays a convex mix that
    # one runaway member cannot carry off on its own.
    weights = consensus_weights(np.vstack([oof_pred[s][a] for a in GRIDS]), obs)
    consensus_pred = weighted_consensus(np.vstack([pred[s][a] for a in GRIDS]), weights)
    entry["consensus_weights"] = {a: round(float(w), 4) for a, w in zip(GRIDS, weights)}
    print(f"[{SETS[s]}] consensus weights (NNLS on the out-of-fold train predictions): "
          + ", ".join(f"{a} {w:.2f}" for a, w in zip(GRIDS, weights)), flush=True)
    series = {**pred[s], "Best of each method": best_pred, "Consensus": consensus_pred}
    # q2 is a per-model quantity, so pooling over methods takes the median of the methods' values; it is reported
    # as q2_median and that is what the acceptability test reads. The other criteria are computed on the pooled
    # held-out rows directly.
    q2_pooled = {a: [] for a in series}
    for m_ in per_method[s]:
        res = per_method[s][m_]["targets"][PRIMARY]
        if not res.get("fitted"):
            continue
        for a in res["algorithms"]:
            if a["q2"] is None:
                continue
            q2_pooled[a["name"]].append(a["q2"])
            if a["name"] == res["best_algorithm"]:
                q2_pooled["Best of each method"].append(a["q2"])
        got_q2 = [a["q2"] for a in res["algorithms"] if a["q2"] is not None]
        if got_q2:
            q2_pooled["Consensus"].append(float(np.median(got_q2)))
    for name, p in series.items():
        m = {p_: metrics(obs[done & (split[s] == p_)], p[done & (split[s] == p_)]) for p_ in SPLITS}
        q = interval(np.abs(obs - p)[done & (split[s] == "validation")])
        test = done & (split[s] == "test")
        covered = float(np.mean(np.abs(obs - p)[test] <= q)) if q is not None and test.any() else None
        got = q2_pooled.get(name, [])
        median_q2 = float(np.median(got)) if got else None
        entry["algorithms"].append({"name": name, "metrics": m, "prediction_interval_half_width": q,
                                    "test_coverage": covered, "q2_median": median_q2, "q2_methods": len(got),
                                    "acceptability": {p_: criteria(obs[done & (split[s] == p_)],
                                                                   p[done & (split[s] == p_)], median_q2,
                                                                   train_observed=obs[done & (split[s] == "train")])
                                                      for p_ in ("validation", "test")},
                                    "balance": {p_: gap(m["train"], m[p_], median_q2)
                                                for p_ in ("validation", "test")}})
    # The acceptance test: a predicted apex is right when it falls inside the observed peak (apex +/- the observed
    # half-width), for every algorithm and both composites, per split.
    entry["window"] = {name: {p_: window_scores(obs, obs_half, p, done & (split[s] == p_)) for p_ in SPLITS}
                       for name, p in series.items()}
    entry["window_meaning"] = ("the observed peak is apex +/- half-width on the normalized gradient; inside = the "
                               "predicted apex falls in it (|shift| <= observed half-width); shift_median = median "
                               "|shift| in observed half-widths (1 = the edge of the peak)")
    w = entry["window"]["Best of each method"]
    print(f"{SETS[s]} clusters, predicted apex inside the observed peak (best of each method): "
          + ", ".join(f"{p_} " + ("n/a" if w[p_]["inside"] is None else f"{w[p_]['inside']:.0%}") for p_ in SPLITS)
          + "; median shift " + ", ".join(
              f"{p_} " + ("n/a" if w[p_]["shift_median"] is None else f"{w[p_]['shift_median']:.2f}")
              for p_ in SPLITS) + " half-widths", flush=True)
    # The endpoint itself: its range against the measurement error, and the largest gap in it (OECD principle 1).
    entry["endpoint_quality"] = endpoint_quality(obs[done], float(np.nanmedian(rows["y_sd"][done, J])))
    # The applicability domain pooled over the methods, each row judged by its own method's domain.
    entry["applicability"] = {
        "coverage": {p_: coverage(domain_of[s][done & (split[s] == p_)]) for p_ in SPLITS},
        "accuracy": accuracy_inside(obs[done], best_pred[done], domain_of[s][done]),
        "prediction_group": coverage(new_domain[s].ravel()) if len(new) else None,
        "prediction_group_insubria": coverage(new_insubria[s].ravel()) if len(new) else None}
    # The best of the fitted algorithms, pooled: the highest median tuning q2 over the methods, for the same
    # reason the per-method winner is chosen on the folds and not on the validation rows. The composites are
    # scored beside the algorithms, not against them; an algorithm with no q2 sorts last rather than raising.
    entry["best_algorithm"] = max((a for a in entry["algorithms"] if a["name"] in GRIDS),
                                  key=lambda a: (a["q2_median"] is not None,
                                                 a["q2_median"] if a["q2_median"] is not None else -math.inf))["name"]
    # Whether the algorithms really differ, or one simply won more coin tosses (Kumari 2023; Demsar 2006).
    entry["friedman"] = friedman({a: [next((x["metrics"]["validation"]["RMSE"]
                                            for x in per_method[s][m_]["targets"][PRIMARY].get("algorithms", [])
                                            if x["name"] == a), None)
                                      for m_ in sorted(per_method[s])] for a in GRIDS})
    entry["controls"] = []
    for name in CONTROLS:
        cp = control_pred[s][name]
        entry["controls"].append({"name": name, "label": CONTROLS[name],
                                  "metrics": {p_: metrics(obs[done & (split[s] == p_)], cp[done & (split[s] == p_)])
                                              for p_ in SPLITS}})
        saved[f"{s}.{TI}.control.{name}"] = cp.astype(np.float32)
    entry_set["targets"].append(entry)
    for a in GRIDS:
        saved[f"{s}.{TI}.{a}"] = pred[s][a].astype(np.float32)
    saved[f"{s}.{TI}.best"] = best_pred.astype(np.float32)
    saved[f"{s}.{TI}.consensus"] = consensus_pred.astype(np.float32)
    saved[f"{s}.{TI}.leverage"] = leverage_of[s].astype(np.float32)
    saved[f"{s}.{TI}.standardized_residual"] = residual_of[s].astype(np.float32)
    saved[f"{s}.{TI}.neighbour_distance"] = distance_of[s].astype(np.float32)
    q_best = next(a for a in entry["algorithms"] if a["name"] == "Best of each method")["prediction_interval_half_width"]
    sheet = pd.DataFrame({"compound": compound_name.reindex(rows["compound_id"]).to_numpy(),
                          "method": method_name.reindex(rows["method_id"]).to_numpy(), "split": split[s],
                          "cluster": cluster[s], "injections": rows["n_injections"], "observed": obs,
                          "lowest injection": rows["y_low"][:, J], "highest injection": rows["y_high"][:, J],
                          **{f"predicted {a}": pred[s][a] for a in GRIDS},
                          **{f"predicted ({CONTROLS[n]})": control_pred[s][n] for n in CONTROLS},
                          "predicted Consensus": consensus_pred,
                          "best algorithm of the method": best_of_row[s], "best - observed": best_pred - obs,
                          "consensus - observed": consensus_pred - obs,
                          "leverage h": leverage_of[s], "standardized residual": residual_of[s],
                          "distance to nearest train": distance_of[s], "applicability": domain_of[s]})
    sheet["inside 95% interval"] = (sheet["best - observed"].abs() <= q_best) if q_best is not None else None
    # The same row's observed peak: whether the predicted apex landed inside it, and by how many half-widths it missed.
    sheet["observed half-width"] = obs_half
    with np.errstate(divide="ignore", invalid="ignore"):
        sheet["shift in half-widths (best)"] = np.abs(best_pred - obs) / obs_half
    sheet["inside the observed peak (best)"] = sheet["shift in half-widths (best)"] <= 1.0
    sheet = sheet[done]
    prediction_sheets[f"{SETS[s]} {SHORT[PRIMARY]}"] = sheet.reindex(
        sheet["best - observed"].abs().sort_values(ascending=False).index)
    best = next(a for a in entry["algorithms"] if a["name"] == "Best of each method")
    print(f"{SETS[s]} clusters, {TARGETS[PRIMARY]}: best of each method, validation RMSE "
          f"{best['metrics']['validation']['RMSE']:.3g}, test RMSE {best['metrics']['test']['RMSE']:.3g}")
    print(f"    held-out test R2 against the controls: best of each method {best['metrics']['test']['R2']:.3f}"
          + "".join(f" | {c['label']} "
                    + ("n/a" if c["metrics"]["test"]["R2"] is None else f"{c['metrics']['test']['R2']:.3f}")
                    for c in entry["controls"]))
    lc = {}
    for a in GRIDS:
        got = {f: [] for f in LEARNING_FRACTIONS}
        got_train = {f: [] for f in LEARNING_FRACTIONS}
        for c in curves[s][a]:
            for point in c:
                if point["validation_rmse"] is not None:
                    got[point["fraction"]].append(point["validation_rmse"])
                got_train[point["fraction"]].append(point["train_rmse"])
        lc[a] = {"fractions": LEARNING_FRACTIONS, "methods": len(curves[s][a]),
                 "validation_rmse": [float(np.median(got[f])) if got[f] else None for f in LEARNING_FRACTIONS],
                 "train_rmse": [float(np.median(got_train[f])) if got_train[f] else None
                                for f in LEARNING_FRACTIONS]}
    entry_set["learning_curve"] = lc
    # The training curves pooled the same way: every method runs the same number of steps, so the median at each
    # step is over the methods that have one. An algorithm solved in one shot contributes nothing and is left out.
    entry_set["training_curve"] = {
        a: {"step": got[0]["step"],
            **{k: ([float(np.median(v)) for v in zip(*have)] if (have := [c[k] for c in got if c[k]]) else None)
               for k in ("loss", "fit_rmse", "held_rmse")},
            "methods": len(got)}
        for a in GRIDS if (got := step_curves[s][a])}
    results["sets"][s] = entry_set

# ---- prediction group: compounds without usable retention data, predicted by each method's models --------------------
# Pressure = the method's median; the apex % organic is converted to a retention time through the method's gradient
# program (Waters curves inverted) plus t0 and t_D.
names_all, status_all = comp_info["names"], comp_info["status"]
results["prediction_group"] = {"compounds": int(len(new)), "methods": int(len(method_ids)),
                               "by_status": pd.Series([status_all[i] for i in new]).value_counts().to_dict(),
                               "sets": {}}
for s in SETS:
    apex = results["sets"][s]["targets"][0]
    q = next(a for a in apex["algorithms"] if a["name"] == "Best of each method")["prediction_interval_half_width"]
    records = []
    for m in method_ids:
        i = m_index[m]
        res = per_method[s][m]["targets"][PRIMARY]
        if not res.get("fitted"):
            continue
        best = next(a for a in res["algorithms"] if a["name"] == res["best_algorithm"])
        steps = gradient_steps(programs.at[m, "gradient_table"])
        initial, final = programs.at[m, "initial_organic_pct"], programs.at[m, "final_organic_pct"]
        t0, td = programs.at[m, "void_time_min"], programs.at[m, "dwell_time_min"]
        for n_, c_idx in enumerate(new):
            norm = float(new_best[s][i, n_])
            phi = initial + norm * (final - initial)
            t_out, note = time_at(steps, phi)
            records.append({
                "compound": names_all[c_idx], "status": status_all[c_idx],
                f"{SETS[s]} cluster": int(design[f"{s}_cluster"][c_idx]), "method": method_name[m],
                "algorithm": res["best_algorithm"],
                "normalized % organic, apex": norm,
                "95% interval low": norm - q if q is not None else None,
                "95% interval high": norm + q if q is not None else None,
                "% organic at column outlet": phi,
                "predicted RT (min)": t_out + t0 + td if t_out is not None else None, "RT note": note,
                "leverage h": float(new_leverage[s][i, n_]), "applicability": new_domain[s][i, n_],
                "applicability (Insubria)": new_insubria[s][i, n_],
                "method validation RMSE": best["metrics"]["validation"]["RMSE"],
                "method train compounds": per_method[s][m]["compounds"]["train"]})
    prediction_sheets[f"{SETS[s]} prediction group"] = pd.DataFrame(records)
    results["prediction_group"]["sets"][s] = {
        "rows": len(records), "with_rt": int(sum(r["predicted RT (min)"] is not None for r in records)),
        "applicability": coverage([r["applicability"] for r in records])}
    for a in GRIDS:
        saved[f"{s}.{TI}.new.{a}"] = new_pred[s][a].astype(np.float32)
    saved[f"{s}.{TI}.new.best"] = new_best[s].astype(np.float32)
    saved[f"{s}.new.leverage"] = new_leverage[s].astype(np.float32)
    saved[f"{s}.shap"] = shap_full[s]
saved["new_compound_id"] = comp["compound_id"][new].astype(np.int64)
saved["method_ids"] = np.array(method_ids, dtype=np.int64)
results["clusters"]["model_and_prediction"] = {
    s: {int(c): {"model": int(((design[f"{s}_cluster"] == c) & (comp["in_model"] == 1)).sum()),
                 "prediction": int(((design[f"{s}_cluster"] == c) & (comp["in_model"] == 0)).sum())}
        for c in range(1, info["n_clusters"][s] + 1)} for s in SETS}

with database(db) as con:
    method_table = pd.read_sql(
        "SELECT m.method_id, m.method, m.additive, m.flow_ml_min, m.gradient_time_min, m.delta_phi, m.void_volume_ml, "
        "m.void_time_min, m.dwell_volume_ml, m.dwell_time_min, m.gradient_volume_cv, m.k_star, m.pressure_median_psi, "
        "m.gradient_curve, m.reversed_phase, c.column_id, c.description AS column_description, c.length_mm, "
        "c.particle_type, c.total_porosity, s.n_shared, s.slope, s.intercept, s.r2, s.used, "
        "(SELECT COUNT(DISTINCT p.compound_id) FROM lc_peaks p WHERE p.method_id = m.method_id "
        "AND p.left_out IS NULL) AS compounds, "
        "(SELECT COUNT(*) FROM lc_peaks p WHERE p.method_id = m.method_id AND p.left_out IS NULL) AS peaks "
        "FROM lc_methods m JOIN lc_columns c USING (column_id) LEFT JOIN lc_common_scale s USING (method_id) "
        "ORDER BY m.method_id", con)
    left = pd.read_sql("SELECT left_out, COUNT(*) AS peaks, COUNT(DISTINCT compound_id) AS compounds FROM lc_peaks "
                       "WHERE left_out IS NOT NULL GROUP BY left_out", con)
method_table["S"] = method_table.gradient_volume_cv / (method_table.delta_phi.abs() * method_table.k_star)
method_table["label"] = method_table.method_id.map(method_label)
results["methods"] = method_table.astype(object).where(method_table.notna(), None).to_dict(orient="records")
results["normalization"] = {"dwell_volume_ml": float(method_table.dwell_volume_ml.iloc[0]),
                            "S": float(method_table.S.iloc[0]),
                            "porosity": {t: float(p) for t, p in method_table.groupby("particle_type")
                                         .total_porosity.first().items()}}
left["reason"] = left.left_out.str.replace(r" on .*", "", regex=True)
results["left_out"] = left.groupby("reason").agg(peaks=("peaks", "sum"), compounds=("compounds", "sum")) \
    .reset_index().to_dict(orient="records")
# The five OECD principles, each with the outputs of this build that evidence it (chemometrics.OECD_PRINCIPLES).
results["oecd"] = OECD_PRINCIPLES
results["data"] = {"rows": n_rows, "methods": int(len(method_ids)),
                   "features": {k_: int(info["feature_kinds"].count(k_))
                                for k_ in ("method", "physicochemical property", "structural modifier")},
                   "n_compounds": int(len(comp["compound_id"]))}

(OUT / "results.json").write_text(json.dumps(tidy(results), indent=1, sort_keys=True))
save_file(saved, OUT / "qsrr_predictions.safetensors",
          metadata={"info": json.dumps({"targets": list(TARGETS), "algorithms": list(GRIDS), "sets": list(SETS),
                                        "key": "<set>.<target index>.<algorithm or best>; <set>.shap = SHAP of the "
                                               "normalized % organic at the apex, rows x features (best algorithm of "
                                               "each method; NaN = row not explained); "
                                               "<set>.<target index>.leverage and .standardized_residual = the "
                                               "Williams plot of the applicability domain, one value per row; "
                                               "<set>.new.leverage = leverage of every prediction-group compound on "
                                               "every method, methods x compounds"}, sort_keys=True)})
write_workbook(OUT / "qsrr_predictions.xlsx", prediction_sheets)
print(f"qsrr_model: {len(SETS)} cluster sets x {len(method_ids)} methods x {len(GRIDS)} algorithms -> results.json, "
      "qsrr_predictions.safetensors, qsrr_predictions.xlsx; per-method figures under Figures/RT")
