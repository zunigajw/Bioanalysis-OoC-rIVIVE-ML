"""What every model stage shares: the algorithms, their grids, the predictions, the metrics and the SHAP.

qsrr_model.py (retention, one model per method), fu_model.py (the fraction unbound) and strategy_models.py (every
clustering strategy put to both endpoints) fit the same algorithms the same way. They used to carry their own copy of
each class and function below, and the copies drifted; now there is one of each, and a change here reaches all three.
Nothing in this module reads a file or writes one.

Algorithms (make): MLR on the principal components covering MLR_VARIANCE of the variance (at most MLR_MAX_COMPONENTS,
and at most a third of the rows), PLSR, SVR with a radial basis kernel, random forest, histogram gradient boosting
with the leaf size scaled to the rows (SizedGBM), the explicit sparse quadratic equation (equation.Equation), and for
retention only the Window network (WindowNet), which reports the normalized % organic at the apex after being trained
on a band loss against the observed peak. Every algorithm is wrapped in a TransformedTargetRegressor so that SHAP can
be given back in the units of the target.

Grids: GRIDS is the six-algorithm grid of the fraction unbound, and GRIDS_QSRR widens SVR and adds the Window
model for retention. Two grids, one per endpoint, and every stage uses the one its endpoint uses - including
strategy_models.py, which used to carry a narrower third grid of its own and so scored the design clustering
differently from the stage that reports it.

Watching a fit (watch, training_curve): two of the algorithms are trained in steps and can be followed while they
run, the Window network over its epochs and boosting over its trees. A model script wraps the one fit it reports in
`with models.watch(label):` and those two then print their progress; every other fit stays quiet, because the folds
are fitted in a worker pool and a print from each would interleave into nothing readable. training_curve() reads the
same history back off the fitted model for the figures. The algorithms solved in one shot have no such history and
report the learning curve against the number of train rows instead.
"""
import itertools
import math
import sqlite3
from contextlib import closing, contextmanager

import numpy as np
import pandas as pd
import shap
import torch
from equation import Equation
from scipy.optimize import nnls
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

SEED = 42
WATCHING = None            # the label of the fit being followed, set by watch(); None keeps every model quiet
WATCH_EVERY = 25           # epochs between the Window network's progress lines while it is being watched
N_TREES, N_TREES_CV = 300, 100          # trees of the reported forest / boosting, and of every cross-validation fit
MLR_VARIANCE, MLR_MAX_COMPONENTS = 0.95, 15
PI_LEVEL = 0.95                          # the conformal prediction interval
SHAP_ROWS = {"RF": 120, "GBM": 120, "SVR": 25, "Symbolic Regression": 25, "Window": 25}   # rows per cluster (MLR, PLSR: all)
# Kernel SHAP samples, for the algorithms with no exact attribution (SVR, the equation, the Window network). SHAP is
# how a model is read, not how it is validated, and the figures show the ten most influential descriptors per cluster,
# a ranking that is stable well below the 500 this used to take, which cost more than the fitting did.
SHAP_SVR_SAMPLES = 120
TOP_FEATURES = 10
MIN_GROUPS = 5             # compound groups a fit needs before anything is fitted: fewer cannot be cross-validated
SELECT_FOLDS = 10          # grouped folds that choose the feature count (selection.choose_size)
SELECT_RIDGE_ALPHA = 1.0   # the cheap stand-in model while the count is chosen
LEARNING_FRACTIONS = [0.1, 0.25, 0.5, 0.75, 1.0]   # share of the train rows in the learning curve
SPLITS = ["train", "validation", "test"]
MISSING = -1.0   # a target the row does not have, inside the two-column y of the Window model (both are >= 0)
# One worker per task where the machine allows it, capped at the performance-thread count rather than the logical-
# processor count: a hybrid CPU with 8 slower E-cores finishes a batch when its slowest worker does, and n_jobs=-1
# guarantees some workers land there. Every estimator inside is single-threaded (RF and GBM are built with n_jobs=1).
import os  # noqa: E402
WORKERS = max(1, min(12, os.cpu_count() or 8))

# The trees are held by structure: sqrt feature subsampling in the forest, a leaf of at least 3 rows, and a
# bounded depth in both the forest and the boosting, so that neither can memorize a method of 60 to 140 rows.
GRIDS = {"MLR": {"variance": [MLR_VARIANCE]},
         "PLSR": {"n_components": list(range(1, 16))},
         "SVR": {"C": [1, 10], "gamma": ["scale"], "epsilon": [0.1]},
         "RF": {"max_features": ["sqrt"], "min_samples_leaf": [3, 5], "max_depth": [8, 16]},
         "GBM": {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [7, 15], "max_depth": [4]},
         # The explicit sparse quadratic surface (equation.py). Its one hyperparameter is how many terms the LASSO
         # path may add, chosen by the same grouped cross-validation as every other algorithm's, so the size of the
         # equation is read off the data rather than decided in advance.
         "Symbolic Regression": {"max_terms": [4, 8, 16]}}
GRIDS_QSRR = {**GRIDS,
              "SVR": {"C": [1, 10, 100], "gamma": ["scale", 0.003], "epsilon": [0.05, 0.1]},
              # The Window network: the width of its hidden layers is the one setting the folds choose.
              "Window": {"hidden": [16, 32]}}
SPREAD_FLOOR = 0.002   # the replicate injection spread below which a row is not weighted any higher (noise floor)


def database(path):
    """A read-only connection, closed on leaving the `with`."""
    return closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True))


class Components(BaseEstimator, TransformerMixin):
    """Principal components covering `variance` of the variance, at most `cap` and fewer than the rows."""

    def __init__(self, variance=MLR_VARIANCE, cap=MLR_MAX_COMPONENTS):
        self.variance, self.cap = variance, cap

    def fit(self, x, y=None):
        self.pca_ = PCA(random_state=SEED).fit(x)
        k = int(np.searchsorted(np.cumsum(self.pca_.explained_variance_ratio_), self.variance) + 1)
        # At most a third as many components as rows: unregularized least squares on 15 components from 22 rows
        # leaves 6 degrees of freedom, and the prediction variance and the leverage h* = 3(p + 1) / n go with it.
        self.k_ = max(1, min(k, self.cap, max(1, x.shape[0] // 3)))
        return self

    def transform(self, x):
        return self.pca_.transform(x)[:, :self.k_]


@contextmanager
def watch(label):
    """Inside this block the models trained in steps print their progress under `label`. Wrap it around a fit in the
    main process only: the cross-validation folds run in a worker pool, where each fit would print over the others."""
    global WATCHING
    WATCHING = label
    try:
        yield
    finally:
        WATCHING = None


class SizedGBM(HistGradientBoostingRegressor):
    """HistGradientBoosting with min_samples_leaf scaled to the rows it is fitted on. The default is 20, which on a
    35-row method means a tree can barely make one split and the model is the train mean, quietly, for every
    boosting round; on thousands of rows 20 is too permissive. A tenth of the rows, between 3 and 20."""

    def fit(self, x, y, sample_weight=None):
        self.min_samples_leaf = int(max(3, min(20, len(y) // 10)))
        return super().fit(x, y, sample_weight)


class Unit(BaseEstimator, TransformerMixin):
    """Identity target transformer carrying the scale_ the SHAP code reads: the Window network's apex is already a
    fraction of the gradient (a sigmoid), so nothing is scaled."""

    def fit(self, y, _=None):
        self.scale_ = np.ones(1)
        return self

    def transform(self, y):
        return np.asarray(y)

    def inverse_transform(self, y):
        return np.asarray(y)


class WindowNet(BaseEstimator, RegressorMixin):
    """The Window model of retention: one small network trained against the observed peak as a band, reporting the
    apex. Its two heads are the apex (a sigmoid, on the gradient) and the band's half-width (the train median
    half-width times exp(z), z clamped to [-1, 1]); the width head exists only to shape the loss, and predict()
    returns the apex alone. The loss reads the observed and the predicted peak as Gaussian band profiles on the
    normalized gradient (the half-width as two standard deviations, so the peak's start and end sit at +/- 2 sigma)
    and takes the 2-Wasserstein distance between them, sqrt(d^2 + (sigma_hat - sigma)^2) with d the apex miss, each
    term in units of its own train spread (the apex miss over the apexes' SD, the width error over the widths').
    Each row's distance is weighted by the inverse of its replicate injection spread (the SD of the apex over the
    row's injections, floored at SPREAD_FLOOR and the weights normalized to a mean of one; a row with one injection
    carries the median weight), so a row whose apex is known to a thousandth of the gradient pulls harder than one
    whose injections disagree. Gaussian rather than uniform bands because the 1-Wasserstein distance between two
    boxes is |d| whenever the apex miss exceeds the width error, which hands the width no gradient on most rows.
    Weight decay 0.05: at 1e-3 the net fitted its train rows to R2 0.8 and its grouped folds below zero.
    y has three columns, the apex, the observed half-width and the replicate spread of the apex; a row without the
    half-width or the spread carries MISSING there."""

    def __init__(self, hidden=32, weight_decay=0.05, epochs=800, lr=0.02, seed=SEED):
        self.hidden, self.weight_decay, self.epochs, self.lr, self.seed = hidden, weight_decay, epochs, lr, seed

    def heads(self, out):
        return torch.sigmoid(out[:, 0]), self.width_scale_ * torch.exp(out[:, 1].clamp(-1.0, 1.0))

    @staticmethod
    def loss(apex, half, a, h, w, sa=1.0, sh=1.0):
        """One batch: the row-weighted W2 between the Gaussian bands. A row without a half-width contributes |d|.
        `sa` and `sh` are the units of the apex miss and of the width error (1 = real units); `w` the row weights."""
        have_a, have_h = a >= 0, h >= 0
        d = torch.where(have_a, apex - a, torch.zeros_like(apex))
        sigma_hat = half / 2
        sigma = torch.where(have_h, h, half.detach()) / 2
        e = torch.where(have_h, sigma_hat - sigma, torch.zeros_like(half))
        wasserstein = torch.sqrt((d / sa) ** 2 + (e / sh) ** 2 + 1e-12)
        return (w * wasserstein).mean()

    @staticmethod
    def weights(spread):
        """Inverse replicate spread, floored and normalized to a mean of one; rows without a spread get the median."""
        have = spread >= 0
        w = torch.where(have, 1.0 / torch.clamp(spread, min=SPREAD_FLOOR), torch.zeros_like(spread))
        if have.any():
            w = torch.where(have, w, w[have].median())
            return w / w.mean()
        return torch.ones_like(spread)

    def fit(self, x, y):
        torch.set_num_threads(1)   # the pool already runs a task per core
        torch.manual_seed(self.seed)
        x = torch.as_tensor(np.asarray(x, dtype=np.float32))
        y = torch.as_tensor(np.asarray(y, dtype=np.float32))
        apexes, widths = y[:, 0][y[:, 0] >= 0], y[:, 1][y[:, 1] >= 0]
        w = self.weights(y[:, 2]) if y.shape[1] > 2 else torch.ones(len(y))
        self.width_scale_ = float(widths.median()) if len(widths) else 0.02
        sa = float(apexes.std()) if len(apexes) > 1 and float(apexes.std()) > 0 else 1.0
        sh = float(widths.std()) / 2 if len(widths) > 1 and float(widths.std()) > 0 else self.width_scale_ / 2
        net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], self.hidden), torch.nn.SiLU(),
                                  torch.nn.Linear(self.hidden, self.hidden), torch.nn.SiLU(),
                                  torch.nn.Linear(self.hidden, 2))
        opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        # The history of the fit, kept because the loss is the only window onto a network's training: the band loss it
        # is actually minimizing, and beside it the apex error in the target's own units, which is what the model is
        # judged on. Two floats an epoch, so it costs nothing and training_curve() reads it back for the figures.
        self.loss_, self.apex_rmse_ = [], []
        have = y[:, 0] >= 0
        for e in range(self.epochs):
            opt.zero_grad()
            apex, half = self.heads(net(x))
            value = self.loss(apex, half, y[:, 0], y[:, 1], w, sa, sh)
            value.backward()
            opt.step()
            self.loss_.append(float(value))
            self.apex_rmse_.append(float(torch.sqrt(((apex[have] - y[have, 0]) ** 2).mean())) if have.any()
                                   else float("nan"))
            if WATCHING and ((e + 1) % WATCH_EVERY == 0 or e == 0):
                print(f"      {WATCHING} | Window epoch {e + 1:4d}/{self.epochs}  band loss {self.loss_[-1]:.5f}  "
                      f"train apex RMSE {self.apex_rmse_[-1]:.4f}", flush=True)
        self.net_ = net.eval()
        self.n_features_in_ = int(x.shape[1])
        return self

    def predict(self, x):
        with torch.no_grad():
            apex, _ = self.heads(self.net_(torch.as_tensor(np.asarray(x, dtype=np.float32))))
        return apex.numpy().astype(np.float64)


def make(algorithm, p, trees=N_TREES):
    """One unfitted model of `algorithm` at the setting `p`, its target standardized (the Window model's apex is
    already a fraction of the gradient and is left alone)."""
    if algorithm == "Window":
        steps, transformer = [("scale", StandardScaler()), ("model", WindowNet(hidden=p["hidden"]))], Unit()
    elif algorithm == "MLR":
        steps, transformer = [("scale", StandardScaler()), ("pcs", Components(p["variance"])),
                              ("model", LinearRegression())], StandardScaler()
    elif algorithm == "PLSR":
        steps, transformer = [("scale", StandardScaler()),
                              ("model", PLSRegression(n_components=p["n_components"], scale=False))], StandardScaler()
    elif algorithm == "SVR":
        steps, transformer = [("scale", StandardScaler()),
                              ("model", SVR(C=p["C"], gamma=p["gamma"], epsilon=p["epsilon"]))], StandardScaler()
    elif algorithm == "Symbolic Regression":
        # No scaling step: the equation autoscales the descriptors itself, because its coefficients are reported on
        # that scale and the mean and sd of every descriptor it uses have to be reported with them.
        steps, transformer = [("model", Equation(max_terms=p["max_terms"]))], StandardScaler()
    elif algorithm == "GBM":
        steps, transformer = [("model", SizedGBM(learning_rate=p["learning_rate"], max_leaf_nodes=p["max_leaf_nodes"],
                                                 max_depth=p.get("max_depth"), max_iter=trees, early_stopping=False,
                                                 random_state=SEED))], StandardScaler()
    elif algorithm == "RF":
        steps, transformer = [("model", RandomForestRegressor(n_estimators=trees, max_features=p["max_features"],
                                                              min_samples_leaf=p["min_samples_leaf"],
                                                              max_depth=p.get("max_depth"), random_state=SEED,
                                                              n_jobs=1))], StandardScaler()
    else:
        raise ValueError(f"no such algorithm: {algorithm}")
    return TransformedTargetRegressor(regressor=Pipeline(steps), transformer=transformer)


def grid(algorithm, n_features, n_fit, grids=GRIDS):
    """Settings of the grid; the number of PLS components is capped by the features and the rows fitted."""
    names, values = zip(*grids[algorithm].items())
    settings = [dict(zip(names, v)) for v in itertools.product(*values)]
    cap = max(1, min(n_features, n_fit - 1))
    capped = [{k: (min(v, cap) if k == "n_components" else v) for k, v in s.items()} for s in settings]
    return [dict(t) for t in dict.fromkeys(tuple(s.items()) for s in capped)]


def training_curve(algorithm, model, x_fit, y_fit, held=None, clip=None):
    """How a fit improved while it was being trained, for the two algorithms trained in steps.

    The Window network gives the band loss it minimizes and the apex RMSE on the rows it is fitted on, at every
    epoch. Boosting gives the RMSE after every tree, on the rows fitted and, where `held` is an (x, y) pair, on rows
    it never saw, which is where the two curves part and the model begins memorizing. Both are returned in the
    target's own units. Every other algorithm is solved in one shot, has no history to show, and returns None."""
    inner = model.regressor_.named_steps["model"]
    if algorithm == "Window":
        return {"step": "epoch", "loss": [round(v, 6) for v in inner.loss_],
                "fit_rmse": [round(v, 6) for v in inner.apex_rmse_], "held_rmse": None}
    if algorithm != "GBM":
        return None
    # The pipeline's own steps first, then the boosting rounds; the target comes back out of its scaler, so the
    # numbers on the axis are the ones every other metric in the report is quoted in.
    def through(x):
        for _, step in model.regressor_.steps[:-1]:
            x = step.transform(x)
        return x

    def staged(x, obs):
        obs = np.asarray(obs, dtype=np.float64).ravel()
        out = []
        for p in inner.staged_predict(through(x)):
            p = model.transformer_.inverse_transform(np.asarray(p).reshape(-1, 1)).ravel()
            out.append(round(rmse(obs, p if clip is None else np.clip(p, *clip)), 6))
        return out

    return {"step": "tree", "loss": None, "fit_rmse": staged(x_fit, y_fit),
            "held_rmse": staged(*held) if held is not None and len(held[1]) else None}


def watch_curve(label, algorithm, curve, at=(1, 5, 10, 25, 50, 100, 200, 300)):
    """One line putting a training curve into the log at a few step counts. The whole curve is hundreds of numbers
    and goes to the figures; this is what makes the run readable while it is happening. Boosting is printed here
    rather than through its own verbose setting, which writes a line per tree in each of a dozen workers at once."""
    if not curve:
        return
    held, fit_ = curve.get("held_rmse"), curve.get("fit_rmse") or []
    steps = [n for n in at if n <= len(fit_)]
    if not steps:
        return
    print(f"      {label} | {algorithm} training curve, RMSE after n {curve['step']}s: "
          + ", ".join(f"{n}: {fit_[n - 1]:.4f}" + ("" if held is None else f"/{held[n - 1]:.4f}") for n in steps)
          + ("" if held is None else "  (fitted/held out)"), flush=True)


def predict(model, x, clip=None):
    """A flat float64 prediction, clipped to the physical range of the target where it has one. The equation,
    extrapolating off its fitted surface, once returned compositions of seventeen gradients for one test row: no
    column elutes anything at 1,700% organic, and a prediction outside the gradient is the edge of the gradient."""
    p = np.asarray(model.predict(x), dtype=np.float64).ravel()
    return p if clip is None else np.clip(p, *clip)


def metrics(obs, p, fold_error=False):
    """R2, RMSE, MAE and n; with fold_error, also 10^(median |error|) for a log10 target (the factor by which a typical
    prediction is out)."""
    if len(obs) == 0:
        m = {"R2": None, "RMSE": None, "MAE": None, "n": 0}
        return {**m, "fold_error": None} if fold_error else m
    r2 = float(1 - np.sum((obs - p) ** 2) / np.sum((obs - obs.mean()) ** 2)) if len(obs) > 1 and np.var(obs) > 0 \
        else None
    m = {"R2": r2, "RMSE": float(math.sqrt(np.mean((obs - p) ** 2))), "MAE": float(np.mean(np.abs(obs - p))),
         "n": int(len(obs))}
    return {**m, "fold_error": float(10 ** np.median(np.abs(obs - p)))} if fold_error else m


def rmse(obs, p):
    return float(math.sqrt(np.mean((np.asarray(obs) - np.asarray(p)) ** 2)))


def interval(residual, level=PI_LEVEL):
    """The conformal half-width: the ceil((n + 1) level) / n quantile of the absolute validation residuals, None
    without validation rows."""
    n = len(residual)
    return float(np.quantile(residual, min(1.0, math.ceil((n + 1) * level) / n), method="higher")) if n else None


def pick_best(candidates, cv_rmse, validation_rmse):
    """The best algorithm: the lowest out-of-fold RMSE on the train rows (the tuning quantity), never the lowest
    validation RMSE. The validation rows were being read twice, once to pick the winner and again to report it, and a
    winner picked on the rows it is reported on reports high: that is how a validation R2 of 0.54 became a test R2
    of 0.39. One without a cross-validated RMSE sorts last rather than raising."""
    return min(candidates, key=lambda a: (cv_rmse(a) is None, cv_rmse(a) if cv_rmse(a) is not None else math.inf,
                                          validation_rmse(a) is None, validation_rmse(a) or 0))


def consensus_weights(members, y):
    """The consensus members' weights: non-negative least squares (scipy.optimize.nnls) of the observed value on the
    members' out-of-fold predictions of the train rows, normalized to sum to one. Fitted on out-of-fold predictions
    and never on the validation or test rows, so the weights are chosen without reading the rows they are reported
    on. `members` is members x rows; a row where any member has no prediction is left out of the fit. Equal weights
    where fewer than twice the number of members rows remain, or where every weight came out zero."""
    members, y = np.asarray(members, dtype=float), np.asarray(y, dtype=float)
    k = members.shape[0]
    ok = np.isfinite(members).all(axis=0) & np.isfinite(y)
    if ok.sum() < 2 * k:
        return np.full(k, 1.0 / k)
    w, _ = nnls(members[:, ok].T, y[ok])
    return w / w.sum() if w.sum() > 0 else np.full(k, 1.0 / k)


def weighted_consensus(members, w):
    """The weighted mean of the members' predictions, row by row, over the members that predicted the row (the
    weights renormalized on them); NaN where none did."""
    members = np.asarray(members, dtype=float)
    have = np.isfinite(members)
    ww = np.where(have, np.asarray(w, dtype=float)[:, None], 0.0)
    mass = ww.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(mass > 0, (np.where(have, members, 0.0) * ww).sum(axis=0) / mass, np.nan)


def select_score(x_fit, y_fit, x_held):
    """The cheap stand-in model used while the feature count is being chosen: ridge on standardized features."""
    model = Pipeline([("scale", StandardScaler()), ("model", Ridge(alpha=SELECT_RIDGE_ALPHA))])
    return model.fit(x_fit, y_fit).predict(x_held)


def linear_shap(algorithm, model, x, x_train):
    """Exact SHAP of a linear model on the standardized features, in target units."""
    pipe, y_scale = model.regressor_, model.transformer_.scale_[0]
    z, z_train = pipe["scale"].transform(x), pipe["scale"].transform(x_train)
    if algorithm == "MLR":
        coef = pipe["pcs"].pca_.components_[:pipe["pcs"].k_].T @ pipe["model"].coef_.ravel()
    else:
        coef = pipe["model"].coef_.ravel()
    return (z - z_train.mean(axis=0)) * coef * y_scale


def _kernel_shap(estimator, y_scale, x, x_train):
    """Kernel SHAP against a 10-centre k-means background, for a model with no exact attribution."""
    np.random.seed(SEED)
    background = shap.kmeans(x_train, 10) if len(x_train) > 10 else x_train
    explainer = shap.KernelExplainer(lambda zz: estimator.predict(zz) * y_scale, background)
    return np.asarray(explainer.shap_values(x, nsamples=SHAP_SVR_SAMPLES, silent=True))


def shap_values(algorithm, model, x, x_train, clusters):
    """(rows explained, SHAP values in target units): every row for the linear models, a seeded sample of
    SHAP_ROWS per cluster for the rest. Exact linear SHAP for MLR and PLSR, Tree SHAP for RF and GBM (Kernel SHAP
    if SHAP cannot read the tree model), Kernel SHAP for SVR, the equation and the Window network."""
    rng = np.random.default_rng(SEED)
    if algorithm in ("MLR", "PLSR"):
        return np.arange(len(x)), linear_shap(algorithm, model, x, x_train)
    picked = np.concatenate([idx if len(idx) <= SHAP_ROWS[algorithm] else
                             np.sort(rng.choice(idx, SHAP_ROWS[algorithm], replace=False))
                             for idx in (np.flatnonzero(clusters == c) for c in sorted(np.unique(clusters)))])
    y_scale, pipe = model.transformer_.scale_[0], model.regressor_
    if algorithm == "Symbolic Regression":
        # Explained on the raw descriptors: the equation autoscales inside, so the pipeline has no scaling step.
        return picked, _kernel_shap(pipe["model"], y_scale, x[picked], x_train)
    if algorithm in ("RF", "GBM"):
        try:
            return picked, np.asarray(shap.TreeExplainer(pipe["model"]).shap_values(
                x[picked], check_additivity=False)) * y_scale
        except Exception:                      # SHAP cannot read this tree model: explain it as a black box instead
            return picked, _kernel_shap(pipe["model"], y_scale, x[picked], x_train)
    z, z_train = pipe["scale"].transform(x[picked]), pipe["scale"].transform(x_train)
    return picked, _kernel_shap(pipe["model"], y_scale, z, z_train)


def tidy(v):
    """JSON-ready: floats to six significant figures, NaN and infinities to null, numpy scalars to Python."""
    if isinstance(v, float):
        return None if not math.isfinite(v) else float(f"{v:.6g}")
    if isinstance(v, dict):
        return {str(k): tidy(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [tidy(x) for x in v]
    if isinstance(v, np.generic):
        return tidy(v.item())
    return v


MAX_SHEET_CELLS = 500_000   # a larger table is written as CSV next to the workbook (Excel is slow and caps rows)


def write_workbook(path, sheets):
    """One sheet per table; a table of more than MAX_SHEET_CELLS cells goes to a CSV beside the workbook, listed in
    the sheet "Large tables". Earlier CSVs of the workbook are removed first."""
    for old in path.parent.glob(f"{path.stem} - *.csv"):
        old.unlink()
    large = []
    with pd.ExcelWriter(path) as xl:
        for name, df in sheets.items():
            if df.size > MAX_SHEET_CELLS:
                df.to_csv(path.parent / f"{path.stem} - {name}.csv", index=False)
                large.append({"table": name, "file": f"{path.stem} - {name}.csv", "rows": len(df),
                              "columns": df.shape[1]})
            else:
                df.to_excel(xl, sheet_name=name[:31], index=False)
        if large:
            pd.DataFrame(large).to_excel(xl, sheet_name="Large tables", index=False)
