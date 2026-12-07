"""Feature selection: eliminate collinear descriptors, then keep the few most predictive of the endpoint.

Why this module exists. The 20261206 run fitted 175 features against 50-150 train compounds per method, and the SHAP
tables came out led by FpDensityMorgan1, Kappa2 and fr_ester while MolWt, TPSA, NumRotatableBonds, NumHDonors,
NumHAcceptors and LabuteASA had been dropped from the feature matrix altogether - each absorbed by whichever
topological index happened to come first in RDKit's own descriptor order. The properties that explain a separation
mechanism were not losing to the modifiers; they were never on the field.

The method, from his specification and from the QSRR papers in his library (Goodarzi 2012, Liapikos 2022,
Souihi 2022, Barron & Loftus 2019):

  1. Properties lead.      Every physicochemical property is offered before any structural modifier, and the
                           modifiers are fine-tuning: a modifier enters only after the properties, and only if it
                           lowers the cross-validated error. A property is never dropped in favour of one.
  2. Collinearity.         A candidate that repeats an already-selected feature above SELECT_REDUNDANT is dropped
                           (the literature's pairwise cutoff, 0.8-0.96, applied before modelling). Spearman, so a
                           monotone but curved duplicate is caught too.
  3. Elastic Net (L1/L2).  Ranks what survives by the size of its standardized coefficient along the Elastic Net
                           path, which shrinks irrelevant and redundant coefficients to exactly zero. Ridge-like
                           enough to keep one of a correlated pair rather than discarding both.
  4. Size.                 FEATURE_COUNTS candidate sizes; the winner is the one with the lowest cross-validated
                           error, which is where the literature's 4-16 features comes from.
  5. VIF is a check.       Reported on the final set, never used to select (Goodarzi reports 1.05-4.31 for every
                           set it selected, calls below 5 clean and above 10 a problem).

Leakage. select() is given one fold's fitting rows and nothing else, and choose_size() calls it separately inside
every fold, so no validation or test row influences which features a model is allowed to see. The size that wins is
then used to select once on all train rows for the model that gets reported.
"""
import numpy as np
from chemometrics import FEATURE_COUNTS, MODIFIER, NEAR_CONSTANT, PROPERTY, SELECT_REDUNDANT
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GroupKFold

SEED = 42
EN_L1_RATIO = 0.7        # between ridge and lasso: sparse, but one of a correlated pair survives
EN_ALPHA = 0.01          # on standardized features and a standardized target
VIF_LIMIT = 5.0          # a candidate that would push any chosen feature's variance inflation factor to this is skipped
ALWAYS_KEEP = ("method: ", "run: ")   # the method and the run are not descriptors; they are never selected away


def _standardize(x):
    centre = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0] = 1.0
    return (x - centre) / scale


def _spearman_columns(x):
    """Column ranks, so a Pearson correlation of these is Spearman's."""
    order = np.argsort(x, axis=0, kind="stable")
    ranks = np.empty_like(order, dtype=np.float64)
    rows = np.arange(x.shape[0])[:, None]
    np.put_along_axis(ranks, order, np.broadcast_to(rows, order.shape).astype(np.float64), axis=0)
    return ranks


def _correlation(a, b):
    """|Pearson| of every column of a against every column of b, with zero-variance columns reading 0."""
    a, b = _standardize(a), _standardize(b)
    return np.abs(a.T @ b) / len(a)


def rank_by_elastic_net(x, y):
    """Features ordered by how much the Elastic Net leans on them, strongest first."""
    if len(x) < 3 or np.allclose(y, y[0]):
        return np.argsort(-np.abs(_correlation(x, y.reshape(-1, 1))).ravel())
    target = (y - y.mean()) / (y.std() or 1.0)
    model = ElasticNet(alpha=EN_ALPHA, l1_ratio=EN_L1_RATIO, max_iter=5000, random_state=SEED)
    model.fit(_standardize(x), target)
    weight = np.abs(model.coef_)
    if not weight.any():     # the penalty zeroed everything: fall back on plain correlation with the endpoint
        weight = np.abs(_correlation(x, y.reshape(-1, 1))).ravel()
    return np.argsort(-weight)


def varying_enough(x):
    """Which columns are not near-constant on these rows: the commonest value covers less than NEAR_CONSTANT.

    Gramatica's objective pre-reduction. A descriptor that takes one value for almost every compound can only
    separate the handful that differ, and a model that reaches for it has been steered by those few rather than by
    the chemistry. Counting the commonest value catches the shape that matters - a sparse count sitting at zero -
    where a variance threshold would not, because variance depends on the units.

    The commonest value is read off the median, which is exact here and costs no sort: any value held by more than
    half the rows is the median, and NEAR_CONSTANT is well above a half. This runs inside every fold of every
    model, so the difference between O(n) and O(n log n) per column is worth having.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return np.zeros(x.shape[1], dtype=bool)
    with np.errstate(invalid="ignore"):
        middle = np.nanmedian(x, axis=0)
        share = np.mean(x == middle, axis=0)
    return np.isfinite(middle) & (share < NEAR_CONSTANT)


def select(x, y, names, kinds, n_features):
    """Column indices of the features one model may use, chosen from these rows alone.

    Method covariates are kept as they are. Near-constant descriptors are dropped before anything is offered;
    the rest are offered properties first, then modifiers; a candidate that repeats one already chosen above
    SELECT_REDUNDANT, or that would push any chosen feature's variance inflation factor to VIF_LIMIT (collinearity
    the pairwise test cannot see: log D with log P and the charges, a descriptor with its conformer spread), is
    skipped; what remains is ordered by the Elastic Net and cut to n_features. A model never sees two descriptors
    that say the same thing, so SHAP cannot split one effect between them and flip its sign from cluster to cluster.
    """
    keep = [j for j, n in enumerate(names) if n.startswith(ALWAYS_KEEP)]
    describing = [j for j, n in enumerate(names) if not n.startswith(ALWAYS_KEEP)]
    if describing:
        usable = varying_enough(x[:, describing])
        if usable.any():            # if every candidate is near-constant, keep them all rather than offer nothing
            describing = [j for j, ok in zip(describing, usable) if ok]
    if not describing:
        return np.array(keep, dtype=int)
    ranked = [describing[i] for i in rank_by_elastic_net(x[:, describing], y)]
    tiers = {PROPERTY: [j for j in ranked if kinds.get(names[j]) == PROPERTY],
             MODIFIER: [j for j in ranked if kinds.get(names[j]) != PROPERTY]}
    ranks = _spearman_columns(x)
    chosen = []
    for tier in (PROPERTY, MODIFIER):           # properties first: modifiers are fine-tuning
        for j in tiers[tier]:
            if len(chosen) >= n_features:
                break
            if chosen:
                r = _correlation(ranks[:, chosen], ranks[:, [j]]).ravel()
                if r.max() > SELECT_REDUNDANT:
                    continue
                if vif(x[:, chosen + [j]]).max() >= VIF_LIMIT:
                    continue
            chosen.append(j)
    return np.array(keep + chosen, dtype=int)


def choose_size(x, y, groups, names, kinds, score, counts=None, max_folds=None):
    """The feature count with the lowest cross-validated error, selection repeated inside every fold.

    score(x_fit, y_fit, x_held) -> predictions for the held-out rows: whatever cheap model stands in for the real
    ones while the size is being chosen.

    Returns (n_features, {n: RMSE}, {feature: share of folds that selected it at the winning count}). That third
    value is the stability check: Abu Shuheil (RSC Adv. 2026) runs the selection repeatedly "to confirm the
    consistency of selected descriptors and to ensure that the final models were not dependent on random
    initialization", and a descriptor that only some folds pick was chosen by the noise in those folds. It costs
    nothing here, because the folds have already been run.
    """
    counts = [n for n in (counts or FEATURE_COUNTS)]
    n_describing = sum(1 for n in names if not n.startswith(ALWAYS_KEEP))
    counts = sorted({min(n, n_describing) for n in counts if n > 0})
    unique_groups = np.unique(groups)
    if len(x) < 6 or len(unique_groups) < 3 or not counts:
        return (counts[-1] if counts else n_describing), {}, {}
    n_folds = min(len(unique_groups), max_folds or len(unique_groups))
    folds = list(GroupKFold(n_folds).split(x, groups=groups))
    error, picked_at = {}, {}
    for n_features in counts:
        residual, picked = [], []
        for fit, held in folds:
            cols = select(x[fit], y[fit], names, kinds, n_features)
            picked.append(cols)
            predicted = score(x[np.ix_(fit, cols)], y[fit], x[np.ix_(held, cols)])
            residual.append(np.asarray(predicted, dtype=np.float64) - y[held])
        error[n_features] = float(np.sqrt(np.mean(np.concatenate(residual) ** 2)))
        picked_at[n_features] = picked
    best = min(error, key=lambda n: (error[n], n))   # ties go to the smaller, simpler set
    chosen = picked_at[best]
    frequency = {}
    for cols in chosen:
        for j in cols:
            name = names[j]
            if not name.startswith(ALWAYS_KEEP):
                frequency[name] = frequency.get(name, 0) + 1
    frequency = {n: round(c / len(chosen), 3) for n, c in
                 sorted(frequency.items(), key=lambda kv: (-kv[1], kv[0]))}
    return best, error, frequency


def vif(x):
    """Variance inflation factor of every column: 1 / (1 - R2) of that column on the others."""
    z = _standardize(np.asarray(x, dtype=np.float64))
    out = np.ones(z.shape[1])
    if z.shape[1] < 2 or len(z) <= z.shape[1]:
        return out
    for j in range(z.shape[1]):
        others = np.delete(z, j, axis=1)
        coef, *_ = np.linalg.lstsq(others, z[:, j], rcond=None)
        residual = z[:, j] - others @ coef
        unexplained = float(residual @ residual) / float(z[:, j] @ z[:, j] or 1.0)
        out[j] = 1.0 / max(unexplained, 1e-12)
    return out
