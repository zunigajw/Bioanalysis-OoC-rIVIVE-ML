"""External-validation metrics and Y-randomization, to the acceptability criteria the QSAR literature agreed on.

Why this module exists. Tropsha, "Best Practices for QSAR Model Development, Validation, and Exploitation"
(Mol. Inf. 2010, 29, 476-488) makes two points this build has to answer for:

  1. A high cross-validated R2 on the training set is necessary but not sufficient. His own paper on the subject is
     titled "Beware of q2!": the majority of models with high q2 predicted the external set poorly. Predictive power
     may be claimed only from compounds that took no part in fitting.
  2. Selecting the "best" model by its test-set statistics turns the test set into a selection set and "practically
     negates the consideration of such routine as an adequate external model validation". So his workflow holds out a
     third set - an external evaluation set, 15-20% of the data - that chooses nothing.

This build already follows (2): every split is made before any fitting, the feature count and the hyperparameters are
chosen by grouped cross-validation inside the train rows, the best algorithm of a method is chosen on validation, and
the test rows are read once at the end. What was missing is the arithmetic of (1), which this module supplies.

The criteria are Golbraikh & Tropsha's, as restated in the 2010 review (section 2.5). For a continuous endpoint a
model is considered predictive when all of these hold:

    q2 > 0.5                         cross-validated, on the training rows
    R2 > 0.6                         squared correlation of observed and predicted, on the held-out rows
    (R2 - R0_2) / R2 < 0.1  with  0.85 <= k  <= 1.15     regression of predicted on observed through the origin
      or (R2 - R0_2') / R2 < 0.1  with  0.85 <= k' <= 1.15     regression of observed on predicted through the origin
    |R0_2 - R0_2'| < 0.3

R2 here is the squared Pearson correlation, which is what those criteria were written against; it rewards a model
that reproduces the trend. The coefficient of determination reported elsewhere in this build, 1 - SSE/SST, is the
stricter quantity: it also penalises a systematic offset. Both are reported, never conflated.

Gramatica (Int. J. QSPR 2020, 5(3), 61-97, "Principles of QSAR Modeling: Comments and Suggestions From Personal
Experience") tightens this. Chirico & Gramatica simulated how each validation parameter behaves on realistic and on
deliberately awkward data, and concluded that the thresholds in general use are too lenient and not comparable with
each other. Their replacements, which this module reports beside the older criteria:

    Q2Fn > 0.70     the external predictivity coefficients - "the previously proposed value of 0.50 is absolutely
                    too low". Q2F1, Q2F2 and Q2F3 differ only in what they compare the error against, and they
                    disagree most on small or oddly distributed sets, which is why all three are reported.
    CCC  > 0.85     Lin's concordance correlation coefficient: precision and accuracy in one number, measuring
                    agreement with the 1:1 line rather than with the best-fit line. It reaches the same goal as the
                    Golbraikh-Tropsha battery in a single quantity.
    r2m  > 0.65     Roy's metric, which penalises the gap between R2 and the through-origin R0_2.

Q2F3 and CCC were the most stable of the family in those simulations. Gramatica's rule for choosing between models
is not a single number either: the best one has its external parameters in agreement and above threshold, the
smallest gap between internal and external predictivity, RMSE and MAE similar on train and on held-out rows, and
the fewest compounds outside its domain. gap() and the criteria below report each of those.

Y-randomization (section 2.4, and the examples in section 3) repeats the whole procedure - feature selection
included, so the scrambled labels have to be learned from scratch - on permuted labels. If a scrambled run scores
near the real one, the real score is chance correlation.
"""
import math

import numpy as np

Q2_MIN = 0.5             # Golbraikh & Tropsha: cross-validated, on the training rows
R2_MIN = 0.6             # squared correlation of observed and predicted, on the held-out rows
SLOPE_LOW, SLOPE_HIGH = 0.85, 1.15      # slope of the regression through the origin
R0_TOLERANCE = 0.1       # (R2 - R0_2) / R2
R0_DIFFERENCE = 0.3      # |R0_2 - R0_2'|
# Chirico & Gramatica's inter-comparable thresholds, which replace the lenient ones above rather than relaxing them.
Q2F_MIN = 0.70           # each of Q2F1, Q2F2, Q2F3 on the held-out rows
CCC_MIN = 0.85           # Lin's concordance correlation coefficient
R2M_MIN = 0.65           # Roy's r2m
Y_RANDOM_RUNS = 5        # permutations of the labels
Y_RANDOM_FOLDS = 5       # grouped folds used for both the real and the permuted runs, so they are comparable
SEED = 42
# Requirements on the dataset itself, from section 2.2 of the review: reported, not enforced.
MIN_TRAIN_ROWS = 20              # at least 20 compounds in the training set for a continuous endpoint
MIN_HELD_ROWS = 10               # and about 10 in each of the test and external evaluation sets
MAX_ACTIVITY_GAP = 0.15          # no gap above 10-15% of the endpoint range between two consecutive values
ACTIVITY_RANGE_MULTIPLE = 5.0    # the endpoint range should exceed five times the experimental error


def _finite(observed, predicted):
    observed = np.asarray(observed, dtype=np.float64).ravel()
    predicted = np.asarray(predicted, dtype=np.float64).ravel()
    ok = np.isfinite(observed) & np.isfinite(predicted)
    return observed[ok], predicted[ok]


def q2(observed, out_of_fold):
    """Cross-validated R2 of the training rows: 1 - PRESS / sum of squares about the training mean."""
    observed, out_of_fold = _finite(observed, out_of_fold)
    if len(observed) < 3:
        return None
    total = float(np.sum((observed - observed.mean()) ** 2))
    if total <= 0:
        return None
    return float(1 - np.sum((observed - out_of_fold) ** 2) / total)


def r2_correlation(observed, predicted):
    """Squared Pearson correlation of observed and predicted - the R2 of the acceptability criteria."""
    observed, predicted = _finite(observed, predicted)
    if len(observed) < 3 or np.std(observed) == 0 or np.std(predicted) == 0:
        return None
    return float(np.corrcoef(observed, predicted)[0, 1] ** 2)


def through_origin(observed, predicted):
    """Regression of predicted on observed forced through the origin: its slope k and determination R0_2.

    k = sum(y * yhat) / sum(y * y); R0_2 = 1 - sum((yhat - k*y)^2) / sum((yhat - mean yhat)^2).
    """
    observed, predicted = _finite(observed, predicted)
    if len(observed) < 3:
        return None, None
    denominator = float(observed @ observed)
    spread = float(np.sum((predicted - predicted.mean()) ** 2))
    if denominator <= 0 or spread <= 0:
        return None, None
    k = float((observed @ predicted) / denominator)
    residual = predicted - k * observed
    return k, float(1 - float(residual @ residual) / spread)


def ccc(observed, predicted):
    """Lin's concordance correlation coefficient: agreement with the 1:1 line, precision and accuracy in one.

    2 cov(y, yhat) / (var y + var yhat + (mean y - mean yhat)^2). A model that tracks the trend perfectly but sits
    above the line scores high on R2 and low here, which is the point of it.
    """
    observed, predicted = _finite(observed, predicted)
    if len(observed) < 3:
        return None
    covariance = float(np.mean((observed - observed.mean()) * (predicted - predicted.mean())))
    bottom = float(np.var(observed) + np.var(predicted) + (observed.mean() - predicted.mean()) ** 2)
    return float(2 * covariance / bottom) if bottom > 0 else None


def q2_external(observed, predicted, train_observed=None):
    """Q2F1, Q2F2 and Q2F3: the three external predictivity coefficients, which differ in their denominator.

    F1 compares the error against the spread of the held-out values about the TRAINING mean, F2 against their
    spread about their own mean, F3 against the training mean squared error per compound (Consonni's form). They
    disagree most on small or unevenly spread held-out sets, so all three are reported. Without the training
    values, F1 and F3 cannot be computed and read None.
    """
    observed, predicted = _finite(observed, predicted)
    out = {"Q2F1": None, "Q2F2": None, "Q2F3": None}
    if len(observed) < 3:
        return out
    error = float(np.sum((observed - predicted) ** 2))
    own = float(np.sum((observed - observed.mean()) ** 2))
    if own > 0:
        out["Q2F2"] = float(1 - error / own)
    if train_observed is not None:
        train = np.asarray(train_observed, dtype=np.float64).ravel()
        train = train[np.isfinite(train)]
        if len(train) > 1:
            about_train = float(np.sum((observed - train.mean()) ** 2))
            if about_train > 0:
                out["Q2F1"] = float(1 - error / about_train)
            train_spread = float(np.sum((train - train.mean()) ** 2)) / len(train)
            if train_spread > 0:
                out["Q2F3"] = float(1 - (error / len(observed)) / train_spread)
    return out


def r2m(observed, predicted):
    """Roy's r2m = R2 (1 - sqrt(|R2 - R0_2|)): the squared correlation, penalised by its drift from the origin."""
    r2 = r2_correlation(observed, predicted)
    _, r0 = through_origin(observed, predicted)
    if r2 is None or r0 is None:
        return None
    return float(r2 * (1 - math.sqrt(abs(r2 - r0))))


def gap(train_metrics, held_metrics, q2_value=None):
    """Gramatica's balance checks: fitting against cross-validation, and RMSE against MAE on each set.

    A model whose R2 towers over its q2 has been fitted rather than learned; one whose RMSE runs far above its MAE
    is carrying a few large errors rather than predicting evenly. Both are reported as differences, not verdicts.
    """
    def difference(a, b):
        return None if a is None or b is None else float(a - b)

    out = {"R2_minus_q2": difference(train_metrics.get("R2"), q2_value),
           "train_RMSE_minus_MAE": difference(train_metrics.get("RMSE"), train_metrics.get("MAE")),
           "held_RMSE_minus_MAE": difference(held_metrics.get("RMSE"), held_metrics.get("MAE")),
           "held_minus_train_RMSE": difference(held_metrics.get("RMSE"), train_metrics.get("RMSE"))}
    return out


def criteria(observed, predicted, q2_value=None, train_observed=None):
    """Every acceptability test of Golbraikh & Tropsha on one set of held-out rows, each with its own verdict.

    `q2_value` is the cross-validated R2 of the training rows (the only criterion not computed from these rows).
    Returns the quantities, the per-criterion booleans, and `predictive`: all of them together. A criterion that
    cannot be computed (too few rows, no spread) reads None and leaves `predictive` None rather than False.
    """
    observed, predicted = _finite(observed, predicted)
    r2 = r2_correlation(observed, predicted)
    k, r0 = through_origin(observed, predicted)
    k_prime, r0_prime = through_origin(predicted, observed)
    out = {"n": int(len(observed)), "q2": q2_value, "R2_correlation": r2, "k": k, "R0_2": r0,
           "k_prime": k_prime, "R0_2_prime": r0_prime}
    out["q2_above_0.5"] = None if q2_value is None else bool(q2_value > Q2_MIN)
    out["R2_above_0.6"] = None if r2 is None else bool(r2 > R2_MIN)

    def through_origin_ok(slope, r0_value):
        if r2 is None or r2 <= 0 or slope is None or r0_value is None:
            return None
        return bool((r2 - r0_value) / r2 < R0_TOLERANCE and SLOPE_LOW <= slope <= SLOPE_HIGH)

    first, second = through_origin_ok(k, r0), through_origin_ok(k_prime, r0_prime)
    out["origin_fit_ok"] = None if first is None and second is None else bool(first or second)
    out["R0_2_difference"] = None if r0 is None or r0_prime is None else float(abs(r0 - r0_prime))
    out["R0_2_difference_ok"] = None if out["R0_2_difference"] is None \
        else bool(out["R0_2_difference"] < R0_DIFFERENCE)
    tests = [out["q2_above_0.5"], out["R2_above_0.6"], out["origin_fit_ok"], out["R0_2_difference_ok"]]
    out["predictive"] = None if any(t is None for t in tests) else bool(all(tests))
    out["failed"] = [name for name, key in (("q2 > 0.5", "q2_above_0.5"), ("R2 > 0.6", "R2_above_0.6"),
                                            ("regression through the origin", "origin_fit_ok"),
                                            ("|R0_2 - R0_2'| < 0.3", "R0_2_difference_ok"))
                     if out[key] is False]
    # Chirico & Gramatica's stricter, inter-comparable set, reported beside the one above rather than instead of it.
    out |= q2_external(observed, predicted, train_observed)
    out["CCC"], out["r2m"] = ccc(observed, predicted), r2m(observed, predicted)
    for key, floor in (("Q2F1", Q2F_MIN), ("Q2F2", Q2F_MIN), ("Q2F3", Q2F_MIN), ("CCC", CCC_MIN), ("r2m", R2M_MIN)):
        out[f"{key}_above_{floor:g}"] = None if out[key] is None else bool(out[key] > floor)
    strict = [out[f"{k}_above_{f:g}"] for k, f in (("Q2F1", Q2F_MIN), ("Q2F2", Q2F_MIN), ("Q2F3", Q2F_MIN),
                                                   ("CCC", CCC_MIN), ("r2m", R2M_MIN))]
    got = [t for t in strict if t is not None]
    out["predictive_strict"] = bool(got and all(got))
    return out


def endpoint_quality(observed, measurement_sd=None):
    """Whether the endpoint itself can carry a model, by the requirements of the 2010 review (section 2.2).

    The total range of a continuous endpoint should be at least ACTIVITY_RANGE_MULTIPLE times the experimental
    error, and no gap between two consecutive values, sorted by value, should exceed MAX_ACTIVITY_GAP of the range.
    A dataset that fails the first is being modelled inside its own noise; one that fails the second is two
    populations with empty space between them, and a model fitted across the gap is interpolating nothing.
    """
    y = np.asarray(observed, dtype=np.float64).ravel()
    y = y[np.isfinite(y)]
    out = {"n": int(len(y))}
    if len(y) < 3:
        return out | {"range": None, "largest_gap_fraction": None}
    span = float(y.max() - y.min())
    ordered = np.sort(y)
    gap = float(np.max(np.diff(ordered))) if len(ordered) > 1 else 0.0
    out |= {"low": float(y.min()), "high": float(y.max()), "range": span,
            "largest_gap": gap, "largest_gap_fraction": float(gap / span) if span > 0 else None,
            "no_large_gap": bool(span > 0 and gap / span <= MAX_ACTIVITY_GAP)}
    if measurement_sd is not None and np.isfinite(measurement_sd) and measurement_sd > 0:
        out |= {"measurement_sd": float(measurement_sd),
                "range_over_error": float(span / measurement_sd),
                "range_above_5x_error": bool(span > ACTIVITY_RANGE_MULTIPLE * float(measurement_sd))}
    return out


def dataset_size(n_train, n_validation, n_test):
    """Whether each split is large enough to do its job (section 2.2: at least 20 train, about 10 in each held set).

    Reported, never enforced: this build fits a model per LC method, and a method with few compounds is still worth
    fitting as long as the reader is told which ones rest on too little data.
    """
    return {"train": int(n_train), "validation": int(n_validation), "test": int(n_test),
            "train_above_20": bool(n_train >= MIN_TRAIN_ROWS),
            "validation_above_10": bool(n_validation >= MIN_HELD_ROWS),
            "test_above_10": bool(n_test >= MIN_HELD_ROWS),
            "enough": bool(n_train >= MIN_TRAIN_ROWS and n_validation >= MIN_HELD_ROWS
                           and n_test >= MIN_HELD_ROWS)}


def leave_one_cluster_out(fit_predict, x, y, clusters, min_train=MIN_TRAIN_ROWS):
    """Q2 when a whole cluster is held out of training: extrapolation, where the usual folds measure interpolation.

    Every cross-validation scheme in this build holds out compound groups that are scattered through the chemical
    space, so each held-out compound still has near neighbours in the training set and the model interpolates to
    it. That is the right measure of the error to expect on a compound like the ones already measured, and it is
    the wrong measure of whether the relationship is chemistry or bookkeeping. Holding out an entire cluster asks
    the harder question: does what the model learned on the other regions transfer to a region it has never seen.

    Gramatica's warning is the reason to care - a model can fit well because a few high-leverage compounds forced
    the descriptor selection around them, and such a model collapses the moment it has to leave their neighbourhood.
    A nonlinear model that matches a linear one on stratified folds and falls far behind it under LOCO is
    memorising regions rather than learning a mechanism.

    fit_predict(x_fit, y_fit, x_held) -> predictions. The features are whatever the caller fixed, so that LOCO and
    the stratified folds differ in how the folds are formed and in nothing else. Clusters with fewer than
    min_train rows left to train on are skipped, and how many were skipped is reported.
    """
    y = np.asarray(y, dtype=np.float64)
    clusters = np.asarray(clusters)
    labels = np.unique(clusters)
    predicted = np.full(len(y), np.nan)
    per_cluster, skipped = {}, []
    for c in labels:
        held = np.flatnonzero(clusters == c)
        fit = np.flatnonzero(clusters != c)
        if len(fit) < min_train or len(held) == 0 or np.allclose(y[fit], y[fit][0]):
            skipped.append(str(c))
            continue
        predicted[held] = np.asarray(fit_predict(x[fit], y[fit], x[held]), dtype=np.float64).ravel()
        residual = y[held] - predicted[held]
        per_cluster[str(c)] = {"n": int(len(held)),
                               "RMSE": float(np.sqrt(np.mean(residual ** 2))),
                               "MAE": float(np.mean(np.abs(residual)))}
    done = np.isfinite(predicted)
    out = {"clusters": int(len(labels)), "clusters_scored": len(per_cluster), "skipped": skipped,
           "rows": int(done.sum()), "by_cluster": per_cluster,
           "q2_loco": q2(y[done], predicted[done]) if done.any() else None}
    if done.any():
        out["RMSE"] = float(np.sqrt(np.mean((y[done] - predicted[done]) ** 2)))
    return out


def friedman(scores, lower_is_better=True):
    """Whether the algorithms really differ, across the methods they were all fitted on (Kumari 2023, Demsar 2006).

    scores: {algorithm: [one score per method]}, every list the same length and aligned by method. The algorithms
    are ranked within each method, best 1, ties sharing the average rank; the test asks whether the average ranks
    differ by more than chance. Reported with the Iman-Davenport correction, which is less conservative than
    Friedman's chi-square on the small number of methods this build has.

    Without it, "SVR won on 5 of 8 methods" is a tally, not a result.
    """
    names = [n for n, v in scores.items() if v]
    if len(names) < 2:
        return {"algorithms": names, "reason": "fewer than 2 algorithms"}
    table = np.array([[np.nan if v is None else float(v) for v in scores[n]] for n in names], dtype=np.float64)
    usable = np.all(np.isfinite(table), axis=0)
    table = table[:, usable]
    n_sets, n_algorithms = table.shape[1], len(names)
    if n_sets < 2:
        return {"algorithms": names, "n_methods": int(n_sets), "reason": "fewer than 2 methods scored by all"}
    ranks = np.empty_like(table)
    for j in range(n_sets):                      # rank within one method, average ranks for ties
        column = table[:, j] if lower_is_better else -table[:, j]
        order = np.argsort(column, kind="stable")
        plain = np.empty(n_algorithms)
        plain[order] = np.arange(1, n_algorithms + 1)
        for value in np.unique(column):
            tied = column == value
            if tied.sum() > 1:
                plain[tied] = plain[tied].mean()
        ranks[:, j] = plain
    average = ranks.mean(axis=1)
    chi_square = (12 * n_sets / (n_algorithms * (n_algorithms + 1))
                  * float(np.sum(average ** 2) - n_algorithms * (n_algorithms + 1) ** 2 / 4))
    out = {"algorithms": names, "n_methods": int(n_sets),
           "average_rank": {n: float(r) for n, r in zip(names, average)},
           "best_by_rank": names[int(np.argmin(average))], "chi_square": float(chi_square),
           "df": int(n_algorithms - 1)}
    bottom = n_sets * (n_algorithms - 1) - chi_square
    if bottom > 0 and n_sets > 1:
        f = (n_sets - 1) * chi_square / bottom
        out |= {"iman_davenport_F": float(f), "df1": int(n_algorithms - 1),
                "df2": int((n_algorithms - 1) * (n_sets - 1))}
        try:
            from scipy.stats import f as f_distribution
            out["p_value"] = float(f_distribution.sf(f, out["df1"], out["df2"]))
            out["differ"] = bool(out["p_value"] < 0.05)
        except Exception:                       # scipy absent: the ranks and the statistic still stand
            pass
    return out


def grouped_folds(groups, n_folds):
    """[(fit rows, held rows)] of a grouped split, built here so a real and a permuted run see the same folds."""
    groups = np.asarray(groups)
    unique = np.unique(groups)
    n_folds = int(min(len(unique), n_folds))
    if n_folds < 2:
        return []
    # Groups are dealt round-robin from the largest down, which keeps the folds close in size without sklearn's
    # object overhead and is deterministic for a given group ordering.
    order = sorted(unique, key=lambda g: (-int(np.sum(groups == g)), g))
    fold_of = {g: i % n_folds for i, g in enumerate(order)}
    which = np.array([fold_of[g] for g in groups])
    return [(np.flatnonzero(which != f), np.flatnonzero(which == f)) for f in range(n_folds)]


def y_randomization(fit_predict, x, y, groups, runs=Y_RANDOM_RUNS, n_folds=Y_RANDOM_FOLDS, seed=SEED):
    """q2 of the real labels and of `runs` label permutations, every run under the same grouped folds.

    fit_predict(x_fit, y_fit, x_held) -> predictions for the held rows. It must repeat the whole procedure the real
    model uses, feature selection included: a scrambled run that is handed the real model's features has already been
    told something about the labels.

    `separated` is the verdict Tropsha's examples report: every permuted q2 came out below the real one.
    """
    folds = grouped_folds(groups, n_folds)
    if not folds:
        return {"runs": 0, "reason": "fewer than 2 compound groups"}

    def run(labels):
        predicted = np.full(len(labels), np.nan)
        for fit, held in folds:
            predicted[held] = np.asarray(fit_predict(x[fit], labels[fit], x[held]), dtype=np.float64).ravel()
        return q2(labels, predicted)

    y = np.asarray(y, dtype=np.float64)
    real = run(y)
    rng = np.random.default_rng(seed)
    scrambled = [run(rng.permutation(y)) for _ in range(runs)]
    got = [v for v in scrambled if v is not None]
    out = {"runs": int(runs), "folds": len(folds), "q2": real, "scrambled_q2": scrambled,
           "scrambled_mean": float(np.mean(got)) if got else None,
           "scrambled_max": float(np.max(got)) if got else None}
    out["separated"] = bool(real is not None and got and real > max(got))
    return out
