"""Applicability domain: the region of descriptor space where a model may be used, and where it may not.

OECD principle 3 of the five adopted in Paris in November 2004 - a defined endpoint, an unambiguous algorithm, a
defined domain of applicability, appropriate measures of goodness-of-fit, robustness and predictivity, and a
mechanistic interpretation where possible. Tropsha (Mol. Inf. 2010, 29, 476-488, section 2.5) is blunt about why it
matters: "In the absence of the applicability domain restriction, each model can formally predict the activity of any
compound, even with a completely different structure from those included in the training set", and the absence of one
"would lead to the unjustified extrapolation of the model in the chemistry space and, as a result, a high likelihood
of inaccurate predictions". In the aquatic-toxicity comparison he reports, the models with no declared domain were
exactly the ones whose accuracy collapsed on the second external set.

Two tests, both measured on the train rows of the model being asked:

  Leverage (the Williams plot).  h = x (Xt X)^-1 xt from the train design matrix, with the warning leverage
                                 h* = 3(p + 1) / n: above it a compound sits far enough from the train centroid that
                                 its prediction is an extrapolation of the fitted surface rather than an
                                 interpolation. Plotted against the standardized residual, this is the Williams plot:
                                 the rectangle h <= h*, |residual| <= 3 is the domain, and the four regions outside
                                 it say different things. High leverage with a small residual is a compound the model
                                 extrapolates to but still fits - influential, not wrong. A large residual at low
                                 leverage is a response outlier: an activity cliff in Maggiora's sense, where a small
                                 structural change moved the endpoint a long way, which is where this field's
                                 predictions genuinely fail.
  Neighbour distance.            Tropsha's own definition, the one his group applies: for each train compound take
                                 the mean Euclidean distance to its k nearest neighbours in the model's descriptor
                                 space, and let <Dk> and sk be the mean and standard deviation of those. A compound
                                 is inside when its own mean distance to its k nearest train neighbours satisfies
                                 D <= <Dk> + Z sk, with Z = 0.5 by default. Leverage asks whether a compound is far
                                 from the centroid; this asks whether anything in the training set is near it,
                                 which is a different question and catches a compound sitting in a hole in the
                                 middle of the data. Z is the tunable parameter of his advice, so the coverage and
                                 the accuracy are reported across a range of it, not at one value.
  Descriptor range.              Every selected feature inside the interval the train rows spanned. Cruder than
                                 leverage and not a substitute for it - a compound can be inside every one-dimensional
                                 range and still be nowhere near any train compound - but it is the test that names
                                 the offending descriptor, which is what makes a refusal explainable.

A prediction outside the domain is not thrown away here; it is labelled, counted, and reported with its reason, and
the coverage is reported beside the accuracy. Tropsha's advice is to treat the domain as a tunable parameter: a tight
domain buys accuracy and loses coverage, a loose one does the reverse, and which you want depends on whether you are
picking ten compounds to synthesise or screening a library.

For a compound with no measured value - the prediction group, which is most of the compound list - the response half
of the domain cannot be tested at all: there is no residual to standardize. Gramatica's answer is the Insubria graph,
the Williams plot with the predicted value on the vertical axis in place of the residual, which asks the only
question that can still be asked of such a compound: is it structurally inside the training set, and does the value
the model gives it fall inside the range of values the model was trained on. insubria() returns both.
"""
import numpy as np

LEVERAGE_MULTIPLE = 3.0      # h* = 3 (p + 1) / n, the usual warning leverage
RESIDUAL_LIMIT = 3.0         # standardized residuals, the horizontal bounds of the Williams plot (Gramatica: 2.5-3)
RANGE_TOLERANCE = 0.0        # fraction of each train range allowed beyond its ends; 0 = the range exactly
NEIGHBOURS = 5               # k of the neighbour-distance domain
Z_CUTOFF = 0.5               # D <= <Dk> + Z sk; Tropsha's default
Z_RANGE = [0.5, 1.0, 2.0, 3.0, 5.0]   # the trade-off curve: how coverage and accuracy move as the domain loosens
INSIDE = "inside the domain"
HIGH_LEVERAGE = "extrapolated: leverage above h*"
RESPONSE_OUTLIER = "response outlier: standardized residual beyond 3"
BOTH = "extrapolated and a response outlier"
OUT_OF_RANGE = "outside the train range of at least one feature"
FAR_FROM_TRAIN = "no near neighbour in the training set"
OUT_OF_RESPONSE_RANGE = "predicted outside the range of the train endpoint"


def h_star(n_rows, n_features):
    """The warning leverage, 3 (p + 1) / n: capped at 1, which is the largest a leverage can be."""
    if n_rows <= 0:
        return None
    return float(min(1.0, LEVERAGE_MULTIPLE * (n_features + 1) / n_rows))


class Domain:
    """One model's applicability domain, fitted on the rows it was trained on.

    train_x is the selected feature matrix of the train rows, in the same column order every later row will use.
    train_residual, when given, sets the scale of the standardized residuals; without it the residuals read None and
    only the leverage half of the Williams plot is available.
    """

    def __init__(self, train_x, train_residual=None, train_y=None):
        x = np.asarray(train_x, dtype=np.float64)
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        self.n_rows, self.n_features = x.shape
        self.h_star = h_star(self.n_rows, self.n_features)
        design = np.hstack([np.ones((self.n_rows, 1)), x])        # the intercept belongs in the hat matrix
        # Pseudo-inverse of the Gram matrix: the selected features are pruned for collinearity, not orthogonal, so a
        # plain inverse can still be singular on a method with few rows. The pseudo-inverse gives the leverage of the
        # subspace the train rows actually span, which is the quantity wanted.
        self.gram_inverse = np.linalg.pinv(design.T @ design)
        self.low = x.min(axis=0)
        self.high = x.max(axis=0)
        pad = RANGE_TOLERANCE * (self.high - self.low)
        self.low, self.high = self.low - pad, self.high + pad
        self.residual_scale = None
        if train_residual is not None:
            residual = np.asarray(train_residual, dtype=np.float64).ravel()
            residual = residual[np.isfinite(residual)]
            degrees = max(1, len(residual) - self.n_features - 1)
            scale = float(np.sqrt(float(residual @ residual) / degrees))
            self.residual_scale = scale if scale > 0 else None
        self.response_range = None
        if train_y is not None:
            y = np.asarray(train_y, dtype=np.float64).ravel()
            y = y[np.isfinite(y)]
            if len(y):
                self.response_range = (float(y.min()), float(y.max()))
        # Neighbour distances, standardized so that one wide-ranging feature does not become the whole metric.
        self.centre, spread = x.mean(axis=0), x.std(axis=0)
        spread[spread == 0] = 1.0
        self.spread = spread
        self.train_z = (x - self.centre) / spread
        own = self._neighbour_distance(self.train_z, exclude_self=True)
        self.distance_mean = float(np.mean(own)) if len(own) else None
        self.distance_sd = float(np.std(own)) if len(own) else None

    def _neighbour_distance(self, z, exclude_self=False):
        """Mean Euclidean distance from each row to its NEIGHBOURS nearest train rows, in standardized space."""
        if self.n_rows < 2:
            return np.zeros(len(z))
        k = min(NEIGHBOURS, self.n_rows - 1 if exclude_self else self.n_rows)
        gap = z[:, None, :] - self.train_z[None, :, :] if len(z) * self.n_rows <= 4_000_000 else None
        if gap is not None:
            distance = np.sqrt(np.einsum("ijk,ijk->ij", gap, gap))
        else:                                   # too large to hold at once: one block of rows at a time
            distance = np.empty((len(z), self.n_rows))
            step = max(1, 4_000_000 // max(1, self.n_rows))
            for start in range(0, len(z), step):
                block = z[start:start + step, None, :] - self.train_z[None, :, :]
                distance[start:start + step] = np.sqrt(np.einsum("ijk,ijk->ij", block, block))
        if exclude_self:
            np.fill_diagonal(distance, np.inf)
        nearest = np.partition(distance, k - 1, axis=1)[:, :k]
        return nearest.mean(axis=1)

    def neighbour_distance(self, x):
        """D of every row: its mean distance to the k nearest training compounds."""
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        return self._neighbour_distance((x - self.centre) / self.spread)

    def distance_cutoff(self, z=Z_CUTOFF):
        """<Dk> + Z sk, the threshold a compound's neighbour distance must not exceed."""
        if self.distance_mean is None or self.distance_sd is None:
            return None
        return float(self.distance_mean + z * self.distance_sd)

    def leverage(self, x):
        """h of every row: how far it sits from the train centroid in the metric of the train design matrix."""
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        design = np.hstack([np.ones((len(x), 1)), x])
        return np.einsum("ij,jk,ik->i", design, self.gram_inverse, design)

    def standardized_residual(self, observed, predicted):
        """Residuals in units of the train residual spread; NaN where there is nothing to compare against."""
        observed = np.asarray(observed, dtype=np.float64).ravel()
        predicted = np.asarray(predicted, dtype=np.float64).ravel()
        if self.residual_scale is None:
            return np.full(len(observed), np.nan)
        return (observed - predicted) / self.residual_scale

    def out_of_range(self, x):
        """How many selected features of each row fall outside the interval the train rows spanned."""
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        return ((x < self.low) | (x > self.high)).sum(axis=1)

    def offending_features(self, x, names):
        """The features that put each row outside the train range, for the rows that have any."""
        x = np.asarray(x, dtype=np.float64)
        beyond = (x < self.low) | (x > self.high)
        return [[names[j] for j in np.flatnonzero(row)] for row in beyond]

    def verdict(self, h, standardized=None, outside=None, distance=None, z=Z_CUTOFF):
        """One phrase per row: inside the domain, or the first way it left it.

        The two structural tests come first because they say the prediction is an extrapolation; the response test
        says the model got this compound wrong, which is a different claim and only available where there is a
        measurement; the range test is reported last because it is the crudest.
        """
        h = np.asarray(h, dtype=np.float64)
        high = h > (self.h_star if self.h_star is not None else np.inf)
        if standardized is None:
            far = np.zeros(len(h), dtype=bool)
        else:
            standardized = np.asarray(standardized, dtype=np.float64)
            far = np.isfinite(standardized) & (np.abs(standardized) > RESIDUAL_LIMIT)
        out = np.where(high & far, BOTH, np.where(high, HIGH_LEVERAGE, np.where(far, RESPONSE_OUTLIER, INSIDE)))
        cutoff = self.distance_cutoff(z)
        if distance is not None and cutoff is not None:
            lonely = np.asarray(distance, dtype=np.float64) > cutoff
            out = np.where((out == INSIDE) & lonely, FAR_FROM_TRAIN, out)
        if outside is not None:
            out = np.where((out == INSIDE) & (np.asarray(outside) > 0), OUT_OF_RANGE, out)
        return out

    def insubria(self, predicted, h):
        """Gramatica's graph for compounds with no measured value: the predicted value against the leverage.

        Returns the verdict of the only two tests available without a measurement - inside the structural domain,
        and predicting inside the range of values the model was trained on.
        """
        predicted = np.asarray(predicted, dtype=np.float64).ravel()
        h = np.asarray(h, dtype=np.float64).ravel()
        out = np.where(h > (self.h_star if self.h_star is not None else np.inf), HIGH_LEVERAGE, INSIDE)
        if self.response_range is not None:
            low, high = self.response_range
            beyond = np.isfinite(predicted) & ((predicted < low) | (predicted > high))
            out = np.where((out == INSIDE) & beyond, OUT_OF_RESPONSE_RANGE, out)
        return out

    def describe(self, names=None):
        """The domain itself, for the report: its bounds and the interval of each feature."""
        out = {"train_rows": int(self.n_rows), "n_features": int(self.n_features), "h_star": self.h_star,
               "residual_limit": RESIDUAL_LIMIT, "residual_scale": self.residual_scale,
               "neighbours": NEIGHBOURS, "z_cutoff": Z_CUTOFF,
               "distance_mean": self.distance_mean, "distance_sd": self.distance_sd,
               "distance_cutoff": self.distance_cutoff(),
               "response_range": list(self.response_range) if self.response_range else None,
               "definition": f"leverage h <= h* = {LEVERAGE_MULTIPLE:g}(p + 1)/n; |standardized residual| <= "
                             f"{RESIDUAL_LIMIT:g}; mean distance to the {NEIGHBOURS} nearest train compounds "
                             f"<= <Dk> + {Z_CUTOFF:g} sk; and every feature inside its train range"}
        if names is not None:
            out["range"] = {n: [float(lo), float(hi)] for n, lo, hi in zip(names, self.low, self.high)}
        return out

    def trade_off(self, h, distance, observed=None, predicted=None, standardized=None, outside=None):
        """How coverage and accuracy move as Z loosens the domain - the tunable parameter, measured.

        Tropsha's point is that the size of the domain is a choice, not a property of the model: a tight domain
        buys accuracy and loses coverage. This is that curve, so the choice can be made on evidence.
        """
        curve = []
        for z in Z_RANGE:
            verdicts = self.verdict(h, standardized, outside, distance, z=z)
            point = {"z": z, "cutoff": self.distance_cutoff(z), **coverage(verdicts)}
            if observed is not None and predicted is not None:
                point["accuracy"] = accuracy_inside(observed, predicted, verdicts)
            curve.append(point)
        return curve


def coverage(verdicts):
    """What share of these rows the domain covers, and the count of each way the rest left it."""
    verdicts = np.asarray(verdicts).astype(str)   # a row of a model that was not fitted carries no verdict
    if len(verdicts) == 0:
        return {"n": 0, "inside": 0, "fraction_inside": None, "by_reason": {}}
    inside = int(np.sum(verdicts == INSIDE))
    reasons = {str(v): int(np.sum(verdicts == v)) for v in np.unique(verdicts) if v != INSIDE}
    return {"n": int(len(verdicts)), "inside": inside, "fraction_inside": float(inside / len(verdicts)),
            "by_reason": reasons}


def accuracy_inside(observed, predicted, verdicts):
    """RMSE of the rows the domain covers against the rows it does not - the coverage/accuracy trade-off, measured."""
    observed = np.asarray(observed, dtype=np.float64).ravel()
    predicted = np.asarray(predicted, dtype=np.float64).ravel()
    verdicts = np.asarray(verdicts).astype(str)
    usable = np.isfinite(observed) & np.isfinite(predicted)
    out = {}
    for name, keep in (("inside", usable & (verdicts == INSIDE)), ("outside", usable & (verdicts != INSIDE))):
        out[name] = {"n": int(keep.sum()),
                     "RMSE": float(np.sqrt(np.mean((observed[keep] - predicted[keep]) ** 2))) if keep.any() else None}
    return out
