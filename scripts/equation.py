"""The explicit equation: a sparse quadratic response surface, and a complexity count for every algorithm.

Why this module exists. Two of the five OECD principles ask for something none of MLR-on-principal-components, PLSR,
SVR, RF or GBM can give on its own:

  Principle 2, an unambiguous algorithm. A random forest is reproducible but it is not transparent: nobody can read
      300 trees, and nobody outside this build can apply them without the pickled object. A principal-component MLR
      is a formula, but in the components, not in the descriptors - the coefficients belong to directions, not to
      properties.
  Principle 5, a mechanistic interpretation if possible. Tropsha (Mol. Inf. 2010, 29, 476-488) and Gramatica
      (Int. J. QSPR 2020, 5(3), 61-97) both make the same point about parsimony: of two models that predict equally
      well, the one with fewer terms is preferred, because its terms can be argued about. Gramatica is blunter - a
      model nobody can interpret is a model nobody can challenge.

So this module fits the model a chromatographer can type into a spreadsheet:

    y = b0 + sum(b_i z_i) + sum(b_ii z_i^2) + sum(b_ij z_i z_j)

on the autoscaled descriptors z = (x - mean) / sd of the fitting rows. That is response surface methodology, the
same form used for the quadratic designs in the project's own process work, and it is the natural extension of the
linear-solvent-strength equation that retention modelling starts from: the linear terms are the solvent-strength
part, the squares bend it, the products are where two properties only matter together (a lipophilic base on a
residual-silanol column, for instance).

The term count is the problem. With p selected descriptors the expansion carries p linear, p square and p(p-1)/2
product terms - 152 of them at p = 16, against 74-175 train rows per method. Fitting all of them is how response
surfaces get a reputation for overfitting. Three things keep it honest:

  1. LASSO path (least-angle regression). Terms enter one at a time in order of how much they explain, and the path
     is cut at max_terms, which is a hyperparameter chosen by the same grouped cross-validation as every other
     algorithm's. The count is never chosen on validation or test rows.
  2. Relaxed refit. The surviving terms are refitted by ordinary least squares. LASSO coefficients are shrunk
     towards zero by the penalty, so quoting them as an equation would understate every effect; the penalty is used
     to choose the terms and then discarded (Meinshausen's relaxed LASSO, 2007).
  3. Hierarchy (weak heredity). A surface that contains z_i^2 or z_i z_j also contains z_i and z_j, whether the path
     chose them or not. Without this the equation can read "retention depends on log P squared but not on log P",
     which is an artefact of where the origin of the autoscaling happens to sit, not a mechanism. The repaired terms
     are counted and reported, so the fitted size is always stated rather than assumed equal to max_terms.

A fourth rule keeps the formula readable. The path adds one term per step whether or not the data support another
one, so whenever max_terms is larger than the surface needs, the final steps are spent on noise: on a test surface
with four real terms and max_terms = 6 the path spent its spare steps on a noise descriptor whose refitted
coefficient was 0.15% of the largest, and hierarchy then brought that descriptor's main effect in behind it. Terms
below NEGLIGIBLE of the largest effect are therefore dropped and the rest refitted. The floor is applied to the
refitted coefficients rather than to the path's, because the path shrinks its newest terms towards zero and so
overstates them relative to what the equation will actually print (that noise term stood at 1.6% along the path and
at 0.15% after the refit). Hierarchy outranks the floor: a linear term that a surviving square or product needs is
never dropped for being small. Cross-validation would mostly see through such terms anyway - they change the error
in the fourth decimal - but they would still be printed, and a formula carrying terms its own author would not
defend is not an interpretable model.

The equation is reported on autoscaled descriptors and in the real units of the response. Autoscaled, because then
the size of a coefficient is the size of an effect and the terms can be ranked against each other; in real response
units, because the number a user wants out is a retention or a fraction unbound, not a z-score. Everything needed to
apply it by hand - the mean and sd of every descriptor it uses - is reported with it.

complexity() is the other half of the module: the free-parameter count of a fitted model of any of the families, for
the complexity-against-error front. Across families the counts are not on one scale (a support vector is not a leaf
is not a coefficient), so each count is returned with the name of what was counted and the front is read as an
order of magnitude, not as a ranking of equals. Within a family - and for the equation against the linear models,
where both count coefficients - it is a straight comparison.
"""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import lars_path

MAX_PRODUCT_FEATURES = 20   # products are offered for at most this many base descriptors, the strongest first
MIN_ROWS = 4                # below this the equation is the mean of the fitting rows
TERM_FLOOR = 1e-12          # a coefficient smaller than this is reported as absent
NEGLIGIBLE = 0.01           # the path's own coefficient, against its largest: below this the term is not a term


def _scale(x):
    centre = x.mean(axis=0)
    spread = x.std(axis=0)
    spread = np.where(spread > 0, spread, 1.0)
    return centre, spread


class Equation(BaseEstimator, RegressorMixin):
    """Sparse quadratic response surface on autoscaled descriptors: LASSO path, hierarchy repair, relaxed refit.

    max_terms   how many terms the LASSO path may add before it is cut (hierarchy may add a few more).
    squares     include z_i^2.
    products    include z_i z_j for i < j.

    After fitting: terms_ is a list of (i, j) with j = None for a linear term and j = i for a square; coef_ holds
    one coefficient per term and intercept_ the constant, both in the real units of the response.
    """

    def __init__(self, max_terms=8, squares=True, products=True):
        self.max_terms = max_terms
        self.squares = squares
        self.products = products

    def _candidates(self, x, y):
        """[(i, j)] offered to the path: every linear term, then squares and products of the strongest features."""
        n_features = x.shape[1]
        terms = [(i, None) for i in range(n_features)]
        if not (self.squares or self.products):
            return terms
        # Which base features get a curved or a joint term, when there are too many to offer them all. Ranked by
        # |correlation| with the response of the fitting rows only, so this sees nothing held out.
        spread = x.std(axis=0)
        strength = np.zeros(n_features)
        usable = spread > 0
        if usable.any() and y.std() > 0:
            centred = x[:, usable] - x[:, usable].mean(axis=0)
            strength[usable] = np.abs(centred.T @ (y - y.mean())) / (len(y) * spread[usable] * y.std())
        order = [i for i in np.argsort(-strength) if usable[i]][:MAX_PRODUCT_FEATURES]
        if self.squares:
            terms += [(i, i) for i in order]
        if self.products:
            # The pair is stored in feature order, not in strength order, so a product is always named the same way.
            terms += [(min(i, j), max(i, j)) for a, i in enumerate(order) for j in order[a + 1:]]
        return terms

    @staticmethod
    def _design(z, terms):
        columns = [z[:, i] if j is None else z[:, i] * z[:, j] for i, j in terms]
        return np.column_stack(columns) if columns else np.zeros((len(z), 0))

    @staticmethod
    def _with_parents(terms, chosen):
        """Weak heredity: every square and product brings its own linear terms in with it."""
        keep = {terms[k] for k in chosen}
        for i, j in list(keep):
            if j is not None:
                keep.add((i, None))
                keep.add((j, None))
        return sorted(keep, key=lambda t: (t[1] is not None, t[0], -1 if t[1] is None else t[1]))

    def fit(self, x, y):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        self.centre_, self.spread_ = _scale(x)
        self.n_features_in_ = x.shape[1]
        self.terms_ = []
        self.coef_ = np.zeros(0)
        self.intercept_ = float(y.mean()) if len(y) else 0.0
        self.path_terms_ = 0
        self.hierarchy_terms_ = 0
        self.dropped_terms_ = 0
        if len(y) < MIN_ROWS or x.shape[1] == 0 or y.std() == 0:
            return self                      # nothing defensible to fit: the equation is the mean

        z = (x - self.centre_) / self.spread_
        candidates = self._candidates(x, y)
        design = self._design(z, candidates)
        usable = design.std(axis=0) > 0
        candidates = [t for t, u in zip(candidates, usable) if u]
        design = design[:, usable]
        if not candidates:
            return self

        # Room for an ordinary least squares refit afterwards: terms + intercept must stay below the rows.
        room = max(1, min(int(self.max_terms), len(y) - 2, design.shape[1]))
        _, _, path = lars_path(design, y - y.mean(), method="lasso", max_iter=room)
        size = np.abs(path[:, -1])
        chosen = list(np.flatnonzero(size > TERM_FLOOR))
        if len(chosen) > room:               # the path can hold more than it added; keep the largest
            chosen = list(np.argsort(-size)[:room])
        self.path_terms_ = len(chosen)
        if not chosen:
            return self

        # Relaxed refit: the penalty chose the terms, it does not shrink what is reported. Then the negligible
        # terms the path had spare steps for are dropped and the rest refitted, at most twice.
        terms = self._with_parents(candidates, chosen)
        self.hierarchy_terms_ = len(terms) - len(chosen)
        fitted = len(terms)
        intercept, coef = self._least_squares(z, y, terms)
        for _ in range(2):
            kept = self._prune(terms, coef)
            if kept == terms or not kept:
                break
            terms = kept
            intercept, coef = self._least_squares(z, y, terms)
        self.dropped_terms_ = fitted - len(terms)
        self.terms_, self.intercept_, self.coef_ = terms, float(intercept), coef
        return self

    def _least_squares(self, z, y, terms):
        design = np.column_stack([np.ones(len(z)), self._design(z, terms)])
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        return coef[0], coef[1:]

    @staticmethod
    def _prune(terms, coef):
        """Terms worth keeping: above NEGLIGIBLE of the largest effect, or a parent of one that is.

        The floor is applied to the refitted coefficients, which are the ones printed in the equation, and never to
        a linear term that a surviving square or product needs: hierarchy outranks the floor, so a pure interaction
        keeps its main effects however small they are.
        """
        biggest = np.abs(coef).max() if len(coef) else 0.0
        if biggest <= 0:
            return terms
        small = {t for t, c in zip(terms, coef) if abs(c) < NEGLIGIBLE * biggest}
        parents = set()
        for i, j in terms:
            if j is not None and (i, j) not in small:
                parents |= {(i, None), (j, None)}
        return [t for t in terms if t not in small or t in parents]

    def predict(self, x):
        x = np.asarray(x, dtype=np.float64)
        if not self.terms_:
            return np.full(len(x), self.intercept_)
        z = (x - self.centre_) / self.spread_
        return self.intercept_ + self._design(z, self.terms_) @ self.coef_

    # --- reporting -------------------------------------------------------------------------------------------
    def term_names(self, names=None):
        """Readable name of every fitted term, in the order of coef_."""
        def one(i):
            return names[i] if names is not None else f"x{i + 1}"
        out = []
        for i, j in self.terms_:
            if j is None:
                out.append(one(i))
            elif i == j:
                out.append(f"{one(i)}^2")
            else:
                out.append(f"{one(i)} x {one(j)}")
        return out

    def coefficients(self, names=None):
        """[{term, coefficient, kind, features, mean, sd}], largest effect first; autoscaled descriptors."""
        out = []
        for (i, j), name, value in zip(self.terms_, self.term_names(names), self.coef_):
            kind = "linear" if j is None else ("square" if i == j else "product")
            used = [i] if j is None else sorted({i, j})
            out.append({"term": name, "coefficient": float(value), "kind": kind,
                        "scaling": [{"feature": names[k] if names is not None else f"x{k + 1}",
                                     "mean": float(self.centre_[k]), "sd": float(self.spread_[k])} for k in used]})
        return sorted(out, key=lambda d: -abs(d["coefficient"]))

    def formula(self, names=None, digits=4):
        """The equation as one line, on autoscaled descriptors z = (x - mean) / sd, in response units."""
        parts = [f"{self.intercept_:.{digits}g}"]
        for name, value in zip(self.term_names(names), self.coef_):
            if abs(value) < TERM_FLOOR:
                continue
            parts.append(f"{'-' if value < 0 else '+'} {abs(value):.{digits}g}*{name}")
        return "y = " + " ".join(parts)

    def report(self, names=None):
        """Everything the equation needs to be applied and judged, for results.json."""
        counts = {k: sum(1 for c in self.coefficients() if c["kind"] == k)
                  for k in ("linear", "square", "product")}
        return {"formula": self.formula(names), "intercept": float(self.intercept_),
                "terms": self.coefficients(names), "n_terms": len(self.terms_),
                "terms_by_kind": counts, "terms_from_path": int(self.path_terms_),
                "terms_added_for_hierarchy": int(self.hierarchy_terms_),
                "terms_dropped_as_negligible": int(self.dropped_terms_),
                "max_terms": int(self.max_terms),
                "scaled": "coefficients are for autoscaled descriptors z = (x - mean) / sd; the mean and sd of "
                          "every descriptor used are given with its terms; the response is in its own units"}


def _inner(model):
    """The estimator inside the project's TransformedTargetRegressor(Pipeline(...)) wrapper."""
    est = getattr(model, "regressor_", model)
    steps = getattr(est, "named_steps", None)
    return steps["model"] if steps and "model" in steps else est


def _pcs(model):
    est = getattr(model, "regressor_", model)
    steps = getattr(est, "named_steps", None)
    return getattr(steps["pcs"], "k_", None) if steps and "pcs" in steps else None


def complexity(model, name):
    """{free_parameters, counts} of a fitted model: what the complexity-against-error front is drawn against.

    The count is the number of quantities fitted from the data that the model needs in order to predict. What that
    means differs by family, so `counts` names it; see the module docstring.
    """
    if name == "Consensus":      # not a fitted model, so it is answered before the model is looked at
        return {"free_parameters": None, "counts": "the mean of the other algorithms; not a fitted model"}
    if model is None:
        return None
    est = _inner(model)
    try:
        if name == "Symbolic Regression":
            return {"free_parameters": int(len(getattr(est, "terms_", [])) + 1),
                    "counts": "equation terms, with the intercept"}
        if name == "MLR":
            k = _pcs(model)
            return {"free_parameters": int(k + 1) if k else None,
                    "counts": "principal components, with the intercept"}
        if name == "PLSR":
            return {"free_parameters": int(est.n_components) + 1, "counts": "PLS components, with the intercept"}
        if name == "SVR":
            return {"free_parameters": int(len(est.support_)) + 1, "counts": "support vectors, with the bias"}
        if name == "RF":
            return {"free_parameters": int(sum(t.tree_.n_leaves for t in est.estimators_)),
                    "counts": "leaves over every tree"}
        if name == "GBM":
            leaves = sum(p.get_n_leaf_nodes() for stage in est._predictors for p in stage)
            return {"free_parameters": int(leaves), "counts": "leaves over every boosting stage"}
        if name == "Window":
            return {"free_parameters": int(sum(int(p.numel()) for p in est.net_.parameters())),
                    "counts": "network weights and biases, both outputs together"}
    except Exception as exc:# a complexity count is never worth failing a run for
        return {"free_parameters": None, "counts": f"not counted ({type(exc).__name__})"}
    return None
