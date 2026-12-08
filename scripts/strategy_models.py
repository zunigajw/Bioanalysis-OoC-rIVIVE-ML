"""Every clustering strategy scored on both endpoints: local models inside its clusters, on the same held-out rows.

What this answers. The cluster designs have been compared on silhouettes and on how much they agree with each
other, and that comparison cannot say whether a model built inside one of them predicts anything better. This
stage asks the endpoint instead. For each strategy of each space (cluster_designs.py), with the number of clusters
that strategy's own technique chose, every algorithm is fitted inside every cluster on that cluster's train rows
alone - its own feature selection, its own cross-validated settings - the best by cross-validated RMSE is kept, and
the cluster's validation and test rows are scored with it. The last strategy of every space is the direct one: no
clustering, one model on the whole space. That is the global model the clustered strategies have to beat, and it is
fitted once per space and endpoint and used both as the direct strategy's own score and as the line every other
strategy is measured against. So each clustered strategy carries two numbers: what its clusters did locally, and
what ignoring them did on the same rows. A strategy whose local models beat the global one is organising the
compounds in a way the endpoint responds to; one that does not is a picture.

Posterior-weighted predictions. The design of a manifold space is a Gaussian mixture, and a mixture gives every
compound a membership in every cluster, not one label. Where the design's clusters have local models, a second
score is added: each row's prediction is the sum of the local models' predictions weighted by the row's posterior
membership in their clusters, renormalized over the clusters that have a model. A compound on a boundary is then
predicted by both neighbouring models in proportion to how much it belongs to each, instead of by whichever side of
the boundary it fell on; a row whose covered membership is below MIN_POSTERIOR keeps the pooled prediction.

What is held fixed, so the comparison is fair. Within a space every strategy is scored on the same held-out rows:
the split of that space's tensors, drawn once by fu_tensors.py and qsrr_tensors.py inside the design's clusters.
Changing the split per strategy would change the test compounds, and then two strategies' numbers would not be
about the strategies. Compounds a strategy leaves unassigned (HDBSCAN noise; a consensus disagreement) are never
in a local training set - that is the boundary cleaning - and are scored by the pooled model, so every test row is
still predicted and the strategy is not credited for the rows it declined.

Retention is pooled across the methods with a stationary-phase indicator and the method covariates, which carry
signal only once the methods are pooled (inside one method they are constants). A method alone has about 140 rows
and a cluster of one method 35, which is not a training set; pooled, a cluster holds a few hundred. Censored
injections (a normalized composition of 0 or 1) are already NaN in the target and are left out of every fit.

The algorithms, their grid and the feature selection are the endpoint models' own (models.py, selection.py): the
fraction unbound is scored with models.GRIDS and retention with models.GRIDS_QSRR, the same grids and the same 300
trees their own stages use. There is no smaller grid here. One used to exist, so that a few hundred local fits
would cost less, and it meant the design strategy was fitted on a narrow grid here and the full one in fu_model.py:
the same clustering carried two different numbers and only the weaker could be compared with the other strategies.

Input : output/cluster_designs.safetensors, output/clusters.safetensors (the mixture posteriors), output/fu_<set>
        and output/qsrr_<set>.safetensors for every set, the database (stationary phase per method)
Output: output/strategy_models.json, output/strategy_models.xlsx,
        "Figures/Chemometrics/01 Cluster design/<endpoint> - strategies on the endpoint.png"
Usage : python scripts/strategy_models.py <database.db>
        python scripts/strategy_models.py <database.db> --figures   (redraw the figures from strategy_models.json)
"""
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np   # noqa: E402
import pandas as pd   # noqa: E402
from chemometrics import SETS, STYLE, measured_only, shared_folder   # noqa: E402
from joblib import Parallel, delayed   # noqa: E402
from matplotlib.patches import Patch   # noqa: E402
from models import GRIDS, GRIDS_QSRR, N_TREES, SEED, WORKERS   # noqa: E402
from models import database, grid, make, predict, rmse, select_score   # noqa: E402
from safetensors import safe_open   # noqa: E402
from safetensors.numpy import load_file   # noqa: E402
from selection import choose_size, select   # noqa: E402
from sklearn.metrics import r2_score   # noqa: E402
from sklearn.model_selection import GroupKFold   # noqa: E402
from threadpoolctl import threadpool_limits   # noqa: E402

warnings.filterwarnings("ignore")
MIN_TRAIN = 40            # a cluster with fewer train rows is scored by the pooled model and reported as such
N_FOLDS = 5
ROW_HEIGHT = 0.63         # inches of panel per strategy in the comparison figure (see draw_figures)
MIN_POSTERIOR = 0.5       # the covered membership a row needs before the posterior-weighted prediction replaces the pooled one
# The direct strategy of every space (cluster_designs.direct) is one group holding every compound, so its one local
# model is the pooled model of that space: the same rows, the same features, the same fit. It is fitted once, under
# this key, and reported as the direct strategy rather than as a baseline of its own, so no bar of the figure is
# drawn twice and each strategy of a space is one row.
DIRECT = "Direct (no clustering)"
DESIGN_MIXTURE = "Gaussian mixture (the design)"            # the strategy whose posteriors clusters.py saved
WEIGHTED = "Gaussian mixture, posterior-weighted"           # its second score: the local models blended by membership
# Feature selection is the endpoint models' own (selection.py): Elastic Net ranking after a collinearity filter,
# properties before modifiers, the COUNT chosen by cross-validation with the selection repeated inside every fold,
# and - in the cross-validation that picks the algorithm below - the selection redone on each fold's fitting rows
# alone, so no held-out row of any fold ever influences the features the model is scored with. The final model is
# then given the selection made once on all train rows at the winning count.
#
# Each endpoint is scored with the grid its own stage uses, not with a smaller one. This stage used to carry a grid
# of its own (models.GRIDS_STRATEGY), narrower than GRIDS and with 150 trees instead of 300, to keep the cost down
# across every cluster of every strategy. That made the comparison unreadable where it mattered most: the design
# strategy was fitted here on the small grid and in fu_model.py on the full one, so the same clustering carried two
# different numbers, and only the weaker of the two could be compared with the other strategies. One grid per
# endpoint, used by every stage, is the whole point of the comparison.
#
# The Window model is not here. It is the band model of a single LC method (models.WindowNet: an apex and a
# half-width against one gradient), and this stage pools every method together with a stationary-phase indicator,
# where a band has no single width to be trained against. Retention's strategy comparison is therefore the six
# algorithms of GRIDS with the wider SVR of GRIDS_QSRR; the Window model is scored per method in qsrr_model.py.
QSRR_GRIDS = {a: p for a, p in GRIDS_QSRR.items() if a != "Window"}
ENDPOINTS = {"fu": {"file": "fu_{s}.safetensors", "target": "log10 fraction unbound", "grids": GRIDS,
                    "label": "Fraction unbound in plasma (log10)", "folder": "Protein-Binding"},
             "qsrr": {"file": "qsrr_{s}.safetensors", "target": "normalized % organic, peak apex",
                      "grids": QSRR_GRIDS,
                      "label": "Retention: normalized % organic at the apex", "folder": "RT"}}

db = Path(sys.argv[1])
OUT = db.parent
ROOT = Path(__file__).resolve().parent.parent
plt.rcParams.update(STYLE)
strategies = load_file(OUT / "cluster_designs.safetensors")
with safe_open(OUT / "cluster_designs.safetensors", "np") as f:
    sinfo = json.loads(f.metadata()["info"])
design = load_file(OUT / "clusters.safetensors")   # same compound order as cluster_designs (built from it)
with database(db) as con:
    phase = pd.read_sql("SELECT m.method_id, c.stationary_phase FROM lc_methods m JOIN lc_columns c "
                        "USING (column_id)", con).set_index("method_id").stationary_phase
biphenyl = phase.str.contains("iphenyl", case=False).astype(float)
GOOD, BAD, POOLED_BAR = "#2E7D32", "#C62828", "0.72"


def draw_figures(summary):
    """One figure per endpoint, a panel per space: every strategy's local models against the pooled model, both
    scored on the held-out test rows the local models cover. Returns {endpoint: figure path}."""
    folder = shared_folder("design")
    (ROOT / folder).mkdir(parents=True, exist_ok=True)
    figures = {}

    def val(x):
        # pandas turns a None in a float column into NaN: a missing score is None here, whichever way it arrived.
        return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)

    for endpoint, spec in ENDPOINTS.items():
        part = summary[summary.endpoint == spec["label"]]
        # The panels are as tall as the space with the most strategies needs. The spaces no longer carry the same
        # number of them (a manifold space has the plain technique as well, and the mixture carries its weighted
        # score), so a fixed height squeezed the rows of whichever panel had most. ROW_HEIGHT is the room one
        # strategy's pair of bars had when the height was fixed at 6.8 inches for seven of them, so a panel keeps
        # the density it had and only grows by what the extra strategies need.
        tallest = max([int((part.space == name).sum()) for name in SETS.values()] + [6])
        fig, axes = plt.subplots(1, len(SETS), figsize=(6.3 * len(SETS), max(6.8, ROW_HEIGHT * tallest + 2.4)))
        for ax, (s, space_name) in zip(axes, SETS.items()):
            q = part[part.space == space_name].set_index("strategy")
            names = list(q.index)   # the space's strategies, the weighted score among them
            ypos = np.arange(len(names))[::-1]
            # The direct strategy has no local models: its two scores are one model's, so only the grey bar is
            # drawn for it. Drawing both would put two identical bars on the row and colour the second one red for
            # failing to beat itself.
            local_v = [None if n == DIRECT else val(q.at[n, "local RMSE, covered test rows"]) for n in names]
            pooled_v = [val(q.at[n, "pooled RMSE, covered test rows"]) for n in names]
            colors = [GOOD if (lv is not None and pv is not None and lv < pv) else BAD
                      for lv, pv in zip(local_v, pooled_v)]
            # Two bars per strategy, on the same rows: the local models (green where they beat the pooled model on
            # those rows, red where they do not) and the pooled model (grey). The values sit at the bar ends and
            # nothing else is drawn in the panel, so no label can land on a line and no legend on a bar.
            ax.barh(ypos + 0.19, [v or 0 for v in local_v], 0.36, color=colors, edgecolor="0.25", zorder=3)
            ax.barh(ypos - 0.19, [v or 0 for v in pooled_v], 0.36, color=POOLED_BAR, edgecolor="0.4", zorder=3)
            for yp, lv, pv in zip(ypos, local_v, pooled_v):
                if lv is not None:
                    ax.text(lv, yp + 0.19, f" {lv:.3f}", va="center", fontsize=10.5)
                if pv is not None:
                    ax.text(pv, yp - 0.19, f" {pv:.3f}", va="center", fontsize=10.5, color="0.35")
            # The coverage is written inside each panel, under its pair of bars.
            for yp, n in zip(ypos, names):
                k, share, rows = (val(q.at[n, "clusters with a local model"]),
                                  val(q.at[n, "share of test rows scored locally"]), val(q.at[n, "covered test rows"]))
                if n == DIRECT:
                    ax.text(0.005, yp - 0.5, f"no clustering: one model on all {int(rows or 0)} test rows",
                            transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=9, color="0.4",
                            zorder=4)
                elif k is not None and share is not None:
                    ax.text(0.005, yp - 0.5, f"{int(k)} local model{'s' if k != 1 else ''}, {share:.0%} of the test "
                            f"rows ({int(rows or 0)})", transform=ax.get_yaxis_transform(), ha="left", va="center",
                            fontsize=9, color="0.4", zorder=4)
            ax.set_yticks(ypos)
            ax.set_yticklabels(names, fontsize=11)
            ax.set_ylim(-0.8, len(names) - 0.35)
            base = q.loc[DIRECT, "test RMSE"]
            ax.set_title(f"{space_name} space\nno clustering ({q.loc[DIRECT, 'pooled best algorithm']}) "
                         f"on every test row: {base:.3f}", fontsize=12.5)
            ax.set_xlabel("Held-out test RMSE on the covered rows", fontsize=12)
            ax.grid(axis="x", color="0.93", zorder=0)
            finite = [v for v in local_v + pooled_v if v is not None]
            ax.set_xlim(0, 1.2 * max(finite) if finite else 1)
        fig.legend(handles=[Patch(fc=GOOD, ec="0.25", label="local models, where they beat the global model on the same rows"),
                            Patch(fc=BAD, ec="0.25", label="local models, where they do not"),
                            Patch(fc=POOLED_BAR, ec="0.4", label="the global model on those same rows "
                                                                 "(the direct strategy's own score)")],
                   loc="lower center", ncol=3, frameon=False, fontsize=11, bbox_to_anchor=(0.5, 0.0))
        fig.suptitle(f"{spec['label']}: every clustering strategy's local models against the global model, scored on "
                     "the same held-out rows\n(the rows a local model covers; the direct strategy is the global "
                     "model itself, so it carries one bar; posterior-weighted = the mixture's local models blended "
                     "by membership)", fontsize=14, weight="bold")
        fig.tight_layout(rect=(0, 0.07, 1, 0.9))
        rel = f"{folder}/{spec['folder']} - strategies on the endpoint.png"
        fig.savefig(ROOT / rel, bbox_inches="tight")
        plt.close(fig)
        figures[endpoint] = rel
    return figures


if "--figures" in sys.argv:
    # Redraw the figures from the stored scores (a layout change needs no refit; the Makefile runs the full stage).
    stored = json.loads((OUT / "strategy_models.json").read_text())
    drawn = draw_figures(pd.DataFrame(stored["summary"]))
    print("strategy_models: figures redrawn from strategy_models.json -> " + ", ".join(drawn.values()))
    sys.exit(0)


def fit_local(job):
    """Every algorithm on one set of train rows; the best by cross-validated RMSE, scored on the held-out rows.
    Feature selection is nested: the count by choose_size (selection repeated inside its own folds), the features
    of every cross-validation fold chosen from that fold's fitting rows alone, and the reported model's features
    chosen once from all train rows. `x_every` (the rows of the whole space, or None) is predicted by the best model
    too, for the posterior-weighted score."""
    endpoint, s, strategy, c, x, y, groups, which, names, kinds, x_every, grids = job
    warnings.simplefilter("ignore")
    tr = which == "train"
    x_tr, y_tr, g_tr = x[tr], y[tr], groups[tr]
    varying = np.flatnonzero(np.ptp(x_tr, axis=0) > 0)
    varying_names = [names[j] for j in varying]
    x_v = x_tr[:, varying]
    result = {"endpoint": endpoint, "set": s, "strategy": strategy, "cluster": c, "n_train": int(tr.sum()),
              "n_validation": int((which == "validation").sum()), "n_test": int((which == "test").sum()),
              "algorithms": {}, "best": None, "prediction": None, "prediction_every": None}
    best = None
    with threadpool_limits(limits=1):
        n_features, size_error, how_often = choose_size(x_v, y_tr, g_tr, varying_names, kinds, select_score,
                                                        max_folds=N_FOLDS)
        folds = list(GroupKFold(n_splits=min(N_FOLDS, len(np.unique(g_tr)))).split(x_v, y_tr, g_tr)) \
            if len(np.unique(g_tr)) >= 2 else []
        # The selection of each fold, from its fitting rows only; the same for every algorithm, so done once.
        picked_by_fold = [select(x_v[fit_idx], y_tr[fit_idx], varying_names, kinds, n_features)
                          for fit_idx, _ in folds]
        cols = varying[select(x_v, y_tr, varying_names, kinds, n_features)]
        x_tr_, x_ = x_tr[:, cols], x[:, cols]
        n_fit = min((len(fit_idx) for fit_idx, _ in folds), default=len(y_tr))
        result.update({"n_features": int(len(cols)), "features": [names[j] for j in cols],
                       "stable_features": [names[j] for j in cols if how_often.get(names[j], 0) >= 0.8],
                       "size_error": {str(k): v for k, v in size_error.items()}})
        for algorithm in grids:
            scored = []
            for p in grid(algorithm, len(cols), n_fit, grids):
                cv = []
                for (fit_idx, val_idx), picked in zip(folds, picked_by_fold):
                    try:
                        m = make(algorithm, p, N_TREES).fit(x_v[np.ix_(fit_idx, picked)], y_tr[fit_idx])
                        cv.append(rmse(y_tr[val_idx], predict(m, x_v[np.ix_(val_idx, picked)])))
                    except Exception:
                        cv.append(np.inf)
                scored.append((float(np.mean(cv)) if cv else np.inf, p))
            cv_rmse, p = min(scored, key=lambda t: t[0])
            try:
                model = make(algorithm, p, N_TREES).fit(x_tr_, y_tr)
                pred = predict(model, x_)
            except Exception:
                continue
            entry = {"settings": p, "cv_rmse": None if not np.isfinite(cv_rmse) else cv_rmse}
            for part in ("validation", "test"):
                sel = which == part
                entry[part] = ({"RMSE": rmse(y[sel], pred[sel]), "R2": float(r2_score(y[sel], pred[sel]))}
                               if sel.sum() >= 2 else None)
            result["algorithms"][algorithm] = entry
            if np.isfinite(cv_rmse) and (best is None or cv_rmse < best[0]):
                best = (cv_rmse, algorithm, pred, model)
        if best is not None:
            result["best"], result["prediction"] = best[1], best[2]
            if x_every is not None:
                result["prediction_every"] = predict(best[3], x_every[:, cols])
    return result


jobs, where = [], []
tables = {}
for endpoint, spec in ENDPOINTS.items():
    tables[endpoint] = {}
    for s in SETS:
        # measured_only: the fraction-unbound tensor carries censored rows as bounds, and every model fitted below
        # is a least-squares fit. The retention tensor has no censor column and comes back unchanged.
        data = measured_only(load_file(OUT / spec["file"].format(s=s)))
        with safe_open(OUT / spec["file"].format(s=s), "np") as f:
            info = json.loads(f.metadata()["info"])
        code = {c: name for name, c in info["split_codes"].items()}
        y = data["y"][:, info["targets"].index(spec["target"])].astype(np.float64)
        x = data["x"].astype(np.float64)
        names = list(info["features"])
        # The kind of every descriptor (property or modifier), for the properties-first selection. Retention's
        # feature list is its descriptors plus the method covariates; the covariates carry no kind and are never
        # selected away (selection.ALWAYS_KEEP), which is also what the phase indicator appended below becomes.
        kinds = dict(zip(info.get("descriptors", info["features"]), info["feature_kinds"]))
        if endpoint == "qsrr":
            # Pooled across methods: the phase indicator is appended, the method covariates already in x now vary.
            x = np.column_stack([x, biphenyl.reindex(data["method_id"]).fillna(0.0).to_numpy()])
            names.append("method: stationary phase is Biphenyl")
        which = np.array([code[c] for c in data["split"]])
        keep = np.isfinite(y)
        position = pd.Series(np.arange(len(strategies["compound_id"])),
                             index=strategies["compound_id"]).reindex(data["compound_id"]).to_numpy()
        tables[endpoint][s] = {"y": y, "which": which, "keep": keep, "compound_id": data["compound_id"],
                               "group": data["group"], "n": int(keep.sum()), "position": position}
        for strategy in sinfo["strategies"][s]:
            # The direct strategy is one group holding every compound, which is the pooled job appended below; it
            # is not fitted a second time here.
            if strategy == DIRECT:
                continue
            labels = strategies[f"{s}::{strategy}"][position]
            # The design mixture's local models also predict every row of the space, for the weighted score.
            every = x[keep] if strategy == DESIGN_MIXTURE and f"{s}_gmm_posterior" in design else None
            for c in sorted(set(labels[keep].tolist())):
                if c == 0:
                    continue
                rows = keep & (labels == c)
                if (rows & (which == "train")).sum() < MIN_TRAIN:
                    where.append({"endpoint": endpoint, "set": s, "strategy": strategy, "cluster": int(c),
                                  "n_train": int((rows & (which == "train")).sum()), "skipped": True})
                    continue
                jobs.append((endpoint, s, strategy, int(c), x[rows], y[rows], data["group"][rows], which[rows],
                             names, kinds, every, spec["grids"]))
        # The pooled model of this space, once: the direct strategy's own model, and the one every other strategy
        # of the space is measured against.
        jobs.append((endpoint, s, DIRECT, 0, x[keep], y[keep], data["group"][keep], which[keep], names, kinds, None,
                     spec["grids"]))
jobs.sort(key=lambda job: -len(job[5]))
# The spaces no longer carry the same number of strategies (a manifold space has the plain technique as well), so
# they are counted rather than taken from the first space.
n_strategies = sum(len(sinfo["strategies"][s]) for s in SETS)
print(f"strategy_models: {len(jobs)} local fits over {n_strategies} strategies in {len(SETS)} spaces x "
      f"{len(ENDPOINTS)} endpoints ({len(where)} clusters below {MIN_TRAIN} train rows, scored by the global "
      f"model) on {WORKERS} workers", flush=True)
# Results come back as they finish rather than in task order, and each one prints as it lands, so a run of several
# hundred fits can be watched instead of going quiet until the last worker is done.
done = []
with Parallel(n_jobs=WORKERS, return_as="generator_unordered") as pool:
    for r in pool(delayed(fit_local)(job) for job in jobs):
        done.append(r)
        cv = (r["algorithms"].get(r["best"], {}) or {}).get("cv_rmse") if r["best"] else None
        print(f"  [{len(done):4d}/{len(jobs)}] {r['endpoint']:4s} | {r['set']:8s} | {r['strategy'][:34]:34s} | "
              f"cluster {r['cluster']:3d} | {r['n_train']:5d} train | "
              + (f"{r['best']}, out-of-fold RMSE {cv:.4f}" if r["best"] and cv is not None else "nothing fitted"),
              flush=True)

# ---- assemble: per strategy, every test row predicted by its cluster's local model, else by the pooled model -------
pooled = {(r["endpoint"], r["set"]): r for r in done if r["cluster"] == 0}
local = {}
for r in done:
    if r["cluster"] != 0:
        local.setdefault((r["endpoint"], r["set"], r["strategy"]), {})[r["cluster"]] = r
summary_rows, cluster_rows = [], []
for endpoint, spec in ENDPOINTS.items():
    for s, space_name in SETS.items():
        t = tables[endpoint][s]
        base = pooled[(endpoint, s)]
        y, which, keep, position = t["y"], t["which"], t["keep"], t["position"]
        pooled_pred = np.full(len(y), np.nan)
        pooled_pred[keep] = base["prediction"] if base["prediction"] is not None else np.nan

        def score(strategy, pred, covered, clusters_fitted):
            """One summary row: the strategy's prediction of every row (local where covered, pooled elsewhere)
            against the pooled model, on all test rows and on the covered test rows alone."""
            row = {"endpoint": spec["label"], "space": space_name, "strategy": strategy,
                   "clusters with a local model": clusters_fitted,
                   "share of test rows scored locally": float(covered[keep & (which == "test")].mean())
                   if (keep & (which == "test")).any() else 0.0}
            for part in ("validation", "test"):
                sel = keep & (which == part) & np.isfinite(pred)
                row[f"{part} RMSE"] = rmse(y[sel], pred[sel]) if sel.sum() >= 2 else None
                row[f"{part} R2"] = float(r2_score(y[sel], pred[sel])) if sel.sum() >= 2 else None
                row[f"{part} rows"] = int(sel.sum())
            # The fair comparison: the local models and the pooled model scored on the same rows, the ones a local
            # model covers. A strategy covering 45% of the test rows was being compared on all of them, with the
            # pooled model filling in the other 55% of its own score, so the two numbers were not of one thing.
            on = keep & (which == "test") & covered & np.isfinite(pred) & np.isfinite(pooled_pred)
            row.update({"covered test rows": int(on.sum()),
                        "local RMSE, covered test rows": rmse(y[on], pred[on]) if on.sum() >= 2 else None,
                        "pooled RMSE, covered test rows": rmse(y[on], pooled_pred[on]) if on.sum() >= 2 else None,
                        "pooled best algorithm": base["best"]})
            return row

        for strategy in sinfo["strategies"][s]:
            if strategy == DIRECT:
                # No clustering: the pooled model is this strategy's model, on every row. Both of the row's scores
                # are that one model's, which is what "no localization" means, and the figure draws it once.
                summary_rows.append(score(strategy, pooled_pred.copy(), keep.copy(), 1))
                continue
            labels = strategies[f"{s}::{strategy}"][position]
            pred = pooled_pred.copy()
            covered = np.zeros(len(y), dtype=bool)
            fitted = {c: r for c, r in local.get((endpoint, s, strategy), {}).items() if r["prediction"] is not None}
            for c, r in fitted.items():
                rows = keep & (labels == c)
                pred[rows] = r["prediction"]
                covered |= rows
                cluster_rows.append({"endpoint": spec["label"], "space": space_name, "strategy": strategy,
                                     "cluster": c, "train rows": r["n_train"], "test rows": r["n_test"],
                                     "features": r["n_features"], "best algorithm": r["best"],
                                     "cv RMSE": r["algorithms"][r["best"]]["cv_rmse"],
                                     "test RMSE": (r["algorithms"][r["best"]]["test"] or {}).get("RMSE"),
                                     "test R2": (r["algorithms"][r["best"]]["test"] or {}).get("R2"),
                                     **{f"{a} cv RMSE": v["cv_rmse"] for a, v in r["algorithms"].items()}})
            summary_rows.append(score(strategy, pred, covered, len(fitted)))
            # The posterior-weighted score of the design mixture: every row predicted by the local models of all the
            # clusters it belongs to, each weighted by its membership, where the covered membership is enough.
            if strategy == DESIGN_MIXTURE and f"{s}_gmm_posterior" in design and fitted:
                posterior = design[f"{s}_gmm_posterior"][position].astype(np.float64)
                weighted, mass = np.zeros(len(y)), np.zeros(len(y))
                for c, r in fitted.items():
                    if r["prediction_every"] is None:
                        continue
                    w = np.where(keep, posterior[:, c - 1], 0.0)
                    every = np.zeros(len(y))
                    every[keep] = r["prediction_every"]
                    weighted += w * every
                    mass += w
                on_w = keep & (mass >= MIN_POSTERIOR)
                pred_w = pooled_pred.copy()
                pred_w[on_w] = weighted[on_w] / mass[on_w]
                summary_rows.append(score(WEIGHTED, pred_w, on_w, len(fitted)))
summary = pd.DataFrame(summary_rows)
per_cluster = pd.DataFrame(cluster_rows)
for endpoint, spec in ENDPOINTS.items():
    part = summary[summary.endpoint == spec["label"]]
    for s, space_name in SETS.items():
        q = part[part.space == space_name].set_index("strategy")
        base = q.loc[DIRECT, "test RMSE"]
        print(f"[{spec['label']} | {space_name}] no clustering, test RMSE {base:.3f}; clustered: "
              + "; ".join(f"{n} {q.at[n, 'test RMSE']:.3f}" for n in q.index
                          if n != DIRECT and q.at[n, "test RMSE"] is not None), flush=True)

# ---- figure: one per endpoint, a panel per space, test RMSE of every strategy against the pooled model ------------
figures = draw_figures(summary)

results = {"settings": {"seed": SEED, "min_train": MIN_TRAIN, "folds": N_FOLDS, "min_posterior": MIN_POSTERIOR,
                        "selection": "selection.py: Elastic Net after a collinearity filter, properties first; the "
                                     "count by choose_size with the selection repeated inside every fold; the "
                                     "features of each algorithm-selection fold chosen from that fold's fitting "
                                     "rows alone; the reported model's features chosen once on all train rows",
                        "grids": {k: v["grids"] for k, v in ENDPOINTS.items()}, "n_trees": N_TREES,
                        "targets": {k: v["target"] for k, v in ENDPOINTS.items()},
                        "split": "the design's own split of each space, shared by every strategy in that space",
                        "direct": f"'{DIRECT}': no clustering, one model on the whole space. It is the global model "
                                  "every other strategy of that space is measured against, and it is fitted once "
                                  "and reported under its own name rather than as a separate baseline",
                        "unassigned": "never in a local training set; scored by the global model",
                        "posterior_weighted": f"'{WEIGHTED}': each row predicted by the local models of the design "
                                              "mixture's clusters, weighted by its posterior membership and "
                                              "renormalized over the clusters that have a model; a row whose covered "
                                              f"membership is below {MIN_POSTERIOR} keeps the pooled prediction",
                        "retention": "pooled across methods with a stationary-phase indicator (1 = Biphenyl)"},
           "summary": summary.astype(object).where(summary.notna(), None).to_dict(orient="records"),
           "clusters": per_cluster.astype(object).where(per_cluster.notna(), None).to_dict(orient="records"),
           "skipped": where, "figures": figures}
(OUT / "strategy_models.json").write_text(json.dumps(results, indent=1, sort_keys=True))
with pd.ExcelWriter(OUT / "strategy_models.xlsx") as xl:
    summary.to_excel(xl, sheet_name="Strategies", index=False)
    per_cluster.to_excel(xl, sheet_name="Clusters", index=False)
    pd.DataFrame(where).to_excel(xl, sheet_name="Skipped", index=False)
catalogue_path = OUT / "figures_clusters.json"
catalogue = json.loads(catalogue_path.read_text()) if catalogue_path.exists() else {}
catalogue["strategies_on_endpoint"] = figures
catalogue_path.write_text(json.dumps(catalogue, indent=1, sort_keys=True))
print(f"strategy_models: {len(summary)} strategy scores, {len(per_cluster)} local models -> strategy_models.json, "
      f"strategy_models.xlsx, {', '.join(figures.values())}")
