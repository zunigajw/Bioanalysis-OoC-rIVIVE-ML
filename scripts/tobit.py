"""The censored records read as bounds: a Tobit fit of the fraction unbound beside the least-squares fit.

Why this stage exists. 675 of the 8,584 structures in fu_<set>.safetensors carry a bound rather than a measurement:
the assay could not resolve the value and ChEMBL printed a relation ("<" on Fu, ">" on PPB), or it reported complete
binding, which is the same statement with the assay's floor left out. fu_tensors.py keeps them, marked in `censor`
(-1 the fraction unbound is at or below y, 0 measured, +1 at or above), and fu_model.py sets them aside, because
every algorithm it fits is a least-squares fit and least squares reads y as a measurement. Dropping them is not
free either: they are the most strongly bound compounds in the set, which is the end of the range the endpoint is
about.

A Tobit model (Tobin, 1958) is the fit that reads a bound as a bound. A measured row contributes the usual normal
density; a left-censored row contributes P(Y <= y) and a right-censored row P(Y >= y), so the row says "somewhere
below this", which is what the record says, instead of "exactly this".

What is compared, per cluster set and per cluster, on that cluster's own selected features:
  least squares  fitted on the measured train rows only - what fu_model.py fits
  Tobit          fitted on the measured train rows AND the bounds of the same clusters
Both are scored on the same held-out measured rows (validation and test), so the comparison is like for like, and
both are then read against the held-out bounds, which neither model was fitted on: a prediction respects a bound
when it falls on the side the record says it does. Nothing in fu_results.json is refitted or changed.

Panels: A held-out RMSE, B held-out R2, C whether each model respects the held-out bounds, D where the bounds sit
against the measured values.

Input : output/fu_<set>.safetensors, output/fu_results.json
Output: Figures/Protein-Binding/Censored values as bounds.png, output/tobit.json
"""
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np   # noqa: E402
from chemometrics import SETS, SET_COLORS, STYLE, darker, endpoint_folder   # noqa: E402
from plots import headline, panel   # noqa: E402
from safetensors import safe_open   # noqa: E402
from safetensors.numpy import load_file   # noqa: E402
from scipy.optimize import minimize   # noqa: E402
from scipy.stats import norm   # noqa: E402

warnings.filterwarnings("ignore")
plt.rcParams.update(STYLE)

LEFT, MEASURED, RIGHT = -1, 0, 1
RIDGE = 1e-4            # a whisper of shrinkage: the likelihood is flat in a direction when a cluster is small
MIN_TRAIN = 25          # train rows a cluster needs before either model is fitted
TARGET = "log10 fraction unbound"

db = Path(sys.argv[1] if len(sys.argv) > 1 else "output/ooc_drug_ml.db").resolve()
OUT = db.parent
ROOT = OUT.parent
FOLDER = endpoint_folder("protein_binding")
(ROOT / FOLDER).mkdir(parents=True, exist_ok=True)


def meta_of(path):
    with safe_open(path, framework="np") as f:
        return json.loads(f.metadata()["info"])


fu = json.loads((OUT / "fu_results.json").read_text())
sets = {s: load_file(OUT / f"fu_{s}.safetensors") for s in SETS}
info = meta_of(OUT / "fu_pca.safetensors")
FEATURES = info["features"]
j_target = info["targets"].index(TARGET)
code = {c: name for name, c in info["split_codes"].items()}
FLOOR = info["record_rule"]["floor_log10_fu"]


def plain(x):
    """A value as JSON can hold it: a number that is not finite becomes null, every numpy scalar a Python one."""
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    return x


def fit_least_squares(x, y, ridge=RIDGE):
    """Ridge-stabilised least squares on standardised columns, returned as (intercept, coefficients)."""
    xb = np.column_stack([np.ones(len(x)), x])
    a = xb.T @ xb + ridge * len(x) * np.eye(xb.shape[1])
    a[0, 0] -= ridge * len(x)                      # the intercept is not shrunk
    return np.linalg.solve(a, xb.T @ y)


def fit_tobit(x, y, c, ridge=RIDGE):
    """Maximum likelihood of the same linear model when some rows are bounds (Tobin 1958).

    A measured row contributes the normal density; a row censored at y contributes the probability that the value
    falls on the side the record says. Started from the least-squares fit of the measured rows, which is where the
    likelihood already is when nothing is censored, so the optimiser only has the bounds left to account for.
    """
    m, left, right = c == MEASURED, c == LEFT, c == RIGHT
    start = fit_least_squares(x[m], y[m], ridge)
    resid = y[m] - (start[0] + x[m] @ start[1:])
    theta0 = np.concatenate([start, [np.log(max(resid.std(), 1e-3))]])
    n = len(y)

    def negative_log_likelihood(theta):
        b, log_sd = theta[:-1], theta[-1]
        sd = np.exp(log_sd)
        z = (y - (b[0] + x @ b[1:])) / sd
        ll = np.empty(n)
        ll[m] = -0.5 * z[m] ** 2 - 0.5 * np.log(2 * np.pi) - log_sd
        ll[left] = norm.logcdf(z[left])            # the value is at or below the printed one
        ll[right] = norm.logsf(z[right])           # at or above it
        return -ll.sum() / n + ridge * float(b[1:] @ b[1:])

    best = minimize(negative_log_likelihood, theta0, method="L-BFGS-B",
                    options={"maxiter": 400, "ftol": 1e-10})
    return (best.x[:-1], float(np.exp(best.x[-1])), bool(best.success)) if best.success or best.nit > 0 \
        else (theta0[:-1], float(np.exp(theta0[-1])), False)


def predict(beta, x):
    return beta[0] + x @ beta[1:]


def scores(y, p):
    if len(y) < 3:
        return {"R2": None, "RMSE": None, "n": int(len(y))}
    ss = float(((y - y.mean()) ** 2).sum())
    return {"R2": float(1 - ((y - p) ** 2).sum() / ss) if ss > 0 else None,
            "RMSE": float(np.sqrt(((y - p) ** 2).mean())), "n": int(len(y))}


def respects(p, y, c):
    """Of the bounds held out, how many does a prediction fall on the right side of."""
    ok = np.where(c == LEFT, p <= y, p >= y)
    return {"respected": int(ok.sum()), "of": int(len(y)),
            "share": float(ok.mean()) if len(y) else None,
            "median_miss": float(np.median(np.abs(p - y)[~ok])) if (~ok).any() else 0.0}


# =================================================================================================================
# the fits, one cluster at a time, on that cluster's own selected features
# =================================================================================================================
results, bounds_seen = {}, []
for s in SETS:
    d = sets[s]
    y_all = d["y"][:, j_target].astype(float)
    censor_all = d["censor"].astype(int)
    split_all = np.array([code[v] for v in d["split"]])
    cluster_all = d["cluster"].astype(int)
    per_cluster = []
    for c_id, entry in sorted(fu["sets"][s]["cluster_models"].items(), key=lambda kv: int(kv[0])):
        names = [n for n in entry.get("features", []) if n in FEATURES]
        if not names:
            continue
        cols = [FEATURES.index(n) for n in names]
        here = cluster_all == int(c_id)
        x_here = d["x"][np.ix_(np.flatnonzero(here), cols)].astype(float)
        y_here, c_here, split_here = y_all[here], censor_all[here], split_all[here]
        # Standardised on the train rows of this cluster, so the two fits see identical columns.
        tr = split_here == "train"
        tr_measured = tr & (c_here == MEASURED)
        held = (split_here != "train") & (c_here == MEASURED)
        held_bounds = (split_here != "train") & (c_here != MEASURED)
        if tr_measured.sum() < MIN_TRAIN or held.sum() < 3:
            continue
        mu, sd = x_here[tr].mean(axis=0), x_here[tr].std(axis=0)
        sd[sd == 0] = 1.0
        xz = (x_here - mu) / sd
        ls = fit_least_squares(xz[tr_measured], y_here[tr_measured])
        tb, tb_sd, converged = fit_tobit(xz[tr], y_here[tr], c_here[tr])
        p_ls, p_tb = predict(ls, xz[held]), predict(tb, xz[held])
        row = {"cluster": int(c_id), "n_features": len(cols),
               "n_train_measured": int(tr_measured.sum()), "n_train_bounds": int((tr & (c_here != MEASURED)).sum()),
               "n_held_measured": int(held.sum()), "n_held_bounds": int(held_bounds.sum()),
               "least_squares": scores(y_here[held], p_ls), "tobit": scores(y_here[held], p_tb),
               "tobit_sd": tb_sd, "converged": converged}
        if held_bounds.any():
            row["least_squares_bounds"] = respects(predict(ls, xz[held_bounds]), y_here[held_bounds],
                                                   c_here[held_bounds])
            row["tobit_bounds"] = respects(predict(tb, xz[held_bounds]), y_here[held_bounds], c_here[held_bounds])
        per_cluster.append(row)
    results[s] = per_cluster
    if s == "pca":
        bounds_seen = [y_all[censor_all == LEFT], y_all[censor_all == RIGHT], y_all[censor_all == MEASURED]]


def pooled(s, key, field):
    """One number for a cluster set: the held-out rows of its clusters pooled by weight, not averaged by cluster."""
    rows = [r for r in results[s] if r[key][field] is not None]
    n = sum(r[key]["n"] for r in rows)
    if not rows or not n:
        return None
    if field == "RMSE":
        return float(np.sqrt(sum(r[key]["n"] * r[key]["RMSE"] ** 2 for r in rows) / n))
    return float(sum(r[key]["n"] * r[key][field] for r in rows) / n)


def pooled_bounds(s, key):
    rows = [r for r in results[s] if key in r]
    of = sum(r[key]["of"] for r in rows)
    return (float(sum(r[key]["respected"] for r in rows) / of) if of else None), of


# =================================================================================================================
# the figure
# =================================================================================================================
fig = plt.figure(figsize=(22, 11))
grid = fig.add_gridspec(2, 2, wspace=0.26, hspace=0.42, left=0.055, right=0.985, top=0.87, bottom=0.085)
ax_a, ax_b = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
ax_c, ax_d = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
width, places = 0.36, np.arange(len(SETS))
LS_COLOR, TB_COLOR = "#7F8C8D", "#1F6FB2"


def two_bars(ax, values_ls, values_tb, ylabel, title, fmt="{:.3f}"):
    for off, values, colour, label in ((-width / 2, values_ls, LS_COLOR, "least squares (measured rows only)"),
                                       (width / 2, values_tb, TB_COLOR, "Tobit (bounds read as bounds)")):
        bars = ax.bar(places + off, [0 if v is None else v for v in values], width, color=colour,
                      edgecolor=darker(colour), lw=0.8, zorder=3, label=label)
        for rect, v in zip(bars, values):
            if v is not None:
                ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height(), fmt.format(v), ha="center",
                        va="bottom", fontsize=9)
    ax.set_xticks(places)
    ax.set_xticklabels([SETS[s].replace("Tanimoto t-SNE", "Tanimoto\nt-SNE") + "\nclusters" for s in SETS],
                       fontsize=10.5)
    ax.set_ylabel(ylabel)
    panel(ax, title)
    ax.grid(axis="y", color="0.93", lw=0.7, zorder=0)
    ax.legend(fontsize=9.5, frameon=False, loc="upper left", ncol=1)


rmse_ls = [pooled(s, "least_squares", "RMSE") for s in SETS]
rmse_tb = [pooled(s, "tobit", "RMSE") for s in SETS]
two_bars(ax_a, rmse_ls, rmse_tb, "RMSE on the held-out measured rows\n(log10 fraction unbound)",
         "A. The same held-out measurements, two fits\n(lower is better; neither model was fitted on\nthe rows "
         "scored here)")
ax_a.set_ylim(0, 1.45 * max([v for v in rmse_ls + rmse_tb if v is not None] + [0.1]))

r2_ls = [pooled(s, "least_squares", "R2") for s in SETS]
r2_tb = [pooled(s, "tobit", "R2") for s in SETS]
two_bars(ax_b, r2_ls, r2_tb, "R² on the held-out measured rows",
         "B. The same, read as explained variance\n(higher is better)")
ax_b.axhline(0, color="0.35", lw=1.1, zorder=4)
ax_b.set_ylim(min(0, 1.35 * min([v for v in r2_ls + r2_tb if v is not None] + [0])),
              1.45 * max([v for v in r2_ls + r2_tb if v is not None] + [0.1]))

share_ls = [pooled_bounds(s, "least_squares_bounds")[0] for s in SETS]
share_tb = [pooled_bounds(s, "tobit_bounds")[0] for s in SETS]
two_bars(ax_c, share_ls, share_tb, "Share of the held-out bounds\nthe prediction falls on the right side of",
         "C. The bounds neither model was fitted on:\ndoes the prediction stay on the side the\nrecord says",
         fmt="{:.0%}")
ax_c.set_ylim(0, 1.35)
ax_c.axhline(1.0, color="0.35", lw=1.0, ls="--", zorder=4)

left_v, right_v, measured_v = bounds_seen if bounds_seen else (np.array([]),) * 3
edges = np.linspace(min(FLOOR, -4.2), 0.25, 46)
ax_d.hist(measured_v, bins=edges, color="#BFC9CA", edgecolor="white", lw=0.4, zorder=2,
          label=f"measured ({len(measured_v):,})")
ax_d.hist(left_v, bins=edges, color="#B5451B", edgecolor="white", lw=0.4, zorder=3,
          label=f"at or below their value ({len(left_v):,})")
ax_d.hist(right_v, bins=edges, color="#2E7D32", edgecolor="white", lw=0.4, zorder=4,
          label=f"at or above their value ({len(right_v):,})")
ax_d.axvline(FLOOR, color="#B5451B", ls="--", lw=1.4, zorder=5)
ax_d.text(FLOOR, ax_d.get_ylim()[1] * 0.92, f"  floor, PPB printed as 100%\n  (fraction unbound {10 ** FLOOR:g})",
          fontsize=9.5, va="top", color="#B5451B")
ax_d.set_yscale("log")
ax_d.set_xlabel("log10 fraction unbound (the value, or the bound, of the PCA cluster set)")
ax_d.set_ylabel("Structures (log scale)")
panel(ax_d, "D. Where the bounds sit against the measured\nvalues: they are the strongly bound end of\nthe range")
ax_d.legend(fontsize=9.5, frameon=False, loc="upper left")
ax_d.grid(axis="y", color="0.93", lw=0.7, zorder=0)

n_bounds = int(sum(len(v) for v in (left_v, right_v)))
better = sum(1 for s in SETS if (pooled(s, "tobit", "RMSE") or 9e9) < (pooled(s, "least_squares", "RMSE") or 9e9))
headline(fig, "The censored records read as bounds: a Tobit fit beside the least-squares fit",
         f"{n_bounds} of the {n_bounds + len(measured_v)} structures carry a bound rather than a measurement: the "
         f"assay could not resolve the value, or it reported complete binding. Least squares cannot read a bound, "
         f"so fu_model.py sets these rows aside and every number it reports is fitted on the measured rows alone. "
         f"Here the same clusters and the same selected features are fitted both ways and scored on the same "
         f"held-out measured rows, then read against the held-out bounds neither model was fitted on. "
         f"Nothing in fu_results.json is changed.")
rel = f"{FOLDER}/Censored values as bounds.png"
fig.savefig(ROOT / rel, bbox_inches="tight")
plt.close(fig)

summary = {"censoring": info["record_rule"]["censoring"], "floor_log10_fu": FLOOR,
           "rows": info["record_rule"]["censored_rows"], "figure": rel,
           "per_cluster": results,
           "pooled": {s: {"least_squares": {"RMSE": pooled(s, "least_squares", "RMSE"),
                                            "R2": pooled(s, "least_squares", "R2")},
                          "tobit": {"RMSE": pooled(s, "tobit", "RMSE"), "R2": pooled(s, "tobit", "R2")},
                          "bounds_respected": {"least_squares": pooled_bounds(s, "least_squares_bounds")[0],
                                               "tobit": pooled_bounds(s, "tobit_bounds")[0],
                                               "of": pooled_bounds(s, "tobit_bounds")[1]}} for s in SETS}}
(OUT / "tobit.json").write_text(json.dumps(plain(summary), indent=1, sort_keys=True))
print(f"tobit: {n_bounds} censored structures fitted as bounds; Tobit beats least squares on the held-out "
      f"measurements in {better} of {len(SETS)} cluster sets -> {rel}, tobit.json")
