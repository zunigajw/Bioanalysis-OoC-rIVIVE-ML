"""Transfer between the two endpoints: what the protein-binding model knows that the retention model does not.

The two endpoints are fitted separately and share only the cluster design. This stage asks, from the saved results
of both, whether what the protein-binding model learned carries over to retention, and writes the numbers and one
figure. Nothing in the two endpoints' own results is changed; this stage reads them and fits its own comparison.

  A  Transferred features against the held-out error. For every cluster set and every LC method, the method's own
     model is fitted twice on the same train rows and scored on the same held-out rows: once on the features the
     main run selected for that method, once on those features plus the transferred ones (the predicted log10
     fraction unbound of that set, the Gaussian-mixture posterior of the compound over the set's clusters, and the
     mixture confidence). The bar is the change in held-out RMSE, so a bar below zero is a method the transfer
     helps.
  B  The protein-binding SHAP against the retention residual. The descriptors are ranked by their mean |SHAP| in
     the protein-binding model; for each one the partial Spearman correlation with the retention apex residual is
     taken inside every method, controlling for the features that method's model already selected, and the median
     over the methods is drawn. A descriptor that matters to binding and still correlates with what retention gets
     wrong is one the retention model has not used.
  C  C18 against Biphenyl. The compounds run on both the Biphenyl and the C18 method of the same gradient time,
     their normalized apex on each, and the descriptors whose rank correlation with the difference is largest.
  D  The two pH values. Distribution coefficient at pH 7.4, which is the plasma the binding is measured in,
     against the same coefficient in the mobile phase, which is what the column sees, coloured by charge class.
  E  The applicability domains of the two endpoints over the whole atlas: inside the retention domain, inside the
     protein-binding domain, inside both, inside neither, by leverage against each endpoint's own h*.
  F  The predicted fraction unbound against the retention apex residual, with the rank correlation.

The predicted fraction unbound of a compound that the protein-binding model fitted is that model's own fitted
value, not an out-of-fold one, because the run saves no out-of-fold vector; the count of such compounds is written
to transfer.json and stated on the figure. Every other compound carries a genuine out-of-sample prediction.

Input : output/results.json, fu_results.json, clusters.safetensors, qsrr_<set>.safetensors,
        qsrr_predictions.safetensors, fu_<set>.safetensors, fu_predictions.safetensors
Output: "Figures/RT/Across the sets/Transfer from protein binding.png", output/transfer.json
Usage : python scripts/transfer.py <database.db>
"""
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np   # noqa: E402
from chemometrics import SETS, SET_COLORS, STYLE, darker, endpoint_folder, measured_only   # noqa: E402
from matplotlib.lines import Line2D   # noqa: E402
from matplotlib.patches import Patch   # noqa: E402
from models import N_TREES, make, predict   # noqa: E402
from plots import headline, panel   # noqa: E402
from safetensors import safe_open   # noqa: E402
from safetensors.numpy import load_file   # noqa: E402
from scipy.stats import rankdata, spearmanr   # noqa: E402

warnings.filterwarnings("ignore")
PRIMARY = "normalized % organic, peak apex"
FU_TARGET = "log10 fraction unbound"
TOP_SHAP = 14          # descriptors carried across in panel B
TOP_DELTA = 8          # descriptors drawn in panel C
FALLBACK = "RF"        # when the method's own best algorithm cannot be rebuilt from its saved settings
db = Path(sys.argv[1])
OUT = db.parent
ROOT = Path(__file__).resolve().parent.parent
FOLDER = f"{endpoint_folder('retention')}/Across the sets"
plt.rcParams.update(STYLE)
(ROOT / FOLDER).mkdir(parents=True, exist_ok=True)


def meta_of(path):
    with safe_open(path, "np") as f:
        return json.loads(f.metadata()["info"])


def num(x):
    return np.nan if x is None else float(x)


def plain(x):
    """A value as JSON can hold it: a number that is not finite becomes null, every numpy scalar a Python one.
    json.dumps writes a bare NaN otherwise, which no JSON parser accepts, the one the report reads included, and
    a model that could not be scored is exactly what null says."""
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


# ---- what is read ---------------------------------------------------------------------------------------------
rt = json.loads((OUT / "results.json").read_text())
fu = json.loads((OUT / "fu_results.json").read_text())
design = load_file(OUT / "clusters.safetensors")
dmeta = meta_of(OUT / "clusters.safetensors")
q_sets = {s: load_file(OUT / f"qsrr_{s}.safetensors") for s in SETS}
qmeta = meta_of(OUT / "qsrr_pca.safetensors")
q_pred = load_file(OUT / "qsrr_predictions.safetensors")
qpmeta = meta_of(OUT / "qsrr_predictions.safetensors")
f_sets = {s: measured_only(load_file(OUT / f"fu_{s}.safetensors")) for s in SETS}
fmeta = meta_of(OUT / "fu_pca.safetensors")
f_pred = load_file(OUT / "fu_predictions.safetensors")

FEATURES = qmeta["features"]
SHARED = dmeta["features"]                     # the 312 descriptors both endpoints share, in this order
TARGET_I = qmeta["targets"].index(PRIMARY)
CODE = qmeta["split_codes"]
atlas_ids = design["compound_id"]
atlas_index = {int(c): i for i, c in enumerate(atlas_ids)}


def apex_of(s):
    return next(e for e in rt["sets"][s]["targets"] if e["key"] == PRIMARY)


def per_method(s):
    return rt["sets"][s]["per_method"]


def entry_of(s, method_id):
    for p in per_method(s):
        if int(p["method_id"]) == method_id:
            return p
    return None


# ---- the transferred features, one row per atlas compound -------------------------------------------------------
# Predicted log10 fu: the protein-binding model's value where it fitted the compound, its prediction where it did
# not. The posterior is the compound's membership of each cluster of the set, and the confidence its largest entry.
fu_hat, fitted_in_fu = {}, {}
for s in SETS:
    col = np.full(len(atlas_ids), np.nan, dtype=float)
    modelled = f_sets[s]["compound_id"]
    best = fu["sets"][s]["best_algorithm"]
    have = f_pred.get(f"{s}.{best}")
    if have is not None:
        for c, v in zip(modelled, have):
            if int(c) in atlas_index:
                col[atlas_index[int(c)]] = float(v)
    new_ids = f_pred.get("new_compound_id")
    new_v = f_pred.get(f"{s}.new.{best}")
    if new_ids is not None and new_v is not None:
        for c, v in zip(new_ids, new_v):
            if int(c) in atlas_index:
                col[atlas_index[int(c)]] = float(v)
    fu_hat[s] = col
    fitted_in_fu[s] = {int(c) for c in modelled}

posterior = {s: design[f"{s}_gmm_posterior"].astype(float) for s in SETS if f"{s}_gmm_posterior" in design}
confidence = {s: design[f"{s}_gmm_confidence"].astype(float) for s in SETS if f"{s}_gmm_confidence" in design}


def transfer_block(s, compound_ids):
    """The transferred columns for a list of compounds: predicted log10 fu, the posterior, the confidence."""
    idx = np.array([atlas_index.get(int(c), -1) for c in compound_ids])
    ok = idx >= 0
    cols = [np.where(ok, fu_hat[s][np.clip(idx, 0, None)], np.nan)[:, None]]
    if s in posterior:
        p = posterior[s][np.clip(idx, 0, None)]
        cols.append(np.where(ok[:, None], p, np.nan))
        cols.append(np.where(ok, confidence[s][np.clip(idx, 0, None)], np.nan)[:, None])
    block = np.hstack(cols)
    # A compound the design has no row for would make the whole column unusable; the train median fills it, which
    # is what the main run does for a missing descriptor.
    for j in range(block.shape[1]):
        v = block[:, j]
        if np.isnan(v).any():
            fill = float(np.nanmedian(v)) if np.isfinite(v).any() else 0.0
            block[np.isnan(v), j] = fill
    return block


TRANSFER_NAMES = ["predicted log10 fu"] + [f"cluster posterior {i + 1}" for i in range(
    posterior["pca"].shape[1] if "pca" in posterior else 0)] + (["mixture confidence"] if "pca" in posterior else [])

# =================================================================================================================
# A: does the transfer change the held-out error?
# =================================================================================================================
transfer_scores = {}
for s in SETS:
    rows = q_sets[s]
    x_all, y_all = rows["x"].astype(float), rows["y"][:, TARGET_I].astype(float)
    split, mid, cid = rows["split"], rows["method_id"], rows["compound_id"]
    held_mask = np.isin(split, [CODE["validation"], CODE["test"]])
    train_mask = split == CODE["train"]
    block_all = transfer_block(s, cid)
    for p in per_method(s):
        m = int(p["method_id"])
        res = p["targets"].get(PRIMARY)
        if not res or not res.get("fitted"):
            continue
        names = res.get("selection", {}).get("features") or []
        cols = [FEATURES.index(n) for n in names if n in FEATURES]
        if not cols:
            continue
        best = res["best_algorithm"]
        params = next((a.get("params", {}) for a in res["algorithms"] if a["name"] == best), {})
        tr = train_mask & (mid == m)
        he = held_mask & (mid == m)
        ok = np.isfinite(y_all)
        tr, he = tr & ok, he & ok
        if tr.sum() < 8 or he.sum() < 4:
            continue
        scores, used_algorithm = {}, best
        for arm, xm in (("base", x_all[:, cols]),
                        ("transfer", np.hstack([x_all[:, cols], block_all]))):
            value, algorithm = np.nan, best
            for candidate, pp in ((best, params), (FALLBACK, {})):
                try:
                    model = make(candidate, pp, N_TREES).fit(xm[tr], y_all[tr])
                    value = float(np.sqrt(np.mean((y_all[he] - predict(model, xm[he])) ** 2)))
                    algorithm = candidate
                    break
                except Exception:
                    continue
            scores[arm] = value
            used_algorithm = algorithm
        transfer_scores.setdefault(s, []).append({
            "method_id": m, "label": p.get("label", p.get("method")), "algorithm": used_algorithm,
            "n_train": int(tr.sum()), "n_held": int(he.sum()), "n_features": len(cols),
            "n_transferred": int(block_all.shape[1]),
            "rmse_base": scores["base"], "rmse_transfer": scores["transfer"],
            "delta_rmse": scores["transfer"] - scores["base"]})

# =================================================================================================================
# B: the protein-binding SHAP against the retention residual
# =================================================================================================================
shap_fu = f_pred.get("pca.shap")
shap_rank = []
if shap_fu is not None:
    mean_abs = np.nanmean(np.abs(shap_fu.astype(float)), axis=0)
    order = np.argsort(np.where(np.isfinite(mean_abs), -mean_abs, 0.0))
    shap_rank = [int(j) for j in order[:TOP_SHAP] if np.isfinite(mean_abs[j]) and mean_abs[j] > 0]


def partial_spearman(a, b, controls):
    """Spearman of a and b with the linear effect of the controls taken out of both (on the ranks)."""
    ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(controls).all(axis=1)
    if ok.sum() < 12:
        return np.nan
    ra, rb = rankdata(a[ok]), rankdata(b[ok])
    c = np.column_stack([rankdata(controls[ok, j]) for j in range(controls.shape[1])] + [np.ones(int(ok.sum()))])
    if np.linalg.matrix_rank(c) < c.shape[1]:
        c = np.column_stack([np.ones(int(ok.sum()))])
    ea = ra - c @ np.linalg.lstsq(c, ra, rcond=None)[0]
    eb = rb - c @ np.linalg.lstsq(c, rb, rcond=None)[0]
    if np.std(ea) == 0 or np.std(eb) == 0:
        return np.nan
    return float(np.corrcoef(ea, eb)[0, 1])


residual_links = []
if shap_rank:
    rows = q_sets["pca"]
    x_all = rows["x"].astype(float)
    obs = rows["y"][:, TARGET_I].astype(float)
    pred_best = q_pred[f"pca.{qpmeta['targets'].index(PRIMARY)}.best"].astype(float)
    resid = obs - pred_best
    mid = rows["method_id"]
    for j in shap_rank:
        name = SHARED[j]
        if name not in FEATURES:
            continue
        col = FEATURES.index(name)
        per = []
        for p in per_method("pca"):
            m = int(p["method_id"])
            res = p["targets"].get(PRIMARY)
            if not res or not res.get("fitted"):
                continue
            names = [n for n in (res.get("selection", {}).get("features") or []) if n in FEATURES and n != name]
            if not names:
                continue
            sel = [FEATURES.index(n) for n in names]
            take = mid == m
            v = partial_spearman(x_all[take, col], resid[take], x_all[np.ix_(np.flatnonzero(take), sel)])
            if np.isfinite(v):
                per.append(v)
        residual_links.append({"feature": name, "mean_abs_shap": float(np.nanmean(np.abs(shap_fu[:, j]))),
                               "partial_spearman_median": float(np.median(per)) if per else np.nan,
                               "methods": len(per)})

# =================================================================================================================
# C: C18 against Biphenyl, same gradient time
# =================================================================================================================
def label_of(m):
    p = entry_of("pca", m)
    return p.get("label", p.get("method")) if p else str(m)


bip = next((int(p["method_id"]) for p in per_method("pca") if "bip 150" in str(p.get("label", "")).lower()
            and "20 min" in str(p.get("label", "")).lower() and "convex" not in str(p.get("label", "")).lower()),
           None)
c18 = next((int(p["method_id"]) for p in per_method("pca") if "c18" in str(p.get("label", "")).lower()
            and "20 min" in str(p.get("label", "")).lower()), None)
phase_delta, delta_links = {}, []
if bip is not None and c18 is not None:
    rows = q_sets["pca"]
    obs = rows["y"][:, TARGET_I].astype(float)
    mid, cid = rows["method_id"], rows["compound_id"]
    by = {}
    for m in (bip, c18):
        take = (mid == m) & np.isfinite(obs)
        for c, v in zip(cid[take], obs[take]):
            by.setdefault(int(c), {})[m] = float(v)
    both = sorted(c for c, d in by.items() if bip in d and c18 in d)
    if both:
        xb = np.array([by[c][bip] for c in both])
        xc = np.array([by[c][c18] for c in both])
        delta = xb - xc
        phase_delta = {"bip": bip, "c18": c18, "bip_label": label_of(bip), "c18_label": label_of(c18),
                       "compounds": both, "bip_apex": xb.tolist(), "c18_apex": xc.tolist(),
                       "delta": delta.tolist(),
                       "median_delta": float(np.median(delta)), "iqr_delta": float(np.subtract(*np.percentile(delta, [75, 25])))}
        xa = design["x"].astype(float)
        idx = [atlas_index[c] for c in both if c in atlas_index]
        keep = [i for i, c in enumerate(both) if c in atlas_index]
        for j, name in enumerate(SHARED):
            v = xa[idx, j]
            if np.isfinite(v).sum() < 12 or np.std(v[np.isfinite(v)]) == 0:
                continue
            rho, _ = spearmanr(v, delta[keep], nan_policy="omit")
            if np.isfinite(rho):
                delta_links.append({"feature": name, "spearman": float(rho)})
        delta_links.sort(key=lambda r: -abs(r["spearman"]))
        delta_links = delta_links[:TOP_DELTA]

# =================================================================================================================
# E: the two applicability domains over the atlas
# =================================================================================================================
def h_star(entry):
    a = (entry or {}).get("applicability") or {}
    return num(a.get("h_star"))


domain = {}
for s in SETS:
    q_h = np.nanmedian([h_star(p["targets"].get(PRIMARY)) for p in per_method(s)
                        if p["targets"].get(PRIMARY)])
    f_h = h_star(fu["sets"][s])
    q_lev = np.full(len(atlas_ids), np.nan)
    nl = q_pred.get(f"{s}.new.leverage")
    nid = q_pred.get("new_compound_id")
    if nl is not None and nid is not None:
        med = np.nanmedian(nl.astype(float), axis=0)
        for c, v in zip(nid, med):
            if int(c) in atlas_index:
                q_lev[atlas_index[int(c)]] = v
    ql = q_pred.get(f"{s}.{qpmeta['targets'].index(PRIMARY)}.leverage")
    if ql is not None:
        acc = {}
        for c, v in zip(q_sets[s]["compound_id"], ql.astype(float)):
            acc.setdefault(int(c), []).append(v)
        for c, v in acc.items():
            if c in atlas_index:
                q_lev[atlas_index[c]] = float(np.nanmedian(v))
    f_lev = np.full(len(atlas_ids), np.nan)
    for key, src_ids in ((f"{s}.leverage", f_sets[s]["compound_id"]),
                         (f"{s}.new.leverage", f_pred.get("new_compound_id"))):
        v = f_pred.get(key)
        if v is None or src_ids is None:
            continue
        for c, val in zip(src_ids, v.astype(float)):
            if int(c) in atlas_index:
                f_lev[atlas_index[int(c)]] = val
    in_q = np.isfinite(q_lev) & (q_lev <= q_h) if np.isfinite(q_h) else np.zeros(len(atlas_ids), bool)
    in_f = np.isfinite(f_lev) & (f_lev <= f_h) if np.isfinite(f_h) else np.zeros(len(atlas_ids), bool)
    known = np.isfinite(q_lev) & np.isfinite(f_lev)
    n = max(1, int(known.sum()))
    domain[s] = {"h_star_retention": float(q_h) if np.isfinite(q_h) else None,
                 "h_star_fu": float(f_h) if np.isfinite(f_h) else None,
                 "compounds_with_both_leverages": int(known.sum()),
                 "both": float((known & in_q & in_f).sum() / n),
                 "retention_only": float((known & in_q & ~in_f).sum() / n),
                 "fu_only": float((known & ~in_q & in_f).sum() / n),
                 "neither": float((known & ~in_q & ~in_f).sum() / n)}

# =================================================================================================================
# F: the predicted fraction unbound against the retention residual
# =================================================================================================================
rows = q_sets["pca"]
obs = rows["y"][:, TARGET_I].astype(float)
pred_best = q_pred[f"pca.{qpmeta['targets'].index(PRIMARY)}.best"].astype(float)
resid_pca = obs - pred_best
fu_row = transfer_block("pca", rows["compound_id"])[:, 0]
ok_f = np.isfinite(resid_pca) & np.isfinite(fu_row)
rho_fu, p_fu = spearmanr(fu_row[ok_f], resid_pca[ok_f]) if ok_f.sum() > 12 else (np.nan, np.nan)
overlap = len({int(c) for c in rows["compound_id"]} & fitted_in_fu["pca"])

# =================================================================================================================
# the figure
# =================================================================================================================
fig = plt.figure(figsize=(26, 12.5))
grid = fig.add_gridspec(2, 3, wspace=0.34, hspace=0.52, left=0.045, right=0.985, top=0.87, bottom=0.075)
ax_a, ax_b, ax_c = (fig.add_subplot(grid[0, j]) for j in range(3))
ax_d, ax_e, ax_f = (fig.add_subplot(grid[1, j]) for j in range(3))

# ---- A ----------------------------------------------------------------------------------------------------------
labels = [r["label"] for r in transfer_scores.get("pca", [])]
width = 0.8 / max(len(SETS), 1)
for n_, s in enumerate(SETS):
    rowsA = transfer_scores.get(s, [])
    order = {r["label"]: r for r in rowsA}
    values = [num(order.get(lab, {}).get("delta_rmse")) for lab in labels]
    ax_a.bar(np.arange(len(labels)) + (n_ - (len(SETS) - 1) / 2) * width, values, width,
             color=SET_COLORS[s], edgecolor=darker(SET_COLORS[s]), lw=0.8, zorder=3, label=f"{SETS[s]} clusters")
ax_a.axhline(0, color="0.35", lw=1.1, zorder=4)
ax_a.set_xticks(range(len(labels)))
ax_a.set_xticklabels([lab.replace(", ", ",\n") for lab in labels], fontsize=9)
ax_a.set_ylabel("Change in held-out RMSE\n(transferred features minus base)")
panel(ax_a, "A. The transferred features against the\nheld-out error of each method\n(below zero = the transfer "
            "lowers the error)")
ax_a.legend(fontsize=9, frameon=False, ncol=2, loc="upper left")
ax_a.set_ylim(ax_a.get_ylim()[0], 1.6 * max(ax_a.get_ylim()[1], 1e-3))
ax_a.grid(axis="y", color="0.93", lw=0.7, zorder=0)

# ---- B ----------------------------------------------------------------------------------------------------------
links = [r for r in residual_links if np.isfinite(r["partial_spearman_median"])]
links.sort(key=lambda r: -abs(r["partial_spearman_median"]))
ypos = np.arange(len(links))[::-1]
colours = ["#B5451B" if r["partial_spearman_median"] > 0 else "#1F6FB2" for r in links]
ax_b.barh(ypos, [r["partial_spearman_median"] for r in links], 0.68, color=colours,
          edgecolor=[darker(c) for c in colours], lw=0.8, zorder=3)
ax_b.set_yticks(ypos)
ax_b.set_yticklabels([r["feature"] if len(r["feature"]) <= 38 else r["feature"][:36] + "..." for r in links],
                     fontsize=8.5)
ax_b.axvline(0, color="0.35", lw=1.1, zorder=4)
ax_b.set_xlabel("Partial Spearman with the retention apex residual\n(median over the methods, that method's own "
                "features held)")
panel(ax_b, "B. What the protein-binding model leans on,\nagainst what the retention model gets wrong\n(the "
            f"{len(links)} strongest of its top descriptors)")
ax_b.grid(axis="x", color="0.93", lw=0.7, zorder=0)

# ---- C ----------------------------------------------------------------------------------------------------------
if phase_delta:
    ax_c.scatter(phase_delta["c18_apex"], phase_delta["bip_apex"], s=44, c="#4C72B0", edgecolors="#2A4A77",
                 linewidths=0.7, zorder=3)
    lo = min(min(phase_delta["c18_apex"]), min(phase_delta["bip_apex"]))
    hi = max(max(phase_delta["c18_apex"]), max(phase_delta["bip_apex"]))
    ax_c.plot([lo, hi], [lo, hi], color="black", ls="--", lw=1.4, zorder=4)
    ax_c.text(0.03, 0.96, f"n = {len(phase_delta['compounds'])} compounds on both\n"
                          f"median shift {phase_delta['median_delta']:+.3f}, IQR {phase_delta['iqr_delta']:.3f}\n"
              + "\n".join(f"{r['feature'][:34]}: rho {r['spearman']:+.2f}" for r in delta_links[:4]),
              transform=ax_c.transAxes, fontsize=9, va="top",
              bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.6"))
    ax_c.set_xlabel(f"Normalized apex, {phase_delta['c18_label']}")
    ax_c.set_ylabel(f"Normalized apex, {phase_delta['bip_label']}")
else:
    ax_c.text(0.5, 0.5, "no compound is measured on both phases at the same gradient time",
              transform=ax_c.transAxes, ha="center", va="center")
panel(ax_c, "C. The same compounds on the two phases,\nsame gradient time (dashed = equal elution;\nthe "
            "descriptors that track the shift)")
ax_c.grid(color="0.93", lw=0.7, zorder=0)

# ---- D ----------------------------------------------------------------------------------------------------------
xa = design["x"].astype(float)
have_pH = "Distribution coefficient, log D at pH 7.4" in SHARED
have_mp = "Distribution coefficient, log D in the mobile phase" in SHARED
if have_pH and have_mp:
    d74 = xa[:, SHARED.index("Distribution coefficient, log D at pH 7.4")]
    dmp = xa[:, SHARED.index("Distribution coefficient, log D in the mobile phase")]
    classes = [("Anion at pH 7.4", "#B5451B"), ("Cation at pH 7.4", "#1F6FB2"),
               ("Zwitterion at pH 7.4", "#6A3D9A")]
    drawn = np.zeros(len(d74), bool)
    for name, colour in classes:
        if name not in SHARED:
            continue
        m = (xa[:, SHARED.index(name)] > 0.5) & np.isfinite(d74) & np.isfinite(dmp) & ~drawn
        drawn |= m
        ax_d.scatter(d74[m], dmp[m], s=7, c=colour, alpha=0.5, linewidths=0, zorder=3,
                     label=f"{name.split(' at ')[0]} ({int(m.sum()):,})")
    rest = np.isfinite(d74) & np.isfinite(dmp) & ~drawn
    ax_d.scatter(d74[rest], dmp[rest], s=6, c="0.65", alpha=0.4, linewidths=0, zorder=2,
                 label=f"neutral at pH 7.4 ({int(rest.sum()):,})")
    both_ok = np.isfinite(d74) & np.isfinite(dmp)
    lo = float(np.nanpercentile(np.concatenate([d74[both_ok], dmp[both_ok]]), 0.5))
    hi = float(np.nanpercentile(np.concatenate([d74[both_ok], dmp[both_ok]]), 99.5))
    ax_d.plot([lo, hi], [lo, hi], color="black", ls="--", lw=1.4, zorder=4)
    shift = float(np.nanmedian(dmp[both_ok] - d74[both_ok]))
    ax_d.text(0.03, 0.96, f"median shift {shift:+.2f} log units", transform=ax_d.transAxes, fontsize=10, va="top",
              bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.6"))
    ax_d.legend(fontsize=9, frameon=False, loc="lower right")
ax_d.set_xlabel("log D at pH 7.4 (the plasma the binding is measured in)")
ax_d.set_ylabel("log D in the mobile phase\n(what the column sees)")
panel(ax_d, "D. The two pH values the endpoints live at\n(dashed = the same value at both)")
ax_d.grid(color="0.93", lw=0.7, zorder=0)

# ---- E ----------------------------------------------------------------------------------------------------------
parts = [("both", "#2E7D32"), ("retention_only", "#1F6FB2"), ("fu_only", "#B5451B"), ("neither", "0.7")]
bottom = np.zeros(len(SETS))
for key, colour in parts:
    values = np.array([domain[s][key] for s in SETS])
    ax_e.bar(range(len(SETS)), values, 0.62, bottom=bottom, color=colour, edgecolor="white", lw=0.8, zorder=3,
             label=key.replace("_", " "))
    for n_, v in enumerate(values):
        if v > 0.06:
            ax_e.text(n_, bottom[n_] + v / 2, f"{v:.0%}", ha="center", va="center", fontsize=9.5,
                      color="white" if key != "neither" else "0.2", weight="bold")
    bottom += values
ax_e.set_xticks(range(len(SETS)))
ax_e.set_xticklabels([SETS[s].replace("Tanimoto t-SNE", "Tanimoto\nt-SNE") + "\nclusters" for s in SETS],
                     fontsize=10.5)
ax_e.set_ylim(0, 1.3)
ax_e.set_ylabel("Share of the atlas compounds")
panel(ax_e, "E. The applicability domains of the two\nendpoints over the whole atlas\n(leverage against each "
            "endpoint's own h*)")
ax_e.legend(fontsize=9.5, frameon=False, ncol=2, loc="upper left")
ax_e.grid(axis="y", color="0.93", lw=0.7, zorder=0)

# ---- F ----------------------------------------------------------------------------------------------------------
ax_f.scatter(fu_row[ok_f], resid_pca[ok_f], s=14, c="#6A3D9A", alpha=0.45, linewidths=0, zorder=3)
ax_f.axhline(0, color="0.35", lw=1.1, zorder=4)
if np.isfinite(rho_fu):
    ax_f.text(0.03, 0.96, f"Spearman rho = {rho_fu:+.2f} (p = {p_fu:.1e})\nn = {int(ok_f.sum())} rows\n"
                          f"{overlap} of the LC compounds are also fitted\nby the protein-binding model",
              transform=ax_f.transAxes, fontsize=9.5, va="top",
              bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.6"))
ax_f.set_xlabel("Predicted log10 fraction unbound (PCA clusters)")
ax_f.set_ylabel("Retention apex residual\n(observed minus predicted)")
panel(ax_f, "F. The predicted fraction unbound against\nwhat the retention model gets wrong")
ax_f.grid(color="0.93", lw=0.7, zorder=0)

headline(fig, "Transfer between the endpoints: what the protein-binding model carries over to retention",
         f"The two endpoints are fitted separately and share only the cluster design. Each method's own model is "
         f"refitted here on its own selected features plus {len(TRANSFER_NAMES)} transferred ones (the predicted "
         f"log10 fraction unbound, the cluster posterior and the mixture confidence) and scored on the same held-out "
         f"rows. Nothing in either endpoint's own results is changed. The predicted fraction unbound is the "
         f"protein-binding model's fitted value for the {overlap} LC compounds it also fitted and an out-of-sample "
         f"prediction for the rest.")
rel = f"{FOLDER}/Transfer from protein binding.png"
fig.savefig(ROOT / rel, bbox_inches="tight")
plt.close(fig)

# =================================================================================================================
# the numbers
# =================================================================================================================
summary = {
    "transferred_features": TRANSFER_NAMES,
    "fitted_by_both_models": overlap,
    "held_out_error": transfer_scores,
    "shap_against_residual": residual_links,
    "phase_pair": {k: v for k, v in phase_delta.items() if k not in ("compounds", "bip_apex", "c18_apex", "delta")},
    "phase_delta_features": delta_links,
    "applicability_overlap": domain,
    "predicted_fu_against_residual": {"spearman": float(rho_fu) if np.isfinite(rho_fu) else None,
                                      "p_value": float(p_fu) if np.isfinite(p_fu) else None,
                                      "n": int(ok_f.sum())},
    "figure": rel,
}
(OUT / "transfer.json").write_text(json.dumps(plain(summary), indent=1, sort_keys=True))
helped = sum(1 for s in transfer_scores for r in transfer_scores[s] if np.isfinite(r["delta_rmse"])
             and r["delta_rmse"] < 0)
total = sum(1 for s in transfer_scores for r in transfer_scores[s] if np.isfinite(r["delta_rmse"]))
print(f"transfer: {helped} of {total} set-method models have a lower held-out RMSE with the {len(TRANSFER_NAMES)} "
      f"transferred features; {overlap} LC compounds are fitted by both endpoints -> {rel}, transfer.json")
