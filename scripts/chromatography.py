"""Chromatography database: QSRR retention data, each data file matched to its column and method, retention normalized.

Column: the sample-list comments give the phase and length of the column in use; QQQ LC Methods gives the Column ID
listed for each inlet file and MassLynx workbook (batch); Column Inventory gives every column's dimensions and
particle. Additive: the sample-list comment, else the column comment, else the last additive stated earlier in the
same batch, else QQQ LC Methods. One method = gradient program (inlet file) + column + additive.

For every method (Snyder and Dolan, linear solvent strength):
  V0 = pi (d/2)^2 L epsilon     column void volume; epsilon by particle type (POROSITY)
  t0 = V0 / F                   void time;  t_D = V_D / F   dwell time of the LC system (DWELL_VOLUME_ML)
  t_G = end of gradient - end of initial hold;  delta_phi = (final - initial % organic) / 100
  G = t_G F / V0                gradient volume in column volumes;  k* = G / (delta_phi S)
For every peak:
  k_app = (RT - t0 - t_D) / t0
  % organic from the gradient table (Waters curves: 6 linear, 5 convex 1 - (1 - x)^2, 7 concave x^2) at the peak
  start (RT - W/2), apex (RT) and end (RT + W/2): as programmed at that time, and at the column outlet (programmed
  at t - t0 - t_D, the composition that carried the peak off the column). A point leaving the column after the
  program has begun returning to initial conditions gets the highest % organic of the program at the outlet.
Common scale: k_app of every method mapped onto the reference method (the reversed-phase method with the most
compounds) by a straight line fitted to the compounds both share (medians over injections); a method is used on the
common scale when it shares MIN_SHARED compounds, the slope is positive and R2 >= MIN_R2.
Left out of the model (kept in every table with the reason): every peak of REJECTED_COMPOUNDS; peaks before
EARLY_RT_MIN (the compound keeps its later
peaks); with SPE_MIX_OWN_FIRST, the SPE Screening Mix peak of a compound that has its own injection on the same
method; with NOT_DETECTED_OUT, peaks at the injection front (at or before
the void t0 + V_extra / F, V_extra from the void time observed on VOID_REFERENCE) or at the end-of-run step; with
GRADIENT_ONLY, peaks whose apex left the column outside the ramp, where the composition carrying the peak off is the
initial mixture or the highest the program ever held rather than one the gradient chose; with SPLIT_MIN, the losing
group where one compound's repeated injections on one method fall into groups further than SPLIT_MIN apart, which are
two different peaks and not one peak's scatter (the group with the most injections is the compound's, a tie going to
the group nearer its place on the common scale fitted from the cells whose injections agree); with
OUTLIER_MIN, every compound with an outlier among repeated injections on one method (one injection more than
OUTLIER_MIN from the median of 3 or more, or 2 injections more than OUTLIER_MIN apart); HILIC peaks; analytes
without a structure.

Input : data/ (Peaks, Inlet Parameters, Pressure and Temperature, Column Inventory, QQQ LC Methods,
        QSRR Working Spreadsheet); table compounds
Output: tables lc_columns, lc_methods, lc_runs, lc_data_files, lc_analytes, lc_peaks, lc_common_scale,
        and output/chromatography.xlsx
Usage : python scripts/chromatography.py <database.db>
"""
import hashlib
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

FILES = Path(__file__).resolve().parent.parent / "data"   # the raw inputs sit flat in data/
DWELL_VOLUME_ML = 0.073                       # ACQUITY UPLC I-Class (Waters knowledge base WKB16115)
POROSITY = {"fully porous": 0.68, "superficially porous": 0.52}
SUPERFICIALLY_POROUS = ("Raptor", "Accucore", "Poroshell")   # brands with core-shell particles
PHASE_OF_COLUMN = {1: "Biphenyl", 2: "Biphenyl"}             # Restek Raptor columns used as the Biphenyl (BiP) columns
S = 4.0                                       # LSS solvent-strength parameter, one value for small molecules
REFERENCE_METHOD = None                       # None = reversed-phase method with the most compounds
MIN_SHARED = 5                                # compounds a method must share with the reference to be mapped
MIN_R2 = 0.8                                  # a method is used on the common scale only if its line fits this well
OUTLIER_MIN = None                            # min: a compound whose repeated injections on one method lie further
#                                               apart than this is left out; None keeps every injection
GRADIENT_ONLY = True                          # True keeps only the peaks whose column-outlet composition was on the
#                                               ramp. Outside it the compound is not eluting at a composition the
#                                               gradient chose: before the ramp reaches the detector it leaves with the
#                                               initial mixture, and after the ramp is over it leaves at the highest
#                                               % organic the program ever held, which pins the model target at 0 or 1.
SPLIT_MIN = 0.5                               # min: repeated injections of one compound on one method that fall this
#                                               far apart are two peaks, not one peak's scatter (about six median peak
#                                               widths). The group holding the most injections is the compound's peak;
#                                               a tie goes to the group nearer the compound's place on the common
#                                               scale. None averages every injection, wherever it eluted.
REJECTED_COMPOUNDS = ("Tetracycline", "Doxycycline", "Valproic Acid")   # rejected on review (20261207): every peak
#                                               of these is left out, on every method, before anything is fitted
REJECTED_REASON = "compound rejected on review"
EARLY_RT_MIN = 1.0                            # min: a peak before this is left out (the compound keeps its later peaks)
SPE_MIX_OWN_FIRST = True                      # an SPE Screening Mix peak is left out when its compound has a peak of its
#                                               own injection on the same method; False uses every SPE mix peak
NOT_DETECTED_OUT = False                      # True leaves out peaks at the injection front and the end-of-run step
VOID_REFERENCE = ("QSRR20250603-008 (BiP, 20 min) | Column 2 | 0.1% formic acid", 0.98)   # observed void time
#   (min) of one method; (void - t0) x F = extra-column volume, which sets the void of every method: t0 + V_extra / F
FRONT_TOLERANCE_MIN = 0.10                    # min: a peak this close to the void, or earlier, is the injection front
WORKBOOK_BATCH = {"1": "20250603", "2": "20250630", "3": "20250812", "5": "20251004", "6": "20260812"}
ADDITIVES = [  # first pattern found in a comment names the additive
    (r"\bTEA\b", "0.08% formic acid + 0.3% TEA"), (r"[Nn]eutral|no additives", "none (neutral)"),
    (r"[Aa]mmonium [Ff]ormate", "ammonium formate (pH 3.88)"), (r"[Ff]ormic [Aa]cid|\bFA\b", "0.1% formic acid")]
db = Path(sys.argv[1])

# ---- columns -----------------------------------------------------------------------------------------------------------
inventory = pd.read_excel(FILES / "Column Inventory.xlsx", header=None, skiprows=3, usecols="B:L",
                          names=["column_id", "vendor", "description", "part_number", "uplc_qqq", "hplc_tof", "lab",
                                 "condition", "application", "qsrr_data", "post_column_infusion"]).dropna(subset=["column_id"])
columns = []
for c in inventory.itertuples(index=False):
    d = str(c.description)
    dims = sorted(float(x) for x in re.search(r"([\d.]+)\s*x\s*([\d.]+)\s*mm", d).groups())
    particle = "superficially porous" if any(b in d for b in SUPERFICIALLY_POROUS) else "fully porous"
    phase = PHASE_OF_COLUMN.get(int(c.column_id)) or ("Amide HILIC" if "Amide" in d else "HILIC" if "HILIC" in d
                                                     else "C18" if "C18" in d else None)
    columns.append({"column_id": int(c.column_id), "vendor": c.vendor, "description": d,
                    "part_number": str(c.part_number), "stationary_phase": phase, "length_mm": dims[1],
                    "inner_diameter_mm": dims[0], "particle_um": float(re.search(r"([\d.]+)\s*um", d).group(1)),
                    "particle_type": particle, "total_porosity": POROSITY[particle],
                    "reversed_phase": int(d.startswith("RP")), "uplc_qqq": c.uplc_qqq})
columns = pd.DataFrame(columns).set_index("column_id")

# ---- QQQ LC Methods: (inlet file, batch) -> listed column IDs and additive ---------------------------------------------
listed = []
for ws in load_workbook(FILES / "QQQ LC Methods.xlsx", data_only=True, read_only=True).worksheets:
    rows = [r for r in ws.iter_rows(values_only=True)]
    head = [str(h).strip() if h else "" for h in rows[0]]
    first = dict(zip(head, rows[1]))
    for r in rows[1:]:
        book = r[head.index("Masslynx Workbook")] if "Masslynx Workbook" in head else None
        if book:
            group = re.search(r"Group (\d+)", book).group(1)
            listed.append({"sheet": ws.title, "inlet_stem": re.sub(r"\s*\(.*", "", str(first["Gradient ID"])),
                           "phase": re.search(r"\((\w+),", str(first["Gradient ID"])).group(1),
                           "batch": WORKBOOK_BATCH.get(group), "column_id": int(first["Column ID"]),
                           "additive": first["Additive"]})
listed = pd.DataFrame(listed)

# ---- runs (rows of Inlet Parameters.xlsx): column, additive, method ----------------------------------------------------
inlet = pd.read_excel(FILES / "Inlet Parameters.xlsx")
inlet["run_id"] = np.arange(1, len(inlet) + 1)
inlet["batch"] = inlet.Batch.astype(str)
NAME_PHASE = {"BiP": "Biphenyl", "C18": "C18", "HI": "HILIC"}
VALVE_PHASE = {"Column 1": "C18", "Column 2": "Biphenyl"}


def text(x):
    return "" if pd.isna(x) else str(x)


def comment_lengths(comment):
    """Column length (mm) per phase named in a sample-list column comment."""
    found = {}
    pair = re.search(r"C18 \((\d+) mm\) vs Biphenyl Column \((\d+) mm\)", comment)
    if pair:
        return {"C18": float(pair.group(1)), "Biphenyl": float(pair.group(2))}
    phase = ("HILIC" if "HILIC" in comment else "Biphenyl" if re.search(r"Biphenyl|BiP", comment)
             else "C18" if "C18" in comment else None)
    length = (re.search(r"(\d+)\s*x\s*2\.1\s*mm", comment) or re.search(r"(\d+)\s*mm", comment))
    if phase and length:
        found[phase] = float(length.group(1))
    return found


def match_column(run):
    """(column ID or None, how it was matched, QQQ LC Methods sheets, listed IDs, note)."""
    phase = NAME_PHASE.get((re.search(r"\((\w+),", run["Inlet file"]) or [None, None])[1]) \
        or VALVE_PHASE.get(run["Column valve position"])
    stem = re.sub(r"\s*\(.*", "", run["Inlet file"])
    here = listed[(listed.inlet_stem == stem) & (listed.batch == run.batch)
                  & (listed.phase.map(NAME_PHASE) == phase)]
    sheets, ids = "; ".join(here.sheet), "; ".join(map(str, sorted(set(here.column_id))))
    length = comment_lengths(text(run["Column comment (latest above)"])).get(phase)
    if length is None:
        return None, f"column comment does not give the {phase} column", sheets, ids, ""
    fits = columns[(columns.stationary_phase == phase) & (columns.length_mm == length)
                   & (columns.inner_diameter_mm == 2.1)]
    agree = [i for i in here.column_id.unique() if i in fits.index]
    note = ""
    if len(here) and not agree:
        note = (f"QQQ LC Methods lists Column {ids} for this inlet file in this workbook; the sample-list comment "
                f"gives a {length:g} mm {phase} column")
    elif len(here.column_id.unique()) > len(agree):
        note = f"QQQ LC Methods also lists Column {ids} for this inlet file in this workbook"
    if len(agree) == 1:
        return int(agree[0]), "QQQ LC Methods + sample-list comment", sheets, ids, note
    comment = text(run["Column comment (latest above)"]).lower()
    words = {i: set(re.findall(r"[a-z][a-z0-9-]+", columns.at[i, "description"][3:].lower())) for i in fits.index}
    shared = set.intersection(*words.values()) if words else set()
    named = [i for i in fits.index if all(w in comment for w in words[i] - shared)]
    if len(named) == 1:
        return int(named[0]), "sample-list comment + Column Inventory", sheets, ids, note
    batch = listed[(listed.batch == run.batch) & listed.column_id.isin(fits.index)]
    if batch.column_id.nunique() == 1:
        return int(batch.column_id.iloc[0]), ("same column as QQQ LC Methods lists for a "
                                               f"{length:g} mm {phase} column in this workbook"), sheets, ids, note
    return None, f"{len(fits)} inventory columns fit a {length:g} mm {phase} column", sheets, ids, note


def stated_additive(*comments):
    for comment in comments:
        for pattern, additive in ADDITIVES:
            if re.search(pattern, text(comment)):
                return additive
    return None


runs = []
for _, run in inlet.iterrows():
    column_id, how, sheets, ids, note = match_column(run)
    runs.append({"run_id": run.run_id, "batch": run.batch, "inlet_file": run["Inlet file"],
                 "sample_comment": text(run["Sample list comment (nearest above)"]) or None,
                 "column_comment": text(run["Column comment (latest above)"]) or None,
                 "column_valve": run["Column valve position"], "column_id": column_id, "column_match": how,
                 "lc_methods_sheet": sheets or None, "lc_methods_column_id": ids or None, "lc_methods_note": note or None,
                 "first_file": run["First data file"], "n_data_files": int(run["Data files (n)"]),
                 "additive_sample": stated_additive(run["Sample list comment (nearest above)"]),
                 "additive_column": stated_additive(run["Column comment (latest above)"])})
runs = pd.DataFrame(runs).sort_values(["batch", "first_file", "run_id"])
last = {}
for i, r in runs.iterrows():   # additive in effect: stated for the run, else the last one stated in the batch
    if r.additive_sample:
        runs.at[i, "additive"], runs.at[i, "additive_source"] = r.additive_sample, "sample-list comment"
    elif r.additive_column:
        runs.at[i, "additive"], runs.at[i, "additive_source"] = r.additive_column, "column comment"
    elif r.batch in last:
        runs.at[i, "additive"], runs.at[i, "additive_source"] = last[r.batch], "last additive stated in this batch"
    else:
        lm = listed[(listed.batch == r.batch) & (listed.inlet_stem == re.sub(r"\s*\(.*", "", r.inlet_file))]
        runs.at[i, "additive"] = stated_additive(*lm.additive) if len(lm) else "not stated"
        runs.at[i, "additive_source"] = "QQQ LC Methods" if len(lm) else "not stated"
    last[r.batch] = runs.at[i, "additive"]
runs = runs.sort_values("run_id").reset_index(drop=True)
program = ["Flow rate (mL/min)", "Organic solvent", "Gradient table (time min / % organic, curve)"]
runs = runs.merge(inlet[["run_id"] + program + ["Initial % organic", "Initial hold end (min)", "Gradient end (min)",
                                                 "Final % organic", "Gradient curve", "Column temperature target (C)"]],
                  on="run_id")

# ---- methods: gradient program + column + additive ---------------------------------------------------------------------
matched = runs[runs.column_id.notna()].copy()
matched["column_id"] = matched.column_id.astype(int)
matched["base"] = [f"{r.inlet_file} | Column {r.column_id} | {r.additive}" for r in matched.itertuples()]
matched["program"] = matched[program].astype(str).agg(" | ".join, axis=1)
variants = matched.groupby("base").program.transform(lambda p: p.map({v: k for k, v in enumerate(dict.fromkeys(p))}))
counts = matched.groupby("base").program.transform("nunique")
matched["method"] = [b if n == 1 else f"{b} | program {chr(97 + v)}" for b, n, v in zip(matched.base, counts, variants)]
methods = matched.drop_duplicates("method").sort_values(["inlet_file", "column_id", "additive", "method"])
methods = methods.reset_index(drop=True)
methods["method_id"] = np.arange(1, len(methods) + 1)
runs = runs.merge(matched[["run_id", "method"]], on="run_id", how="left").merge(
    methods[["method", "method_id"]], on="method", how="left")


def gradient(table):
    """[(time min, % organic, curve)] from the inlet gradient table text."""
    rows = re.findall(r"([\w.]+) / ([\d.]+) \(([^)]+)\)", table)
    return [(0.0 if t.lower().startswith("init") else float(t), float(v), c) for t, v, c in rows]


def organic(steps, t):
    """Programmed % organic at time t (x = fraction of the segment elapsed)."""
    if not np.isfinite(t):
        return np.nan
    if t <= steps[0][0]:
        return steps[0][1]
    for (t0_, v0_, _), (t1_, v1_, c) in zip(steps, steps[1:]):
        if t <= t1_:
            if c == "1":
                return v1_
            if c == "11":
                return v1_ if t >= t1_ else v0_
            x = (t - t0_) / (t1_ - t0_) if t1_ > t0_ else 1.0
            shape = {"6": x, "5": 1 - (1 - x) ** 2, "7": x ** 2}.get(c)
            return np.nan if shape is None else v0_ + shape * (v1_ - v0_)
    return steps[-1][1]


def hold_end(steps):
    """(index of the ramp's end, time the program leaves that composition to return to initial conditions)."""
    times, values = [s[0] for s in steps], [s[1] for s in steps]
    top = int(np.argmin(values)) if values[0] == max(values) else int(np.argmax(values))   # HILIC ramps down
    return top, next((times[i] for i in range(top + 1, len(times)) if values[i] == values[top]), times[top])


def segment(steps, t):
    times, values = [s[0] for s in steps], [s[1] for s in steps]
    top, hold = hold_end(steps)
    start = next((times[i - 1] for i in range(1, len(times)) if values[i] != values[i - 1]), times[-1])
    if t < start:
        return "initial hold"
    if t <= times[top]:
        return "gradient"
    return "final hold" if t <= hold else "return and re-equilibration"


def common_scale(kept, reference=None):
    """Every method's k_app mapped onto one reference method by a straight line through the compounds both share.

    Returns the table of lines, the reference method_id, and the median k_app of every compound on every method.
    Called twice: once on the cells that are not split, to say where a compound belongs when its injections
    disagree, and once on everything the model keeps, which is the scale the database stores."""
    med = kept.groupby(["method_id", "compound_id"]).k_app.median().unstack(0)
    ref = reference if reference is not None else \
        int(med.notna().sum().sort_values(ascending=False, kind="stable").index[0])
    lines = []
    for method_id in med.columns:
        both = med[[ref, method_id]].dropna()
        if method_id == ref:
            lines.append((method_id, ref, len(both), 0.0, 1.0, 1.0, 1))
        elif len(both) < 2:
            lines.append((method_id, ref, len(both), None, None, None, 0))
        else:
            slope, intercept = np.polyfit(both[method_id], both[ref], 1)
            fit = intercept + slope * both[method_id]
            r2 = 1 - ((both[ref] - fit) ** 2).sum() / ((both[ref] - both[ref].mean()) ** 2).sum()
            lines.append((method_id, ref, len(both), float(intercept), float(slope), float(r2),
                          int(len(both) >= MIN_SHARED and slope > 0 and r2 >= MIN_R2)))
    return (pd.DataFrame(lines, columns=["method_id", "reference_method_id", "n_shared", "intercept", "slope", "r2",
                                         "used"]), ref, med)


def groups_of(rt, limit):
    """Indices of each group of injections, split wherever consecutive retention times fall more than `limit` minutes
    apart. One group means the injections agree on where the peak is."""
    order = rt.sort_values()
    return [sub.index for _, sub in order.groupby((order.diff() > limit).cumsum())]


col = columns.loc[methods.column_id]
methods["flow_ml_min"] = methods["Flow rate (mL/min)"].astype(float)
methods["void_volume_ml"] = (np.pi * (col.inner_diameter_mm.to_numpy() / 20) ** 2 * col.length_mm.to_numpy() / 10
                             * col.total_porosity.to_numpy())
methods["void_time_min"] = methods.void_volume_ml / methods.flow_ml_min
methods["dwell_volume_ml"] = DWELL_VOLUME_ML
methods["dwell_time_min"] = DWELL_VOLUME_ML / methods.flow_ml_min
methods["gradient_time_min"] = methods["Gradient end (min)"] - methods["Initial hold end (min)"]
methods["delta_phi"] = (methods["Final % organic"] - methods["Initial % organic"]) / 100
methods["gradient_volume_cv"] = methods.gradient_time_min * methods.flow_ml_min / methods.void_volume_ml
methods["k_star"] = methods.gradient_volume_cv / (methods.delta_phi.abs() * S)
methods["reversed_phase"] = col.reversed_phase.to_numpy()

# ---- peaks ---------------------------------------------------------------------------------------------------------------
peaks = pd.read_excel(FILES / "Peaks.xlsx")
files = inlet.assign(data_file=inlet["Data files"].str.split("; ")).explode("data_file")[["data_file", "run_id"]]
peaks = peaks.merge(files, left_on="Data file", right_on="data_file", how="left")
missing_run = peaks.run_id.isna().sum()
peaks = peaks.merge(runs[["run_id", "method_id"]], on="run_id", how="left")
unmatched = peaks[peaks.method_id.isna()]
peaks = peaks[peaks.method_id.notna()].copy()
peaks["method_id"] = peaks.method_id.astype(int)
m = methods.set_index("method_id")
steps = {i: gradient(t) for i, t in m["Gradient table (time min / % organic, curve)"].items()}
t0 = peaks.method_id.map(m.void_time_min)
td = peaks.method_id.map(m.dwell_time_min)
rt, w = peaks["Peak RT (min)"], peaks["Peak width (min)"]
for name, t in (("start", rt - w / 2), ("apex", rt), ("end", rt + w / 2)):
    peaks[f"organic_programmed_{name}_pct"] = [organic(steps[i], x) for i, x in zip(peaks.method_id, t)]
    peaks[f"organic_outlet_{name}_pct"] = [organic(steps[i], x) for i, x in zip(peaks.method_id, t - t0 - td)]
peaks["k_app"] = (rt - t0 - td) / t0
peaks["elution_segment"] = [segment(steps[i], x) for i, x in zip(peaks.method_id, rt - t0 - td)]
# A peak (start, apex or end) leaving the column after a reversed-phase program has begun returning to initial
# conditions was carried off by the highest % organic of the program: its column-outlet % organic is that maximum.
returning = peaks.method_id.map({i: hold_end(s)[1] for i, s in steps.items()})
highest = peaks.method_id.map({i: max(v for _, v, _ in s) for i, s in steps.items()})
reversed_phase = peaks.method_id.map(m.reversed_phase) == 1
for name, t in (("start", rt - w / 2), ("apex", rt), ("end", rt + w / 2)):
    late = reversed_phase & ((t - t0 - td) > returning)
    peaks.loc[late, f"organic_outlet_{name}_pct"] = highest[late]

working = pd.read_excel(FILES / "QSRR Working Spreadsheet.xlsx", sheet_name="Analytes")
con = sqlite3.connect(db)
compounds = pd.read_sql("SELECT compound_id, name FROM compounds", con).set_index("compound_id").name
known = working["Compound ID"].dropna().astype(int)
wrong = [(a, n) for a, i, n in zip(working.Analyte, working["Compound ID"], working.Compound)
         if pd.notna(i) and str(compounds.get(int(i), "")).strip() != str(n).strip()]
if wrong:
    sys.exit(f"QSRR Working Spreadsheet.xlsx and compound_list.csv disagree for {wrong[:3]}; "
             "run scripts/qsrr_working_spreadsheet.py again")
analyte_compound = dict(zip(working.Analyte, working["Compound ID"]))
peaks["compound_id"] = peaks.Analyte.map(analyte_compound).astype("Int64")

# ---- peaks left out of the model ----------------------------------------------------------------------------------------
# Every peak of REJECTED_COMPOUNDS, then peaks before EARLY_RT_MIN. With SPE_MIX_OWN_FIRST, also the SPE Screening
# Mix peak (short scheduled MRM windows) of
# a compound that has its own injection on the same method; with NOT_DETECTED_OUT, peaks at the injection front or
# the end-of-run step; with OUTLIER_MIN, every
# compound with an outlier among repeated injections on one method (one injection more than OUTLIER_MIN from the
# median of 3 or more, or two injections more than OUTLIER_MIN apart).
reason = pd.Series(None, index=peaks.index, dtype=object)
reason[peaks.method_id.map(m.reversed_phase) == 0] = "HILIC column (not reversed phase)"
reason[peaks.compound_id.isna()] = "no structure in the compound list"
# Rejected compounds first, so a rejection is never hidden behind another reason: they leave the model on every
# method and are gone from the common scale, the tensors and every figure that follows.
rejected_ids = {i for i, n in compounds.items() if str(n).strip() in REJECTED_COMPOUNDS}
reason[peaks.compound_id.isin(rejected_ids) & reason.isna()] = REJECTED_REASON
spe_mix = peaks.Flag.fillna("").str.contains("SPE Screening Mix")
if SPE_MIX_OWN_FIRST:
    own = set(zip(peaks.compound_id[~spe_mix & reason.isna()], peaks.method_id[~spe_mix & reason.isna()]))
    has_own = pd.Series([(c, k) in own for c, k in zip(peaks.compound_id, peaks.method_id)], index=peaks.index)
    reason[spe_mix & has_own & reason.isna()] = "SPE Screening Mix injection (own injection on this method)"
names = methods.set_index("method_id").method
early = (peaks["Peak RT (min)"] < EARLY_RT_MIN) & reason.isna()
reason[early] = f"peak before {EARLY_RT_MIN:g} min"
# The void of each method: t0 + extra-column volume / F, the extra volume from the void time observed on
# VOID_REFERENCE. A peak at or before it is at the injection front; a peak leaving the column after the program began
# returning to initial conditions is at the end-of-run step.
ref_void = methods[methods.method == VOID_REFERENCE[0]]
if ref_void.empty:
    sys.exit(f"VOID_REFERENCE method not found: {VOID_REFERENCE[0]}")
extra_volume = float((VOID_REFERENCE[1] - ref_void.void_time_min.iloc[0]) * ref_void.flow_ml_min.iloc[0])
void_rt = peaks.method_id.map(m.void_time_min + extra_volume / m.flow_ml_min)
if NOT_DETECTED_OUT:
    reason[(peaks["Peak RT (min)"] <= void_rt + FRONT_TOLERANCE_MIN) & reason.isna()] = \
        "not detected: peak at the injection front (at or before the void)"
    reason[(peaks.elution_segment == "return and re-equilibration") & reason.isna()] = \
        "not detected: peak at the end-of-run step (after the gradient began returning)"
if GRADIENT_ONLY:
    off_ramp = (peaks.elution_segment != "gradient") & reason.isna()
    reason[off_ramp] = ("left the column " + peaks.elution_segment[off_ramp].astype(str)
                        + ", not while the gradient was passing the detector")

# Repeated injections of one compound on one method that fall into groups further than SPLIT_MIN apart are two
# different peaks, and only one of them can be the compound: averaging them puts the target where nothing eluted.
# The group holding the most injections wins. A tie goes to whichever group sits nearer the compound's place on the
# common scale, which is fitted here from the cells whose injections do agree, so no split cell helps decide another.
split_note = pd.Series(dtype=object)
if SPLIT_MIN is not None:
    kept = peaks[reason.isna()]
    splits = {key: g for key, g in kept.groupby(["compound_id", "method_id"])
              if len(groups_of(g["Peak RT (min)"], SPLIT_MIN)) > 1}
    agree = kept.drop(index=[i for g in splits.values() for i in g.index])
    lines, ref, med = common_scale(agree)
    usable = lines[lines.used == 1].set_index("method_id")
    loser, note = [], {}
    for (compound_id, method_id), g in splits.items():
        found = groups_of(g["Peak RT (min)"], SPLIT_MIN)
        sizes = [len(i) for i in found]
        best = [i for i, n in zip(found, sizes) if n == max(sizes)]
        how = "most injections"
        if len(best) > 1 and method_id in usable.index and compound_id in med.index:
            # Where the compound sits on the reference method, from its other methods, mapped back onto this one.
            elsewhere = [usable.intercept[j] + usable.slope[j] * med.at[compound_id, j] for j in usable.index
                         if j != method_id and pd.notna(med.at[compound_id, j])]
            if elsewhere:
                want = (float(np.median(elsewhere)) - usable.intercept[method_id]) / usable.slope[method_id]
                best = [min(best, key=lambda i: abs(float(peaks.k_app[i].median()) - want))]
                how = "common scale"
        keep = best[0]
        for i in found:
            if i is not keep:
                loser.extend(i)
        where = ", ".join(f"{peaks['Peak RT (min)'][i].median():.2f}" for i in found)
        note[(compound_id, method_id)] = (f"{len(found)} groups at {where} min; kept "
                                          f"{peaks['Peak RT (min)'][keep].median():.2f} min by {how}")
    reason[peaks.index.isin(loser)] = ("another group of this compound's injections on this method held more peaks "
                                       "or sat nearer its place on the common scale")
    split_note = pd.Series(note)
outlier_where = pd.Series(dtype=object)
if OUTLIER_MIN is not None:
    kept = peaks[reason.isna()]
    by_row = kept.groupby(["compound_id", "method_id"])["Peak RT (min)"]
    n_inj, rt_med = by_row.transform("size"), by_row.transform("median")
    spread = by_row.transform(lambda r: r.max() - r.min())
    outlier = (((n_inj >= 3) & ((kept["Peak RT (min)"] - rt_med).abs() > OUTLIER_MIN))
               | ((n_inj == 2) & (spread > OUTLIER_MIN)))
    outlier_where = kept[outlier].groupby("compound_id").method_id.agg(
        lambda x: "; ".join(names[i] for i in sorted(set(x))))
    removed = peaks.compound_id.isin(outlier_where.index) & reason.isna()
    reason[removed] = ("compound left out: repeated injections more than " + f"{OUTLIER_MIN:g} min apart on "
                       + peaks.compound_id[removed].map(outlier_where))
peaks["left_out"] = reason

pt = pd.read_excel(FILES / "Pressure and Temperature.xlsx").merge(files, left_on="Data file", right_on="data_file")
pressure = pt.merge(runs[["run_id", "method_id"]], on="run_id").groupby("method_id")["System pressure mean (psi)"]
methods["pressure_median_psi"] = methods.method_id.map(pressure.median())

# ---- common scale: every method onto the reference method --------------------------------------------------------------
scale, ref, _ = common_scale(peaks[peaks.left_out.isna()],
                             methods.set_index("method").method_id[REFERENCE_METHOD] if REFERENCE_METHOD else None)

# ---- database ----------------------------------------------------------------------------------------------------------
methods["column_temperature_c"] = methods["Column temperature target (C)"]
methods["organic_solvent"], methods["gradient_table"] = methods["Organic solvent"], methods[program[2]]
methods["initial_organic_pct"], methods["final_organic_pct"] = methods["Initial % organic"], methods["Final % organic"]
methods["initial_hold_min"], methods["gradient_end_min"] = methods["Initial hold end (min)"], methods["Gradient end (min)"]
methods["gradient_curve"] = methods["Gradient curve"].astype(str)
method_cols = ["method_id", "method", "inlet_file", "column_id", "additive", "reversed_phase", "organic_solvent",
               "flow_ml_min", "initial_organic_pct", "initial_hold_min", "gradient_end_min", "final_organic_pct",
               "gradient_curve", "gradient_table", "column_temperature_c", "void_volume_ml", "void_time_min",
               "dwell_volume_ml", "dwell_time_min", "gradient_time_min", "delta_phi", "gradient_volume_cv", "k_star",
               "pressure_median_psi"]
tables = {
    "lc_columns": columns.reset_index()[["column_id", "vendor", "description", "part_number", "stationary_phase",
                                         "length_mm", "inner_diameter_mm", "particle_um", "particle_type",
                                         "total_porosity"]],
    "lc_methods": methods[method_cols],
    "lc_runs": runs[["run_id", "batch", "inlet_file", "sample_comment", "column_comment", "column_valve", "method_id",
                     "column_match", "additive_source", "lc_methods_sheet", "lc_methods_column_id", "lc_methods_note",
                     "n_data_files"]],
    "lc_data_files": pt.rename(columns={"Data file": "data_file_", "System pressure minimum (psi)": "pressure_min_psi",
                                        "System pressure mean (psi)": "pressure_mean_psi",
                                        "System pressure maximum (psi)": "pressure_max_psi",
                                        "Column temperature mean (C)": "column_temperature_mean_c",
                                        "Sample temperature mean (C)": "sample_temperature_mean_c"})[
        ["data_file", "run_id", "pressure_min_psi", "pressure_mean_psi", "pressure_max_psi",
         "column_temperature_mean_c", "sample_temperature_mean_c"]],
    "lc_analytes": pd.DataFrame({"analyte": working.Analyte, "compound_id": working["Compound ID"].astype("Int64"),
                                 "labelled_internal_standard": (working["Labelled internal standard"] == "Yes")
                                 .astype(int), "structure_source": working["Structure source"]}),
    "lc_peaks": peaks.rename(columns={"Peak RT (min)": "rt_min", "Peak width (min)": "peak_width_min",
                                      "Width at half height (min)": "half_width_min",
                                      "% Organic at RT (%)": "organic_at_rt_peaks_pct", "Flag": "flag",
                                      "Analyte": "analyte"})[
        ["data_file", "analyte", "run_id", "method_id", "compound_id", "rt_min", "peak_width_min", "half_width_min",
         "organic_at_rt_peaks_pct", "organic_programmed_start_pct", "organic_programmed_apex_pct",
         "organic_programmed_end_pct", "organic_outlet_start_pct", "organic_outlet_apex_pct", "organic_outlet_end_pct",
         "k_app", "elution_segment", "flag", "left_out"]].sort_values(["data_file", "analyte"]),
    "lc_common_scale": scale}
for name, df in tables.items():
    df = df.astype(object).where(df.notna(), None)
    con.executemany(f"INSERT INTO {name} ({', '.join(df.columns)}) VALUES ({', '.join('?' * df.shape[1])})",
                    df.itertuples(index=False, name=None))
digest = hashlib.sha256()
for f in ("Peaks.xlsx", "Inlet Parameters.xlsx", "Pressure and Temperature.xlsx", "Column Inventory.xlsx",
          "QQQ LC Methods.xlsx", "QSRR Working Spreadsheet.xlsx"):
    digest.update((FILES / f).read_bytes())
con.execute("INSERT INTO sources VALUES (?, ?, ?, ?)",
            ("Chromatography", "sha256:" + digest.hexdigest()[:16], None,
             "data/: Peaks, Inlet Parameters, Pressure and Temperature, Column Inventory, QQQ LC Methods, "
             "QSRR Working Spreadsheet"))
con.commit()

# ---- spreadsheet ---------------------------------------------------------------------------------------------------------
names = methods.set_index("method_id").method
uracil = peaks[peaks.Analyte == "Uracil"].groupby("method_id")["Peak RT (min)"].median()
void_check = pd.DataFrame({
    "Method": methods.method, "Flow rate (mL/min)": methods.flow_ml_min, "t0 (min)": methods.void_time_min,
    "Extra-column time (min)": extra_volume / methods.flow_ml_min,
    "Void time (min)": methods.void_time_min + extra_volume / methods.flow_ml_min,
    "Uracil RT, median (min)": methods.method_id.map(uracil)})
summary = peaks.groupby("method_id").agg(**{"Data files": ("data_file", "nunique"), "Peaks": ("data_file", "size"),
                                            "Compounds": ("compound_id", "nunique")})
pressure_range = pressure.agg(["min", "max"]).rename(columns={"min": "Pressure lowest file mean (psi)",
                                                              "max": "Pressure highest file mean (psi)"})
sheet_methods = methods[method_cols].merge(columns[["description", "particle_type", "total_porosity", "length_mm",
                                                    "inner_diameter_mm", "particle_um"]],
                                           left_on="column_id", right_index=True)
sheet_methods = sheet_methods.merge(summary, left_on="method_id", right_index=True, how="left").merge(
    pressure_range, left_on="method_id", right_index=True, how="left")
sheet_scale = scale.assign(method=scale.method_id.map(names), reference=scale.reference_method_id.map(names))
settings = pd.DataFrame(
    [["Dwell volume V_D (mL)", DWELL_VOLUME_ML, "ACQUITY UPLC I-Class, Waters knowledge base WKB16115"],
     ["Total porosity, fully porous", POROSITY["fully porous"], "epsilon in V0 = pi (d/2)^2 L epsilon"],
     ["Total porosity, superficially porous", POROSITY["superficially porous"], ", ".join(SUPERFICIALLY_POROUS)],
     ["Solvent-strength parameter S", S, "one value for small molecules; scales k* only"],
     ["Void time", "t0 = V0 / F", ""], ["Dwell time", "t_D = V_D / F", ""],
     ["Apparent retention factor", "k_app = (RT - t0 - t_D) / t0", ""],
     ["Gradient volume", "G = t_G F / V0", "t_G = gradient end - initial hold end"],
     ["Gradient retention factor", "k* = t_G F / (V0 delta_phi S)", "delta_phi = (final - initial % organic) / 100"],
     ["% organic, programmed", "gradient table at RT - W/2, RT, RT + W/2", "W = tangent baseline peak width"],
     ["% organic, column outlet", "gradient table at (t - t0 - t_D)", "Waters curves 6 linear, 5 convex, 7 concave"],
     ["% organic, leaving during the return", "highest % organic of the program",
      "peak start, apex or end whose outlet time is after the program began returning to initial conditions"],
     ["Common scale", f"k_app(reference) = a + b k_app(method); used with at least {MIN_SHARED} shared compounds, "
                      f"slope > 0 and R2 >= {MIN_R2}", f"reference = {names[ref]}"],
     ["Extra-column volume (mL)", round(extra_volume, 4),
      f"(void - t0) x F from the void time of {VOID_REFERENCE[1]:g} min on {VOID_REFERENCE[0]}; void of each "
      "method = t0 + extra volume / F (sheet Void time check)"],
     ["Injection front and end-of-run step", f"RT <= void + {FRONT_TOLERANCE_MIN:g} min, or apex leaving during the "
      "return", "left out as system signals" if NOT_DETECTED_OUT else "kept"],
     ["Elution on the ramp only", int(off_ramp.sum()) if GRADIENT_ONLY else "kept",
      "peaks left out because the apex left the column during the initial hold, the final hold or the return, where "
      "the composition is not one the gradient chose" if GRADIENT_ONLY else
      "every peak is kept, wherever in the program its apex left the column"],
     ["Split repeated injections", f"{SPLIT_MIN:g} min" if SPLIT_MIN is not None else "averaged",
      f"{len(split_note)} compound-method cells held injections further than {SPLIT_MIN:g} min apart; the group with "
      "the most injections is the compound's peak, a tie decided on the common scale (sheet Split injections)"
      if SPLIT_MIN is not None else "every injection is averaged, wherever it eluted"],
     ["Left out of the model", int(peaks.left_out.notna().sum()),
      "; ".join(x for x in ["SPE Screening Mix peaks of compounds with their own injection on the same method"
                            if SPE_MIX_OWN_FIRST else None,
                            f"peaks before {EARLY_RT_MIN:g} min",
                            "peaks at the injection front or the end-of-run step" if NOT_DETECTED_OUT else None,
                            "peaks that left the column off the ramp" if GRADIENT_ONLY else None,
                            "the losing group where repeated injections split" if SPLIT_MIN is not None else None,
                            f"compounds with repeated injections more than {OUTLIER_MIN:g} min apart on one method"
                            if OUTLIER_MIN is not None else None, "HILIC", "no structure"] if x)
      + " (sheet Left out of the model)"],
     ["Peaks without a method", int(len(unmatched)), "column not matched (sheet Runs)"],
     ["Peaks of data files not in Inlet Parameters", int(missing_run), ""]], columns=["Item", "Value", "Note"])
with pd.ExcelWriter(db.parent / "chromatography.xlsx") as xl:
    columns.reset_index().to_excel(xl, sheet_name="Columns", index=False)
    runs.drop(columns=program + ["first_file", "additive_sample", "additive_column"]).to_excel(
        xl, sheet_name="Runs", index=False)
    sheet_methods.to_excel(xl, sheet_name="Methods", index=False)
    tables["lc_peaks"].merge(names.rename("method"), left_on="method_id", right_index=True).to_excel(
        xl, sheet_name="Peaks", index=False)
    sheet_scale.to_excel(xl, sheet_name="Common scale", index=False)
    if len(split_note):
        pd.DataFrame([(compounds.get(c), names[k], v) for (c, k), v in split_note.items()],
                     columns=["compound", "method", "groups of injections"]).sort_values(
            ["compound", "method"]).to_excel(xl, sheet_name="Split injections", index=False)
    left = peaks[peaks.left_out.notna()].assign(compound=lambda d: d.compound_id.map(compounds))
    left.groupby(["left_out", "compound"], dropna=False).agg(
        peaks=("data_file", "size"), data_files=("data_file", lambda f: "; ".join(sorted(set(f))))).reset_index() \
        .to_excel(xl, sheet_name="Left out of the model", index=False)
    void_check.to_excel(xl, sheet_name="Void time check", index=False)
    settings.to_excel(xl, sheet_name="Source", index=False)
print(f"chromatography: {len(runs)} inlet rows -> {len(methods)} methods on {methods.column_id.nunique()} columns; "
      f"{len(peaks)} peaks of {peaks.compound_id.nunique()} compounds ({len(unmatched)} peaks without a method); "
      f"model uses {int(peaks.left_out.isna().sum())} peaks of {peaks[peaks.left_out.isna()].compound_id.nunique()} "
      f"compounds ({int(reason.fillna('').str.startswith('SPE Screening Mix').sum())} SPE Screening Mix peaks and "
      f"{int(early.sum())} peaks before {EARLY_RT_MIN:g} min left out; "
      f"{int(off_ramp.sum()) if GRADIENT_ONLY else 0} peaks off the ramp; "
      f"{len(split_note)} cells of split injections resolved; {len(outlier_where)} compounds for outliers); "
      f"reference method: {names[ref]}; {int(scale.used.sum())} methods on the common scale -> chromatography.xlsx")
