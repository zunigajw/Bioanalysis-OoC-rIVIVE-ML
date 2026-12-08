"""Shared chemometric settings: the physicochemical properties, the colors, and the figure helpers.

Imported by clusters.py, the tensor scripts, the model scripts and every figure script, so that one change here
reaches all of them. Nothing in this module reads a database or writes a file.

Descriptors fall into three kinds, and kind() decides which a name belongs to:

  Physicochemical property  What the molecule is: weight, lipophilicity, polar surface area, hydrogen bonding,
                            flexibility, volume, partial charge (PHYSICOCHEMICAL), the shape of its conformer
                            ensemble (SHAPE_3D) and how much that shape flexes (FLEX_4D). Properties lead the
                            models, and a property is never dropped in favour of a modifier. Only the five
                            mechanistic blocks of CLUSTERING_BLOCKS (lipophilicity, charge state, polar surface,
                            hydrogen bonding, molecular volume) form the clusters.
  Structural modifier       Counts of rings, heteroatoms and amide bonds (STRUCTURAL), topological indices,
                            fingerprint density, VSA family, BCUT, WHIM, AUTOCORR3D. Fine-tuning only: offered to
                            a model after every property, and kept only if it lowers the cross-validated error. A
                            modifier never leads. It does group the compounds, but only through the modifier
                            matrix: after Nie (Front. Chem. 2022), who reduced a matrix without and a matrix with
                            his interaction-based features separately, clusters.py reduces a property matrix and a
                            modifier matrix on their own and carries both. Nothing is excluded (20261207).

This ordering is what keeps an interpretable property from being masked. The 20261206 run put FpDensityMorgan1,
Kappa2 and fr_ester at the top of the SHAP tables while MolWt, TPSA, NumRotatableBonds, NumHDonors, NumHAcceptors
and LabuteASA had all been dropped from the feature matrix entirely - absorbed by whichever topological index
happened to come first in RDKit's own descriptor order.

Colors: every algorithm keeps its color in every figure, so one algorithm can be followed from the fits to the
controls to the learning curves. The controls are neutral - black for the positive control, greys for the negative
controls - so a control never reads as an algorithm. Cluster colors are unchanged from the earlier figures.
"""
import math
import re

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import proj3d
from sklearn.metrics import silhouette_score

# ---- the properties that form the clusters -------------------------------------------------------------------------
# Order matters: when two are correlated above the limit, the one listed first is kept, so the more directly
# interpretable property survives.
PHYSICOCHEMICAL = {
    "MolWt": "Molecular weight (Da)",
    "MolLogP": "Lipophilicity, log P",
    "TPSA": "Polar surface area (A2)",
    "NumHDonors": "Hydrogen bond donors",
    "NumHAcceptors": "Hydrogen bond acceptors",
    "NumRotatableBonds": "Rotatable bonds",
    "FractionCSP3": "Fraction of sp3 carbons",
    "MolMR": "Molar refractivity (cm3/mol)",
    "LabuteASA": "Accessible surface area (A2)",
    "MaxPartialCharge": "Most positive partial charge",
    "MinPartialCharge": "Most negative partial charge",
    "MaxAbsPartialCharge": "Largest partial charge",
    "MinAbsPartialCharge": "Smallest partial charge",
}
# Structural counts: rings, heteroatoms, amide bonds and atom counts say what a molecule is built of, not a property
# it has, so they never form a cluster (clustered on them and on the conformer spread, PC1-PC3 carried 49% of the
# variance; without them, 61%). In the models they are structural modifiers, except the aromatic ring count, which
# the positive control keeps whatever else happens.
STRUCTURAL = {
    "NumAromaticRings": "Aromatic rings",
    "NumAliphaticRings": "Aliphatic rings",
    "NumSaturatedRings": "Saturated rings",
    "RingCount": "Rings",
    "NumHeterocycles": "Heterocycles",
    "NumHeteroatoms": "Heteroatoms",
    "HeavyAtomCount": "Heavy atoms",
    "NOCount": "Nitrogen and oxygen atoms",
    "NHOHCount": "NH and OH groups",
    "NumAmideBonds": "Amide bonds",
    "NumValenceElectrons": "Valence electrons",
}
# The five properties of the published solubility baseline, used as the positive control of every model.
CONTROL_PROPERTIES = ["MolLogP", "MolWt", "NumRotatableBonds", "NumAromaticRings", "TPSA"]

# ---- 3D and 4D: shape of the conformer ensemble --------------------------------------------------------------------
# 3D: each descriptor is the Boltzmann-weighted average over the compound's conformers (suffix _3D).
# 4D: the spread of the same descriptor across those conformers (suffix _flex) - how much the shape changes when the
# molecule flexes, which a single conformer cannot show. Both are physicochemical properties of the molecule itself
# and both lead the models; only the 3D averages form clusters (CLUSTERING below).
SHAPE_3D = {
    "RadiusOfGyration_3D": "Radius of gyration (A)",
    "NPR1_3D": "Normalized ratio I1/I3 (rod-like)",
    "NPR2_3D": "Normalized ratio I2/I3 (disc-like)",
    "PBF_3D": "Plane of best fit, mean deviation (A)",
}
# Dropped from the design, with their conformer-spread twins. The three raw principal moments of inertia are a mass
# times a squared length, so they follow molecular weight and one another rather than shape; asphericity,
# eccentricity, the inertial shape factor and the spherocity index are algebraic functions of those same three
# moments, which is the same quantity written four more ways. In the 20261206 run their SHAP values sat around zero
# in every cluster table while still diluting the Random Forest splits. What survives is the scale-free pair NPR1
# and NPR2 - the standard two-number description of molecular shape - the radius of gyration for size and the plane
# of best fit for planarity. The labels stay here so the descriptor inventory can still name what was dropped.
SHAPE_DROPPED = {
    "Asphericity_3D": "Asphericity",
    "Eccentricity_3D": "Eccentricity",
    "SpherocityIndex_3D": "Spherocity",
    "InertialShapeFactor_3D": "Inertial shape factor",
    "PMI1_3D": "Principal moment of inertia 1",
    "PMI2_3D": "Principal moment of inertia 2",
    "PMI3_3D": "Principal moment of inertia 3",
}
UNITS_IN_LABEL = {"A", "A2", "Da", "cm3/mol"}   # a trailing unit moves to the end, a qualifier such as (rod-like) stays


def _spread_label(text):
    """'Radius of gyration (A)' -> 'Radius of gyration, conformer spread (A)', keeping the unit last."""
    m = re.fullmatch(r"(.+?) \(([^)]+)\)", text)
    if m and m.group(2) in UNITS_IN_LABEL:
        return f"{m.group(1)}, conformer spread ({m.group(2)})"
    return f"{text}, conformer spread"


FLEX_4D = {f"{n[:-3]}_flex": _spread_label(lab) for n, lab in SHAPE_3D.items()}

# ---- ionization state at blood pH, from ionization.py --------------------------------------------------------------
# These are not RDKit descriptors: they come from output/ionization.safetensors, where each compound's ionizable
# sites are matched against a curated pKa table and given a fractional occupancy by the Henderson-Hasselbalch
# equation at pH 7.4. They exist because the RDKit table describes only the neutral molecule drawn in the SMILES
# string, while plasma protein binding is in large part electrostatic: acids bind albumin, bases prefer
# alpha-1-acid glycoprotein (Kratochwil, Biochem. Pharmacol. 2002), and Toma (Pharm. Res. 2019) measures the
# descriptor shift between the neutral and the ionized form directly. The keys must match the feature names
# ionization.py writes, which is checked where the file is read.
IONIZATION = {
    "logD 7.4": "Distribution coefficient, log D at pH 7.4",
    "Net charge": "Net charge at pH 7.4",
    "Anionic charge": "Anionic charge at pH 7.4",
    "Cationic charge": "Cationic charge at pH 7.4",
    # Retention happens in the mobile phase, near pH 2.7 with 0.1% formic acid, where an acid is neutral and a base
    # is a cation - the reverse of blood for every acid. These names are fixed by ionization.py; the pH they stand
    # for is MOBILE_PH there and travels in the file's metadata.
    "Mobile phase logD": "Distribution coefficient, log D in the mobile phase",
    "Mobile phase net charge": "Net charge in the mobile phase",
    "Mobile phase anionic charge": "Anionic charge in the mobile phase",
    "Mobile phase cationic charge": "Cationic charge in the mobile phase",
    "Mobile phase neutral fraction": "Uncharged fraction in the mobile phase",
    "Strongest acid pKa": "Strongest acidic pKa",
    "Strongest base pKa": "Strongest basic pKa",
    "Neutral fraction": "Uncharged fraction at pH 7.4",
    "Is anion": "Anion at pH 7.4",
    "Is cation": "Cation at pH 7.4",
    "Is zwitterion": "Zwitterion at pH 7.4",
    "Is neutral": "Uncharged at pH 7.4",
    "Lipophilicity, ionized": "Lipophilicity of the ionized species, log P",
    "Lipophilicity shift on ionization": "Lipophilicity shift on ionization, log P",
    "Polar surface area, ionized": "Polar surface area, ionized species (A2)",
    "Labute surface area, ionized": "Accessible surface area, ionized species (A2)",
    "Molar refractivity, ionized": "Molar refractivity, ionized species (cm3/mol)",
    "Hydrogen bond donors, ionized": "Hydrogen bond donors, ionized species",
    "Hydrogen bond acceptors, ionized": "Hydrogen bond acceptors, ionized species",
    # The share of heavy atoms that are aromatic (ionization.py counts them): the continuous measure of the pi
    # system a biphenyl phase stacks against, reviewer-requested beside the ring counts, which stay structural.
    "Aromatic atom fraction": "Aromatic atom fraction",
}
# Every property that leads the models, most interpretable first.
PROPERTIES = {**PHYSICOCHEMICAL, **IONIZATION, **SHAPE_3D, **FLEX_4D}
# The block that forms the clusters, as mechanistic groups: what drives reversed-phase retention and plasma protein
# binding is lipophilicity, charge state, polar surface exposure, hydrogen-bonding capacity and molecular volume.
# Each group is one block; after z-scoring, a block's columns are divided by the square root of its size (block
# scaling), so lipophilicity, charge, polarity, hydrogen bonding and volume contribute equally to the clustering
# whatever the number of descriptors each one has. No endpoint is referenced: the groups are chosen by mechanism,
# the pruning (|r| > PROPERTY_REDUNDANT in clusters.py) and the scaling see only the descriptors. The conformer
# spread, ring and atom counts and the bulk topological descriptors stay out: they are noise for this purpose.
# Lipophilicity is the distribution coefficient at pH 7.4 - the molecule as it is in blood - and not the neutral-form
# log P: the two are collinear (VIF 8-10 side by side) and of the two it is log D that carries the charge state the
# clusters are meant to separate; log P stays a model feature and the positive control. The ionization group lists
# the two pKa's first, so the acid side is carried by a continuous pKa as well as by the charge at pH 7.4 (|r| 0.85
# between them, under PROPERTY_REDUNDANT in clusters.py, so both stay). The extreme Gasteiger partial charges stand
# for local polarity.
CLUSTERING_BLOCKS = {
    "lipophilicity": ["logD 7.4"],
    "ionization": ["Strongest acid pKa", "Strongest base pKa", "Anionic charge", "Cationic charge"],
    "local polarity": ["MaxPartialCharge", "MinPartialCharge"],
    "polar surface": ["TPSA"],
    "hydrogen bonding": ["NumHDonors", "NumHAcceptors"],
    "molecular volume": ["MolMR", "LabuteASA"],
    # Added 20261207 on review: biphenyl retention diverges from C18 through pi-pi stacking, which none of the other
    # blocks measures. The ring counts stay structural modifiers; the fraction is the property.
    "aromaticity": ["Aromatic atom fraction"],
    # Added 20261207. These are this project's answer to Nie's molecular interaction-based features: he docked each
    # analyte against the stationary phase and used the scores as descriptors, which needs a docking licence this
    # project does not have. What it does have is the analyte described in the eluent it actually meets - near pH
    # 2.7 under 0.1% formic acid - rather than in blood, so an acid that is an anion in plasma is uncharged on the
    # column. They were properties already and were being kept out of the space; two of them are among the most
    # selected features of every retention model, and log D in the mobile phase is the second strongest correlate
    # of the retention residual, which is the evidence that the space was missing them.
    # The cost, stated plainly: this one design is shared by both endpoints, so the protein-binding clusters are now
    # organized partly by chromatographic conditions that have nothing to do with plasma. It is one block of eight
    # and it is block-scaled, the pH 7.4 ionization block is untouched, and the retention endpoint is the weaker of
    # the two by far - so the trade is worth making, but it is a trade.
    "interaction with the mobile phase": ["Mobile phase logD", "Mobile phase neutral fraction",
                                          "Mobile phase anionic charge", "Mobile phase cationic charge",
                                          "Lipophilicity, ionized"],
}
# Kept out on purpose: MolWt and NumRotatableBonds (bulk size and flexibility) and the 3D shape descriptors, so that
# size and shape do not drown out lipophilicity and charge in the spaces; they remain model features.
CLUSTERING = {p: PROPERTIES[p] for block in CLUSTERING_BLOCKS.values() for p in block}
BLOCK_OF = {p: name for name, block in CLUSTERING_BLOCKS.items() for p in block}
BLOCK_SCALING = True

# ---- what a descriptor is allowed to do ----------------------------------------------------------------------------
# Nothing is excluded (20261207, his instruction: integrate rather than exclude, and let what used to be dropped act
# as a structural modifier). Three families used to be deleted outright because each one crowded the properties out:
# fr_ester led the SHAP table of 5 of the 96 clusters in the 20261206 run, and the 3D autocorrelation components took
# almost every place in every cluster of the retention run - components 3, 8, 10, 13, 15, 16 and 18 led all three
# UMAP clusters on the C18 10 min method, leaving one interpretable term in one cluster. But crowding is a scaling
# problem, not grounds for deleting a descriptor, and it is answered where it belongs: each family below is a block
# of its own, and a block's columns are divided by the square root of its size (BLOCK_SCALING), so 194 conformer
# components carry no more total weight than the two hydrogen-bonding counts. They enter as modifiers - offered only
# after every property, and only in the modifier matrix of clusters.py, never in the property one.
# The 3D ensemble components remain conformer-dependent, which is a real instability in the descriptor rather than a
# framing problem: they are read as a block and never one at a time.
MODIFIER_PREFIXES = ("fr_",)
# The collinear shape family of SHAPE_DROPPED, as bare stems so one entry catches both the _3D average and its
# _flex conformer spread.
MODIFIER_SHAPE = tuple(sorted({n[:-len("_3D")] for n in SHAPE_DROPPED}))
# A 3D autocorrelation or WHIM component is a weighted sum over all interatomic distances of a generated conformer:
# a number rather than a mechanism, which is why it is a modifier and not a property.
MODIFIER_OPAQUE_3D = ("AUTOCORR3D", "WHIM", "RDF", "MORSE", "GETAWAY")
MODIFIER = "structural modifier"
PROPERTY = "physicochemical property"
EXCLUDED = "excluded"   # no descriptor carries this now; kept so a run stored before 20261207 still reads back


def kind(name):
    """What a descriptor is allowed to do: property (leads) or modifier (corrects the property baseline)."""
    bare = name[len("log10(1 + "):-1] if name.startswith("log10(1 + ") else name
    return PROPERTY if bare in PROPERTIES else MODIFIER


def modifier_family(name):
    """Which block of the modifier matrix a descriptor belongs to. The matrix is block-scaled by these groups, so a
    family of 194 columns carries the same total weight as a family of two and no family can dominate the rest."""
    bare = name[len("log10(1 + "):-1] if name.startswith("log10(1 + ") else name
    if bare.startswith(MODIFIER_PREFIXES):
        return "functional group counts"
    if bare.startswith(MODIFIER_SHAPE):
        return "shape, principal moments of inertia"
    if bare.startswith(MODIFIER_OPAQUE_3D):
        return "3D ensemble components"
    if "MACCS" in bare:
        return "MACCS structural keys"
    if any(w in bare for w in ("VSA", "EState", "E-state", "Surface area", "Estate")):
        return "surface area and E-state"
    if "ChemBERTa" in bare or "chemberta" in bare:
        return "ChemBERTa components"
    return "topological indices"


# ---- readable descriptor names -------------------------------------------------------------------------------------
# label() turns an RDKit descriptor name into what it measures, short enough for a figure axis, a table column or a
# slide: "Kappa2" -> "Shape index 2 (linearity)", "PEOE_VSA6" -> "Surface area, charge -0.10 to -0.05". It is applied
# once, where the descriptors come out of the database and before any chemometrics, so every design, model, SHAP
# figure and workbook downstream carries the readable name and nothing has to be translated twice. The RDKit name is
# kept beside it (sheet Features of clusters.xlsx) so a result can always be traced back.
#
# The MOE-style VSA families bin atoms by a property and sum the surface area of each bin, so the bin edges are the
# label: they are listed here rather than parsed from RDKit's docstrings, which change between versions.
VSA_BINS = {
    "PEOE_VSA": ("charge", [None, -0.30, -0.25, -0.20, -0.15, -0.10, -0.05, 0.00, 0.05, 0.10, 0.15, 0.20, 0.25,
                            0.30, None]),
    "SMR_VSA": ("refractivity", [None, 1.29, 1.82, 2.24, 2.45, 2.75, 3.05, 3.63, 3.80, 4.00, None]),
    "SlogP_VSA": ("log P", [None, -0.40, -0.20, 0.00, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, None]),
    "EState_VSA": ("E-state", [None, -0.39, 0.29, 0.72, 1.17, 1.54, 1.81, 2.05, 4.69, 9.17, 15.00, None]),
}
VSA_ESTATE_BINS = [None, 4.78, 5.00, 5.41, 5.74, 6.00, 6.07, 6.45, 7.00, 11.00, None]
# The order of the bins as RDKit names them: PEOE_VSA1 is the lowest bin, but the numbering of each family runs
# 1, 10, 11, ... 2, 3 when sorted as text, so the bin index is read from the name itself.
LABEL = {
    "qed": "Drug-likeness (QED)",
    "SPS": "Spatial complexity per atom",
    "HeavyAtomMolWt": "Molecular weight, heavy atoms only (Da)",
    "ExactMolWt": "Monoisotopic weight (Da)",
    "NumRadicalElectrons": "Radical electrons",
    "BalabanJ": "Branching index (Balaban J)",
    "BertzCT": "Molecular complexity (Bertz)",
    "AvgIpc": "Information content per atom",
    "Ipc": "Information content of the structure",
    "HallKierAlpha": "Atom size and hybridization (Hall-Kier alpha)",
    "Kappa1": "Shape index 1 (cyclicity)",
    "Kappa2": "Shape index 2 (linearity)",
    "Kappa3": "Shape index 3 (central branching)",
    "Phi": "Flexibility index (Kier Phi)",
    "MaxEStateIndex": "Most electron-poor atom (E-state)",
    "MinEStateIndex": "Most electron-rich atom (E-state)",
    "MaxAbsEStateIndex": "Largest electronic state of any atom",
    "MinAbsEStateIndex": "Smallest electronic state of any atom",
    "NumAliphaticCarbocycles": "Aliphatic carbon rings",
    "NumAliphaticHeterocycles": "Aliphatic heteroatom rings",
    "NumAromaticCarbocycles": "Aromatic carbon rings",
    "NumAromaticHeterocycles": "Aromatic heteroatom rings",
    "NumSaturatedCarbocycles": "Saturated carbon rings",
    "NumSaturatedHeterocycles": "Saturated heteroatom rings",
    "NumAtomStereoCenters": "Stereocentres",
    "NumUnspecifiedAtomStereoCenters": "Stereocentres, configuration unspecified",
    "NumBridgeheadAtoms": "Bridgehead atoms",
    "NumSpiroAtoms": "Spiro atoms",
}
BCUT_WEIGHT = {"MW": "mass", "CHG": "charge", "LOGP": "log P", "MR": "refractivity"}


def _edge(low, high):
    """How one bin of a VSA family reads: an open end becomes 'below' or 'above'."""
    if low is None:
        return f"below {high:.2f}".rstrip("0").rstrip(".")
    if high is None:
        return f"above {low:.2f}".rstrip("0").rstrip(".")
    return f"{low:g} to {high:g}"


def label(name):
    """What a descriptor measures, in words: short enough for an axis or a slide, specific enough to be unambiguous.
    Unknown names are returned unchanged, so a new RDKit descriptor is never silently mislabelled."""
    if name.startswith("log10(1 + ") and name.endswith(")"):
        return f"{label(name[len('log10(1 + '):-1])}, log scale"
    if name in PROPERTIES:                      # properties already carry their plain name, 3D and 4D included
        return PROPERTIES[name]
    if name in STRUCTURAL:
        return STRUCTURAL[name]
    if name in LABEL:
        return LABEL[name]
    m = re.fullmatch(r"(PEOE_VSA|SMR_VSA|SlogP_VSA|EState_VSA)(\d+)", name)
    if m:
        what, edges = VSA_BINS[m.group(1)]
        i = int(m.group(2))
        return f"Surface area, {what} {_edge(edges[i - 1], edges[i])}"
    m = re.fullmatch(r"VSA_EState(\d+)", name)
    if m:
        i = int(m.group(1))
        return f"E-state sum, surface area {_edge(VSA_ESTATE_BINS[i - 1], VSA_ESTATE_BINS[i])} A2"
    m = re.fullmatch(r"FpDensityMorgan(\d)", name)
    if m:
        return f"Substructure density, radius {m.group(1)}"
    m = re.fullmatch(r"BCUT2D_(MW|CHG|LOGP|MR)(HI|LOW|LO)", name)
    if m:
        return f"Burden eigenvalue, {BCUT_WEIGHT[m.group(1)]} ({'highest' if m.group(2) == 'HI' else 'lowest'})"
    m = re.fullmatch(r"Chi(\d)([nv]?)", name)
    if m:
        kind_ = {"": "", "n": ", valence-electron form", "v": ", valence form"}[m.group(2)]
        return f"Connectivity index, order {m.group(1)}{kind_}"
    m = re.fullmatch(r"WHIM(\d+)_3D", name)
    if m:
        return f"WHIM shape and size component {int(m.group(1))}"
    m = re.fullmatch(r"AUTOCORR3D(\d+)_3D", name)
    if m:
        return f"3D autocorrelation component {int(m.group(1))}"
    if name.startswith("fr_"):   # a modifier since 20261207: its own block of the modifier matrix
        return f"Functional group count: {name[3:].replace('_', ' ')}"
    return name


def plain(name):
    """The plain label of a descriptor: the property name for a physicochemical property, the RDKit name otherwise."""
    return PROPERTIES.get(name, name)


# ---- how a method is named in a figure or a table ---------------------------------------------------------------------
# A chromatographer recognizes a method by its stationary phase, column length and total run time, so that is the
# label: "BiP 150 mm, 20 min". Never the column inventory number or the additive, which every method shares.
PHASE_SHORT = {"Biphenyl": "BiP", "C18": "C18", "HILIC": "HILIC", "Amide HILIC": "Amide HILIC"}
GRADIENT_SHAPE = {"5": "convex gradient", "6": "linear gradient", "7": "concave gradient"}


def run_time_min(gradient_table):
    """The program's total run time: the last time in the gradient table ('...; 19.00 / 5 (6); 20.00 / 5 (6)')."""
    try:
        return float(str(gradient_table).split(";")[-1].split("/")[0].strip())
    except ValueError:
        return None


def method_labels(methods):
    """method_id -> label. `methods` is a DataFrame with stationary_phase, length_mm, gradient_table,
    gradient_end_min, flow_ml_min, gradient_curve and initial_hold_min, indexed by method_id (or carrying it as a
    column). Two methods that would read the same are told apart by the first factor on which they differ: the
    gradient shape, the flow rate, then the initial hold."""
    if "method_id" in methods.columns:
        methods = methods.set_index("method_id")
    labels = {}
    for m, r in methods.iterrows():
        minutes = run_time_min(r.gradient_table) or r.gradient_end_min
        labels[m] = f"{PHASE_SHORT.get(r.stationary_phase, r.stationary_phase)} {r.length_mm:.0f} mm, {minutes:.0f} min"
    factors = [lambda r: GRADIENT_SHAPE.get(str(r.gradient_curve), f"gradient curve {r.gradient_curve}"),
               lambda r: f"{r.flow_ml_min:.2f} mL/min",
               lambda r: f"{r.initial_hold_min:g} min initial hold"]
    for _ in factors:
        groups = {}
        for m, lab in labels.items():
            groups.setdefault(lab, []).append(m)
        changed = False
        for lab, members in groups.items():
            if len(members) < 2:
                continue
            for factor in factors:
                values = {m: factor(methods.loc[m]) for m in members}
                if len(set(values.values())) > 1:
                    for m in members:
                        labels[m] = f"{lab}, {values[m]}"
                    changed = True
                    break
        if not changed:
            break
    return labels


# ---- feature reduction (the literature's practice, measured on train rows only) -------------------------------------
# Your QSRR papers compute a large descriptor pool and cut it to 4-16 features in the final model (Goodarzi 2012,
# Liapikos 2022, Souihi 2022); log P ranks first in every paper that ranks descriptors, polar surface area second.
# Liapikos found redundancy removal matters most when features outnumber compounds, which is this project's case
# (50-150 train compounds per method). So: rank by |Spearman| with the endpoint on TRAIN rows, drop a candidate
# correlated above SELECT_REDUNDANT with one already chosen, offer properties before modifiers, and let
# leave-one-compound-group-out cross-validation inside train pick the size. Validation and test are never consulted.
FEATURE_COUNTS = [4, 8, 12, 16]   # candidate sizes; the cross-validated winner is used
SELECT_REDUNDANT = 0.90           # |Spearman| above which a candidate repeats one already chosen
VIF_CLEAN = 5.0                   # Goodarzi reports 1.05-4.31 for every selected set; above 10 is called a problem
# Near-constant descriptors are removed before anything is offered. Gramatica (Int. J. QSPR 2020) is specific about
# why, and names the exact case: "counters of some functional group: 0 if absent and 1, 2 etc. if present". Such a
# descriptor differs for only a handful of compounds, so if it enters a model it was "specifically selected to allow
# the good modeling of few high leverage chemicals"; it is prominent in the fit and worthless in prediction. Abu
# Shuheil (RSC Adv. 2026) pre-treats the same way - constant, near-constant, then |r| > 0.90, which is the cutoff
# above. It applies to the functional group counts too, which are modifiers rather than excluded since 20261207:
# a count that is non-zero for a handful of compounds is exactly what this filter is for.
NEAR_CONSTANT = 0.95              # a descriptor whose commonest value covers this share of the rows is not offered


# ---- the OECD validation principles --------------------------------------------------------------------------------
# At the 37th Joint Meeting of the Chemicals Committee in Paris, 17-19 November 2004, the OECD member countries
# adopted five principles that a (Q)SAR model should follow to be usable in regulatory assessment. They are the
# standard this project is held to, and the entry for each one names where in the build its evidence is produced -
# so the claim can be checked rather than asserted. Tropsha's review (Mol. Inf. 2010, 29, 476-488) is the source for
# how each is demonstrated in practice; the acceptability arithmetic lives in validation.py and the domain in
# applicability.py.
OECD_PRINCIPLES = {
    1: {"principle": "A defined endpoint",
        "met_by": "Each endpoint is one measured quantity with stated units, measured on one scale, and its "
                  "experimental error is carried with it.",
        "evidence": [
            "Retention: normalized % organic at the peak apex (fraction of the gradient), converted from retention "
            "time through each method's own gradient program, void time and dwell time, and placed on one common "
            "scale across methods (table lc_common_scale).",
            "Protein binding: log10 fraction unbound, one assay type per record, source recorded per value.",
            "Experimental error: the spread of repeat injections of the same compound on the same method is kept "
            "per row (y_sd, lowest and highest injection) and reported as the median measurement SD.",
            "The endpoint range is checked against that error, and against the largest gap between consecutive "
            "values (validation.endpoint_quality).",
        ]},
    2: {"principle": "An unambiguous algorithm",
        "met_by": "Every step is a seeded script in this repository, run in one order by the justfile, with every "
                  "setting recorded in the results file rather than described in prose.",
        "evidence": [
            "One seed (42) for the splits, the embeddings, the clustering, every model and every SHAP sample.",
            "The hyperparameter grids, the selection rules and the chosen setting of every model are written to "
            "results.json under settings and per method.",
            "Descriptors are RDKit's, named and version-stamped in the descriptor inventory; the 3D ensemble is a "
            "seeded ETKDGv3 embedding with MMFF optimization and Boltzmann weighting.",
            "The container pins the dependency versions, so the same input gives the same numbers.",
        ]},
    3: {"principle": "A defined domain of applicability",
        "met_by": "Leverage against the train design matrix with the warning leverage h* = 3(p+1)/n, standardized "
                  "residuals, and the train range of every selected feature - the Williams plot.",
        "evidence": [
            "applicability.Domain: h, h*, standardized residual and a verdict for every row of every split and for "
            "every prediction-group compound.",
            "Williams plot per endpoint, and the coverage of the domain reported beside the accuracy inside and "
            "outside it.",
            "The compound list itself is bounded: small molecules only, MW below 1200.",
            "A prediction outside the domain is labelled with the reason, not silently reported.",
        ]},
    4: {"principle": "Appropriate measures of goodness-of-fit, robustness and predictivity",
        "met_by": "Fit on train, robustness by grouped cross-validation and label scrambling, predictivity on rows "
                  "that chose nothing - judged against the acceptability criteria of Golbraikh and Tropsha.",
        "evidence": [
            "Goodness-of-fit: R2, RMSE and MAE on the train rows of every model.",
            "Robustness: leave-one-compound-group-out cross-validation (q2), Y-randomization with the feature "
            "selection repeated on the scrambled labels, learning curves, and three controls (a five-property "
            "published baseline, the train median, and shuffled labels).",
            "Predictivity: a validation set that selects the best algorithm, and a test set read once at the end "
            "that selects nothing; 95% conformal prediction intervals with their coverage counted on test.",
            "Acceptability: q2 > 0.5, R2 > 0.6, regression through the origin (slope 0.85-1.15, "
            "(R2 - R0_2)/R2 < 0.1) and |R0_2 - R0_2'| < 0.3, each reported with its verdict "
            "(validation.criteria).",
            "Split sizes are checked against the review's minimums - 20 train, 10 in each held set "
            "(validation.dataset_size).",
        ]},
    5: {"principle": "A mechanistic interpretation, if possible",
        "met_by": "The features a model is allowed to lead with are interpretable physicochemical properties, named "
                  "in words, and what each one contributes is measured rather than assumed.",
        "evidence": [
            "Properties lead and modifiers only fine-tune (kind(), selection.select), so a mechanism-bearing "
            "property is never displaced by a fingerprint density. No descriptor is excluded: a modifier family "
            "acts through a block of its own, scaled so that its size cannot outweigh a mechanism.",
            "Every descriptor carries a readable name saying what it measures (label()), with the RDKit name kept "
            "beside it for traceability.",
            "SHAP per cluster for the best algorithm of each method, with interaction values, and the explicit "
            "closed-form equation of the response surface with its coefficients.",
            "The cluster design reduces a property matrix and a modifier matrix separately (after Nie, Front. "
            "Chem. 2022) and carries both, so the property axes keep their meaning: the PCA loadings say which "
            "property each property axis carries, whatever the modifiers do.",
        ]},
}

# ---- the split -----------------------------------------------------------------------------------------------------
# Held out as whole compound groups (Bemis-Murcko skeletons) inside each cluster, and inside each method for
# retention, so a scaffold never appears on both sides of the line and every cluster is represented in every split.
#
# The shares follow the workflow of Tropsha (Mol. Inf. 2010, 29, 476-488, section 2.4), who names three sets and is
# explicit about what each is allowed to do: the training set fits the model, a test set chooses among models, and an
# external evaluation set of 15-20% of the data chooses nothing whatsoever. Of the usual practice of reporting the
# selection set as the evidence of predictivity he writes that it "practically negates the consideration of such
# routine as an adequate external model validation". Gramatica (Int. J. QSPR 2020) and Abu Shuheil (RSC Adv. 2026,
# 85/15) hold the untouched set at the same share.
#
# Mapped onto this build: "validation" is Tropsha's test set - it picks the best algorithm of each method - and
# "test" is his external evaluation set, read once at the end. So it was the external share that had to move. It
# was 5%, which is below every recommendation in that literature and, on a method with 100 train compounds, below
# his floor of about 10 compounds in each held set. It is now 15%, the bottom of his range, taken from train rather
# than from the selection set.
SPLIT = {"train": 0.70, "validation": 0.15, "test": 0.15}
SPLIT_CODE = {"train": 0, "validation": 1, "test": 2}
MIN_SPLIT_ROWS = 4      # a block smaller than this keeps every row in train: there is nothing to spare from it

# A compound whose repeated injections on one method spread more than this in retention time is not modelled on that
# method: the spread is not measurement noise but something the method record does not account for, so the row is
# left out rather than averaged. Read by qsrr_tensors.py and by qsrr_check.py, which must agree.
RT_RANGE_MAX = 1.0      # min

# ---- what every script agrees on -----------------------------------------------------------------------------------
# The cluster spaces. Three are built from the physicochemical block (PCA, t-SNE, UMAP); the fourth is a 3D t-SNE
# of the Morgan fingerprints under the Tanimoto (Jaccard) distance - the structural-similarity space, beside the
# property spaces, so a cluster set can be asked whether chemotype or physicochemistry organizes an endpoint better.
# Every script loops over this dict: adding a space means adding it here and building it in clusters.py.
SETS = {"pca": "PCA", "tsne": "t-SNE", "umap": "UMAP", "tanimoto": "Tanimoto t-SNE"}
SPLITS = ["train", "validation", "test"]
ALGORITHMS = ["MLR", "PLSR", "SVR", "RF"]          # the four of his methodology, in column order
EXTRA_ALGORITHMS = ["GBM", "Symbolic Regression"]             # fitted and scored beside them. GBM is sklearn's
# HistGradientBoosting (the gradient-boosted tree of his methodology); Symbolic Regression is the explicit closed-form model.
ALL_ALGORITHMS = ALGORITHMS + EXTRA_ALGORITHMS
# Every algorithm an endpoint fits gets a column of the grid (20261207): the grid is where an algorithm can be read
# for curvature, spread and the points it misses, and one that is scored but never drawn cannot be read at all.
# The window model of qsrr_model.py (a network trained on the band loss of the observed peak, reporting the apex)
# exists for retention only - a peak has a width, a fraction unbound has not - so retention's grid is seven columns
# wide and the fraction unbound's is six.
WINDOW_ALGORITHM = "Window"
QSRR_ALGORITHMS = ALL_ALGORITHMS + [WINDOW_ALGORITHM]
CONTROLS = {"five properties": "Five properties (positive control)",
            "median": "Train median (negative control)",
            "shuffled": "Shuffled labels (negative control)"}

# ---- the endpoints -------------------------------------------------------------------------------------------------
# One entry per endpoint. Adding an endpoint means adding an entry here and one folder of its own; nothing else is
# renamed or renumbered, because the shared sections are numbered and the endpoints are not. The cluster design is
# shared and endpoint-blind, so a new endpoint inherits it without the clusters moving.
#
# Every figure in the project lives under one folder, FIGURES, with one subfolder per endpoint beside the shared
# chemometrics. Nothing is written anywhere else: there is one place to look, and the same figure is never drawn
# twice into two folders.
#
#   Figures/Chemometrics      the cluster design, the model functions and the correlation section - shared, fitted
#                             on physicochemical properties only, and blind to every measured endpoint
#   Figures/RT                retention
#   Figures/Protein-Binding   fraction unbound in plasma
FIGURES = "Figures"
SHARED = "Chemometrics"
SHARED_FOLDERS = {"design": "01 Cluster design", "functions": "02 Model functions", "correlation": "03 Correlation"}
ENDPOINTS = {
    "retention": {
        "title": "Retention",
        "folder": "RT",
        "prefix": "qsrr",                              # output/<prefix>_pca.safetensors, _compounds, _predictions
        "results": "results.json",
        "catalogue": "figures_retention.json",
        "quantity": "normalized % organic at the peak apex",
        "short": "normalized % organic",
        "units": "fraction of the gradient",
        "per_method": True,                            # one model per LC method
    },
    "protein_binding": {
        "title": "Protein binding",
        "folder": "Protein-Binding",
        "prefix": "fu",
        "results": "fu_results.json",
        "catalogue": "figures_protein_binding.json",
        "quantity": "log10 fraction unbound",
        "short": "log10 fu",
        "units": "log10 units",
        "per_method": False,
        # Every measured-against-predicted axis spans the endpoint's own range, log10 fu from -4 (the floor) to 0,
        # with a little room: an axis stretched to the wildest prediction of one algorithm would squash the cloud
        # of every panel. A prediction beyond the frame is drawn at its edge; the metrics are unchanged.
        "axis": (-4.2, 0.2),
    },
}


def endpoint_folder(key):
    """Where one endpoint's figures live, relative to the project folder."""
    return f"{FIGURES}/{ENDPOINTS[key]['folder']}"


def shared_folder(key):
    """Where a shared section's figures live, relative to the project folder."""
    return f"{FIGURES}/{SHARED}/{SHARED_FOLDERS[key]}"


def measured_only(tensor):
    """A fraction-unbound tensor with its censored rows set aside, which is what every least-squares fit needs.

    fu_tensors.py keeps the records the assay could not resolve, marked in `censor` (-1 the fraction unbound is at
    or below y, 0 measured, +1 at or above). Least squares reads y as a measurement, so a bound read that way is a
    number nobody observed. Every stage that fits or draws those fits loads the tensor through here, so the rows
    the model saw and the rows a figure draws are the same rows. scripts/tobit.py is the one stage that reads the
    bounds, and it loads the file whole. A tensor from before censoring was carried has no column and is returned
    unchanged."""
    if "censor" not in tensor:
        return tensor
    keep = tensor["censor"] == 0
    return {k: v[keep] for k, v in tensor.items()}

# ---- colors -------------------------------------------------------------------------------------------------------
ALGORITHM_COLORS = {"MLR": "#0072B2", "PLSR": "#E69F00", "SVR": "#009E73", "RF": "#CC79A7",
                    "GBM": "#56B4E9", "Symbolic Regression": "#D55E00", "Window": "#5D4037"}
CONTROL_COLORS = {"five properties": "#000000", "median": "#8C8C8C", "shuffled": "#C9C9C9"}
SERIES_COLORS = {**ALGORITHM_COLORS, **CONTROL_COLORS}
CLUSTER_COLORS = ["#E65100", "#6A1B9A", "#0D47A1", "#2E7D32", "#C62828", "#00838F", "#AD1457", "#5D4037",
                  "#B8860B", "#0277BD"]
CLUSTER_MARKERS = ["o"] * 10
SET_COLORS = {"pca": "#E65100", "tsne": "#6A1B9A", "umap": "#00838F", "tanimoto": "#2E7D32"}
SHAP_CMAP = LinearSegmentedColormap.from_list("feature value", ["#008bfb", "#8b2fc9", "#ff0051"])
SHAP_TOP = 10

# Slide-ready type: axis labels and tick labels read from the back of a room when the figure fills a slide.
# savefig.pad_inches 0.3, not the default 0.1: every figure is saved with bbox_inches="tight", which crops to the
# artists themselves, and an axis label or a tick at the edge of the last panel then sat on the edge of the page and
# read as cut off.
STYLE = {"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12,
         "legend.fontsize": 12, "figure.titlesize": 16, "savefig.dpi": 300, "savefig.pad_inches": 0.3,
         "axes.linewidth": 1.2, "axes.spines.top": False, "axes.spines.right": False, "xtick.major.width": 1.1,
         "ytick.major.width": 1.1}
MATH_STYLE = {"mathtext.fontset": "stix", "font.family": "STIXGeneral"}   # textbook maths in the functions figure
MAP_POINT = 7        # marker area (pt^2) in the 3D cluster maps
MAP_MARGIN = 0.03    # share of each axis range left free around the cloud, which sits centred in the box
SEED_VIEW = 42
VIEW_ELEV, VIEW_AZIM = range(14, 37, 7), range(-180, 180, 20)   # moderate elevations keep the box upright


# ---- helpers shared by the figure scripts ---------------------------------------------------------------------------
def darker(color, f=0.55):
    return tuple(c * f for c in to_rgb(color))


def cluster_handles(clusters, label="Cluster"):
    return [Line2D([], [], ls="", marker="o", mfc=CLUSTER_COLORS[c - 1], mec=darker(CLUSTER_COLORS[c - 1]),
                   mew=0.9, ms=9, label=f"{label} {c}") for c in clusters]


def series_handles(names):
    """One handle per algorithm or control, in its fixed color."""
    return [Line2D([], [], color=SERIES_COLORS[n], lw=3, label=CONTROLS.get(n, n)) for n in names]


AXIS_LABELS = {"tsne": ["t-SNE 1", "t-SNE 2", "t-SNE 3"], "umap": ["UMAP 1", "UMAP 2", "UMAP 3"],
               "tanimoto": ["Tanimoto t-SNE 1", "Tanimoto t-SNE 2", "Tanimoto t-SNE 3"]}
MAP_TITLE = {s: f"3D {n} of physicochemical properties, colored by cluster" for s, n in SETS.items()}
MAP_TITLE["tanimoto"] = "3D t-SNE of the Morgan fingerprints (Tanimoto distance), colored by cluster"
_VIEWS = {}


def axis_labels(s, pca_explained):
    """Axis labels of one set's 3D map, PCA labelled with the variance each component carries."""
    if s == "pca":
        return [f"PC{i}  |  Var={100 * v:.1f}%" for i, v in enumerate(pca_explained[:3], 1)]
    return AXIS_LABELS[s]


def best_view(ax, s, xyz, cl):
    """Elevation and azimuth at which the clusters overlap least on the page, found once per set."""
    if s not in _VIEWS:
        pick = np.random.default_rng(SEED_VIEW).choice(len(xyz), size=min(3000, len(xyz)), replace=False)
        scores = {}
        for e in VIEW_ELEV:
            for a in VIEW_AZIM:
                ax.view_init(e, a)
                x2, y2, _ = proj3d.proj_transform(*xyz[pick].T, ax.get_proj())
                scores[(e, a)] = silhouette_score(np.column_stack([x2, y2]), cl[pick])
        _VIEWS[s] = max(scores, key=scores.get)
    return _VIEWS[s]


def map3d(ax, s, xyz, cl, labels, size=MAP_POINT):
    """Every clustered compound in one set's 3D space, colored by cluster: plain dots, no numbers."""
    ax.computed_zorder = False
    for c in sorted(np.unique(cl), key=lambda c: (-int(np.sum(cl == c)), c)):
        ax.scatter(*xyz[cl == c].T, s=size, c=[CLUSTER_COLORS[c - 1]], marker=CLUSTER_MARKERS[c - 1],
                   edgecolors="none", linewidths=0, depthshade=False, alpha=0.85)
    # The cloud centred in a cube: every axis spans its own data range plus the same small margin.
    lo, hi = xyz.min(axis=0), xyz.max(axis=0)
    pad = MAP_MARGIN * (hi - lo)
    ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
    ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    ax.set_zlim(lo[2] - pad[2], hi[2] + pad[2])
    ax.view_init(*best_view(ax, s, xyz, cl))
    ax.set_box_aspect((1, 1, 1), zoom=0.95)
    for setter, text in zip((ax.set_xlabel, ax.set_ylabel, ax.set_zlabel), labels):
        setter(text, labelpad=2)
    ax.tick_params(labelsize=12, pad=0)


def swarm(x, height=0.38, n_bins=60):
    """Vertical offsets that spread the points of one descriptor sharing an x bin, as in a SHAP beeswarm."""
    if len(x) < 2:
        return [0.0] * len(x)
    q = np.round((x - x.min()) / (np.ptp(x) or 1) * n_bins)
    offsets, layer, last = np.zeros(len(x)), 0, None
    for i in np.lexsort((np.arange(len(x)), q)):
        if q[i] != last:
            layer, last = 0, q[i]
        offsets[i] = math.ceil(layer / 2) * (1 if layer % 2 else -1)
        layer += 1
    peak = np.abs(offsets).max()
    return offsets * (height / peak) if peak else offsets
