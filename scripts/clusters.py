"""The cluster design: database -> one set of clusters for every endpoint, formed from physicochemical properties
alone.

The design sees no endpoint. Compounds are grouped by what they are, not by what they do, so the same clusters serve
the retention models, the fraction unbound models and any endpoint added later, and the grouping cannot be said to
have seen a target.

  Properties  Only the mechanistic blocks of chemometrics.CLUSTERING_BLOCKS: lipophilicity, charge state, polar
              surface, hydrogen bonding and molecular volume, the properties that drive reversed-phase retention
              and plasma protein binding. Structural counts, the conformer spread and bulk topological descriptors
              never form a cluster. A property constant over the list is dropped; of two correlated above
              PROPERTY_REDUNDANT the one listed first is kept, which is the feature reduction of the block. What is
              left is passed through Yeo-Johnson where |skew| exceeds SKEW_LIMIT, centred on its median and divided
              by its interquartile range (RobustScaler, so a long tail cannot shrink the rest of the column towards
              zero), values beyond CLIP_ROBUST are set to CLIP_ROBUST, and each block's columns are divided by the
              square root of the block size (block scaling), so every mechanism counts the same. Nothing here
              references an endpoint; cluster_alignment.py measures afterwards how well the clusters follow them.
  Spaces      The principal components carrying PCA_VARIANCE of the variance - every one of them, not a fixed three
              (the first three carry about 61% here, so a mechanism loading on PC4 or PC5 used to be discarded
              before a cluster was drawn) - the 3D t-SNE embedding (perplexity TSNE_PERPLEXITY, early exaggeration
              TSNE_EXAGGERATION) and the 3D UMAP embedding (UMAP_NEIGHBORS neighbours) of those properties; and a
              fourth space of a different kind: the 3D t-SNE of the Morgan fingerprints under the Tanimoto (Jaccard)
              distance, the structural-similarity space, so the property spaces can be compared with a chemotype
              space on the same endpoints.
  Clusters    Ward clustering refined by k-means started from the Ward cluster centres, in each space. Each set has
              its own number of clusters (N_CLUSTERS; None = the set's silhouette peak over SELECT_K, counting only
              numbers whose every cluster holds at least MIN_CLUSTER_SHARE of the compounds). A compound group
              (InChIKey skeleton: stereoisomers and salts together) is given the cluster most of its compounds fall
              in, so a group is never split across clusters.
  Features    The models' feature matrix is built here too, so every endpoint is fitted on the same features: every
              RDKit descriptor (log10(1 + value) above LOG_ABOVE) left after dropping those constant and one of each
              pair correlated above CORRELATION_LIMIT. Each is marked physicochemical property or structural
              modifier. Structural modifiers are in the models and in the SHAP figures; they never form a cluster.

Input : tables compounds, rdkit_descriptors, morgan_fingerprints; output/ionization.safetensors, chemberta.safetensors
Output: output/clusters.safetensors (properties, features, 3D coordinates and cluster of every compound) and
        output/clusters.xlsx
Usage : python scripts/clusters.py <database.db>
"""
import json
import os
import sqlite3
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from chemometrics import (BLOCK_OF, BLOCK_SCALING, CLUSTERING, CLUSTERING_BLOCKS, CONTROL_PROPERTIES,
                          IONIZATION, MODIFIER, PROPERTIES, PROPERTY, SETS, VIF_CLEAN, kind, label,
                          modifier_family)
from joblib import Parallel, delayed
from safetensors import safe_open
from safetensors.numpy import load_file, save_file
import fastcluster
from openTSNE import TSNE as OpenTSNE
from scipy.cluster.hierarchy import fcluster
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import trustworthiness
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import PowerTransformer, RobustScaler
from threadpoolctl import threadpool_limits

warnings.filterwarnings("ignore")
import umap   # noqa: E402  (after the warning filter: umap warns on import)

SEED = 42
N_CLUSTERS = {s: None for s in SETS}   # per set; None = the bootstrap-stable k over SELECT_K (BIC on an embedding)
MAX_CLUSTERS = 10
SELECT_K = range(4, 9)       # numbers of clusters among which k is chosen; 3 is left out because the silhouette of
#                              a non-linear embedding peaks on a few broad islands, which is not a design
MIN_CLUSTER_SHARE = 0.05     # a number of clusters counts only if every cluster holds this share of the compounds
PROPERTY_REDUNDANT = 0.90    # of two properties correlated above this, the one listed first is kept (0.85 took the
#                              acidic pKa away as a twin of the anionic charge; at 0.90 both stay, VIF about 3.6)
# Scaling. The properties are centred on the median and divided by the interquartile range (RobustScaler), not on
# the mean and standard deviation: a handful of very large or very lipophilic compounds moves a mean and inflates a
# standard deviation, and under z-scoring that shrinks everything else towards zero, which is exactly the variance
# a clustering is supposed to use. The median and the IQR do not move when a tail is added.
SKEW_LIMIT = 1.0             # |skew| above which a property is passed through Yeo-Johnson first, so that one long
#                              tail does not become the whole of a component; symmetric properties are left alone
CLIP_ROBUST = 2.0            # robust values beyond this are set to it. 2.0 IQR is 2.0 x 1.349 = 2.7 standard
#                              deviations for a normal column, so this is the same guard the old CLIP_SD = 3 gave
PCA_VARIANCE = 0.90          # components kept: the fewest that carry this share of the variance (was a fixed 3,
#                              which carried 61% - mechanisms below PC3 were discarded before any cluster was drawn)
PCA_FIGURE_AXES = 3          # components the figures draw; the clustering uses every component kept
CORRELATION_LIMIT = 0.95     # model features: one of each pair correlated above this is dropped
LOG_ABOVE = 1e6              # a non-negative descriptor larger than this is used as log10(1 + x)
TSNE_EXAGGERATION, UMAP_MIN_DIST = 4, 0.1
# ---- unsupervised internal diagnostics: everything below reads the descriptor matrix and the embeddings only ------
COMMUNALITY_TARGET = 0.70    # share of a property's variance PC1-PC3 should carry (sum of squared loadings)
MANIFOLD_GRID = [10, 15, 25, 30, 50]   # t-SNE perplexity and UMAP neighbours swept; the winner builds the space
TRUST_NEIGHBOURS = 10        # neighbourhood size of the trustworthiness score
TRUST_TARGET = 0.95          # trustworthiness a setting should reach; among those, the best distance correlation wins
TUNE_SAMPLE = 3000           # compounds the fidelity scores are computed on (pairwise distances of the whole list
#                              would need a 10,000 x 10,000 matrix per setting); the fits use every compound
PAIR_SAMPLE = 60000          # compound pairs behind the distance rank correlation (Mantel-type)
BOOTSTRAPS = 50              # skeleton-grouped subsamples behind the cluster stability
BOOTSTRAP_SHARE = 0.80       # share of the compound groups in each subsample
ARI_TARGET, JACCARD_TARGET = 0.80, 0.75   # a partition counts as stable above both
# The two alternatives to the hard k-means design, fitted beside it on the same spaces.
SILHOUETTE_SAMPLE = 4000    # compounds the descriptor-space silhouettes are read on (the full matrix is n squared)
MANIFOLD_SETS = ("tsne", "umap", "tanimoto")   # the embeddings, whose design is the Gaussian mixture, not Ward then k-means
# What each embedding is held to when its setting is chosen: the property embeddings to the block-scaled properties
# (Euclidean), the Tanimoto t-SNE to the fingerprints (Jaccard). The score never sees an endpoint either way.
REFERENCE_OF = {"tsne": "properties", "umap": "properties", "tanimoto": "fingerprints"}
GMM_RESTARTS = 5            # starts of the Gaussian mixture; the best likelihood is kept
GMM_REG_COVAR = 1e-5        # added to the covariance diagonal: a component on a tight clump is otherwise singular
GMM_CONFIDENT = 0.80        # a compound whose best membership probability is under this sits on a boundary
GMM_SELECT_K = SELECT_K     # the mixture chooses its own number of components over this range, by BIC - a
#                              likelihood penalised for the parameters it spends, so it is a model-selection
#                              criterion rather than a geometric one, and it does not share the silhouette's
#                              preference for two broad blobs on overlapping data
HDBSCAN_MIN = 25            # smallest group HDBSCAN may call a cluster, as a count
HDBSCAN_SHARE = 0.01        # and as a share of the compound list; the larger of the two is used
HDBSCAN_MIN_SAMPLES = 10    # neighbours that must be dense for a point to be a core point
# Processes for the sweep and the bootstrap, each held to one thread by threadpool_limits so that N workers cannot
# spawn N x N BLAS threads. The cap is the performance-core count, not the logical-processor count: this is a
# hybrid CPU (6 P-cores with two threads each, then 8 slower E-cores), joblib treats all 20 as equal, and a batch
# finishes only when its slowest worker does - so the jobs that land on E-cores set the time for the whole batch
# while P-cores sit idle. Asking for fewer workers than there are logical processors keeps the batch on the fast
# half and finishes sooner than asking for all of them.
PERFORMANCE_THREADS = 12
WORKERS = max(1, min(PERFORMANCE_THREADS, os.cpu_count() or 2))
# Nothing is excluded here. Every compound of the list is clustered: the list itself holds only what belongs in the
# design (small molecules, MW < 1200), so a compound is either in the data or not in it at all. The three that used
# to be named here by hand - methyl-beta-cyclodextrin, vitamin B12, vancomycin - were deleted from the compound list
# and the spreadsheets on 20261206 rather than carried along and skipped.
db = Path(sys.argv[1])
con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
compounds = pd.read_sql("SELECT compound_id, name, inchikey FROM compounds WHERE parse_ok = 1 ORDER BY compound_id",
                        con)
descriptors = pd.read_sql("SELECT compound_id, descriptor, value FROM rdkit_descriptors "
                          "ORDER BY compound_id, descriptor", con).pivot(index="compound_id", columns="descriptor",
                                                                         values="value")
fingerprints = pd.read_sql("SELECT compound_id, radius, n_bits, bitstring FROM morgan_fingerprints "
                           "ORDER BY compound_id", con).set_index("compound_id")
con.close()

# ---- the ionization state at blood pH, and the two feature blocks that bypass the correlation filter ---------------
# ionization.py supplies what the RDKit table cannot: the charge at pH 7.4, logD(7.4), the strongest acidic and
# basic pKa and the counts of the groups that drive binding. Those join the descriptors here and go through the same
# ordering, correlation filter and clustering blocks as every other property, because they are properties.
# The MACCS keys and the ChemBERTa components are handled separately, further down, for a mechanical reason: the
# correlation filter below compares each candidate against every column kept so far, which costs O(n k^2), and
# adding a few hundred columns to that loop turns a stage of minutes into one of hours. Both blocks are instead
# filtered among themselves, once, and appended. The ChemBERTa components need no filter at all: they are PCA
# scores, so they are already orthogonal.
ionization_file = db.parent / "ionization.safetensors"
if not ionization_file.exists():
    sys.exit(f"{ionization_file.name} is missing: run scripts/ionization.py before this stage")
with safe_open(ionization_file, "np") as f:
    ion_info = json.loads(f.metadata()["info"])
ion = load_file(ionization_file)
ion_frame = pd.DataFrame(ion["features"], index=ion["compound_id"], columns=ion_info["features"])
missing_ionization = [p for p in IONIZATION if p not in ion_frame.columns]
if missing_ionization:
    sys.exit(f"ionization.safetensors does not carry {', '.join(missing_ionization)}: chemometrics.IONIZATION and "
             f"the feature names of ionization.py have gone out of step")
maccs_frame = pd.DataFrame(ion["maccs"], index=ion["compound_id"], columns=ion_info["maccs_names"])
descriptors = descriptors.join(ion_frame, how="left")

# Readable descriptor names, applied where the descriptors leave the database and before any chemometrics, so that
# every design, model, SHAP figure and workbook downstream names what it measures: "Kappa2" is read as "Shape index 2
# (linearity)" from here on. The RDKit name travels beside it (RDKIT_NAME, written to clusters.xlsx and to the
# safetensors metadata), so any result can be traced back to the descriptor that produced it.
RDKIT_NAME = {label(n): n for n in descriptors.columns}
if len(RDKIT_NAME) != len(descriptors.columns):
    sys.exit("two descriptors share a readable name: chemometrics.label must give each a different one")
descriptors.columns = [label(n) for n in descriptors.columns]
DESCRIPTOR_KIND = {readable: kind(rdkit_name) for readable, rdkit_name in RDKIT_NAME.items()}

ids = compounds.compound_id.to_numpy()
info = compounds.set_index("compound_id").loc[ids]
skeleton = info.inchikey.str[:14]
group = pd.Series(skeleton.map({g: i for i, g in enumerate(sorted(skeleton.unique()))}).to_numpy(), index=ids)
# The Morgan fingerprints behind the Tanimoto space: one row of bits per compound, bit 0 first. The Tanimoto
# similarity of two fingerprints is |A and B| / |A or B|, and 1 - Tanimoto is the Jaccard distance scipy, sklearn
# and pynndescent all know by that name, so the space is built with metric "jaccard" on these rows.
MORGAN_RADIUS, MORGAN_BITS = int(fingerprints.radius.iloc[0]), int(fingerprints.n_bits.iloc[0])
bits = np.array([[ch == "1" for ch in s] for s in fingerprints.bitstring.reindex(ids).fillna("0" * MORGAN_BITS)],
                dtype=np.float32)

# ---- descriptors: log of very large ones (in float64, before any cast), fill, drop constant and correlated ------------
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    d = descriptors.reindex(index=ids).to_numpy(np.float64)
    d[~np.isfinite(d)] = np.nan
names = list(descriptors.columns)
logged = {}
for j, name in enumerate(names):
    finite = d[np.isfinite(d[:, j]), j]
    if finite.size and finite.min() >= 0 and finite.max() > LOG_ABOVE:
        d[:, j] = np.log10(1 + d[:, j])      # float64: an Ipc of 1e40 is a number here, not a float32 inf
        logged[name] = f"{name}, log scale"
        names[j] = logged[name]
        RDKIT_NAME[names[j]] = RDKIT_NAME[name]              # provenance follows the renamed column
        DESCRIPTOR_KIND[names[j]] = DESCRIPTOR_KIND[name]
# A missing value is the column's median over the whole list; which columns needed it is written to the Features
# sheet, so a model script that wants a train-only median knows where it matters.
imputed = {names[j]: int(np.isnan(d[:, j]).sum()) for j in range(d.shape[1]) if np.isnan(d[:, j]).any()}
with warnings.catch_warnings():
    warnings.simplefilter("ignore", RuntimeWarning)
    median = np.nan_to_num(np.nanmedian(d, axis=0), nan=0.0)
d = np.where(np.isnan(d), median, d)
raw = pd.DataFrame(d, index=ids, columns=names)

# Order decides which of a correlated pair survives, so every physicochemical property is offered before any
# structural modifier: a property can no longer be absorbed by whichever topological index happens to come first in
# RDKit's own descriptor order. Since 20261207 every descriptor is offered - the functional group counts, the
# collinear shape family and the 3D ensemble components used to be dropped by rule and are now modifiers, so the
# filter below sees about 430 candidates rather than 312 and prunes the collinear ones on the evidence.
PROPERTY_COLUMN = {p: logged.get(PROPERTIES[p], PROPERTIES[p]) for p in PROPERTIES}   # property -> its column
PROPERTY_SET = set(PROPERTY_COLUMN.values())
PROPERTY_OF = {column: p for p, column in PROPERTY_COLUMN.items()}   # the column back to its RDKit name
# The five descriptors of the positive control (lipophilicity, molecular weight, rotatable bonds, aromatic rings,
# polar surface area) are kept whatever else happens: they are not here to be a parsimonious feature set, they are
# here to reproduce a specified baseline, so the correlation filter below must not take one of them away. Their
# column names are written into the metadata as well, because a column may have been renamed by the log transform
# and the model scripts must not have to reconstruct the name to find it.
CONTROL_COLUMN = {p: logged.get(label(p), label(p)) for p in CONTROL_PROPERTIES
                  if logged.get(label(p), label(p)) in raw.columns}   # a control may be a structural count
CONTROL_SET = set(CONTROL_COLUMN.values())
offered = ([(j, n) for j, n in enumerate(names) if n in PROPERTY_SET]
           + [(j, n) for j, n in enumerate(names) if n not in PROPERTY_SET and DESCRIPTOR_KIND[n] == MODIFIER])
feature_status = {}   # nothing is excluded since 20261207: every descriptor is a property or a modifier
kept = []
# Hoisted out of the loop. raw.to_numpy() built the whole 10,691 x 430 matrix twice for every candidate, which was
# tolerable at 312 candidates and is not now that every descriptor is offered.
raw_np = raw.to_numpy()
std_all = raw_np.std(axis=0)
for j, name in offered:
    if std_all[j] == 0:
        feature_status[name] = "dropped: constant"
        continue
    if kept and name not in CONTROL_SET:
        r = np.corrcoef(np.column_stack([raw_np[:, kept], raw_np[:, j]]), rowvar=False)[-1, :-1]
        worst = int(np.nanargmax(np.abs(r)))
        if abs(r[worst]) > CORRELATION_LIMIT:
            feature_status[name] = f"dropped: |r| = {abs(r[worst]):.3f} with {names[kept[worst]]}"
            continue
    kept.append(j)
    feature_status[name] = "kept: positive-control property, never dropped" if name in CONTROL_SET else "kept"
features = [names[j] for j in kept]
feature_kinds = [PROPERTY if f in PROPERTY_SET else MODIFIER for f in features]

# ---- the two blocks appended after the filter: MACCS structural keys and the ChemBERTa components ------------------
# Both are structural modifiers, so they are offered only after every physicochemical property and can never
# displace one. The MACCS keys are deduplicated among themselves in a single vectorized pass rather than inside the
# loop above; the ChemBERTa components are PCA scores and so are orthogonal already.
extra, extra_status = [], {}
maccs = maccs_frame.reindex(index=ids).fillna(0.0)
if len(maccs.columns):
    with np.errstate(invalid="ignore"):
        among = np.nan_to_num(np.corrcoef(maccs.to_numpy(np.float64), rowvar=False))
    survivors = []
    for j, key in enumerate(maccs.columns):
        twin = next((i for i in survivors if abs(among[j, i]) > CORRELATION_LIMIT), None)
        if twin is None:
            survivors.append(j)
            extra_status[key] = "kept: MACCS structural key"
        else:
            extra_status[key] = f"dropped: |r| = {abs(among[j, twin]):.3f} with {maccs.columns[twin]}"
    extra.append(maccs.iloc[:, survivors])

chemberta_file = db.parent / "chemberta.safetensors"
if chemberta_file.exists():
    cb = load_file(chemberta_file)
    cb_frame = pd.DataFrame(cb["components"], index=cb["compound_id"],
                            columns=[f"ChemBERTa component {i + 1}" for i in range(cb["components"].shape[1])])
    cb_frame = cb_frame.reindex(index=ids)
    cb_frame = cb_frame.fillna(cb_frame.median())
    extra.append(cb_frame)
    extra_status.update({c: "kept: ChemBERTa component (orthogonal by construction)" for c in cb_frame.columns})
else:
    print("chemberta.safetensors is absent: the embedding components are not offered as features", flush=True)

feature_x = pd.concat([raw[features]] + extra, axis=1)
features = list(feature_x.columns)
feature_kinds += [MODIFIER] * (len(features) - len(feature_kinds))
feature_status.update(extra_status)

# ---- the clustering block: mechanistic groups, pruned inside each group, standardized, block-scaled ------------------
present = [PROPERTY_COLUMN[p] for p in CLUSTERING if PROPERTY_COLUMN[p] in raw.columns]
missing_properties = [p for p in CLUSTERING if PROPERTY_COLUMN[p] not in raw.columns]
property_status, block = {}, []
for group_name, members in CLUSTERING_BLOCKS.items():
    kept_here = []
    for p in members:
        name = PROPERTY_COLUMN[p]
        if name not in raw.columns:
            continue
        if raw[name].std(ddof=0) == 0:
            property_status[name] = "dropped: constant over the compound list"
            continue
        if kept_here:   # collinearity is pruned inside the mechanistic group, so no group can be pruned away
            r = np.corrcoef(raw[kept_here + [name]].to_numpy(), rowvar=False)[-1, :-1]
            worst = int(np.nanargmax(np.abs(r)))
            if abs(r[worst]) > PROPERTY_REDUNDANT:
                property_status[name] = f"dropped: |r| = {abs(r[worst]):.2f} with {kept_here[worst]} ({group_name})"
                continue
        kept_here.append(name)
        property_status[name] = f"clustering ({group_name})"
    if not kept_here:
        sys.exit(f"the mechanistic group '{group_name}' lost every property: the design needs each group")
    block += kept_here
block_name = {name: BLOCK_OF.get(PROPERTY_OF.get(name, name), "other") for name in block}


def vif_of(columns):
    """Variance inflation factor of every column against the others (1 / (1 - R2) of its regression on them)."""
    x = raw[columns].to_numpy(np.float64)
    x = (x - x.mean(axis=0)) / x.std(axis=0)
    out = {}
    for j, name in enumerate(columns):
        others = np.delete(x, j, axis=1)
        if others.shape[1] == 0:
            out[name] = 1.0
            continue
        beta = np.linalg.lstsq(others, x[:, j], rcond=None)[0]
        r2 = 1 - (x[:, j] - others @ beta).var() / x[:, j].var()
        out[name] = float(1 / max(1 - r2, 1e-12))
    return out


# Hidden multicollinearity across the whole candidate set (the pairwise filter above cannot see it): the property
# with the highest VIF is dropped until every survivor is under VIF_CLEAN, never taking the last property of a
# mechanistic block, so no mechanism is silenced.
vif_before = vif_of(block)
vif = dict(vif_before)
while vif and max(vif.values()) >= VIF_CLEAN:
    droppable = [n for n in block if vif[n] >= VIF_CLEAN
                 and sum(1 for m in block if block_name[m] == block_name[n]) > 1]
    if not droppable:   # every inflated property is the last of its block: kept, and the VIF is reported
        break
    worst = max(droppable, key=lambda n: vif[n])
    property_status[worst] = f"dropped: VIF = {vif[worst]:.1f}, limit {VIF_CLEAN} ({block_name[worst]})"
    block.remove(worst)
    vif = vif_of(block)
# Across groups a pair may still be correlated (volume with lipophilicity, say): reported, never pruned, because
# pruning it would silence a mechanism.
across = raw[block].corr().abs()
for i, a in enumerate(block):
    for b_ in block[:i]:
        if across.at[a, b_] > PROPERTY_REDUNDANT and block_name[a] != block_name[b_]:
            property_status[a] += f"; |r| = {across.at[a, b_]:.2f} with {b_} across groups"
def pretreat(frame, group_of, status=None):
    """The pre-treatment both matrices get: Yeo-Johnson where the skew is real, then median/IQR scaling, clipped,
    then block scaling.

    Skew first, then scale. A column with one long tail (molar refractivity, polar surface area, anionic charge in
    the mobile phase) contributes its tail rather than its spread to any distance, and the embeddings, the kernels
    and every component-based model are built from distances; Yeo-Johnson pulls the tail in without losing the
    ordering, and only where the skew is real, so a symmetric column is untouched and the figures can still be read
    in its own units. Median and interquartile range rather than mean and standard deviation, for the same reason.
    Block scaling last: a group's columns are divided by the square root of the size of the group, so a family of
    194 conformer components carries no more total weight than the two hydrogen-bond counts.

    One function, both matrices. This was written out for the property matrix alone, which left the modifier matrix
    and every model feature untreated: the models were reading `anionic charge in the mobile phase` at a skew of
    18.9 with one compound 22.7 standard deviations out, while the clustering read the same column at 1.9.

    Returns the treated matrix and what the treatment did to each column, which the metadata reports: the columns
    Yeo-Johnson was applied to, and every column's skew before and after. The caller cannot recompute the second
    of those, because the skew is measured before the scaling and the clipping.
    """
    skew_before = frame.skew()
    skewed = [n for n in frame.columns if abs(skew_before[n]) > SKEW_LIMIT]
    shaped = frame.copy()
    if skewed:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            shaped[skewed] = PowerTransformer(method="yeo-johnson", standardize=False).fit_transform(frame[skewed])
        if status is not None:
            for n in skewed:
                status[n] = status.get(n, "") + (f"; Yeo-Johnson (skew {skew_before[n]:+.2f} -> "
                                                 f"{shaped[n].skew():+.2f})")
    out = pd.DataFrame(RobustScaler().fit_transform(shaped), index=shaped.index,
                       columns=shaped.columns).clip(-CLIP_ROBUST, CLIP_ROBUST)
    if BLOCK_SCALING:
        groups = [group_of[n] for n in frame.columns]
        size = {g: groups.count(g) for g in set(groups)}
        out = out / np.sqrt([size[g] for g in groups])
    return out, {"skewed": skewed,
                 "skew_before": {n: float(f"{skew_before[n]:.4g}") for n in frame.columns},
                 "skew_after": {n: float(f"{shaped[n].skew():.4g}") for n in frame.columns}}


property_raw = raw[block]
z, property_skew = pretreat(property_raw, block_name, property_status)
block_size = {b: sum(1 for n in block if block_name[n] == b) for b in set(block_name.values())}

# ---- the modifier matrix: the second of Nie's two matrices -----------------------------------------------------------
# Nie (Front. Chem. 2022) reduced two matrices separately rather than one combined matrix - one without his molecular
# interaction-based features and one with them - and fitted a model on each. The reason generalizes: a few hundred
# descriptors cannot be reduced in one piece without the largest family deciding what the components mean. The split
# here is property against modifier. The property matrix above carries the mechanisms; this one carries everything
# that modifies them, each family a block of its own so that none outweighs another. Reducing them separately is what
# keeps a property axis a property axis: 123 MACCS keys cannot rotate it, because they are not in that matrix.
modifier_columns = [f for f, k in zip(features, feature_kinds)
                    if k == MODIFIER and feature_x[f].std(ddof=0) > 0]
modifier_group = {f: modifier_family(RDKIT_NAME.get(f, f)) for f in modifier_columns}
z_modifier, _ = pretreat(feature_x[modifier_columns], modifier_group)
modifier_block_size = {g: sum(1 for f in modifier_columns if modifier_group[f] == g)
                       for g in sorted(set(modifier_group.values()))}
print(f"modifier matrix: {len(modifier_columns)} columns in {len(modifier_block_size)} families "
      f"{modifier_block_size}", flush=True)


def ward_tree(e):
    """The Ward linkage of an observation matrix, from fastcluster rather than scipy.

    scipy.cluster.hierarchy.linkage on an observation matrix forms the full condensed distance matrix first: at
    10,691 compounds that is 57 million doubles, 457 MB, for one call - and the bootstrap makes 150 more of them on
    subsamples. fastcluster.linkage_vector runs Ward straight off the coordinates in O(n) memory and gives the same
    linkage matrix, which fcluster then cuts exactly as before. The clustering is unchanged; only the arithmetic
    behind it is."""
    return fastcluster.linkage_vector(np.ascontiguousarray(e, dtype=np.float64), method="ward")


def combined(e, n_clusters, tree=None):
    """Ward clustering cut at n_clusters, refined by k-means started from the Ward cluster centres. The Ward tree
    can be passed in, so one tree serves every number of clusters."""
    if n_clusters == 1:
        return KMeans(n_clusters=1, n_init=1, random_state=SEED).fit(e)
    tree = ward_tree(e) if tree is None else tree
    ward = fcluster(tree, n_clusters, criterion="maxclust")
    centres = np.vstack([e[ward == c].mean(axis=0) for c in np.unique(ward)])
    return KMeans(n_clusters=len(centres), init=centres, n_init=1, random_state=SEED).fit(e)


def fit_mixture(e, n, seed):
    """One full-covariance Gaussian mixture, in its own single-threaded process: the BIC sweep is k fits that do
    not depend on each other, so it runs as k processes rather than one after another. k-means++ starts give the
    restarts somewhere sensible to begin, and reg_covar keeps a covariance invertible when a component lands on a
    tight, nearly flat clump - which is what a manifold embedding is full of."""
    with threadpool_limits(limits=1):
        return GaussianMixture(n_components=n, covariance_type="full", random_state=seed, n_init=GMM_RESTARTS,
                               init_params="k-means++", reg_covar=GMM_REG_COVAR).fit(e)


def large_enough(labels):
    return np.bincount(labels).min() >= MIN_CLUSTER_SHARE * len(labels)


def embed(method, param, data, seed, exaggeration, min_dist):
    """One 3D embedding of every compound, single-threaded in its own process (deterministic for a given seed).
    `data` is the block-scaled property matrix for t-SNE and UMAP and the Morgan bit matrix for the Tanimoto t-SNE."""
    # A writeable copy: loky hands a large array to the worker as a read-only memory map, and pynndescent's compiled
    # neighbour search is typed for writeable arrays only (numba refuses the read-only one at compile time).
    data = np.array(data, dtype=np.float32, copy=True, order="C")
    with threadpool_limits(limits=1):
        if method in ("tsne", "tanimoto"):
            # openTSNE rather than sklearn: the same Barnes-Hut t-SNE, but a much faster implementation, and the
            # only one with a .transform() for placing a compound that was not in the fit. Interpolation ("fft")
            # is the faster gradient still, but it is defined for one and two dimensions only, and these spaces
            # are three-dimensional, so Barnes-Hut is what a 3D embedding can use. The Tanimoto space is the same
            # t-SNE on the fingerprint bits under the Jaccard distance (1 - Tanimoto for binary vectors), its
            # neighbours found by NN-descent, the one neighbour search here that takes a set-overlap metric (and
            # the one openTSNE picks on its own above 10,000 rows).
            tanimoto = method == "tanimoto"
            return np.asarray(OpenTSNE(n_components=3, perplexity=param, early_exaggeration=exaggeration,
                                       metric="jaccard" if tanimoto else "euclidean",
                                       neighbors="pynndescent" if tanimoto else "auto",
                                       initialization="pca", negative_gradient_method="bh", random_state=seed,
                                       n_jobs=1).fit(data))
        import umap as umap_   # noqa: E402  (imported in the worker process)
        return umap_.UMAP(n_components=3, n_neighbors=param, min_dist=min_dist, random_state=seed,
                          n_jobs=1).fit_transform(data)


# One thread: multithreaded t-SNE and k-means sum in a varying order, so the same data would not give the same bytes.
ks = list(range(1, MAX_CLUSTERS + 1))
z_np = z.to_numpy(np.float64)
with threadpool_limits(limits=1):
    scree = PCA(random_state=SEED).fit(z).explained_variance_ratio_   # every component, for the scree plot
    # How many components the design keeps: the fewest that carry PCA_VARIANCE of the variance, never fewer than
    # the three the figures draw. A fixed three carried 61% here, so lipophilicity and charge - the mechanisms that
    # load on the later components - were being discarded before a single cluster was drawn.
    PCA_COMPONENTS = max(PCA_FIGURE_AXES, int(np.searchsorted(np.cumsum(scree), PCA_VARIANCE) + 1))
    pca = PCA(n_components=PCA_COMPONENTS, random_state=SEED).fit(z)
pca_variance_kept = float(scree[:PCA_COMPONENTS].sum())
print(f"PCA: {PCA_COMPONENTS} components carry {pca_variance_kept:.1%} of the variance "
      f"(the first three carry {scree[:3].sum():.1%}); the clustering uses all {PCA_COMPONENTS}")
# Communality of every property over the components kept: the share of its own variance they carry (squared
# loadings scaled by the component variances, divided by the column's variance). Low communality means a mechanism
# leaks into components the clusters never see; reported, never used to drop a property.
communality = dict(zip(block, ((pca.components_.T ** 2) * pca.explained_variance_).sum(axis=1)
                       / z_np.var(axis=0, ddof=1)))
low_communality = [b for b in block if communality[b] < COMMUNALITY_TARGET]

# The second matrix, reduced on its own (Nie, Front. Chem. 2022). Its components are the modifier axes of the
# design: they carry directions the properties do not, and because they come out of a separate reduction they
# cannot rotate a property axis - 123 MACCS keys are not in the matrix that produced PC1. The design is still led
# by the mechanisms, because the two blocks enter at equal total weight however many components each one needed,
# and the modifiers correct the mechanisms rather than replacing them. That is what a modifier is.
z_modifier_np = z_modifier.to_numpy(np.float64)
with threadpool_limits(limits=1):
    modifier_scree = PCA(random_state=SEED).fit(z_modifier).explained_variance_ratio_
    MODIFIER_COMPONENTS = max(1, int(np.searchsorted(np.cumsum(modifier_scree), PCA_VARIANCE) + 1))
    modifier_pca = PCA(n_components=MODIFIER_COMPONENTS, random_state=SEED).fit(z_modifier)
modifier_variance_kept = float(modifier_scree[:MODIFIER_COMPONENTS].sum())
print(f"modifier PCA: {MODIFIER_COMPONENTS} components carry {modifier_variance_kept:.1%} of the variance of "
      f"{len(modifier_columns)} modifier columns (the property matrix needed {PCA_COMPONENTS} for "
      f"{pca_variance_kept:.1%} of {len(block)})")


def design_space(property_scores, modifier_scores):
    """The two reduced matrices side by side, each divided by the square root of the number of components it
    contributes, so the property block and the modifier block carry the same total weight whatever their sizes."""
    return np.column_stack([property_scores / np.sqrt(property_scores.shape[1]),
                            modifier_scores / np.sqrt(modifier_scores.shape[1])])

# Manifold tuning, unsupervised: every t-SNE perplexity (property and Tanimoto spaces) and UMAP neighbourhood of
# MANIFOLD_GRID is fitted on the whole list (in parallel, one thread each), scored on TUNE_SAMPLE compounds by local
# trustworthiness and by the Spearman correlation between pairwise distances in the reference (the block-scaled
# properties, or the fingerprints under Jaccard for the Tanimoto space) and in the embedding, and the winner's
# embedding is the space. The score never sees an endpoint.
rng = np.random.default_rng(SEED)
tune = np.sort(rng.choice(len(ids), size=min(TUNE_SAMPLE, len(ids)), replace=False))
z_tune, bits_tune = z_np[tune], bits[tune].astype(bool)
reference = {"properties": (z_tune, "euclidean", pdist(z_tune)),
             "fingerprints": (bits_tune, "jaccard", pdist(bits_tune, metric="jaccard"))}
pair = np.sort(rng.choice(len(reference["properties"][2]), size=min(PAIR_SAMPLE, len(reference["properties"][2])),
                          replace=False))


def fidelity(embedding, against="properties"):
    x_ref, metric, d_ref = reference[against]
    with threadpool_limits(limits=1):
        trust = trustworthiness(x_ref, embedding[tune], n_neighbors=TRUST_NEIGHBOURS, metric=metric)
        rho = spearmanr(d_ref[pair], pdist(embedding[tune])[pair]).statistic
    return float(trust), float(rho)


candidates = [(m, p) for m in MANIFOLD_SETS for p in MANIFOLD_GRID]
# UMAP's nearest-neighbour descent is compiled by Numba the first time it runs, and loky starts each worker as a
# fresh process: without this, every worker compiles the same kernels at the same moment, which is a burst of CPU
# and memory before any embedding starts. One tiny fit here compiles them once and fills Numba's on-disk cache,
# which the workers then load instead of rebuilding. The result is thrown away.
with threadpool_limits(limits=1):
    umap.UMAP(n_components=2, n_neighbors=5, random_state=SEED, n_jobs=1).fit_transform(
        np.asarray(np.random.default_rng(SEED).random((60, 4)), dtype=np.float32))
fits = Parallel(n_jobs=WORKERS, backend="loky")(
    delayed(embed)(m, p, bits if m == "tanimoto" else z_np, SEED, TSNE_EXAGGERATION, UMAP_MIN_DIST)
    for m, p in candidates)
tuning = []
pca_trust, pca_rho = fidelity(pca.transform(z))
for (m, p), e in zip(candidates, fits):
    trust, rho = fidelity(e, REFERENCE_OF[m])
    tuning.append({"space": SETS[m], "parameter": "n_neighbors" if m == "umap" else "perplexity", "value": p,
                   "reference": REFERENCE_OF[m], "trustworthiness": trust, "distance_rank_correlation": rho})
tuning = pd.DataFrame(tuning)
chosen = {}
for m in MANIFOLD_SETS:
    part = tuning[tuning.space == SETS[m]]
    reaching = part[part.trustworthiness >= TRUST_TARGET]
    pick = (reaching.sort_values(["distance_rank_correlation", "value"], ascending=[False, True]) if len(reaching)
            else part.sort_values(["trustworthiness", "distance_rank_correlation"], ascending=False)).iloc[0]
    chosen[m] = int(pick.value)
tuning["selected"] = [(SETS[m] == row.space and chosen[m] == row.value) for row in tuning.itertuples()
                      for m in MANIFOLD_SETS if SETS[m] == row.space]
TSNE_PERPLEXITY, UMAP_NEIGHBORS, TANIMOTO_PERPLEXITY = chosen["tsne"], chosen["umap"], chosen["tanimoto"]
with threadpool_limits(limits=1):
    space = {"pca": design_space(pca.transform(z), modifier_pca.transform(z_modifier)),
             **{m: fits[candidates.index((m, chosen[m]))] for m in MANIFOLD_SETS}}
    trees = {s: ward_tree(e) for s, e in space.items()}
    kmeans = {s: {k: combined(e, k, trees[s]) for k in ks} for s, e in space.items()}
    # 6 significant digits: multithreaded sums run in a varying order, which changes only the last digits
    inertia = {s: [float(f"{kmeans[s][k].inertia_:.6g}") for k in ks] for s in SETS}
    silhouette = {s: [None] + [float(f"{silhouette_score(space[s], kmeans[s][k].labels_):.6g}") for k in ks[1:]]
                  for s in SETS}
x_ = (np.array(ks) - ks[0]) / (ks[-1] - ks[0])
elbow = {}
for s in SETS:
    y_ = (np.array(inertia[s]) - inertia[s][-1]) / (inertia[s][0] - inertia[s][-1])
    elbow[s] = int(ks[int(np.argmax(np.abs(1 - x_ - y_)))])   # farthest from the line joining the curve's ends


def grouped(labels):
    """Each compound group (InChIKey skeleton: stereoisomers and salts together) takes the cluster most of its
    compounds fall in, so a group is never split. Applied before any cluster-share test, so the test judges the
    clusters as they will be used."""
    c = pd.Series(np.asarray(labels), index=skeleton.to_numpy())
    of_group = c.groupby(level=0).agg(lambda v: v.value_counts().sort_index().idxmax())
    return skeleton.map(of_group).to_numpy(dtype=int)


peak = {s: int(max([n for n in SELECT_K if large_enough(grouped(kmeans[s][n].labels_))] or list(SELECT_K),
                   key=lambda n: silhouette[s][ks.index(n)])) for s in SETS}


def bootstrap(b, z_np, zm_np, spaces, full_labels, groups, ks_select, seed, share, n_pca, n_mod):
    """One skeleton-grouped subsample: both matrices refitted on the subsample and clustered; the embeddings
    re-clustered on the full embedding's coordinates of the subsample (re-embedding 50 times is hours of t-SNE).
    Each k's partition is compared with the full-list partition on the same compounds: adjusted Rand index and
    per-cluster Jaccard after Hungarian matching of the clusters. Both reductions are refitted, not just the
    property one, or the stability of the design would be measured against a modifier block that never moved."""
    rng = np.random.default_rng(seed + b)
    unique = np.unique(groups)
    sub = np.flatnonzero(np.isin(groups, rng.choice(unique, size=int(round(share * len(unique))), replace=False)))
    rows = []
    with threadpool_limits(limits=1):
        for s, e in spaces.items():
            coords = (design_space(PCA(n_components=n_pca, random_state=seed).fit_transform(z_np[sub]),
                                   PCA(n_components=n_mod, random_state=seed).fit_transform(zm_np[sub]))
                      if s == "pca" else e[sub])
            tree = fastcluster.linkage_vector(np.ascontiguousarray(coords, dtype=np.float64), method="ward")
            for k in ks_select:
                ward = fcluster(tree, k, criterion="maxclust")
                centres = np.vstack([coords[ward == c].mean(axis=0) for c in np.unique(ward)])
                lab = KMeans(n_clusters=len(centres), init=centres, n_init=1, random_state=seed).fit(coords).labels_
                ref = full_labels[s][k][sub]
                cats_ref, cats_lab = np.unique(ref), np.unique(lab)
                # The overlap table in one pass. The readable form - a comprehension of np.sum((ref == i) &
                # (lab == j)) - walks both label arrays once per cell, so a 8 x 8 table is 128 passes over 8,500
                # compounds, and the bootstrap asks for 750 such tables. Encoding the pair as a single integer and
                # counting with bincount gives the identical matrix in one pass.
                ref_index = np.searchsorted(cats_ref, ref)
                lab_index = np.searchsorted(cats_lab, lab)
                table = np.bincount(ref_index * len(cats_lab) + lab_index,
                                    minlength=len(cats_ref) * len(cats_lab)).reshape(len(cats_ref), len(cats_lab))
                ri, ci = linear_sum_assignment(-table)
                jaccard = []
                for i, j in zip(ri, ci):
                    inter = table[i, j]
                    union = (ref == cats_ref[i]).sum() + (lab == cats_lab[j]).sum() - inter
                    jaccard.append(inter / union if union else 0.0)
                rows.append({"bootstrap": b, "set": s, "k": k, "ari": adjusted_rand_score(ref, lab),
                             "min_jaccard": float(min(jaccard)), "mean_jaccard": float(np.mean(jaccard))})
    return rows


full_labels = {s: {k: kmeans[s][k].labels_ for k in SELECT_K} for s in SETS}
draws = Parallel(n_jobs=WORKERS, backend="loky")(
    delayed(bootstrap)(b, z_np, z_modifier_np, space, full_labels, group.to_numpy(), list(SELECT_K), SEED,
                       BOOTSTRAP_SHARE, PCA_COMPONENTS, MODIFIER_COMPONENTS)
    for b in range(BOOTSTRAPS))
stability = pd.DataFrame([row for rows in draws for row in rows])
stability_k = (stability.groupby(["set", "k"])
               .agg(ari_mean=("ari", "mean"), ari_sd=("ari", "std"), min_jaccard_mean=("min_jaccard", "mean"),
                    mean_jaccard_mean=("mean_jaccard", "mean")).reset_index())
stability_k["every cluster at least the minimum share"] = [
    bool(large_enough(grouped(kmeans[r.set][r.k].labels_))) for r in stability_k.itertuples()]
stability_k["stable (ARI and minimum Jaccard above target)"] = (
    (stability_k.ari_mean > ARI_TARGET) & (stability_k.min_jaccard_mean > JACCARD_TARGET))
# k: the most stable number of clusters among those whose every cluster holds the minimum share (all of SELECT_K
# if none does), ties broken by the minimum cluster Jaccard. N_CLUSTERS overrides it where set.
stable = {}
for s in SETS:
    part = stability_k[stability_k.set == s].set_index("k")
    eligible = [n for n in SELECT_K if part.at[n, "every cluster at least the minimum share"]] or list(SELECT_K)
    stable[s] = int(max(eligible, key=lambda n: (part.at[n, "ari_mean"], part.at[n, "min_jaccard_mean"])))
stability_k["selected"] = [bool(stable[r.set] == r.k and not N_CLUSTERS.get(r.set)) for r in stability_k.itertuples()]
stability_k["set"] = stability_k.set.map(SETS)
k_of = {s: int(N_CLUSTERS.get(s) or stable[s]) for s in SETS}
cluster = {}
for s in SETS:
    labels = grouped(kmeans[s][k_of[s]].labels_)
    order = pd.Series(labels).value_counts().sort_index().sort_values(ascending=False, kind="stable").index
    cluster[s] = pd.Series(pd.Series(labels).map({c: i + 1 for i, c in enumerate(order)}).to_numpy(), index=ids)

# ---- boundary compounds: a probabilistic and a density-based alternative to the hard k-means design ----------------
# k-means draws spherical clusters with hard edges, and the silhouette scores say these chemical neighbourhoods are
# not that: they overlap. Two alternatives are fitted on the same spaces and reported beside the design. A Gaussian
# mixture with full covariance lets each cluster take its own elongated, tilted shape and returns the posterior
# probability that a compound belongs to the cluster it was given, so a compound on a boundary is visible as one
# instead of being recorded as a confident member of whichever centre was marginally nearer. HDBSCAN assumes
# nothing about shape or number and labels a compound in no dense region as noise, which is the honest answer for
# one that sits between neighbourhoods. The design still writes the k-means labels, so nothing downstream changes;
# these travel beside them with their scores, and the membership probability is written per compound so a model or
# a figure can weight the boundary cases or set them aside.
alternative, gmm_cluster, gmm_confidence, gmm_posterior, hdbscan_cluster, gmm_bic = {}, {}, {}, {}, {}, {}
with threadpool_limits(limits=1):
    for s in SETS:
        e, k = space[s], k_of[s]
        floor = max(HDBSCAN_MIN, int(HDBSCAN_SHARE * len(e)))
        # The mixture picks its own number of components by BIC, over the same range the design chooses k from.
        # This is the one selection criterion here that is not geometric: BIC asks whether an extra component pays
        # for its parameters in likelihood, where the silhouette asks whether the clusters look round and separated
        # and therefore favours two broad blobs on data that overlaps. The whole BIC curve is reported, so the
        # choice can be read rather than taken on trust.
        sweep = dict(zip(GMM_SELECT_K, Parallel(n_jobs=min(WORKERS, len(list(GMM_SELECT_K))), backend="loky")(
            delayed(fit_mixture)(e, n, SEED) for n in GMM_SELECT_K)))
        gmm_bic[s] = {int(n): float(f"{m.bic(e):.6g}") for n, m in sweep.items()}
        gmm_k = int(min(gmm_bic[s], key=gmm_bic[s].get))
        mixture = sweep[gmm_k]
        # The same sweep scored where the chemistry is: silhouette in the block-scaled descriptor space, on a fixed
        # random sample, so a manifold's own compression cannot flatter it and the spaces compare on one footing.
        sil_original = {int(n): float(f"""{silhouette_score(z_np, grouped(m.predict(e)),
                                                             sample_size=min(SILHOUETTE_SAMPLE, len(e)),
                                                             random_state=SEED):.4g}""")
                        for n, m in sweep.items()}
        posterior = mixture.predict_proba(e)
        # Compound groups are kept together, exactly as the design does it, and the probability written out is then
        # the probability of the cluster the compound actually carries - not the largest one it was offered.
        gmm_labels = grouped(posterior.argmax(axis=1))
        order = pd.Series(gmm_labels).value_counts().sort_index().sort_values(ascending=False, kind="stable").index
        renumber = {c: i for i, c in enumerate(order)}
        gmm_labels = np.array([renumber[c] for c in gmm_labels])
        confidence = posterior[np.arange(len(e)), [order[c] for c in gmm_labels]]
        gmm_cluster[s], gmm_confidence[s] = gmm_labels + 1, confidence
        # The whole posterior, columns in the cluster numbering written out (column 0 = cluster 1), so a model can
        # weight a boundary compound's prediction by its memberships rather than hand it to one cluster.
        gmm_posterior[s] = posterior[:, list(order)]
        gmm_posterior[s] = gmm_posterior[s] / np.clip(gmm_posterior[s].sum(axis=1, keepdims=True), 1e-12, None)
        density = HDBSCAN(min_cluster_size=floor, min_samples=HDBSCAN_MIN_SAMPLES).fit(e)
        hdbscan_cluster[s] = density.labels_ + 1          # 0 is noise, 1 and above are clusters
        found = sorted(set(density.labels_) - {-1})
        solid = density.labels_ != -1
        noise = float((~solid).mean())
        alternative[s] = {
            "kmeans_silhouette": float(f"{silhouette_score(e, kmeans[s][k].labels_):.6g}"),
            "gmm": {"k": gmm_k, "chosen_by": "BIC", "k_offered": list(map(int, GMM_SELECT_K)),
                    "bic_curve": gmm_bic[s], "ward_kmeans_k": k,
                    "covariance": "full", "restarts": GMM_RESTARTS,
                    "bic": gmm_bic[s][gmm_k],
                    "silhouette": float(f"{silhouette_score(e, gmm_labels):.6g}"),
                    "silhouette_original_space_curve": sil_original,
                    "mean_membership_probability": float(f"{confidence.mean():.4g}"),
                    "boundary_compounds": int((confidence < GMM_CONFIDENT).sum()),
                    "confident_at": GMM_CONFIDENT,
                    "agreement_with_ward_kmeans": float(
                        f"{adjusted_rand_score(cluster[s].to_numpy(), gmm_labels):.4g}")},
            "hdbscan": {"clusters_found": len(found), "noise_share": float(f"{noise:.4g}"),
                        "min_cluster_size": floor, "min_samples": HDBSCAN_MIN_SAMPLES,
                        "silhouette": float(f"{silhouette_score(e[solid], density.labels_[solid]):.6g}")
                        if len(found) > 1 and int(solid.sum()) > len(found) else None,
                        "agreement_with_ward_kmeans": float(
                            f"{adjusted_rand_score(cluster[s].to_numpy()[solid], density.labels_[solid]):.4g}")
                        if solid.any() and len(found) > 1 else None}}
        a = alternative[s]
        print(f"[{SETS[s]}] Gaussian mixture by BIC: k = {gmm_k} (design k = {k}), BIC "
              f"{' '.join(f'{n}:{v:.0f}' for n, v in gmm_bic[s].items())}", flush=True)
        print(f"[{SETS[s]}] silhouette: k-means {a['kmeans_silhouette']:.3f}, Gaussian mixture "
              f"{a['gmm']['silhouette']:.3f} (mean membership {a['gmm']['mean_membership_probability']:.2f}, "
              f"{a['gmm']['boundary_compounds']} compounds below {GMM_CONFIDENT:g}); HDBSCAN found "
              f"{a['hdbscan']['clusters_found']} clusters and called {noise:.1%} of compounds noise", flush=True)

# ---- the design of the embeddings is the mixture ---------------------------------------------------------------------
# Ward and k-means minimize Euclidean variance, and t-SNE and UMAP coordinates are not Euclidean measurements of
# anything: the embeddings stretch and compress distances to keep neighbourhoods, so an inertia elbow or a silhouette
# read on them reports the compression as much as the chemistry. On the embeddings (the two property manifolds and
# the Tanimoto t-SNE) the design is therefore the full-covariance Gaussian mixture with k chosen by BIC, which reads
# density and shape rather than centroid distances and gives every compound a posterior membership. PCA keeps Ward
# then k-means, which is valid in a linear space. The k-means sweep still runs on the manifolds and is kept beside
# the design, so the two can be compared.
clustering_of = {s: "Ward then k-means" for s in SETS}
for s in MANIFOLD_SETS:
    cluster[s] = pd.Series(gmm_cluster[s], index=ids)
    k_of[s] = int(alternative[s]["gmm"]["k"])
    clustering_of[s] = "Gaussian mixture (full covariance), k by BIC"


def original_space_scores(labels):
    """Validity read in the block-scaled descriptor space, not on the coordinates the clusters were drawn on: the
    silhouette (on a fixed random sample), Calinski-Harabasz and Davies-Bouldin, so the spaces compare on one footing
    and a manifold's compression cannot flatter its own clusters. The Tanimoto clusters are read here too: the
    question of that space is whether chemotype clusters separate in property space, which this answers."""
    lab = np.asarray(labels)
    if len(np.unique(lab)) < 2:
        return None
    return {"silhouette": float(f"{silhouette_score(z_np, lab, sample_size=min(SILHOUETTE_SAMPLE, len(lab)), random_state=SEED):.4g}"),
            "calinski_harabasz": float(f"{calinski_harabasz_score(z_np, lab):.6g}"),
            "davies_bouldin": float(f"{davies_bouldin_score(z_np, lab):.4g}")}


original_space = {s: {"design": original_space_scores(cluster[s].to_numpy()),
                      "ward_kmeans": (original_space_scores(grouped(kmeans[s][k_of[s]].labels_))
                                      if k_of[s] in kmeans[s] else None),
                      "gaussian_mixture": original_space_scores(gmm_cluster[s])} for s in SETS}
for s in SETS:
    d_ = original_space[s]["design"]
    print(f"[{SETS[s]}] design: {clustering_of[s]}, k = {k_of[s]}; in the descriptor space silhouette "
          f"{d_['silhouette']:.3f}, Calinski-Harabasz {d_['calinski_harabasz']:.0f}, Davies-Bouldin "
          f"{d_['davies_bouldin']:.2f}", flush=True)

# ---- files ----------------------------------------------------------------------------------------------------------
loadings = pd.DataFrame(pca.components_.T, index=block,
                        columns=[f"PC{i + 1}" for i in range(PCA_COMPONENTS)])
meta = {"properties": block, "property_labels": {b: b for b in block},
        "rdkit_names": {n: RDKIT_NAME[n] for n in names},
        "property_columns": block, "features": features, "feature_kinds": feature_kinds,
        # RDKit name -> the feature column it ended up as, for the five properties of the positive control. The
        # model scripts read this instead of rebuilding the name, so the control is always those five descriptors.
        "control_columns": CONTROL_COLUMN,
        "control_missing": [p for p in CONTROL_PROPERTIES if p not in CONTROL_COLUMN],
        "sets": SETS, "n_clusters": k_of, "elbow": elbow, "silhouette_peak": peak,
        "kmeans": {"k": ks, "inertia": inertia, "silhouette": silhouette},
        "alternative_clustering": alternative,
        "clustering": "PCA: Ward then k-means; t-SNE, UMAP and the Tanimoto t-SNE: Gaussian mixture (full "
                      "covariance), k by BIC",
        "clustering_of": clustering_of, "manifold_sets": list(MANIFOLD_SETS),
        "original_space_scores": original_space,
        "design": "mechanistic physicochemical blocks (lipophilicity, charge state, local polarity, polar surface, "
                  f"hydrogen bonding, molecular volume), pruned at |r| > {PROPERTY_REDUNDANT}, Yeo-Johnson on the "
                  "skewed columns, median/IQR scaled and block-scaled; no endpoint is used, so the clusters serve "
                  "every endpoint",
        "blocks": block_name, "block_scaling": BLOCK_SCALING, "mechanistic_blocks": CLUSTERING_BLOCKS,
        "pca_explained": [float(f"{v:.6g}") for v in pca.explained_variance_ratio_],
        "pca_scree": [float(f"{v:.6g}") for v in scree],
        "pca_loadings": {c: {p: float(f"{v:.6g}") for p, v in loadings[c].items()} for c in loadings},
        "tsne": {"perplexity": TSNE_PERPLEXITY, "early_exaggeration": TSNE_EXAGGERATION},
        "umap": {"n_neighbors": UMAP_NEIGHBORS, "min_dist": UMAP_MIN_DIST},
        "tanimoto": {"perplexity": TANIMOTO_PERPLEXITY, "early_exaggeration": TSNE_EXAGGERATION,
                     "metric": "Jaccard (1 - Tanimoto) between the Morgan fingerprints",
                     "morgan_radius": MORGAN_RADIUS, "morgan_bits": MORGAN_BITS},
        # the unsupervised diagnostics: descriptor matrix and embeddings only, no endpoint
        "vif": {n: float(f"{v:.4g}") for n, v in vif.items()}, "vif_limit": VIF_CLEAN,
        "communality": {n: float(f"{v:.4g}") for n, v in communality.items()},
        "communality_target": COMMUNALITY_TARGET, "low_communality": low_communality,
        "manifold_tuning": {"grid": MANIFOLD_GRID, "trust_neighbours": TRUST_NEIGHBOURS, "trust_target": TRUST_TARGET,
                            "reference": {SETS[m]: REFERENCE_OF[m] for m in MANIFOLD_SETS},
                            "sample": int(len(tune)), "pca": {"trustworthiness": float(f"{pca_trust:.4g}"),
                                                               "distance_rank_correlation": float(f"{pca_rho:.4g}")},
                            "scores": [{k: (float(f"{v:.4g}") if isinstance(v, float) else v) for k, v in row.items()}
                                       for row in tuning.to_dict("records")]},
        "stability": {"bootstraps": BOOTSTRAPS, "share": BOOTSTRAP_SHARE, "ari_target": ARI_TARGET,
                      "jaccard_target": JACCARD_TARGET, "k_selected": stable,
                      "scores": [{k: (float(f"{v:.4g}") if isinstance(v, float) else v) for k, v in row.items()}
                                 for row in stability_k.to_dict("records")]},
        "scaling": {"centre": "median", "scale": "interquartile range (RobustScaler)",
                    "clip_robust": CLIP_ROBUST, "skew_limit": SKEW_LIMIT,
                    "skew_transformed": property_skew["skewed"], "skew_before": property_skew["skew_before"],
                    "skew_after": property_skew["skew_after"]},
        "pca_components": PCA_COMPONENTS, "pca_variance_target": PCA_VARIANCE,
        "pca_variance_kept": float(f"{pca_variance_kept:.4g}"),
        "pca_variance_first_three": float(f"{scree[:3].sum():.4g}"),
        "property_redundant": PROPERTY_REDUNDANT, "correlation_limit": CORRELATION_LIMIT,
        "min_cluster_share": MIN_CLUSTER_SHARE, "select_k": [min(SELECT_K), max(SELECT_K)], "seed": SEED,
        "names": info.name.tolist(),
        "groups": "InChIKey skeleton (first block): stereoisomers and salts together"}
# Every array is made C-contiguous before it is written: a column subset of a DataFrame comes out of to_numpy()
# Fortran-ordered, and a Fortran-ordered buffer written as raw bytes reads back with its values scrambled across
# rows and columns (row 1 would hold the first seven log P values).
tensors = {"x": feature_x.to_numpy(np.float32), "x_median": median.astype(np.float32),
           "properties": z.to_numpy(np.float32), "properties_raw": property_raw.to_numpy(np.float32),
           "compound_id": ids.astype(np.int64), "group": group.to_numpy(np.int64),
           # Two widths on purpose. {set}_coordinates is the three axes the figures draw, which is the contract
           # every figure script already reads (map3d unpacks exactly three). {set}_space is the space the
           # clustering actually ran in, which for PCA is now every component carrying PCA_VARIANCE of the
           # variance, not the first three; anything that wants the space rather than the picture reads that.
           # The figures draw the first three axes of each space. For the PCA set those are the property
           # components in their own units rather than the design space's rescaled copy, so a loading still reads
           # as a loading on the axis the figure shows.
           **{f"{s}_coordinates": (pca.transform(z) if s == "pca" else space[s])[:, :PCA_FIGURE_AXES]
              .astype(np.float32) for s in SETS},
           **{f"{s}_space": space[s].astype(np.float32) for s in SETS},
           **{f"{s}_cluster": cluster[s].to_numpy(np.int64) for s in SETS},
           # Beside the design: the Gaussian-mixture label and how sure it is, and the HDBSCAN label where 0 is
           # noise. Downstream reads {set}_cluster as before; these are here for anything that wants to treat a
           # boundary compound as one.
           **{f"{s}_gmm_cluster": gmm_cluster[s].astype(np.int64) for s in SETS},
           **{f"{s}_gmm_confidence": gmm_confidence[s].astype(np.float32) for s in SETS},
           # The full membership matrix (compounds x mixture clusters, column c = cluster c + 1), read by
           # strategy_models.py to weight a boundary compound's prediction over the clusters it may belong to.
           **{f"{s}_gmm_posterior": gmm_posterior[s].astype(np.float32) for s in SETS},
           **{f"{s}_hdbscan_cluster": hdbscan_cluster[s].astype(np.int64) for s in SETS}}
save_file({k: np.ascontiguousarray(v) for k, v in tensors.items()}, db.parent / "clusters.safetensors",
          metadata={"info": json.dumps(meta, sort_keys=True)})
# Read back and checked against the frame it came from, so a layout problem can never reach a model unnoticed.
_back = load_file(db.parent / "clusters.safetensors")
if not np.allclose(_back["x"], feature_x.to_numpy(np.float32)) or \
        not np.allclose(_back["properties_raw"], property_raw.to_numpy(np.float32)):
    sys.exit("clusters.safetensors does not read back as written: the array layout was scrambled")

per_compound = pd.DataFrame({"compound_id": ids, "name": info.name.to_numpy(),
                             "InChIKey skeleton": skeleton.to_numpy(), "group": group.to_numpy(),
                             **{f"{SETS[s]} cluster": cluster[s].to_numpy() for s in SETS},
                             **{f"{SETS[s]} mixture cluster": gmm_cluster[s] for s in SETS},
                             **{f"{SETS[s]} membership probability": gmm_confidence[s] for s in SETS},
                             **{f"{SETS[s]} HDBSCAN cluster (0 = noise)": hdbscan_cluster[s] for s in SETS},
                             **{b: property_raw[b].to_numpy() for b in block}})
property_sheet = pd.DataFrame([{"property": n, "RDKit name": RDKIT_NAME[n],
                                "mechanistic block": BLOCK_OF.get(PROPERTY_OF.get(n, n), ""),
                                "block scaling (divided by)": (f"sqrt({block_size[block_name[n]]})"
                                                               if BLOCK_SCALING and n in block_name else ""),
                                "VIF before pruning": vif_before.get(n), "VIF final": vif.get(n),
                                "status": property_status[n]} for n in present]
                              + [{"property": PROPERTIES[p], "RDKit name": p, "mechanistic block": BLOCK_OF.get(p, ""),
                                  "block scaling (divided by)": "", "VIF before pruning": None, "VIF final": None,
                                  "status": "not in the database"}
                                 for p in missing_properties])
loading_sheet = loadings.reset_index().rename(columns={"index": "property"})
loading_sheet[f"communality PC1-PC{PCA_COMPONENTS}"] = [communality[p] for p in loading_sheet.property]
loading_sheet[f"communality at least {COMMUNALITY_TARGET}"] = [communality[p] >= COMMUNALITY_TARGET
                                                                for p in loading_sheet.property]
counts = pd.DataFrame([{"set": SETS[s], "cluster": c, "compounds": int((cluster[s] == c).sum()),
                        "share": round(float((cluster[s] == c).mean()), 4)}
                       for s in SETS for c in range(1, k_of[s] + 1)])
feature_sheet = pd.DataFrame([{"feature": n, "RDKit name": RDKIT_NAME[n], "kind": DESCRIPTOR_KIND[n],
                               "status": feature_status[n], "imputed (missing values set to the median)":
                               imputed.get(n, 0)} for n in names])
settings = pd.DataFrame(
    [["Design", "mechanistic physicochemical blocks only; no endpoint is used, so one design serves every endpoint"],
     ["Properties", f"{len(block)} of {len(CLUSTERING)} offered: "
      + "; ".join(f"{g}: " + ", ".join(PROPERTIES[PROPERTY_OF[b]] for b in block if block_name[b] == g)
                  for g in CLUSTERING_BLOCKS)],
     ["Feature reduction", f"a property constant over the list is dropped; inside a mechanistic block, of two "
      f"correlated above {PROPERTY_REDUNDANT} the one listed first is kept; then the property with the highest "
      f"variance inflation factor is dropped until every survivor is under VIF {VIF_CLEAN}, never the last of a "
      f"block; across blocks a correlation above {PROPERTY_REDUNDANT} is reported, never pruned (sheet Properties)"],
     ["Communalities", f"share of each property's variance carried by PC1-PC{PCA_COMPONENTS} (sheet PCA "
      f"loadings); target "
      f"{COMMUNALITY_TARGET}; " + ("every property reaches it" if not low_communality else
                                   "below it: " + ", ".join(f"{b} {communality[b]:.2f}" for b in low_communality))],
     ["Manifold tuning", f"t-SNE perplexity (property and Tanimoto spaces) and UMAP neighbours swept over "
      f"{MANIFOLD_GRID}, each fitted on every compound and scored on {len(tune)} of them by trustworthiness "
      f"({TRUST_NEIGHBOURS} neighbours) and the Spearman correlation of {len(pair):,} pairwise distances with the "
      f"block-scaled properties (the Tanimoto space with the Jaccard distances between the fingerprints); among "
      f"settings with trustworthiness at least {TRUST_TARGET} the best distance correlation wins, else the most "
      f"trustworthy (sheet Manifold tuning); chosen: perplexity {TSNE_PERPLEXITY}, {UMAP_NEIGHBORS} neighbours, "
      f"Tanimoto perplexity {TANIMOTO_PERPLEXITY}; no endpoint used"],
     ["Cluster stability", f"{BOOTSTRAPS} subsamples of {BOOTSTRAP_SHARE:.0%} of the compound groups; PCA refitted "
      f"on each, the embeddings re-clustered on the full embedding's coordinates of the subsample; Ward + k-means "
      f"at every k of {min(SELECT_K)}-{max(SELECT_K)} compared with the full-list partition by adjusted Rand index "
      f"and per-cluster Jaccard (sheet Stability); k is the most stable number whose every cluster holds the "
      f"minimum share; targets ARI > {ARI_TARGET}, minimum Jaccard > {JACCARD_TARGET}"],
     ["Scaled", f"Yeo-Johnson where |skew| > {SKEW_LIMIT} ({len(property_skew['skewed'])} of {len(block)} "
                f"properties), then median 0 "
                f"and interquartile range 1 (RobustScaler); values beyond {CLIP_ROBUST} set to {CLIP_ROBUST}"],
     ["PCA space", f"{PCA_COMPONENTS} components, carrying {pca_variance_kept:.1%} of the variance (target "
                   f"{PCA_VARIANCE:.0%}; the first three alone carry {scree[:3].sum():.1%}); the clustering uses "
                   f"every component, the figures draw the first {PCA_FIGURE_AXES}"],
     ["Block scaling", ("on: each column divided by the square root of its block's surviving size ("
                        + ", ".join(f"{g} {block_size.get(g, 0)}" for g in CLUSTERING_BLOCKS)
                        + "), so every mechanism contributes the same total variance") if BLOCK_SCALING else "off"],
     ["Spaces", f"PC1-PC{PCA_COMPONENTS} "
      f"({', '.join(f'{100 * v:.1f}%' for v in pca.explained_variance_ratio_)} of the variance), "
      f"3D t-SNE (perplexity {TSNE_PERPLEXITY}, early exaggeration {TSNE_EXAGGERATION}), 3D UMAP "
      f"({UMAP_NEIGHBORS} neighbours); 3D t-SNE of the Morgan fingerprints (radius {MORGAN_RADIUS}, {MORGAN_BITS} "
      f"bits, Jaccard = 1 - Tanimoto distance, perplexity {TANIMOTO_PERPLEXITY}): the structural-similarity space "
      "beside the three property spaces"],
     ["Clustering", "; ".join(f"{SETS[s]}: {clustering_of[s]}" for s in SETS) + ". Ward and k-means minimize "
      "Euclidean variance, which embedding coordinates do not measure, so on the embeddings the design is the "
      "mixture (density and shape, posterior membership per compound); the k-means sweep is kept beside it"],
     ["Clusters", "; ".join(
         f"{SETS[s]} {k_of[s]} ("
         + ("set" if N_CLUSTERS.get(s) else "BIC" if s in MANIFOLD_SETS else "bootstrap-stable")
         + f"; k-means sweep: silhouette peak {peak[s]}, elbow {elbow[s]})" for s in SETS)
      + f"; every PCA cluster holds at least {MIN_CLUSTER_SHARE:.0%} of the compounds"],
     ["Validity in the descriptor space", "; ".join(
         f"{SETS[s]} silhouette {original_space[s]['design']['silhouette']:.3f}, Calinski-Harabasz "
         f"{original_space[s]['design']['calinski_harabasz']:.0f}, Davies-Bouldin "
         f"{original_space[s]['design']['davies_bouldin']:.2f}" for s in SETS)
      + f" (block-scaled properties, silhouette on {SILHOUETTE_SAMPLE} compounds; sheet Source only, the "
        "embedding-space silhouettes are in sheet Clusters)"],
     ["Groups", "InChIKey skeleton; a group is given the cluster most of its compounds fall in"],
     ["Model features", f"{len(features)} ({feature_kinds.count('physicochemical property')} physicochemical "
      f"properties, {feature_kinds.count('structural modifier')} structural modifiers); constant or "
      f"|r| > {CORRELATION_LIMIT} with a feature kept before it dropped (sheet Features)"],
     ["Structural modifiers", "in the models and in the SHAP figures; they never form a cluster"],
     ["Compounds", f"every one of the {len(ids)} in the compound list; the list holds only small molecules "
                   "(MW < 1200), so nothing is carried along and skipped"], ["Seed", SEED]],
    columns=["Item", "Value"])
with pd.ExcelWriter(db.parent / "clusters.xlsx") as xl:
    for sheet, df in {"Compounds": per_compound, "Properties": property_sheet, "PCA loadings": loading_sheet,
                      "Cluster sizes": counts,
                      "Clusters": pd.DataFrame({"k": ks, **{f"{SETS[s]} inertia": inertia[s] for s in SETS},
                                                **{f"{SETS[s]} silhouette": silhouette[s] for s in SETS}}),
                      "Manifold tuning": tuning, "Stability": stability_k,
                      "Features": feature_sheet, "Source": settings}.items():
        df.to_excel(xl, sheet_name=sheet, index=False)
if low_communality:
    print("clusters: communality below "
          f"{COMMUNALITY_TARGET} for {', '.join(f'{b} ({communality[b]:.2f})' for b in low_communality)}")
unstable = [SETS[s] for s in SETS if not stability_k[(stability_k.set == SETS[s]) & stability_k.selected]
            ["stable (ARI and minimum Jaccard above target)"].all()]
if unstable:
    print(f"clusters: the chosen k is below the stability targets (ARI > {ARI_TARGET}, minimum Jaccard > "
          f"{JACCARD_TARGET}) in {', '.join(unstable)}; see sheet Stability")
print(f"clusters: {len(ids)} compounds clustered on {len(block)} physicochemical properties "
      f"({[PROPERTY_OF[b] for b in block]}; VIF {', '.join(f'{v:.1f}' for v in vif.values())}); "
      f"PC1-PC{PCA_COMPONENTS} "
      f"{', '.join(f'{100 * v:.1f}%' for v in pca.explained_variance_ratio_)} of the variance; communalities "
      f"{', '.join(f'{communality[b]:.2f}' for b in block)}; t-SNE perplexity {TSNE_PERPLEXITY}, UMAP neighbours "
      f"{UMAP_NEIGHBORS}, Tanimoto t-SNE perplexity {TANIMOTO_PERPLEXITY} (trustworthiness/distance correlation: "
      + "; ".join(f"{r.space} {r.value} {r.trustworthiness:.3f}/{r.distance_rank_correlation:.2f}"
                  for r in tuning.itertuples())
      + f"); k {k_of} (bootstrap-stable {stable}, silhouette peaks {peak}, elbows {elbow}); stability at the "
      "chosen k: " + "; ".join(f"{SETS[s]} ARI {float(stability_k[(stability_k.set == SETS[s]) & (stability_k.k == k_of[s])].ari_mean.iloc[0]):.2f}, "
                               f"min Jaccard {float(stability_k[(stability_k.set == SETS[s]) & (stability_k.k == k_of[s])].min_jaccard_mean.iloc[0]):.2f}"
                               for s in SETS)
      + "; sizes "
      + "; ".join(f"{SETS[s]} {[int((cluster[s] == c).sum()) for c in range(1, k_of[s] + 1)]}" for s in SETS)
      + f"; model features {len(features)} ({feature_kinds.count('physicochemical property')} properties, "
        f"{feature_kinds.count('structural modifier')} modifiers) -> clusters.safetensors, clusters.xlsx")
