"""Five clustering strategies per space, computed once and shared by the figure and by the endpoint models.

Why the strategies differ by space. PCA is a linear projection: distances in it are Euclidean distances between
real descriptor combinations, so centroid and variance methods - Ward, k-means - are the methods that match it,
and the five PCA strategies are the permutations of those two. t-SNE and UMAP are not projections. They are
neighbour embeddings: they preserve who is near whom and deliberately distort distance and density, so a centroid
is not a meaningful object in them and a k-means partition of a UMAP plot cuts through lobes that the embedding
drew as separate. The methods that match a neighbour embedding are the ones that read neighbourhoods - density
(HDBSCAN), full-covariance probability (a Gaussian mixture) and the neighbour graph itself (Leiden on the k-nearest
neighbour graph) - so those are the five strategies in those two spaces.

Each strategy is a complete labelling of every compound, so each one can be carried through to an endpoint and
scored. That is the point: clustering strategies have been compared here on silhouettes and on how much they agree
with each other, which says nothing about whether a model built inside them predicts better. strategy_models.py
takes these labels and fits every algorithm inside every cluster of every strategy, on the same held-out
compounds, so the comparison is made on the endpoint instead of on the geometry.

  PCA           Ward alone; k-means alone; Ward then k-means (the design, k-means started from the Ward centres);
                k-means to MICRO centres then Ward merging those centres; and where Ward and k-means agree.
  t-SNE, UMAP   HDBSCAN alone; a full-covariance Gaussian mixture alone; Leiden communities on the k-nearest
                neighbour graph merged by HDBSCAN over the community centroids; HDBSCAN density cores used as the
                starting means of a Gaussian mixture; and where HDBSCAN and the mixture agree.

Cluster 0 always means "no cluster": HDBSCAN noise, or a compound the consensus strategies leave unassigned
because their two partitions disagree about it. Every other label is 1 and above. Nothing here reads an endpoint.

Input : output/clusters.safetensors
Output: output/cluster_designs.safetensors ({set}_{strategy} labels per compound) and output/cluster_designs.xlsx
Usage : python scripts/cluster_designs.py <database.db>
"""
import json
import sys
import warnings
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from chemometrics import SETS
from networkx.algorithms.community import leiden_communities
from safetensors import safe_open
from safetensors.numpy import load_file, save_file
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import kneighbors_graph
from threadpoolctl import threadpool_limits

warnings.filterwarnings("ignore")
SEED = 42
MICRO = 50                   # k-means centres that Ward then merges, in the k-means-then-Ward strategy
GMM_RESTARTS = 5
HDBSCAN_MIN = 25             # smallest group HDBSCAN may call a cluster, as a count
HDBSCAN_SHARE = 0.01         # and as a share of the compound list; the larger of the two is used
HDBSCAN_MIN_SAMPLES = 10
KNN_NEIGHBOURS = 15          # the neighbour graph Leiden runs on
LEIDEN_RESOLUTION = 1.0      # with metric="modularity"; CPM at this resolution returns every compound on its own
LEIDEN_METRIC = "modularity"

db = Path(sys.argv[1])
OUT = db.parent
design = load_file(OUT / "clusters.safetensors")
with safe_open(OUT / "clusters.safetensors", "np") as f:
    info = json.loads(f.metadata()["info"])
ids = design["compound_id"]


def matched(labels, to, k):
    """The partition relabelled so each cluster takes the number of the cluster of `to` it overlaps most (Hungarian
    assignment on the contingency table), leaving 0 where it is: the same color then means the same compounds
    across every panel of a figure, and across every strategy of a table."""
    to, labels = np.asarray(to), np.asarray(labels)
    cats = [c for c in np.unique(labels) if c != 0]
    if not cats:
        return labels.astype(int)
    table = np.array([[np.sum((labels == c) & (to == j + 1)) for j in range(k)] for c in cats])
    rows, cols = linear_sum_assignment(-table)
    mapping = {cats[i]: j + 1 for i, j in zip(rows, cols)}
    spare = iter(range(k + 1, k + 1 + len(cats)))
    out = np.zeros(len(labels), dtype=int)
    for c in cats:
        out[labels == c] = mapping.get(c) or next(spare)
    return out


def agreement_of(a, b, k):
    """Where two partitions put a compound with the same neighbours: b aligned to a directly, never through a third
    partition, so agreement is a statement about the two methods and not about the design."""
    aligned = matched(b, a, k)
    agree = (aligned == a) & (a != 0) & (aligned != 0)
    return np.where(agree, a, 0), float(agree.mean())


def hdbscan_of(e):
    floor = max(HDBSCAN_MIN, int(HDBSCAN_SHARE * len(e)))
    return HDBSCAN(min_cluster_size=floor, min_samples=HDBSCAN_MIN_SAMPLES).fit(e)


def leiden_of(e, seed):
    """Leiden communities of the mutual k-nearest-neighbour graph of the embedding, weighted by a Gaussian kernel on
    the edge distances. This is the one strategy that never measures a distance between two compounds that are not
    already neighbours, which is exactly what a neighbour embedding claims to represent."""
    knn = kneighbors_graph(e, n_neighbors=KNN_NEIGHBOURS, mode="distance", include_self=False)
    knn = knn.maximum(knn.T)
    sigma = float(np.median(knn.data[knn.data > 0])) or 1.0
    graph = nx.from_scipy_sparse_array(knn)
    for _, _, data in graph.edges(data=True):
        data["weight"] = float(np.exp(-(data["weight"] / sigma) ** 2))
    communities = leiden_communities(graph, weight="weight", resolution=LEIDEN_RESOLUTION, seed=seed,
                                     metric=LEIDEN_METRIC)
    labels = np.zeros(len(e), dtype=int)
    for i, members in enumerate(communities, start=1):
        labels[list(members)] = i
    return labels


def linear_strategies(e, k, reference, seed):
    """PCA: the permutations of the two methods that suit a linear space."""
    tree = linkage(e, "ward")
    ward = matched(fcluster(tree, k, criterion="maxclust"), reference, k)
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(e).labels_ + 1
    micro = KMeans(n_clusters=MICRO, n_init=10, random_state=seed).fit(e)
    merged = fcluster(linkage(micro.cluster_centers_, "ward"), k, criterion="maxclust")
    consensus, share = agreement_of(ward, kmeans, k)
    return [("Ward", ward),
            ("k-means", matched(kmeans, reference, k)),
            ("Ward then k-means (the design)", np.asarray(reference, dtype=int)),
            (f"k-means ({MICRO} centres) then Ward", matched(merged[micro.labels_], reference, k)),
            ("Ward and k-means consensus", consensus)], {"consensus_share": share}


def manifold_strategies(e, k, reference, seed):
    """t-SNE and UMAP: the methods that read neighbourhoods rather than centroids."""
    density = hdbscan_of(e)
    hdb = matched(density.labels_ + 1, reference, k)          # 0 stays 0: HDBSCAN noise
    # The design of a manifold is the mixture itself (clusters.py: full covariance, k by BIC, posterior membership),
    # so this strategy is the design's own labels, exactly as "Ward then k-means (the design)" is in PCA.
    gmm = np.asarray(reference, dtype=int)

    # Leiden communities merged by HDBSCAN over the community centroids: many small graph communities grouped into
    # density-connected clusters, the neighbour-graph counterpart of "k-means to 50 centres then Ward" in PCA.
    community = leiden_of(e, seed)
    found = [c for c in np.unique(community) if c != 0]
    centroids = np.vstack([e[community == c].mean(axis=0) for c in found])
    merge = HDBSCAN(min_cluster_size=2, min_samples=1).fit(centroids).labels_ + 1
    unmerged = iter(range(int(merge.max()) + 1, int(merge.max()) + 1 + len(found)))
    of_community = {c: (int(m) if m > 0 else next(unmerged)) for c, m in zip(found, merge)}
    leiden_hdb = matched(np.array([of_community.get(c, 0) for c in community]), reference, k)

    # HDBSCAN density cores as the starting means of a full-covariance mixture: the dense regions decide how many
    # components there are and where they start, the mixture then draws soft boundaries between them, so every
    # compound - including the ones HDBSCAN called noise - gets a probability instead of being discarded.
    cores = [c for c in np.unique(density.labels_) if c != -1]
    if len(cores) > 1:
        means = np.vstack([e[density.labels_ == c].mean(axis=0) for c in cores])
        seeded = GaussianMixture(n_components=len(cores), covariance_type="full", means_init=means,
                                 n_init=1, random_state=seed).fit(e)
        hdb_gmm = matched(seeded.predict(e) + 1, reference, k)
    else:
        hdb_gmm = np.zeros(len(e), dtype=int)
    consensus, share = agreement_of(hdb, gmm, k)
    return [("HDBSCAN", hdb),
            ("Gaussian mixture (the design)", gmm),
            ("Leiden then HDBSCAN", leiden_hdb),
            ("HDBSCAN then Gaussian mixture", hdb_gmm),
            ("HDBSCAN and mixture consensus", consensus)], {
        "consensus_share": share, "leiden_communities": len(found),
        "hdbscan_noise_share": float((density.labels_ == -1).mean())}


tensors = {"compound_id": ids.astype(np.int64)}
meta = {"sets": SETS, "strategies": {}, "notes": {}, "seed": SEED,
        "leiden": {"neighbours": KNN_NEIGHBOURS, "resolution": LEIDEN_RESOLUTION, "metric": LEIDEN_METRIC},
        "hdbscan": {"min_cluster_size": f"max({HDBSCAN_MIN}, {HDBSCAN_SHARE} x compounds)",
                    "min_samples": HDBSCAN_MIN_SAMPLES},
        "unassigned": "cluster 0: HDBSCAN noise, or a compound the two partitions of a consensus disagree about",
        "fitted_on": "the embeddings only; no endpoint is read here"}
rows, columns = [], {"compound_id": ids}
for s, space_name in SETS.items():
    # The space the clustering ran in, not the three axes the figures draw: for PCA those differ now.
    e = design[f"{s}_space" if f"{s}_space" in design else f"{s}_coordinates"].astype(np.float64)
    k = int(info["n_clusters"][s])
    reference = design[f"{s}_cluster"].astype(int)
    with threadpool_limits(limits=1):
        built, extra = (linear_strategies if s == "pca" else manifold_strategies)(e, k, reference, SEED)
    meta["notes"][s] = extra
    meta["strategies"][s] = [name for name, _ in built]
    for name, labels in built:
        key = f"{s}::{name}"
        tensors[key] = labels.astype(np.int64)
        columns[f"{space_name} - {name}"] = labels
        assigned = labels != 0
        found = sorted(set(labels[assigned].tolist()))
        sil = (float(silhouette_score(e[assigned], labels[assigned]))
               if len(found) > 1 and assigned.sum() > len(found) else None)
        rows.append({"space": space_name, "strategy": name, "clusters": len(found),
                     "unassigned compounds": int((~assigned).sum()),
                     "largest cluster": int(max((labels == c).sum() for c in found)) if found else 0,
                     "smallest cluster": int(min((labels == c).sum() for c in found)) if found else 0,
                     "silhouette": sil,
                     "ARI with the design": float(adjusted_rand_score(reference, labels))})
    print(f"[{space_name}] " + "; ".join(
        f"{r['strategy']} {r['clusters']} clusters"
        + (f" ({r['unassigned compounds']} unassigned)" if r["unassigned compounds"] else "")
        for r in rows if r["space"] == space_name), flush=True)

summary = pd.DataFrame(rows)
meta["summary"] = summary.astype(object).where(summary.notna(), None).to_dict(orient="records")
save_file({k_: np.ascontiguousarray(v) for k_, v in tensors.items()}, OUT / "cluster_designs.safetensors",
          metadata={"info": json.dumps(meta, sort_keys=True)})
back = load_file(OUT / "cluster_designs.safetensors")
for key, value in tensors.items():
    if not np.array_equal(back[key], value):
        sys.exit("cluster_designs.safetensors does not read back as written: the array layout was scrambled")

with pd.ExcelWriter(OUT / "cluster_designs.xlsx") as xl:
    summary.to_excel(xl, sheet_name="Strategies", index=False)
    pd.DataFrame(columns).to_excel(xl, sheet_name="Per compound", index=False)
print(f"cluster_designs: {len(rows)} strategies over {len(SETS)} spaces on {len(ids):,} compounds "
      f"-> cluster_designs.safetensors, cluster_designs.xlsx")
