"""Writes "Figures/00 Index.txt" from the endpoint registry and what is actually on disk.

Every figure in the project is under the one Figures folder: the shared chemometrics in Figures/Chemometrics, and
one folder per endpoint beside it (Figures/RT, Figures/Protein-Binding). This script runs last, after every figure
script, and writes the single index that says what each figure shows. It reads chemometrics.ENDPOINTS rather than a
fixed list of folders, so an endpoint added to the registry appears in the index the next time the pipeline runs,
and an endpoint not yet fitted is listed as not built instead of silently missing.

Input : the folders under "Figures"
Output: "Figures/00 Index.txt"
Usage : python scripts/figure_index.py
"""
import sys
from pathlib import Path

from chemometrics import ENDPOINTS, FIGURES, SHARED, SHARED_FOLDERS, endpoint_folder, shared_folder

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / FIGURES
WHAT = {
    "design": "The cluster design, shared by every endpoint and built without seeing any endpoint: the scree plot "
              "and property loadings; per cluster set how k was chosen (the k-means sweep's elbow and silhouette, "
              "and for t-SNE and UMAP the BIC of the Gaussian mixture that is their design, with the silhouette "
              "read in the descriptor space), the Ward dendrogram of the PCA design, and the median of each "
              "property inside each cluster; every clustering strategy under evaluation drawn in its own panel, "
              "the strategies aligned across the spaces, and each strategy scored on both endpoints.",
    "functions": "Every step of the models written as an equation, with each symbol named.",
    "correlation": "How the physicochemical properties relate to each endpoint, and how the endpoints relate to "
                   "each other; and the two study figures that read the whole project at once: the shared atlas "
                   "with the gain over the baseline, the peak window, the extrapolation risk, the library coverage "
                   "and the robustness; and the four geometries with the endpoint coupling, the algorithm "
                   "progression and the interpolation-extrapolation gap.",
}
ENDPOINT_WHAT = ("The approved four-algorithm grid (MLR, PLSR, SVR, RF) against train, validation and test; the six "
                 "algorithms (GBM and the explicit equation beside them) and their consensus compared across the "
                 "cluster sets; SHAP by cluster; each cluster set from cluster to prediction; the held-out test "
                 "metric next to the positive and negative controls; the learning curves; and the training "
                 "diagnostics. The cluster design itself is in Chemometrics/01 and is not redrawn here.")


def listing(folder):
    path = ROOT / folder
    if not path.exists():
        return ["    (not built yet)"]
    files = sorted(p.relative_to(path).as_posix() for p in path.rglob("*.png"))
    return [f"    {f}" for f in files] or ["    (no figures)"]


lines = [FIG.name, "",
         "Every figure of the project, redrawn on every run. The cluster design is made once and shared by every "
         "endpoint, so the groups are the same wherever they appear.", "",
         f"{SHARED}/      the shared chemometrics: sections numbered, blind to every measured endpoint",
         "            " + ", ".join(f"{e['folder']}/" for e in ENDPOINTS.values())
         + "   one folder per endpoint, not numbered, so adding an endpoint renumbers nothing", ""]
lines += [f"{SHARED}", ""]
for key, name in SHARED_FOLDERS.items():
    lines += [f"  {name}", f"    {WHAT[key]}"] + ["  " + line for line in listing(shared_folder(key))] + [""]
lines += ["Endpoints", ""]
for key, endpoint in ENDPOINTS.items():
    lines += [f"  {endpoint['folder']}  -  {endpoint['title']} ({endpoint['quantity']}, {endpoint['units']})",
              f"    {ENDPOINT_WHAT}"]
    lines += ["  " + line for line in listing(endpoint_folder(key))]
    lines += [""]
FIG.mkdir(parents=True, exist_ok=True)
(FIG / "00 Index.txt").write_text("\n".join(lines), encoding="utf-8")
built = [e["title"] for k, e in ENDPOINTS.items() if (ROOT / endpoint_folder(k)).exists()]
print(f"figure_index: {len(list(FIG.rglob('*.png')))} figures, {len(SHARED_FOLDERS)} shared sections, "
      f"{len(built)} of {len(ENDPOINTS)} endpoints built ({', '.join(built) or 'none'}) -> {FIG.name}/00 Index.txt",
      file=sys.stdout)
