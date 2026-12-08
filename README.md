# Bioanalysis-OoC-rIVIVE-ML

One command builds a database of structures, physicochemical descriptors, ionization state, ADME and protein-binding
records and chromatographic retention data for the compounds in `data/compound_list.csv`, designs one set of
compound clusters that every model shares, fits the retention models (QSRR: where a peak's apex sits on the
gradient, from structure and method) and the protein-binding models (the fraction unbound in plasma, from
structure), scores every clustering strategy on both endpoints, draws every figure and writes the report. The
report is the figures, in three parts: `output/report_qsrr.pdf` (the retention model), `report_protein_binding.pdf`
(the protein-binding model) and `report_appendix.pdf` (what they share: the pipeline, the cluster design, the
property correlations, the clustering strategies and every method's own figures). Each part opens with a title page
and a list of its figures and tables, then places every figure with a descriptive caption and the held-out metrics
of every algorithm beside the negative and positive controls. It carries no interpretation.

```
git clone https://github.com/zunigajw/Bioanalysis-OoC-rIVIVE-ML && cd Bioanalysis-OoC-rIVIVE-ML && just && just check
```

Requires `git`, `podman` and `just`. Everything else runs inside the container (`Containerfile`: python 3.12, make,
the pinned `requirements.txt`). Only steps whose inputs changed are rebuilt: editing `scripts/qsrr_model.py` refits
the retention models and redraws their figures and the report parts without touching the database; `just figures`
redraws the figures and the report from the saved results. `just check` runs every check, each beside a negative control that
must fail.

## Repository layout

```
Justfile             one command per task; builds the image and runs make inside it
compose.yml          the same container as a compose service
Containerfile        the image: python:3.12-slim + make + the pinned requirements
Makefile             the chain, one rule per step, each rebuilt only when its inputs change
Data_Pipeline.sql    the database schema, every table and column described
requirements.txt     the pinned Python packages
report_common.typ    the report: the files of the run, the page style, the title page and the pipeline schema
report_qsrr.typ      part 1, the retention model; report_protein_binding.typ part 2; report_appendix.typ part 3
scripts/             every step of the pipeline, one file per step (below)
data/                the measured inputs: peak tables, inlet parameters, pressure traces, methods, column inventory,
                     the compound list, the QSRR working spreadsheet and the clinical fraction-unbound workbook
data/inputs/         train.safetensors, eval.safetensors: the protein-binding and ADME model inputs (made by the run)
output/              everything else the run produces: the database, the tensors, the results, the predictions,
                     the report (made by the run, not stored)
Figures/             every figure, by section: Chemometrics (shared), RT (retention), Protein-Binding
.github/workflows/   the CI chain: container, database, inputs, clusters, endpoint tensors, checks
```

The scripts, in the order the Makefile runs them:

| Script | Step |
|---|---|
| `qsrr_working_spreadsheet.py` | Links every analyte of `Peaks.xlsx` and every compound of the full analyte list to one compound of `compound_list.csv` (PubChem for names not yet in the list; every ChEMBL molecule with a human PPB or Fu record added the same way). An isotope-labelled internal standard is its parent compound. Built once and kept in `data/` |
| `rdkit_features.py` | Canonical SMILES, InChIKey, RDKit descriptors, Morgan fingerprints, 3D conformer shape descriptors |
| `chembl.py` | ChEMBL: mechanism-of-action targets, human ADME records with their study details, binding affinities |
| `ice.py` | NICEATM ICE: plasma fraction unbound (httk human and rat measured, OPERA human predicted) |
| `chromatography.py` | Every inlet file matched to its column and method; void time, dwell time, apparent retention factor, % organic at the column outlet at the peak start, apex and end; every method mapped onto the reference method; the screen (peaks before 1 min; the SPE-mix peak of a compound with its own injection) |
| `tensors.py`, `check.py` | The protein-binding and ADME tensors (scaffold groups, whole groups to train or eval, 5 folds) and their checks |
| `ionization.py` | Ionization state at blood pH and in the mobile phase from a curated pKa table (Henderson-Hasselbalch occupancies), log D, charge classes, aromaticity; reads no endpoint |
| `chemberta.py` | The frozen ChemBERTa embedding of every structure, reduced by PCA; reads no endpoint |
| `clusters.py` | The shared cluster design, never fitted on a measured value: the clustering block of properties (VIF-filtered, Yeo-Johnson, block-scaled), PCA, 3D t-SNE, 3D UMAP, a t-SNE of the Morgan fingerprints on the Jaccard distance, and one partition per space (the four cluster sets) with the elbow, BIC, stability and validity diagnostics |
| `cluster_designs.py`, `cluster_strategies.py`, `cluster_alignment.py` | Five clustering strategies per space, each a complete labelling; their figures; how the clusters align with each endpoint, measured afterwards |
| `clinical_fu.py` | An outside clinical fraction-unbound dataset (`data/manchester_clinical_fu.xlsx`) as an empirical bound on fu and as the independent check on the charge classes |
| `chemometric_figures.py`, `correlation_figures.py` | Figures/Chemometrics: the cluster design (01), the model functions (02), the property correlations with both endpoints (03) |
| `qsrr_tensors.py`, `qsrr_check.py` | The retention tensors, one file per cluster set, each with its own 70 / 15 / 15 split by whole compound groups inside every method and cluster; their checks |
| `qsrr_model.py` | The retention models, each method and each cluster set separately; `results.json` and every prediction |
| `qsrr_figures.py` | Figures/RT from the saved results, no fitting |
| `fu_tensors.py`, `fu_check.py` | The fraction-unbound tensors (one row per compound with an in vitro value), the same cluster sets and split rule; their checks |
| `fu_model.py`, `fu_figures.py` | The fraction-unbound models and Figures/Protein-Binding |
| `strategy_models.py` | Every clustering strategy scored on both endpoints: inside each cluster of each strategy every algorithm is fitted on that cluster's train compounds alone and scored on the design's held-out compounds, with the pooled model and the posterior-weighted mixture beside it |
| `study_figures.py`, `figure_index.py` | The three study figures (the whole project at once; the two spaces figures and the same reading on a single LC method) and `Figures/00 Index.txt` |
| `models.py`, `plots.py`, `selection.py`, `validation.py`, `applicability.py`, `equation.py`, `chemometrics.py` | Shared by every model stage: the algorithms and their grids, the SHAP, the grid figures, feature selection, the validation criteria, the applicability domain, the symbolic-regression equation, and the one registry of sets, endpoints, properties, colours and folders |

## Pipeline flow

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 440, "nodeSpacing": 28, "rankSpacing": 42, "padding": 16}}}%%
flowchart TD
    J["<b>Justfile</b><br/>the one command: just"]
    C["<b>Containerfile</b> (Podman)<br/>the same Linux environment on any computer"]
    G["<b>Makefile</b><br/>every step in order, only the steps whose inputs changed"]
    S["<b>Data_Pipeline.sql</b><br/>the empty database tables"]
    P[/"<b>data/</b><br/>compound_list.csv, QSRR Working Spreadsheet, QSRR Experimental Checklist Audit,<br/>Peaks, Inlet Parameters, Pressure and Temperature, Column Inventory, QQQ LC Methods,<br/>manchester_clinical_fu"/]
    R["<b>rdkit_features.py</b>"]
    M["<b>chembl.py</b>"]
    I["<b>ice.py</b>"]
    L["<b>chromatography.py</b>"]
    D[/"<b>ooc_drug_ml.db</b><br/>one SQLite file, every table linked by compound_id"/]
    T["<b>tensors.py</b> + <b>check.py</b>"]
    TT[/"<b>data/inputs/train.safetensors</b> + <b>eval.safetensors</b>"/]
    N["<b>ionization.py</b> + <b>chemberta.py</b><br/>charge state, log D, embedding (no endpoint read)"]
    K["<b>clusters.py</b><br/>the shared cluster design: PCA, t-SNE, UMAP, Tanimoto t-SNE<br/>one partition per space = four cluster sets"]
    KD["<b>cluster_designs.py</b> / <b>cluster_strategies.py</b> / <b>cluster_alignment.py</b><br/><b>clinical_fu.py</b>, <b>chemometric_figures.py</b>, <b>correlation_figures.py</b>"]
    FC[/"<b>Figures/Chemometrics</b><br/>01 Cluster design, 02 Model functions, 03 Correlation"/]
    Q["<b>qsrr_tensors.py</b> + <b>qsrr_check.py</b><br/>compound x method rows, one file per set"]
    O["<b>qsrr_model.py</b><br/>each set, each method: MLR, PLSR, SVR, RF, GBM, Symbolic Regression, Window, Consensus"]
    RJ[/"<b>results.json</b> + qsrr_predictions"/]
    FG["<b>qsrr_figures.py</b>"]
    FR[/"<b>Figures/RT</b><br/>one folder per set (Each method inside), Across the sets"/]
    FU["<b>fu_tensors.py</b> + <b>fu_check.py</b><br/>one row per compound with an in vitro fraction unbound"]
    FUM["<b>fu_model.py</b><br/>each set: MLR, PLSR, SVR, RF, GBM, Symbolic Regression, Consensus"]
    FUJ[/"<b>fu_results.json</b> + fu_predictions"/]
    FUF["<b>fu_figures.py</b>"]
    FP[/"<b>Figures/Protein-Binding</b>"/]
    ST["<b>strategy_models.py</b><br/>every strategy scored on both endpoints"]
    SF["<b>study_figures.py</b> + <b>figure_index.py</b>"]
    RT["<b>report_qsrr.typ</b> / <b>report_protein_binding.typ</b> / <b>report_appendix.typ</b><br/>(Typst, on report_common.typ)"]
    RP[/"<b>report_qsrr.pdf</b> + <b>report_protein_binding.pdf</b> + <b>report_appendix.pdf</b>"/]

    J --> C --> G --> S --> P
    P --> R & M & I & L --> D
    D --> T --> TT
    D --> N --> K --> KD --> FC
    K --> Q --> O --> RJ --> FG --> FR
    K --> FU --> FUM --> FUJ --> FUF --> FP
    Q & FU & KD --> ST
    RJ & FUJ & ST --> SF
    FC & FR & FP & SF --> RT --> RP
```

Rectangles are code; slanted boxes are data files (the inputs and every output).

## What the run creates

| Where | What |
|---|---|
| `output/ooc_drug_ml.db` | The database. Every table and column is described in `Data_Pipeline.sql` |
| `output/rdkit.xlsx`, `chembl.xlsx`, `ice.xlsx`, `chromatography.xlsx`, `ionization.xlsx`, `chemberta.xlsx`, `clinical_fu.xlsx` | One workbook per source, with its settings and equations in a sheet named Source. A table of more than 500,000 cells is written as CSV next to its workbook |
| `data/inputs/train.safetensors`, `eval.safetensors`, `output/tensors.xlsx` | The protein-binding and ADME model inputs (section below) |
| `output/clusters.safetensors`, `clusters.xlsx`, `cluster_designs.safetensors`, `cluster_designs.xlsx` | The shared cluster design: the clustering block, the coordinates of every space, the four partitions, the Gaussian-mixture posteriors, every diagnostic; the six strategies per space |
| `output/qsrr_<set>.safetensors`, `qsrr_compounds.safetensors`, `qsrr_tensors.xlsx` | The retention model inputs, one file per cluster set (section below) |
| `output/results.json`, `qsrr_predictions.safetensors`, `qsrr_predictions.xlsx` | Every retention result (settings, clusters, per set and method every algorithm's hyperparameters, out-of-fold RMSE, R2 / RMSE / MAE on train, validation and test, the acceptance against the observed peak, the 95 % prediction interval and its coverage, Y-randomization, leave one cluster out, the applicability domain, SHAP per cluster) and every prediction, the prediction group included |
| `output/fu_<set>.safetensors`, `fu_compounds.safetensors`, `fu_tensors.xlsx`, `fu_results.json`, `fu_predictions.safetensors`, `fu_predictions.xlsx` | The same for the fraction unbound |
| `output/strategy_models.json`, `strategy_models.xlsx` | Every clustering strategy's score on both endpoints |
| `output/check.xlsx`, `qsrr_check.xlsx`, `fu_check.xlsx` | Written by `just check`: each check, PASS or FAIL, and its negative control |
| `output/report_qsrr.pdf`, `report_protein_binding.pdf`, `report_appendix.pdf` | The report in three parts: a title page, a list of the figures and tables, then every figure with a descriptive caption and the metric tables. The two study figures open both model parts |
| `output/cache/` | The database replies (ChEMBL, ICE, PubChem), the conformer ensemble and the ChemBERTa weights; kept by `just clean` so they are downloaded once |
| `Figures/00 Index.txt` | Every figure, its file and what it shows |
| `Figures/Chemometrics/` | `01 Cluster design` (scree, elbow, dendrogram, profile and the six strategies of every space, the alignment with both endpoints), `02 Model functions`, `03 Correlation` (the property heatmap, the correlation of every property with both endpoints, the scatter grids by property group, the two study figures) |
| `Figures/RT/` | One folder per cluster set (`PCA clusters`, `t-SNE clusters`, `UMAP clusters`, `Tanimoto t-SNE clusters`: the seven-column algorithm grid, the peak-window figure, SHAP by cluster, and `Each method` with every method's grid and SHAP) and `Across the sets` (validation by cluster set, the controls, the peak-window acceptance, the learning curves) |
| `Figures/Protein-Binding/` | The six-column algorithm grid and SHAP per set, validation by cluster set, the controls, the learning curves, the training diagnostics |

## Data sources

Everything the models see comes from one of these. Each source is written to the database by its own script and to
its own workbook in `output/`, with the settings and equations it used in a sheet named Source, so any number can be
traced back to the file it came from.

| Source | Read by | What it contributes |
|---|---|---|
| `data/compound_list.csv` | `rdkit_features.py` | The compounds of the study: one row per compound, the name and the structure. Names not yet in the list are resolved against PubChem when the working spreadsheet is built |
| `data/Peaks.xlsx`, `Inlet Parameters`, `Pressure and Temperature`, `Column Inventory`, `QQQ LC Methods` | `chromatography.py` | The measured chromatography: every integrated peak (retention time, width, half-width), the gradient program and dwell volume of every inlet file, the pressure and temperature trace of every run, and the column each run used (phase, length, particle size, porosity) |
| `data/QSRR Working Spreadsheet.xlsx`, `QSRR Experimental Checklist Audit.xlsx` | `qsrr_working_spreadsheet.py`, `chromatography.py` | Every analyte linked to one compound of the list, and the run-by-run record of what was injected on which method |
| ChEMBL (REST, cached in `output/cache/`) | `chembl.py` | Human ADME records with their study details, plasma protein binding and fraction unbound, mechanism-of-action targets, binding affinities |
| NICEATM ICE | `ice.py` | Plasma fraction unbound: httk human and rat measured values and OPERA human predictions |
| `data/manchester_clinical_fu.xlsx` | `clinical_fu.py` | An outside clinical fraction-unbound set, used as an empirical bound on fu and as an independent check on the charge classes; never as training data |
| RDKit (computed, no download) | `rdkit_features.py`, `ionization.py` | Canonical SMILES, InChIKey, the descriptor set, Morgan fingerprints, 3D conformer shape descriptors; the ionization state at pH 7.4 and in the mobile phase from a curated pKa table |
| ChemBERTa (frozen checkpoint) | `chemberta.py` | A structure embedding reduced by PCA. It reads no endpoint |

Both network sources are cached on disk. `ICE_OFFLINE=1` and `CHEMBERTA_OFFLINE=1` make a run use the cache only,
so a build can be repeated without the network; a cache miss is then reported rather than fetched.

## The shared cluster design

- **Every compound of the list is clustered** on structure alone: no endpoint is read. The clustering block is the
  set of mechanistic property groups of `chemometrics.CLUSTERING_BLOCKS` (lipophilicity, ionization, local polarity,
  polar surface, hydrogen bonding, molecular volume); inside a block one of each pair correlated above |r| 0.90 is
  dropped, then the property with the highest variance inflation factor until every survivor has VIF < 5; the
  survivors are Yeo-Johnson transformed where skewed, median/IQR scaled, clipped at 3 SD and block-scaled so every
  mechanism contributes the same variance.
- **Four spaces, four cluster sets:** Ward clustering refined by k-means on the principal components of the block
  (PCA); a full-covariance Gaussian mixture with k chosen by BIC in 3D t-SNE and in 3D UMAP of the block; and the
  same mixture in a t-SNE of the Morgan fingerprints (radius 2, 2048 bits) on the Jaccard distance (Tanimoto t-SNE).
  The number of clusters per space is the most stable k over skeleton-grouped subsamples (adjusted Rand index and
  per-cluster Jaccard). Every endpoint downstream reads the same file, so the clusters, the splits and the
  leave-one-cluster-out test are the same for retention and for protein binding.
- **Five strategies per space** (`cluster_designs.py`) are drawn beside the design and scored on both endpoints by
  `strategy_models.py`, so the strategies are compared on prediction and not on geometry.
- **Split:** in every set, 70 / 15 / 15 % of each cluster's compounds to train / validation / test by whole compound
  groups (inside each method for retention). The train rows fit, the validation rows choose the number of features
  and the hyperparameters, the test rows choose nothing.

## Correlation analysis

`correlation_figures.py` reads how each property moves with each endpoint before any model is fitted, on the
compounds that carry both halves of the pair. It is a reading of the data, not a feature-selection step: the models
select their own features inside the training rows (`selection.py`), and nothing here is allowed to reach them.

- **The heatmap:** Pearson correlation of retention on every method, protein binding and the key properties against
  each other, each cell computed on the compounds that have both of its pair, so a sparse pair is never filled in.
- **The bars:** Spearman rank correlation of every physicochemical property and structural count in the descriptor
  set with protein binding and with retention on each method, in one panel per property group. Rank correlation,
  because the relations are monotone but not linear, and the structural counts are discrete.
- **The scatter panels:** each endpoint against the properties of one group at a time (physicochemical, ionization,
  conformer shape and its spread, structural counts), coloured by PCA cluster, with the rank correlation and the
  number of compounds in each panel, so a correlation that lives in a single cluster can be seen for what it is.
- **The two endpoints together:** the compounds that have both a retention apex and a measured fraction unbound are
  plotted against each other in the study geometry figure, with the rank correlation over that overlap.

## Retention (QSRR)

- **Rows:** one per compound and reversed-phase method, the median over its injections, with the lowest and highest
  injection kept for the error bars and the standard deviation over the injections kept as the replicate spread. An
  isotope-labelled internal standard is its parent compound, so its peaks are the parent's injections. Compounds
  without usable retention data form the prediction group, predicted by every method's models.
- **Methods:** the six reversed-phase methods of the run files in `data/` (Biphenyl 150 mm and 100 mm, C18 100 mm, the
  two gradient programs), labelled by phase, column length and run time ("BiP 150 mm, 20 min"). One method =
  gradient program + column + additive.
- **Retention normalization:** V0 = pi (d/2)^2 L epsilon, t0 = V0 / F, tD = VD / F, k_app = (tR - t0 - tD) / t0, the
  gradient volume tG F / V0 and k* as method covariates; % organic over the peak read at the column outlet; every
  method mapped onto the reference method when the line fits.
- **Screen:** left out of the model, kept in the database with the reason: peaks before 1 min, the SPE Screening Mix
  peak of a compound that has its own injection on the same method, and a compound-method row whose repeated
  injections differ by more than 1 min of retention time.
- **Target:** the apex of the peak as normalized % organic, (% organic at the column outlet at the apex - initial %)
  / (final % - initial %) of the method's gradient. The observed peak, apex +/- its half-width on the same scale, is
  the tolerance a prediction is held to: a predicted apex is right when it falls inside the observed peak, and the
  Window model is trained against the peak as a band. The half-width is observed, never predicted.
- **Features:** the RDKit descriptors, the ionization features (charge and log D at pH 7.4 and in the mobile phase,
  aromaticity), the conformer shape descriptors and the run pressure; the method covariates inside a method are
  constant and are not offered. Feature selection (`selection.py`) on the method's train rows only: VIF filtering,
  then an Elastic Net ranking with the count chosen by grouped cross-validation, the selection repeated inside every
  fold.
- **Algorithms (`models.py`):** MLR on principal components, PLSR, SVR, RF, GBM, an explicit sparse quadratic equation
  (Symbolic Regression), the Window network (trained against the observed peak as a band, the apex residual weighted
  by the inverse replicate spread), and their Consensus: the algorithms combined with non-negative least-squares
  weights fitted on their out-of-fold predictions of the train rows. The trees are bounded in depth and leaf size and
  the forest subsamples sqrt of the features. Every algorithm's setting is chosen by leave-one-compound-group-out
  cross-validation on the method's train rows; the best algorithm of a method is the one with the lowest out-of-fold
  RMSE.
- **Controls:** the method's train median and the five-property linear model fitted on shuffled labels (negative);
  the same five-property model fitted on the true labels (positive). Every figure and table shows the algorithms
  beside them.
- **Validation (`validation.py`, `applicability.py`):** the external-validation criteria, q2 of the out-of-fold
  predictions, Y-randomization with the feature selection repeated on every permutation, leave one cluster out, the
  learning curve, the conformal prediction interval and its test coverage, the applicability domain (leverage,
  standardized residuals, the train range of every selected feature) for every row and for the prediction group.

| Tensor (`qsrr_<set>.safetensors`) | Shape, type | What it is |
|---|---|---|
| `x` | rows x features, float32 | Method and run covariates, then the RDKit, ionization and shape descriptors (names in the metadata) |
| `y`, `y_low`, `y_high`, `y_sd` | rows x targets, float32 | Normalized % organic at the peak start, apex, half-width and end, the peak width (min), the retention time (min), % organic at the outlet at the apex: median, lowest, highest and standard deviation over the injections. The models fit the apex |
| `y_mask` | rows x targets, bool | True where `y` has a value |
| `compound_id`, `method_id`, `group`, `n_injections` | rows | Links, compound group, injections |
| `cluster`, `split` | rows | Cluster and split (0 train, 1 validation, 2 test) of this set |

```python
from safetensors.torch import load_file
from sklearn.model_selection import GroupKFold
from torch.utils.data import Subset, TensorDataset

rows = load_file("output/qsrr_umap.safetensors")
train = (rows["split"] == 0) & (rows["method_id"] == 14)
ds = TensorDataset(rows["x"][train], rows["y"][train], rows["group"][train])
g = rows["group"][train].numpy()
folds = [(Subset(ds, tr), Subset(ds, te)) for tr, te in GroupKFold(len(set(g))).split(g, groups=g)]
```

## Fraction unbound in plasma

The same steps with the fraction unbound measured in vitro in place of retention.

- **Rows:** one per compound with an in vitro value, the median over its records. A plasma protein binding record
  (PPB, % bound) is read as fu = 1 - PPB / 100.
- **Left out** (kept in `fu_tensors.xlsx` with the reason): values outside 0 to 1, censored values, units that cannot
  be read, in vivo values, and a value reported as 0 (censored, not measured).
- **Target:** log10 of the fraction unbound. Results are also given as a fold error, 10 raised to the median absolute
  error.
- **Models:** the same algorithms without Window, one of each per cluster set; hyperparameters by grouped
  cross-validation on the train compounds; the same controls, validation and applicability domain.
- **Prediction group:** every compound of the list without an in vitro value, predicted by each cluster set.

## Models and validation

Both endpoints are fitted with the same algorithms, the same controls and the same validation battery, so the two
can be read side by side. Retention fits one model per method and per cluster set; the fraction unbound fits one per
cluster set.

| Algorithm | What it fits |
|---|---|
| MLR | A linear model on the principal components of the selected features |
| PLSR | Partial least squares, the number of components chosen by cross-validation |
| SVR | Support vector regression, RBF kernel |
| RF | Random forest, bounded depth and leaf size, sqrt of the features per split |
| GBM | Histogram gradient boosting, bounded depth and leaf nodes |
| Symbolic Regression | An explicit sparse quadratic equation, printed in full in `equation.py` output |
| Window (retention only) | A network trained against the observed peak as a band, the apex residual weighted by the inverse replicate spread |
| Consensus | The algorithms combined with non-negative least-squares weights fitted on their out-of-fold predictions of the train rows, the weights normalised to sum to one |
| Best of each method (retention only) | Each method's own best algorithm by out-of-fold RMSE, read together |

- **Controls, in every figure and table:** the train median and a five-property linear model fitted on shuffled
  labels (negative controls, which must fail) and the same five-property model fitted on the true labels (positive
  control). A model that does not beat the positive control has not earned its complexity.
- **Split:** 70 / 15 / 15 % of each cluster's compounds to train / validation / test by whole compound groups
  (inside each method for retention). The train rows fit, the validation rows choose the number of features and the
  hyperparameters, the test rows choose nothing and are read once.
- **Hyperparameters and features:** chosen by leave-one-compound-group-out cross-validation on the train rows
  alone, with the feature selection repeated inside every fold, so no fold sees a selection made with its own rows.
- **External-validation criteria (`validation.py`):** q² of the out-of-fold predictions, Q²F1, Q²F2, Q²F3, the
  concordance correlation coefficient, r²m, R0² and R0²′ with their difference, and the slopes k and k′, each
  reported against its accepted threshold and marked passed or failed.
- **Leave one cluster out (`loco`):** every model is also scored with one whole cluster held out, which is the
  standard this project judges a model by; it is the only test that asks what happens on chemistry the model has
  never seen.
- **Y-randomization:** the labels are permuted and the whole pipeline, feature selection included, is refitted; the
  real q² is reported against the best q² any permutation reached.
- **Learning curves:** train and validation RMSE against the share of the train rows, so a model that is still
  short of data can be told from one that has saturated.
- **Conformal prediction interval:** a 95 % interval on every prediction, with its coverage measured on the test
  rows.
- **Applicability domain (`applicability.py`):** leverage against h* = 3(p + 1)/n, standardized residuals within 3,
  the mean distance to the five nearest train compounds within its cutoff, and every feature inside its train
  range. Each row and every compound of the prediction group gets a verdict and, when outside, the reason; the
  Insubria graph (leverage and response range) is reported beside it for the compounds with no measured value.
- **The peak window (retention only):** a predicted apex is right when it falls inside the observed peak, apex ±
  its observed half-width. The half-width is the tolerance a prediction is held to and is never itself predicted.

## Protein-binding and ADME tensors

| Tensor | Shape, type | What it is |
|---|---|---|
| `x` | compounds x features, float32 | The RDKit descriptors (alphabetical), then the Morgan bits |
| `y` | compounds x targets, float32 | Every ADME parameter, one column per parameter, system and unit (names in the metadata and in `tensors.xlsx`); NaN = no value |
| `y_mask` | compounds x targets, bool | True where `y` has a value |
| `compound_id` | compounds, int64 | Links back to the database |
| `group` | compounds, int64 | Scaffold group |
| `fold` | compounds, int64 | Cross-validation fold 0-4 (train); -1 in eval |
| `x_median` | features (train only) | Train medians used to fill missing descriptor values in both files |

- **One scale for protein binding:** ICE fu and ChEMBL Fu as reported; ChEMBL PPB as 1 - PPB / 100.
- **One unit per column:** every other ChEMBL unit is converted with the factors in `UNITS` in `tensors.py`; units that
  would need a body weight stay in separate columns.
- **Exact values only:** censored values and units with an unclear meaning are left out and counted in `tensors.xlsx`.
- **Groups, not rows:** each compound gets the Bemis-Murcko scaffold of its largest fragment; scaffolds that share an
  InChIKey skeleton are merged, so salts and stereoisomers stay together. Whole groups go to train or eval, and the
  train groups are dealt into 5 folds.
- **Deterministic:** every query has `ORDER BY`, the group order comes from SHA-256 of the scaffold, the metadata is
  one sorted JSON key. The same database gives byte-identical files, which `just check` tests by rebuilding them.

```python
import torch
from safetensors.torch import load_file
from torch.utils.data import DataLoader, TensorDataset

train = load_file("data/inputs/train.safetensors")
test = load_file("data/inputs/eval.safetensors")

k = 0                                    # cross-validation: fold k is validation, the rest is fit
fit, val = train["fold"] != k, train["fold"] == k
loader = DataLoader(TensorDataset(train["x"][fit], train["y"][fit], train["y_mask"][fit]),
                    batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(42))
```
