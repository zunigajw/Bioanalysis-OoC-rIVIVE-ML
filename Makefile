# Makefile: the whole chain, in one command.
#
#   Justfile -> compose.yml | Containerfile -> Makefile -> ./scripts/*.py -> *.db
#            -> data/inputs/{train,eval}.safetensors -> output/results.json -> report_*.typ -> output/report_*.pdf
#
# Called by the Justfile inside the Podman container (make). The stages can also be run one at a time
# (make schema, rdkit, chembl, ice, chromatography, replace), which GitHub does to draw the flow; `make database`
# runs the whole chain, which is what `just data` and the CI job ask for.
# Each step is rebuilt only when its inputs change: editing qsrr_model.py reruns the models and the report only,
# and changing the training data reruns the analysis and redraws every figure.
PYTHON ?= python
OUT    := output
INPUTS := data/inputs
DB     := $(OUT)/ooc_drug_ml.db
TMP    := $(OUT)/building.db
STAGES := schema rdkit chembl ice chromatography replace
TENSORS := $(INPUTS)/train.safetensors $(INPUTS)/eval.safetensors
# Structure-derived inputs the cluster design reads. Both are unsupervised and read no endpoint, so they sit
# between the database and the design: ionization gives the charge, logD and group counts that RDKit cannot, and
# ChemBERTa the learned embedding. Build them before clusters or the design will refuse to run.
IONIZATION := $(OUT)/ionization.safetensors
CHEMBERTA  := $(OUT)/chemberta.safetensors
CLINICAL   := $(OUT)/clinical_fu.safetensors
# An outside retention database put into this project's feature space and target, for pretraining the retention
# models. It reads the cluster design, so it is built after it, not beside ionization and ChemBERTa.
MCMRT      := $(OUT)/mcmrt.safetensors
CLUSTERS := $(OUT)/clusters.safetensors
# The clustering strategies of each space, each a complete labelling with the number of clusters its own technique
# chose: the figure draws them and strategy_models.py
# scores every one of them on both endpoints, so the strategies are compared on prediction, not on geometry.
DESIGNS  := $(OUT)/cluster_designs.safetensors
STRATEGY := $(OUT)/strategy_models.json
CLUSTER_FIGURES     := $(OUT)/figures_clusters.json
CORRELATION_FIGURES := $(OUT)/figures_correlation.json
# The two study figures (Figures/Chemometrics/03 Correlation) read both endpoints' results and the strategy scores,
# so they are drawn last, after everything they summarize.
STUDY_FIGURES       := $(OUT)/figures_study.json
QSRR    := $(OUT)/qsrr_pca.safetensors $(OUT)/qsrr_tsne.safetensors $(OUT)/qsrr_umap.safetensors \
           $(OUT)/qsrr_tanimoto.safetensors $(OUT)/qsrr_compounds.safetensors
RESULTS := $(OUT)/results.json
FIGURES := $(OUT)/figures_retention.json
# The report is three parts, one PDF each: the retention model, the protein-binding model, and the appendix that
# carries what they share (the pipeline, the cluster design, the correlations, the strategies, every method).
REPORT_PARTS := qsrr protein_binding appendix
REPORT  := $(addprefix $(OUT)/report_,$(addsuffix .pdf,$(REPORT_PARTS)))
REPORT_SRC   := report_common.typ $(addprefix report_,$(addsuffix .typ,$(REPORT_PARTS)))
FU         := $(OUT)/fu_pca.safetensors $(OUT)/fu_tsne.safetensors $(OUT)/fu_umap.safetensors \
              $(OUT)/fu_tanimoto.safetensors $(OUT)/fu_compounds.safetensors
FU_RESULTS := $(OUT)/fu_results.json
FU_FIGURES := $(OUT)/figures_protein_binding.json
# What the protein-binding model carries over to retention: every method refitted on its own selected features plus
# the transferred ones and scored on the same held-out rows. It reads both endpoints' results and writes into the
# retention figures, so it runs after both model stages and after qsrr_figures.py, which clears that folder.
TRANSFER := $(OUT)/transfer.json
PHASE_TRANSFER := $(OUT)/phase_transfer.json
# The censored fraction-unbound records read as bounds (a Tobit fit beside the least-squares fit). It writes into
# the protein-binding figures, so it follows fu_figures.py, which clears that folder.
TOBIT := $(OUT)/tobit.json
# The raw inputs sit flat in data/ (names with spaces: make reads them with each space escaped); data/inputs holds
# the tensors the ETL delivers. The working spreadsheet is built from the raw inputs and the clinical workbook feeds
# clinical_fu.py, so neither is a database input. (RAW, not INPUTS: INPUTS is data/inputs above, which clean removes.)
WORKING := data/QSRR\ Working\ Spreadsheet.xlsx
RAW     := $(shell find data -maxdepth 1 -type f ! -name '~$$*' ! -name 'QSRR Working Spreadsheet.xlsx' ! -name 'manchester_clinical_fu.xlsx' | LC_ALL=C sort | sed 's/ /\\ /g')
DB_CODE := $(addprefix scripts/,rdkit_features.py chembl.py ice.py chromatography.py)

.PHONY: all clean clean_all database $(STAGES)
.PHONY: tensors clusters cluster_figures correlation_figures figure_index
.PHONY: qsrr_tensors model figures report check working_spreadsheet
.PHONY: fu_tensors fu_model fu_figures
.PHONY: ionization chemberta clinical_fu mcmrt cluster_designs strategy_models study_figures transfer phase_transfer tobit
.PHONY: written_report
all: $(DB) $(TENSORS) $(IONIZATION) $(CHEMBERTA) $(CLUSTERS) $(DESIGNS) $(MCMRT) $(CLINICAL) $(CLUSTER_FIGURES) \
     $(CORRELATION_FIGURES) \
     $(QSRR) $(RESULTS) $(FIGURES) $(FU) $(FU_RESULTS) $(FU_FIGURES) $(STRATEGY) $(TRANSFER) $(PHASE_TRANSFER) \
     $(TOBIT) $(STUDY_FIGURES) $(REPORT) figure_index

# The one index of every figure, written last from the endpoint registry and what is on disk: Figures/00 Index.txt.
figure_index: $(CLUSTER_FIGURES) $(CORRELATION_FIGURES) $(FIGURES) $(FU_FIGURES) $(STUDY_FIGURES) $(TRANSFER) \
              $(PHASE_TRANSFER) $(TOBIT)
	$(PYTHON) scripts/figure_index.py

# The study figures: the whole project read at once (both endpoints, the strategies, the design), drawn last.
$(STUDY_FIGURES): $(RESULTS) $(FU_RESULTS) $(STRATEGY) $(CORRELATION_FIGURES) scripts/study_figures.py scripts/chemometrics.py
	$(PYTHON) scripts/study_figures.py $(DB)

study_figures:
	$(PYTHON) scripts/study_figures.py $(DB)

# The transfer between the endpoints, read from the saved models of both: nothing either endpoint reports is refitted.
$(TRANSFER): $(RESULTS) $(FU_RESULTS) $(FIGURES) $(FU_FIGURES) scripts/transfer.py scripts/models.py scripts/plots.py
	$(PYTHON) scripts/transfer.py $(DB)

transfer:
	$(PYTHON) scripts/transfer.py $(DB)

# How far retention carries from one column to another, measured on the data alone: no model of this study is read,
# so it does not wait on either endpoint. It does need MCMRT, for the alkyl-to-alkyl pairs it is compared against.
$(PHASE_TRANSFER): $(DB) $(MCMRT) scripts/phase_transfer.py scripts/plots.py scripts/chemometrics.py
	$(PYTHON) scripts/phase_transfer.py $(DB)

phase_transfer:
	$(PYTHON) scripts/phase_transfer.py $(DB)

# The censored records fitted as bounds, read from the saved cluster models: fu_results.json is not changed.
$(TOBIT): $(FU_RESULTS) $(FU_FIGURES) scripts/tobit.py scripts/plots.py
	$(PYTHON) scripts/tobit.py $(DB)

tobit:
	$(PYTHON) scripts/tobit.py $(DB)

# QSRR working spreadsheet: every analyte in Peaks.xlsx and every compound of the full analyte list linked to a
# compound and its structure. New compounds are added to compound_list.csv. Only names not yet in the spreadsheet are
# searched in PubChem, so it is built once and kept with the project files.
FULL_LIST := data/QSRR\ Experimental\ Checklist\ Audit.xlsx
$(WORKING): data/Peaks.xlsx $(FULL_LIST) data/compound_list.csv scripts/qsrr_working_spreadsheet.py
	$(PYTHON) scripts/qsrr_working_spreadsheet.py

working_spreadsheet:
	$(PYTHON) scripts/qsrr_working_spreadsheet.py

# Starts from an empty database every time and replaces the old one only if every stage succeeds,
# so running it again gives the same database. Downloads are cached in output/cache.
$(DB): Data_Pipeline.sql requirements.txt $(DB_CODE) $(RAW) $(WORKING)
	$(MAKE) $(STAGES)

schema:
	mkdir -p $(OUT)
	rm -f $(TMP)
	$(PYTHON) -c "import sqlite3; sqlite3.connect('$(TMP)').executescript(open('Data_Pipeline.sql').read())"

rdkit:
	$(PYTHON) scripts/rdkit_features.py $(TMP)

chembl:
	$(PYTHON) scripts/chembl.py $(TMP)

ice:
	$(PYTHON) scripts/ice.py $(TMP)

chromatography:
	$(PYTHON) scripts/chromatography.py $(TMP)

# The last stage: the database just built replaces the one in place, so a failed run leaves the old one untouched.
replace:
	mv $(TMP) $(DB)

# The whole chain by name, for anyone (or any CI job) asking for the database rather than for a file path.
database:
	$(MAKE) $(STAGES)

# Train and eval tensors from the database, rebuilt only when the database or tensors.py changes:
# compounds grouped by scaffold, whole groups to train or eval, train groups in cross-validation folds,
# every ADME parameter on one unit per column, protein binding as fraction unbound. Also output/tensors.xlsx.
$(TENSORS) &: $(DB) scripts/tensors.py
	$(PYTHON) scripts/tensors.py $(DB)

tensors:
	$(PYTHON) scripts/tensors.py $(DB)

# One cluster design for every endpoint, never fitted on a measured value: Ward + k-means in PCA space, a Gaussian
# mixture in t-SNE and UMAP space (physicochemical properties) and in a Tanimoto t-SNE of the Morgan fingerprints
# (the cluster sets of chemometrics.SETS). Every endpoint downstream reads this file, so the clusters, and with
# them the splits and the leave-one-cluster-out test, are the same for retention and for protein binding.
# Ionization state at blood pH and in the mobile phase, with the MACCS structural keys: a curated pKa table matched
# to each structure, the charge taken as a fractional occupancy from Henderson-Hasselbalch. It reads no endpoint.
$(IONIZATION): $(DB) scripts/ionization.py
	$(PYTHON) scripts/ionization.py $(DB)

ionization:
	$(PYTHON) scripts/ionization.py $(DB)

# The frozen ChemBERTa embedding, reduced by PCA. Set CHEMBERTA_OFFLINE=1 to use only the local weights cache.
$(CHEMBERTA): $(DB) scripts/chemberta.py
	$(PYTHON) scripts/chemberta.py $(DB)

chemberta:
	$(PYTHON) scripts/chemberta.py $(DB)

$(CLUSTERS): $(DB) $(IONIZATION) $(CHEMBERTA) scripts/clusters.py scripts/chemometrics.py
	$(PYTHON) scripts/clusters.py $(DB)

clusters:
	$(PYTHON) scripts/clusters.py $(DB)

# The six strategies per space (PCA: Ward and k-means and their permutations; t-SNE and UMAP: HDBSCAN, a Gaussian
# mixture, Leiden, and their permutations; and in every space the direct strategy, which does not cluster), every
# one a complete labelling of the compound list. No endpoint read.
$(DESIGNS): $(CLUSTERS) scripts/cluster_designs.py scripts/chemometrics.py
	$(PYTHON) scripts/cluster_designs.py $(DB)

cluster_designs:
	$(PYTHON) scripts/cluster_designs.py $(DB)

# MCMRT: an outside retention database (Zhang 2024, 343 molecules on 30 methods), put into this project's feature
# space and target so a baseline fitted on it can be carried into the retention models. Needs the cluster design,
# because the features it rebuilds are the ones clusters.py selected. Set CHEMBERTA_OFFLINE=1 for the local weights.
# The spaces in the workbook's name are escaped, not quoted: make splits a prerequisite list on whitespace and does
# not read quotes, so "data/MCMRT Supplementary Data 1-14.xlsx" was four prerequisites, the first of them a file
# called "data/MCMRT that nothing builds. That stopped every target after it.
$(MCMRT): $(DB) $(CLUSTERS) $(CHEMBERTA) scripts/mcmrt.py data/MCMRT\ Supplementary\ Data\ 1-14.xlsx
	$(PYTHON) scripts/mcmrt.py $(DB)

mcmrt:
	$(PYTHON) scripts/mcmrt.py $(DB)

# An outside clinical dataset: fraction unbound in special populations, used as an empirical bound on fu and as the
# independent check on the charge classes ionization.py assigns. Nothing here is fitted.
$(CLINICAL): $(DB) $(IONIZATION) scripts/clinical_fu.py data/manchester_clinical_fu.xlsx
	$(PYTHON) scripts/clinical_fu.py $(DB)

clinical_fu:
	$(PYTHON) scripts/clinical_fu.py $(DB)

# Cluster-design figures (Figures/Chemometrics 01-02) and the correlation section (03). Drawn from the design alone,
# before any model is fitted.
$(CLUSTER_FIGURES): $(CLUSTERS) $(DESIGNS) scripts/chemometric_figures.py scripts/cluster_strategies.py scripts/cluster_alignment.py scripts/chemometrics.py
	$(PYTHON) scripts/chemometric_figures.py $(DB)
	$(PYTHON) scripts/cluster_strategies.py $(DB)
	$(PYTHON) scripts/cluster_alignment.py $(DB)

cluster_figures:
	$(PYTHON) scripts/chemometric_figures.py $(DB)
	$(PYTHON) scripts/cluster_strategies.py $(DB)
	$(PYTHON) scripts/cluster_alignment.py $(DB)

$(CORRELATION_FIGURES): $(CLUSTERS) $(DB) scripts/correlation_figures.py scripts/chemometrics.py
	$(PYTHON) scripts/correlation_figures.py $(DB)

correlation_figures:
	$(PYTHON) scripts/correlation_figures.py $(DB)

# QSRR tensors: one row per compound and reversed-phase method (the median over its injections); one file per
# cluster set of chemometrics.SETS, each with its own 70 / 15 / 15 split inside each method and each cluster. Also
# output/qsrr_tensors.xlsx.
$(QSRR) &: $(DB) $(CLUSTERS) scripts/qsrr_tensors.py scripts/chemometrics.py
	$(PYTHON) scripts/qsrr_tensors.py $(DB)

qsrr_tensors:
	$(PYTHON) scripts/qsrr_tensors.py $(DB)

# QSRR models (MLR, PLSR, SVR, RF, GBM, Symbolic Regression, Window and their consensus) for each cluster set and
# method: results.json and every prediction, with the external-validation criteria, the applicability domain,
# Y-randomization and LOCO. The per-method figures are drawn as each method's models come back from the pool.
# models.py holds the algorithms, grids and SHAP that every model stage shares.
MODEL_CODE := $(addprefix scripts/,chemometrics.py models.py plots.py equation.py selection.py validation.py applicability.py)
$(RESULTS): $(QSRR) scripts/qsrr_model.py $(MODEL_CODE)
	$(PYTHON) scripts/qsrr_model.py $(DB)

model:
	$(PYTHON) scripts/qsrr_model.py $(DB)

# Figures from the saved results (no fitting): "Figures/RT" in the project, one folder per cluster set.
$(FIGURES): $(RESULTS) scripts/qsrr_figures.py scripts/chemometrics.py scripts/plots.py
	$(PYTHON) scripts/qsrr_figures.py $(DB)

figures:
	$(PYTHON) scripts/qsrr_figures.py $(DB)

# The report is the figures, in three parts: each part places the figures of its stage with a descriptive caption
# and, beside each endpoint's figures, the held-out test metrics of every algorithm next to the negative and
# positive controls, read from the results files; Typst writes one PDF per part. It carries no interpretation.
# The two study figures open both model parts. report_common.typ holds what the three share.
$(OUT)/report_%.pdf: report_%.typ report_common.typ $(RESULTS) $(FIGURES) $(FU_RESULTS) $(FU_FIGURES) \
                     $(STUDY_FIGURES) $(STRATEGY) $(CLUSTER_FIGURES) $(CORRELATION_FIGURES) $(TRANSFER) $(TOBIT)
	$(PYTHON) -c "import typst; typst.compile('report_$*.typ', output='$@')"

report:
	@for p in $(REPORT_PARTS); do \
	    $(PYTHON) -c "import typst; typst.compile('report_$$p.typ', output='$(OUT)/report_$$p.pdf')"; \
	done

# The written report (the interpretation: written_report.typ with its two parts, retention.typ and
# protein_binding.typ) is kept beside the project and is not part of `all`; it is built on request.
written_report:
	$(PYTHON) -c "import typst; typst.compile('written_report.typ', output='$(OUT)/written_report.pdf')"

# Fraction unbound in plasma, measured in vitro: one row per compound (Fu as reported, PPB as 1 - PPB / 100), the
# same cluster sets and the same algorithms as the QSRR models (plus their consensus); target log10 of the fraction
# unbound.
$(FU) &: $(DB) $(CLUSTERS) scripts/fu_tensors.py scripts/chemometrics.py
	$(PYTHON) scripts/fu_tensors.py $(DB)

fu_tensors:
	$(PYTHON) scripts/fu_tensors.py $(DB)

$(FU_RESULTS): $(FU) scripts/fu_model.py $(MODEL_CODE)
	$(PYTHON) scripts/fu_model.py $(DB)

fu_model:
	$(PYTHON) scripts/fu_model.py $(DB)

# Figures from the saved results (no fitting): "Figures/Protein-Binding" in the project.
$(FU_FIGURES): $(FU_RESULTS) scripts/fu_figures.py scripts/chemometrics.py scripts/plots.py
	$(PYTHON) scripts/fu_figures.py $(DB)

fu_figures:
	$(PYTHON) scripts/fu_figures.py $(DB)

# Every clustering strategy scored on both endpoints: inside each cluster of each strategy, every algorithm is
# fitted on that cluster's train compounds alone and scored on the same held-out compounds the design uses, with
# a pooled model beside it. Retention is pooled across the methods with a stationary-phase indicator, which is what
# gives a cluster enough rows to fit. Writes strategy_models.json, strategy_models.xlsx and the comparison figures.
$(STRATEGY): $(DESIGNS) $(FU) $(QSRR) scripts/strategy_models.py $(MODEL_CODE)
	$(PYTHON) scripts/strategy_models.py $(DB)

strategy_models:
	$(PYTHON) scripts/strategy_models.py $(DB)

# Checks with a negative control each: no compound or scaffold group in both sets, folds, fractions 0-1,
# train-only fill values, byte-identical rebuild, TensorDataset + DataLoader. Writes output/check.xlsx.
# QSRR: t0 and k_app equations, % organic against Peaks.xlsx, late peaks, screening, groups apart, 70 / 15 / 15
# inside each method and cluster, GroupKFold + Subset folds, seeded folds, byte-identical rebuild. Writes
# output/qsrr_check.xlsx.
check: $(TENSORS) $(QSRR) $(FU)
	$(PYTHON) scripts/check.py $(DB)
	$(PYTHON) scripts/qsrr_check.py $(DB)
	$(PYTHON) scripts/fu_check.py $(DB)

# Removes everything the pipeline made except the download cache (output/cache: the ChEMBL and ICE records and the
# conformer ensemble), so that a rebuild takes minutes rather than searching every database again.
clean:
	find $(OUT) -mindepth 1 -maxdepth 1 ! -name cache -exec rm -rf {} +
	rm -rf $(INPUTS) Figures

# The cache too: the next run downloads everything and re-embeds every conformer.
clean_all:
	rm -rf $(OUT) $(INPUTS) Figures
