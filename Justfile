# The whole project from one command:
#
#   git clone <this repo> && cd ooc-drug-ml && just && just check
#
#   Justfile -> compose.yml | Containerfile -> Makefile -> ./scripts/*.py -> *.db
#            -> data/inputs/{train,eval}.safetensors -> output/results.json -> report_*.typ -> output/report_*.pdf
#
# `just` builds the Podman image from the Containerfile and runs the Makefile inside it: the database (RDKit, ChEMBL,
# ICE, chromatography), the model inputs, one shared cluster design (four cluster sets), then both endpoints with the
# same steps - retention (Figures/RT) and the fraction unbound in plasma (Figures/Protein-Binding) - every clustering
# strategy scored on both, every figure under the one Figures folder, and the report in three parts (the retention
# model, the protein-binding model and the appendix they share: output/report_qsrr.pdf, report_protein_binding.pdf
# and report_appendix.pdf, every figure with a descriptive caption and the held-out metrics beside the controls; no
# interpretation). Only changed steps are
# rebuilt, so a change to the training data reruns the analysis and redraws the figures that depend on it.
#
# `just check` runs every check with its negative control; `just clean` empties output/ but keeps the download cache.
#
# Each recipe runs through `podman compose` when it is available and falls back to plain `podman run`, so the chain
# works whether or not the compose plugin is installed.

_container := "podman"

# The whole chain.
default: all

# Everything: database, tensors, clusters, both endpoints, every figure, the report.
# It already arrives in stages, because each step depends only on what it needs:
#   1 data      the database and the model inputs
#   2 clusters  the shared cluster design and Figures/Chemometrics  (needs no endpoint)
#   3 rt        the retention models and Figures/RT
#   4 pb        the protein-binding models and Figures/Protein-Binding
# so Figures/Chemometrics is on disk before any model is fitted; the three report PDFs are written once both
# endpoints are in. Any stage can also be asked for on its own, by the name above.
all:
    @just _run make

# Stage 1: the database and the model inputs, with every check.
data:
    @just _run make database tensors check

# Stage 3: the retention endpoint, end to end.
rt:
    @just _run make model figures report figure_index

# Stage 4: the protein-binding endpoint, end to end (the report needs both endpoints: `just` or `just report`).
pb:
    @just _run make fu_model fu_figures figure_index

# The report, all three parts, from the saved results and figures of both endpoints.
report:
    @just _run make report

# Every check, each with a negative control that must fail.
check:
    @just _run make check

# Rebuilds the QSRR working spreadsheet (PubChem only for analytes not yet in it).
working_spreadsheet:
    @just _run make working_spreadsheet

# The shared cluster design and its figures (no endpoint is seen). Ionization and ChemBERTa come first: the design
# reads both, and clusters.py stops rather than build a design without the charge state.
clusters:
    @just _run make ionization chemberta clusters cluster_designs clinical_fu cluster_figures correlation_figures figure_index

# Every clustering strategy scored on both endpoints (needs the tensors of both): strategy_models.json and figures.
strategies:
    @just _run make cluster_designs strategy_models figure_index

# The three study figures (Figures/Chemometrics/03 Correlation): the whole project read at once, from the saved
# results of both endpoints and the strategy scores, without fitting.
study:
    @just _run make study_figures figure_index

# What the protein-binding model carries over to retention: every method refitted on its own selected features plus
# the transferred ones, scored on the same held-out rows. Reads both endpoints' saved models; refits nothing of
# either endpoint's own results. Run it after the retention figures, which clear the folder it writes into.
transfer:
    @just _run make transfer figure_index

# The censored fraction-unbound records read as bounds: a Tobit fit beside the least-squares fit, on the same
# clusters and the same selected features. Changes nothing the protein-binding model reports.
tobit:
    @just _run make tobit figure_index

# Reruns the retention models, figures and report (after changing settings in scripts/qsrr_model.py).
model:
    @just _run make model figures report figure_index

# Redraws the retention figures and report from the saved results, without fitting.
figures:
    @just _run make figures report figure_index

# Reruns the protein-binding models, figures and report (after changing settings in scripts/fu_model.py).
fu_model:
    @just _run make fu_model fu_figures report figure_index

# Redraws the protein-binding figures and report from the saved results, without fitting.
fu_figures:
    @just _run make fu_figures report figure_index

# Empties output/ but keeps output/cache (the downloads and the conformer ensemble).
clean:
    @just _run make clean

# Removes the cache too: the next run downloads everything again.
clean_all:
    @just _run make clean_all

# A shell in the image, for looking around.
shell:
    {{_container}} run --rm -it -v "$PWD":/work -w /work $({{_container}} build -q -f Containerfile .) bash

# How every recipe above reaches the container: compose when the plugin is there, plain podman run otherwise.
[private]
_run +args:
    #!/usr/bin/env bash
    set -euo pipefail
    if {{_container}} compose version >/dev/null 2>&1; then
        {{_container}} compose run --rm --build build {{args}}
    else
        {{_container}} run --rm -v "$PWD":/work -w /work \
            "$({{_container}} build -q -f Containerfile .)" {{args}}
    fi
