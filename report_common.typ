// Shared by the three parts of the report (report_qsrr.typ, report_protein_binding.typ, report_appendix.typ):
// the files of the run, the helpers, the page style, the title page and the pipeline schema. The report is the
// figures: each part places the figures of its stage with a caption that says what is drawn and nothing more, and
// beside each endpoint's figures the held-out test metrics of every algorithm next to the negative controls (the
// train median; a five-property regression on shuffled labels) and the positive control (the same regression on
// the true labels). Every number is read from the results files of the run; the text carries no interpretation.
// Figure paths come from the catalogues the figure scripts write (output/figures_*.json) and are relative to the
// project folder.
#let rt = json("output/results.json")
#let fu = json("output/fu_results.json")
#let SM = json("output/strategy_models.json")
#let FR = json("output/figures_retention.json")
#let FP = json("output/figures_protein_binding.json")
#let G = json("output/figures_clusters.json")
#let C = json("output/figures_correlation.json")
#let S = json("output/figures_study.json")
#let T = json("output/transfer.json")
#let TB = json("output/tobit.json")
#let f(x, d: 3) = if x == none { "n/a" } else { str(calc.round(x, digits: d)) }
#let pct(x) = if x == none { "n/a" } else { str(calc.round(100 * x, digits: 1)) + "%" }
#let fig(path, caption, width: 100%) = figure(image(path, width: width), caption: caption)
#let sets = rt.sets.keys()
#let setname(s) = rt.sets.at(s).name
#let primary = "normalized % organic, peak apex"
#let rt_target(s) = { let t = rt.sets.at(s).targets.find(x => x.key == primary); if t == none { rt.sets.at(s).targets.first() } else { t } }
#let at(d, key) = d.at(key, default: none)

// ---- the pipeline schema -------------------------------------------------------------------------------------
// The same graph as the one in README.md: a box per script, a shaded box per data file, in the order make runs
// them. Drawn in Typst so the document needs nothing outside the project.
// Every name here carries the pl_ prefix: this module is imported with *, and a helper called "right" or "top"
// would shadow Typst's own alignments, which the tables of the other parts use.
#let pl_node(body, data: false) = rect(
  width: 100%, inset: 3.5pt, radius: 3pt,
  fill: if data { rgb("#E9F1F9") } else { luma(247) },
  stroke: if data { (paint: rgb("#4A7FB5"), thickness: 0.7pt, dash: "dashed") } else { 0.7pt + luma(140) },
)[#align(center, text(size: 6.8pt, body))]
#let pl_down = align(center, text(size: 9pt, fill: luma(90))[#sym.arrow.b])
#let pl_right = align(center + horizon, text(size: 9pt, fill: luma(90))[#sym.arrow.r])
#let pl_row(..items) = {
  let cells = items.pos()
  grid(columns: (1fr,) * cells.len(), column-gutter: 6pt, align: top, ..cells)
}
#let pl_chain(..items) = {
  let cells = ()
  let cols = ()
  let n = items.pos().len()
  for (i, it) in items.pos().enumerate() {
    cells.push(it)
    cols.push(1fr)
    if i < n - 1 { cells.push(pl_right); cols.push(auto) }
  }
  grid(columns: cols, column-gutter: 5pt, align: horizon, ..cells)
}
#let pl_branch(..steps) = {
  let out = ()
  for (i, s) in steps.pos().enumerate() {
    if i > 0 { out.push(pl_down) }
    out.push(s)
  }
  block(width: 100%, stack(spacing: 2pt, ..out))
}

// kind and supplement are given so the schema is numbered as a figure and listed with the others; without them
// Typst infers the kind from the content and numbers it as a listing.
#let pipeline_diagram() = figure(
  kind: image, supplement: [Figure],
  block(width: 100%)[
    #pl_chain(pl_node[*Justfile* \ the one command: `just`],
              pl_node[*Containerfile* (Podman) \ the same Linux environment \ on any computer],
              pl_node[*Makefile* \ every step in order, only \ the steps whose inputs changed],
              pl_node[*Data_Pipeline.sql* \ the empty database tables])
    #pl_down
    #pl_node(data: true)[*`data/`*: compound_list.csv, QSRR Working Spreadsheet, QSRR Experimental Checklist
      Audit, Peaks, Inlet Parameters, Pressure and Temperature, Column Inventory, QQQ LC Methods,
      manchester_clinical_fu]
    #pl_down
    #pl_row(pl_node[*`rdkit_features.py`*], pl_node[*`chembl.py`*], pl_node[*`ice.py`*],
            pl_node[*`chromatography.py`*])
    #pl_down
    #pl_node(data: true)[*`ooc_drug_ml.db`*: one SQLite file, every table linked by `compound_id`]
    #pl_down
    #pl_chain(pl_node[*`tensors.py`* + *`check.py`*],
              pl_node(data: true)[*`data/inputs/train.safetensors`* + *`eval.safetensors`*])
    #pl_down
    #pl_node[*`ionization.py`* + *`chemberta.py`*: charge state, log D, embedding (no endpoint read)]
    #pl_down
    #pl_node[*`clusters.py`*: the shared cluster design, PCA, t-SNE, UMAP, Tanimoto t-SNE; \
      one partition per space = four cluster sets]
    #pl_down
    #pl_row(
      pl_branch(
        pl_node[*`cluster_designs.py`* / *`cluster_strategies.py`* / *`cluster_alignment.py`* \
          *`clinical_fu.py`*, *`chemometric_figures.py`*, *`correlation_figures.py`*],
        pl_node(data: true)[*`Figures/Chemometrics`* \ 01 Cluster design, 02 Model functions, 03 Correlation]),
      pl_branch(
        pl_node[*`qsrr_tensors.py`* + *`qsrr_check.py`* \ compound × method rows, one file per set],
        pl_node[*`qsrr_model.py`* \ each set, each method: MLR, PLSR, SVR, \ RF, GBM, Symbolic Regression,
          Window, Consensus],
        pl_node(data: true)[*`results.json`* + `qsrr_predictions`],
        pl_node[*`qsrr_figures.py`*],
        pl_node(data: true)[*`Figures/RT`* \ one folder per set (Each method inside), \ Across the sets]),
      pl_branch(
        pl_node[*`fu_tensors.py`* + *`fu_check.py`* \ one row per compound with an in vitro \ fraction unbound],
        pl_node[*`fu_model.py`* \ each set: MLR, PLSR, SVR, RF, GBM, \ Symbolic Regression, Consensus],
        pl_node(data: true)[*`fu_results.json`* + `fu_predictions`],
        pl_node[*`fu_figures.py`*],
        pl_node(data: true)[*`Figures/Protein-Binding`*]),
    )
    #pl_down
    #pl_node[*`strategy_models.py`*: every strategy scored on both endpoints]
    #pl_down
    #pl_node[*`study_figures.py`* + *`figure_index.py`*]
    #pl_down
    #pl_row(pl_node[*`report_qsrr.typ`* (Typst)], pl_node[*`report_protein_binding.typ`*],
            pl_node[*`report_appendix.typ`*])
    #pl_down
    #pl_row(pl_node(data: true)[*`report_qsrr.pdf`*], pl_node(data: true)[*`report_protein_binding.pdf`*],
            pl_node(data: true)[*`report_appendix.pdf`*])
  ],
  caption: [The pipeline, in the order `make` runs it. Plain boxes are code; shaded, dashed boxes are data files
    (the inputs and every output). Each step is rebuilt only when its inputs change.],
)

// The two study figures open both model parts, so they are written once here and placed by each.
#let study_figures() = {
  if at(S, "overview") != none {
    fig(S.overview, [The study overview: the physicochemical atlas with the clusters; the held-out test RMSE of
      the best model of each space as a share of the five-property baseline, both endpoints; the peak window
      scores; within-cluster against leave-one-cluster-out q#super[2]; the share of the unmeasured library inside
      the applicability domain; the real q#super[2] against the best scrambled-label q#super[2]; every clustering
      strategy's held-out test R#super[2] in each space.])
  }
  if at(S, "geometry") != none {
    fig(S.geometry, [The geometry of the spaces: each space colored by its design's clusters with the LC-measured
      compounds ringed; the two endpoints on the compounds that have both; the progression of the algorithms
      across the spaces; interpolation against extrapolation, both endpoints.])
  }
}

// The style, the title page and the contents of one part. Each part file names itself:
//   #show: part.with("QSRR RT Prediction Model")
#let part(name, body) = {
  set document(title: "Bioanalysis-OoC-rIVIVE-ML: " + name)
  set page(paper: "us-letter", margin: (x: 0.75in, y: 0.75in), numbering: "1")
  set text(size: 10pt)
  set heading(numbering: "1.1")
  show heading.where(level: 1): it => { pagebreak(weak: true); text(size: 15pt)[#it]; v(4pt) }
  show figure.caption: set text(size: 9pt)
  show figure.where(kind: image): set block(breakable: false)
  show figure.where(kind: table): set block(breakable: true)
  set table(stroke: 0.4pt + luma(160), inset: 4pt)
  show table: set text(size: 8.5pt)
  v(2.4in)
  align(center)[#text(size: 20pt, weight: "bold")[Bioanalysis-OoC-rIVIVE-ML: #name]]
  pagebreak()
  // One list for both: the figures and the tables of this part, in the order they appear.
  outline(target: figure, title: [Figures and tables])
  body
}
