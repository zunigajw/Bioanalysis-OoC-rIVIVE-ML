// The report is the figures. This document places every figure the run produced, with a caption that says what is
// drawn and nothing more, and beside each endpoint's figures the held-out test metrics of every algorithm next to
// the negative controls (the train median; a five-property regression on shuffled labels) and the positive control
// (the same regression on the true labels). Every number is read from the results files of the run; the text
// carries no interpretation. Figure paths come from the catalogues the figure scripts write (output/figures_*.json)
// and are relative to the project folder.
#let rt = json("output/results.json")
#let fu = json("output/fu_results.json")
#let SM = json("output/strategy_models.json")
#let FR = json("output/figures_retention.json")
#let FP = json("output/figures_protein_binding.json")
#let G = json("output/figures_clusters.json")
#let C = json("output/figures_correlation.json")
#let S = json("output/figures_study.json")
#let f(x, d: 3) = if x == none { "n/a" } else { str(calc.round(x, digits: d)) }
#let pct(x) = if x == none { "n/a" } else { str(calc.round(100 * x, digits: 1)) + "%" }
#let fig(path, caption, width: 100%) = figure(image(path, width: width), caption: caption)
#let sets = rt.sets.keys()
#let setname(s) = rt.sets.at(s).name
#let primary = "normalized % organic, peak apex"
#let rt_target(s) = { let t = rt.sets.at(s).targets.find(x => x.key == primary); if t == none { rt.sets.at(s).targets.first() } else { t } }
#let at(d, key) = d.at(key, default: none)

#set document(title: "Bioanalysis-OoC-rIVIVE-ML: the models and the figures")
#set page(paper: "us-letter", margin: (x: 0.75in, y: 0.75in), numbering: "1")
#set text(size: 10pt)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => { pagebreak(weak: true); text(size: 15pt)[#it]; v(4pt) }
#show figure.caption: set text(size: 9pt)
#show figure.where(kind: image): set block(breakable: false)
#show figure.where(kind: table): set block(breakable: true)
#set table(stroke: 0.4pt + luma(160), inset: 4pt)
#show table: set text(size: 8.5pt)

#align(center)[
  #text(size: 17pt, weight: "bold")[Bioanalysis-OoC-rIVIVE-ML: the models and the figures] \
  #v(3pt)
  #text(size: 11pt)[Gradient retention on #rt.data.methods reversed-phase LC methods and the plasma fraction
    unbound, from one physicochemical atlas of #rt.data.at("n_compounds", default: 0) compounds, for
    #sets.len() cluster designs] \
  #v(3pt)
  #text(size: 9.5pt)[Built by `just` on #datetime.today().display("[year]-[month]-[day]"). Every figure and every
    number below is read from the files of that run (`output/`, `Figures/`).]
]

#heading(numbering: none)[How to read this document]
Each section places the figures of one stage of the pipeline with a caption that says what is drawn. The tables
give the held-out test metrics of every algorithm beside the controls fitted on the same train rows: the train
median (negative control), a five-property regression on shuffled labels (negative control, must fail) and the same
regression on the true labels (positive control). The validation rows chose features and hyperparameters; the
test rows were read once, for these tables.

= The pipeline
#figure(
  table(
    columns: (1.2fr, 1.6fr, 2.6fr), align: left,
    table.header([*Stage*], [*Script*], [*What it writes*]),
    [Schema], [`Data_Pipeline.sql`], [the empty tables of `output/ooc_drug_ml.db`],
    [Database], [`rdkit_features.py`, `chembl.py`, `ice.py`, `chromatography.py`],
      [descriptors and fingerprints; ChEMBL ADME, mechanisms, binding; ICE fraction unbound; columns, methods, runs,
       peaks, the common gradient scale; one spreadsheet per source],
    [Model inputs], [`tensors.py`, `ionization.py`, `chemberta.py`, `clinical_fu.py`],
      [`data/inputs/train.safetensors`, `data/inputs/eval.safetensors`; the ionization state at pH 7.4 and in the
       mobile phase; the ChemBERTa embedding; the clinical fraction unbound],
    [Cluster design], [`clusters.py`, `cluster_designs.py`, `chemometric_figures.py`, `cluster_strategies.py`,
      `cluster_alignment.py`, `correlation_figures.py`],
      [one shared design per space (#sets.map(s => setname(s)).join(", ")); five clustering strategies per space;
       `Figures/Chemometrics`],
    [Retention], [`qsrr_tensors.py`, `qsrr_model.py`, `qsrr_figures.py`],
      [one tensor file per cluster set; `output/results.json`, `output/qsrr_predictions.*`; `Figures/RT`],
    [Protein binding], [`fu_tensors.py`, `fu_model.py`, `fu_figures.py`],
      [one tensor file per cluster set; `output/fu_results.json`, `output/fu_predictions.*`;
       `Figures/Protein-Binding`],
    [Strategies], [`strategy_models.py`], [every clustering strategy scored on both endpoints],
    [Study figures], [`study_figures.py`], [the whole study in two figures],
    [Checks], [`check.py`, `qsrr_check.py`, `fu_check.py`], [`just check`: every check with its negative control],
    [Report], [`report.typ`], [this document, `output/report.pdf`],
  ),
  caption: [The stages of the pipeline, in the order `make` runs them, and what each writes.],
)

#figure(
  table(
    columns: 2, align: (left, right),
    table.header([*Quantity*], [*Count*]),
    [Compounds in the list (clustered)], [#rt.data.at("n_compounds", default: 0)],
    [Reversed-phase LC methods], [#rt.data.methods],
    [Compound-method rows with usable retention data], [#rt.data.rows],
    [Compounds without usable retention data (the retention prediction group)], [#rt.prediction_group.compounds],
    [Compounds with an in vitro fraction unbound (modelled)], [#fu.data.compounds_modelled],
    [Compounds without a measured fraction unbound (the prediction group)], [#fu.prediction_group.compounds],
    [Descriptors per compound: physicochemical properties], [#rt.data.features.at("physicochemical property", default: 0)],
    [Descriptors per compound: structural modifiers], [#rt.data.features.at("structural modifier", default: 0)],
    [Method covariates], [#rt.data.features.at("method", default: 0)],
    [Cluster sets], [#sets.len()],
  ),
  caption: [The data of the run.],
)

= The cluster design
#if at(G, "design") != none and at(G.design, "scree") != none [
  #fig(G.design.scree, [The principal components of the clustering block: the variance each component carries and
    the loadings of the properties.])
]
#for s in sets [
  #let c = G.clusters.at(s, default: none)
  #if c != none [
    == #setname(s) space (#c.clustering)
    #if at(c, "elbow") != none [
      #fig(c.elbow, [#setname(s) space: the sweep of the number of clusters (inertia, silhouette, BIC where the
        design is a mixture) and the number chosen.])
    ]
    #if at(c, "dendrogram") != none [
      #fig(c.dendrogram, [#setname(s) space: the Ward dendrogram of the compounds, cut at the number of clusters
        chosen.])
    ]
    #if at(c, "profile") != none [
      #fig(c.profile, [#setname(s) space: the clustering properties of the compounds in each cluster.])
    ]
    #if at(G, "strategies") != none and at(G.strategies, s) != none [
      #fig(G.strategies.at(s), [#setname(s) space: the five clustering strategies on the same compounds, the
        design marked.])
    ]
  ]
]
#if at(G, "alignment") != none [
  #fig(G.alignment, [Alignment of the clusters of every space with the endpoints: eta-squared and
    nearest-neighbour consistency, measured after the design was fixed.])
]
#if at(G, "functions") != none [
  #fig(G.functions, [The model functions: what each algorithm fits.])
]

= Correlation of the properties with the endpoints
#if at(C, "heatmap") != none [
  #fig(C.heatmap, [Pearson correlation of retention on each method, protein binding and the key properties, on
    the compounds carrying both of each pair.])
]
#if at(C, "bars") != none [
  #fig(C.bars, [Spearman rank correlation of every property and count with protein binding and with retention on
    each method.])
]
#for (endpoint, groups) in C.at("scatter", default: (:)) [
  #for (group, path) in groups [
    #fig(path, [#upper(endpoint.slice(0, 1))#endpoint.slice(1) against the #group, colored by PCA cluster, with
      the rank correlation and the number of compounds in each panel.])
  ]
]

= Retention: the normalized % organic at the peak apex
The target is the % organic at the column outlet at the peak apex, normalized to each method's gradient. The
observed peak (apex ± its observed half-width) is the tolerance a prediction is held to: a prediction is inside
the observed peak when its apex falls within that band.

== Held-out test metrics beside the controls
#for s in sets [
  #let t = rt_target(s)
  #figure(
    table(
      columns: 8, align: (left,) + (right,) * 7,
      table.header([*Series*], [*R#super[2] val.*], [*RMSE val.*], [*R#super[2] test*], [*RMSE test*],
        [*MAE test*], [*Test rows*], [*Coverage*]),
      ..for c in t.controls {
        let m = c.metrics
        ([_#c.label _], [#f(m.validation.R2, d: 2)], [#f(m.validation.RMSE)], [#f(m.test.R2, d: 2)],
         [#f(m.test.RMSE)], [#f(m.test.MAE)], [#m.test.n], [])
      },
      ..for a in t.algorithms {
        let m = a.metrics
        ([#a.name], [#f(m.validation.R2, d: 2)], [#f(m.validation.RMSE)], [#f(m.test.R2, d: 2)],
         [#f(m.test.RMSE)], [#f(m.test.MAE)], [#m.test.n], [#pct(a.test_coverage)])
      },
    ),
    caption: [#setname(s) clusters, #t.name (#t.units): the controls (in italics) and every algorithm on the
      validation and the held-out test rows, pooled over the methods; coverage is the share of test rows inside
      the 95% conformal prediction interval. Best algorithm by out-of-fold RMSE: #t.best_algorithm.],
  )
]
#let sb = FR.side_by_side.at(primary, default: none)
#if sb != none and at(sb, "controls") != none [
  #fig(sb.controls, [The held-out test R#super[2] and RMSE of every algorithm and of the composites next to the
    positive and negative controls, one group of bars per cluster set.])
]
#if sb != none and at(sb, "validation") != none [
  #fig(sb.validation, [Validation R#super[2], validation RMSE and test RMSE of each algorithm and composite, one
    bar per cluster set.])
]

== The peak window
#figure(
  table(
    columns: 5, align: (left, left) + (right,) * 3,
    table.header([*Set*], [*Algorithm*], [*Inside, val.*], [*Inside, test*], [*Median shift, test*]),
    ..for s in sets {
      let w = rt_target(s).at("window", default: (:))
      for (a, v) in w {
        ([#setname(s)], [#a], [#pct(v.validation.inside)], [#pct(v.test.inside)], [#f(v.test.shift_median, d: 2)])
      }
    },
  ),
  caption: [The share of predictions whose apex falls inside the observed peak, and the median shift of the apex
    in observed half-widths (1 = the edge of the peak), for each cluster set and algorithm.],
)
#if at(FR, "window") != none [
  #fig(FR.window, [The share of predictions inside the observed peak on the validation and the test rows, and the
    median shift on the test rows, for every algorithm and both composites, one bar per cluster set.])
]
#if at(FR, "learning_curve") != none [
  #fig(FR.learning_curve, [Learning curves: train and validation RMSE against the share of each method's train
    rows, median over the methods, for each algorithm and cluster set.])
]

== Each cluster set
#for s in sets [
  #let t = rt_target(s)
  #let e = rt.sets.at(s)
  === #setname(s) clusters
  Rows: #e.rows.train train, #e.rows.validation validation, #e.rows.test test; methods fitted:
  #t.methods_fitted.
  #if at(FR.sets.at(s), primary) != none [
    #fig(FR.sets.at(s).at(primary), [#setname(s) clusters: observed against predicted normalized % organic at the
      apex for MLR, PLSR, SVR and RF (columns) on the train, validation and test rows (rows), every row predicted
      by the models of its own method; color gives the cluster, bars span the lowest to the highest repeated
      injection, the dashed line is 1:1.])
  ]
  #if at(FR.sets.at(s), "window") != none [
    #fig(FR.sets.at(s).window, [#setname(s) clusters: the predicted apex (best algorithm of each method) against
      the observed apex on the train, validation and test rows; the bars span the observed peak.])
  ]
  #if at(FR, "shap_by_cluster") != none and at(FR.shap_by_cluster, s) != none [
    #fig(FR.shap_by_cluster.at(s), [#setname(s) clusters: SHAP values of the ten most influential descriptors
      pooled over every explained row (left) and the mean |SHAP| of the same descriptors inside each cluster
      (right), best algorithm of each method.])
  ]
  #figure(
    table(
      columns: (3fr,) + (1fr,) * 6, align: (left,) + (right,) * 6,
      table.header([*Method*], [*Compounds*], [*Best*], [*R#super[2] val.*], [*RMSE val.*], [*R#super[2] test*],
        [*RMSE test*]),
      ..for pm in e.per_method {
        let res = pm.targets.at(primary, default: none)
        if res != none and res.at("fitted", default: false) {
          let b = res.algorithms.find(a => a.name == res.best_algorithm)
          let m = if b == none { none } else { b.metrics }
          ([#pm.at("label", default: pm.method)], [#pm.compounds], [#res.best_algorithm],
           [#if m == none [n/a] else [#f(m.validation.R2, d: 2)]], [#if m == none [n/a] else [#f(m.validation.RMSE)]],
           [#if m == none [n/a] else [#f(m.test.R2, d: 2)]], [#if m == none [n/a] else [#f(m.test.RMSE)]])
        }
      },
    ),
    caption: [#setname(s) clusters: each method's best algorithm (by out-of-fold RMSE on its train rows) and its
      validation and test metrics.],
  )
]

= Protein binding: the plasma fraction unbound (log10)
== Held-out test metrics beside the controls
#for s in fu.sets.keys() [
  #let e = fu.sets.at(s)
  #figure(
    table(
      columns: 8, align: (left,) + (right,) * 7,
      table.header([*Series*], [*R#super[2] val.*], [*RMSE val.*], [*R#super[2] test*], [*RMSE test*],
        [*MAE test*], [*Fold error*], [*Coverage*]),
      ..for (name, c) in e.controls {
        let m = c.metrics
        ([_#c.label _], [#f(m.validation.R2, d: 2)], [#f(m.validation.RMSE)], [#f(m.test.R2, d: 2)],
         [#f(m.test.RMSE)], [#f(m.test.MAE)], [#f(m.test.at("fold_error", default: none), d: 2)], [])
      },
      ..for a in e.algorithms {
        let m = a.metrics
        ([#a.name], [#f(m.validation.R2, d: 2)], [#f(m.validation.RMSE)], [#f(m.test.R2, d: 2)],
         [#f(m.test.RMSE)], [#f(m.test.MAE)], [#f(m.test.at("fold_error", default: none), d: 2)],
         [#pct(a.test_coverage)])
      },
    ),
    caption: [#e.name clusters, log10 fraction unbound: the controls (in italics) and every algorithm on the
      validation and the held-out test compounds (#e.split_sizes.at("train", default: "")
      train, #e.split_sizes.at("validation", default: "") validation, #e.split_sizes.at("test", default: "")
      test); the fold error is 10 to the MAE. Best algorithm by out-of-fold RMSE: #e.best_algorithm.],
  )
]
#if at(FP, "controls") != none [
  #fig(FP.controls, [The held-out test R#super[2] and RMSE of every algorithm and the consensus next to the
    positive and negative controls, one group of bars per cluster set.])
]
#if at(FP, "validation") != none [
  #fig(FP.validation, [Validation R#super[2], validation RMSE and test RMSE of each algorithm and the consensus,
    one bar per cluster set.])
]
#if at(FP, "learning_curve") != none [
  #fig(FP.learning_curve, [Learning curves: train and validation RMSE against the number of train compounds, for
    each algorithm and cluster set.])
]
#if at(FP, "diagnostics") != none [
  #fig(FP.diagnostics, [Diagnostics of the best algorithm of each cluster set on the test compounds: residuals
    against the prediction, their distribution, and the ROC curve for telling strongly bound compounds apart.])
]

== Each cluster set
#for s in fu.sets.keys() [
  #let e = fu.sets.at(s)
  === #e.name clusters
  #if at(FP.sets, s) != none [
    #fig(FP.sets.at(s), [#e.name clusters: measured against predicted log10 fraction unbound for MLR, PLSR, SVR
      and RF (columns) on the train, validation and test compounds (rows); color gives the cluster, bars span the
      lowest to the highest record, the dashed line is 1:1.])
  ]
  #if at(FP, "shap_by_cluster") != none and at(FP.shap_by_cluster, s) != none [
    #fig(FP.shap_by_cluster.at(s), [#e.name clusters: SHAP values of the ten most influential descriptors pooled
      over every explained compound (left) and the mean |SHAP| of the same descriptors inside each cluster
      (right), best algorithm of the set.])
  ]
]

= Every clustering strategy on both endpoints
#for (endpoint, path) in G.at("strategies_on_endpoint", default: (:)) [
  #fig(path, [#if endpoint == "qsrr" [Retention] else [Fraction unbound]: each strategy's local models against
    the pooled model, scored on the same held-out rows the local models cover, one panel per space; the
    posterior-weighted row blends the mixture's local models by membership.])
]
#figure(
  table(
    columns: 7, align: (left, left, left) + (right,) * 4,
    table.header([*Endpoint*], [*Space*], [*Strategy*], [*Local models*], [*Test RMSE*],
      [*Local RMSE, covered*], [*Pooled RMSE, covered*]),
    ..for row in SM.summary {
      ([#row.endpoint], [#row.space], [#row.strategy], [#row.at("clusters with a local model", default: "")],
       [#f(row.at("test RMSE", default: none))], [#f(row.at("local RMSE, covered test rows", default: none))],
       [#f(row.at("pooled RMSE, covered test rows", default: none))])
    },
  ),
  caption: [Every strategy's score: the number of clusters with a local model, the test RMSE of the strategy's
    prediction of every test row (local where a model covers the row, pooled elsewhere), and the local and the
    pooled RMSE on the covered test rows alone.],
)

= The study in three figures
#if at(S, "overview") != none [
  #fig(S.overview, [The study overview: the physicochemical atlas with the clusters; the held-out test RMSE of
    the best model of each space as a share of the five-property baseline, both endpoints; the peak window scores;
    within-cluster against leave-one-cluster-out q#super[2]; the share of the unmeasured library inside the
    applicability domain; the real q#super[2] against the best scrambled-label q#super[2]; every clustering
    strategy's held-out test R#super[2] in each space.])
]
#if at(S, "geometry") != none [
  #fig(S.geometry, [The geometry of the spaces: each space colored by its design's clusters with the LC-measured
    compounds ringed; the two endpoints on the compounds that have both; the progression of the algorithms across
    the spaces; interpolation against extrapolation, both endpoints.])
]
#if at(S, "method_overview") != none [
  #fig(S.method_overview, [The same study read on one method: the convex-gradient method beside the method that
    shares its column, its length and its gradient time and differs only in the shape of the gradient. The
    compounds the method reaches on the atlas; every algorithm on the method's own held-out rows against that
    method's five-property baseline; the peak window; within-cluster against leave-one-cluster-out q#super[2]; the
    share of the unmeasured library inside the method's applicability domain; the real q#super[2] against the best
    scrambled-label q#super[2]; and the descriptors that move the predicted apex most on each method.])
]

#heading(numbering: none)[Appendix: every method, every cluster set]
#for s in sets [
  #let pms = FR.per_method.at(s, default: (:))
  #for pm in rt.sets.at(s).per_method [
    #let files = pms.at(str(pm.method_id), default: none)
    #if files != none [
      #fig(files.figure, [#setname(s) clusters, #pm.at("label", default: pm.method): observed against predicted
        normalized % organic at the apex for MLR, PLSR, SVR and RF on the train, validation and test rows of this
        method.])
      #if at(files, "shap") != none [
        #fig(files.shap, [#setname(s) clusters, #pm.at("label", default: pm.method): the mean |SHAP| of the leading
          descriptors inside each cluster, best algorithm of the method.], width: 85%)
      ]
    ]
  ]
]
