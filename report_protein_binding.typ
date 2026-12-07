// Part 2 of the report: the protein-binding model. The figures of the run with a caption that says what is drawn,
// and the held-out test metrics of every algorithm beside the controls. The shared stages (the pipeline, the
// cluster design, the correlation of the properties, the clustering strategies, every method's own figures) are in
// report_appendix.typ; the retention model is in report_qsrr.typ.
#import "report_common.typ": *
#show: part.with("Protein-Binding Model")

= The study at a glance
The two figures that read the whole study at once; they open the retention part as well.
#study_figures()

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
