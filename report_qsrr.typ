// Part 1 of the report: the retention model. The figures of the run with a caption that says what is drawn, and
// the held-out test metrics of every algorithm beside the controls. The shared stages (the pipeline, the cluster
// design, the correlation of the properties, the clustering strategies, every method's own figures) are in
// report_appendix.typ; the protein-binding model is in report_protein_binding.typ.
#import "report_common.typ": *
#show: part.with("QSRR RT Prediction Model")

= The study at a glance
The two figures that read the whole study at once; they open the protein-binding part as well.
#study_figures()
#if at(S, "method_overview") != none [
  #fig(S.method_overview, [The same study read on one method: the convex-gradient method beside the method that
    shares its column, its length and its gradient time and differs only in the shape of the gradient. The
    compounds the method reaches on the atlas; every algorithm on the method's own held-out rows against that
    method's five-property baseline; the peak window; within-cluster against leave-one-cluster-out q#super[2]; the
    share of the unmeasured library inside the method's applicability domain; the real q#super[2] against the best
    scrambled-label q#super[2]; and the descriptors that move the predicted apex most on each method.])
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

= Transfer from the protein-binding model

#let scored = T.held_out_error.pairs().map(p => p.at(1).filter(r => r.delta_rmse != none)).flatten()
#let lowered = scored.filter(r => r.delta_rmse < 0).len()

#fig(T.figure, [The two endpoints are fitted separately and share only the cluster design. Each method's model is
  refitted here on its own selected features plus the #T.transferred_features.len() transferred ones (the predicted
  log10 fraction unbound, the eight cluster posteriors and the mixture confidence) and scored on the same held-out
  rows: #lowered of #scored.len() set-method models reach a lower held-out RMSE with them.
  #T.fitted_by_both_models of the LC compounds are also fitted by the protein-binding model, whose fitted value is
  used for them and an out-of-sample prediction for the rest. Nothing either endpoint reports elsewhere in this
  report is refitted.])
