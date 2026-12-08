// Part 3 of the report: everything the two model parts share. The pipeline and the data of the run, the cluster
// design, the correlation of the properties with the endpoints, every clustering strategy scored on both
// endpoints, and each method's own figures in every cluster set.
#import "report_common.typ": *
#show: part.with("Appendix All")

= The pipeline
#pipeline_diagram()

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
      #fig(G.strategies.at(s), [#setname(s) space: the clustering strategies on the same compounds, each with
        the number of clusters its own technique chose, the design marked.])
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

= Every method, every cluster set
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
