# Changelog

All notable changes to pdstools are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Prediction Studio 27.1 API support.
  `infinity.resources.prediction_studio.v27_1` implementation, registered
  as the latest known version in the version-dispatch map. It mirrors the
  26.1 surface but targets the new **PredictionStudio `v5` REST endpoints**
  (all previously `v1`–`v4` PredictionStudio paths are served under `v5`
  in Pega 27.1). Passing `pega_version="27.1"` (or `"27"`) now resolves to
  this implementation.

  Automatic version inference now probes `/v5/settings` first, returning
  `"27.1"` when it exists; older systems fall back to the existing v3 and
  repository probes. Passing `pega_version=` skips probing altogether. Known
  older version strings not explicitly mapped (such as `25.2`) retain the
  previous 26.1 API fallback rather than selecting v5. Known client-side
  unsupported features such as static predictors on the 26.1/27.1
  champion/challenger resource raise
  `PegaFeatureUnavailableError` (importable from `pdstools.infinity`), a
  `NotImplementedError` subtype. The existing 24.1 `upload_model()` stub and
  24.2 static-predictor errors remain unchanged; backend support for upload on
  24.1 has not been verified.
  Prediction and Prediction Studio operations now reuse the 26.1 sync/async
  implementations with version-specific endpoint configuration and resource
  classes. The 27.1 champion/challenger resource inherits 26.1's implementation,
  including replacement-option listing, with v5 endpoints and its own uploaded
  model type; 24.2 retains its distinct polling and approval behavior. Only
  27.1's settings-based repository and model-category parsing differs; adding
  another compatible API version no longer requires copying those implementations.
- `demo_data(spec=...)` generates the datamart, prediction and Interaction
  History views for a caller's own catalog. `pdstools.sample_data` exports
  `SampleSpec` and its records. Channel behaviour is part of the `Channel`
  record instead of tables keyed by the built-in names, a channel is
  identified by name and direction, any channel can have a challenger, and
  planted model defects are `ModelCase` and `SeededCases` records, so
  `stories=()` and `cases=()` give a control world. `DemoData.models` maps
  each `ModelID` to the action and treatment identifiers of the
  specification. The built-in demo data is unchanged.
- Sample data has a Decision Analyzer view and an explanations view of the
  same world, for the built-in catalog and a caller's `SampleSpec`:
  `DecisionAnalyzer.from_mock_data`, `Explanations.from_mock_data`,
  `DemoData.decision_analyzer`, `DemoData.explanations`,
  `DemoData.explanations_of` and `DemoData.explanation_rows`. The decision
  funnel (Explainability Extract v2 shape) has the offers of the Interaction
  History as its output rows; the explanations are of offers a Gradient Boost
  configuration scored and follow the feature importance of the predictor
  binning. `DemoData.write_parquet` writes both, and `SampleSpec` names the
  application and the subject class. The existing views are unchanged.
- `DemoData.outcome_counts`: daily counts per treatment and outcome of the
  sample world in the shape of the aggregated `actuals` table of Customer
  Decision Hub analytics; `DemoData.write_parquet` writes it as
  `actuals.parquet`.
- `DemoData.subject_profiles`: the attributes of the customers of the sample
  world, one row per customer, equal to the values in the explanations, and
  with values for the fields that are no model input (age, gender, opt-ins,
  vulnerability flags, account terms). The built-in specification no longer
  has 28 unused name, address, contact and identity fields;
  `DemoData.write_parquet` writes them as `subject_profiles.parquet`.
  `SampleSpec.subject_ids` generates the sample data for the customers of an
  existing table instead of invented ones.
- `ValueFinder.from_mock_data` and `DemoData.value_finder`: a Value Finder
  view of the sample world, for the customers of the Interaction History.
- `DemoData.score_distribution`: score distributions of the sample
  predictions in the `Data-DM-Distribution` shape of Prediction Studio,
  reconciled with the prediction snapshots; `DemoData.write_parquet` writes
  them too.
- `pdstools.sample_data.uplus_bank_spec()`: a sample specification on the
  channels, issues, groups, actions and treatments of the U+ Bank sample
  application, as a worked example of `demo_data(spec=...)` that gives every
  view. The names are read from `data/sample_catalogs/uplus_bank.json`.
- Sample data stories for a caller's catalog: `Story.volume_multiplier` plants
  a volume outage or surge on a channel and `Story.action_id` restricts a
  story to one action.
- `DemoData.interaction_counts`: daily impressions and positive responses per
  treatment at the world's full channel volumes, an aggregate counterpart of
  the sampled Interaction History.
- What-if: Business Levers in the Decision Analysis Tool: replace levers at
  Issue, Group, or Action level with a -50% to +50% slider centered on the
  selected offers' median recorded lever and compare
  reconstructed Top-N winning-share changes in a delta chart, with independent
  Issue/Group/Action analysis granularity, arbitration-only selected-target
  decision coverage, evaluated decision counts, and elapsed time.
  Reset restores the original levers; 0% replaces them with their median.
  The same simulation is available through
  `DecisionAnalyzer.scoring.lever_simulation()` (#1033).
- Thresholding Analysis shares the same delta comparison, Top-N and analysis
  granularity controls, and timing footer. Global propensity/priority thresholds
  filter offers before re-ranking survivors; notebook users can reproduce this
  with `DecisionAnalyzer.scoring.threshold_simulation()` (#1033).
- Both simulation pages show overall Before/After horizontal stacked distributions
  above the gains/losses chart, with shared scales, all categories, and decision
  counts on hover. Action colors follow the baseline distribution, stay fixed
  across scenarios, and repeat as needed. Notebook users can call
  `DecisionAnalyzer.plot.simulation_distribution()` (#1033).
- Simulation analysis granularity defaults to Group, with explicit choices
  preserved across both pages (#1033).
- AGB category gain and split-share plots support `by_split_type=True`
  for independently normalized All splits, Numeric, and Symbolic rows,
  classified by actual conditions, with per-subset totals on hover.
  Paler subset bars at 60% of the reference height emphasize All splits;
  absent types and models without splits display explanatory notes.
- `ADMTreesModel.plot.splits_by_namespace()` shows the percentage of split
  nodes in each predictor category as a 100% stacked horizontal bar, ordered
  from largest to smallest split share.
- Per-tree reliability-weighted leaf-score spreads and their ensemble mean
  for AGB exports with usable leaf sample counts (#1019).
- AGB `sanity_check()` advisories report the 50% cumulative-gain crossover
  and the leading non-context predictor's gain share, separately from
  heuristic warnings. The AGB Explained notebook marks warnings with a
  red flag icon, distinguishes advisories and predictor warnings with
  information and warning icons, and handles unavailable AUC and response counts.

### Changed

- **Breaking:** pdstools needs Python 3.11.5 or later; support for Python 3.10
  is dropped. On Python 3.10, installers keep selecting the last release that
  supports it.
- The `pdstools` apps listen on `127.0.0.1` by default instead of on all network
  interfaces, because they have no authentication and can read and write files
  on the host. To share an app, or run it in a container, pass
  `--server.address 0.0.0.0` or set `STREAMLIT_SERVER_ADDRESS`.
- Decision Analysis Tool re-ranking treats a zero Value as neutral and keeps
  mandatory-action ordering independent of reconstructed PVCL scores (#1033).
- Business Levers marks all-mandatory selections with ★; Thresholding flags
  all-mandatory populations and explains that thresholds can still filter them.
- The affected Decision Analysis pages share a collapsed explanation of
  prioritization and the app's reconstruction assumptions (#1033).
- Decision Analysis Tool hover tooltips include absolute counts beside
  percentages, and stacked distribution bars show segment and whole-bar
  totals. Colored optionality labels fractional counts as weighted decisions.
  Rank-based win/loss data now retains an additional `Count` column (#1033).
- **Breaking:** Rename `propensity_th` / `priority_th` to
  `propensity_threshold` / `priority_threshold` on
  `DecisionAnalyzer.aggregates.filtered_action_counts()`, and rename
  `propensity_th` to `propensity_threshold` on the offer-quality pie helpers.
  Update keyword callers; positional calls are unchanged (#1033).
- Decision Analysis Tool charts share stable stage/filter-family and categorical
  colors. Outside simulation distributions, the ten most frequent actions retain
  distinct colors, with other actions in gray; Win/Loss bars stay fully opaque and outlined. Optionality
  adds persistent Issue/Group coloring without changing its counts or
  propensity line (#1033).
- Thresholding distribution charts are reusable through
  `DecisionAnalyzer.plot.threshold_distribution()`; existing sliders and
  chart-click selection behavior are unchanged (#1033).
- `ADMTreesModel.from_file`, `from_url`, `from_dict` and `from_datamart_blob`
  now detect encoded AGB scoring-model JSON and decode it, so encoded
  exports load the same way as decoded ones (#1020). Decoding no longer
  modifies the caller's dict. Unsupported encodings, unknown predictor
  indices, out-of-range bins, missing `inputsEncoder` data and models that
  mix encoded and decoded splits now raise a `ValueError` that explains the
  problem.
- `ADMTreesModel.plot.gain_by_namespace()` now shows category gain shares
  as a 100% stacked horizontal bar, with raw signed gains available on hover
  and through `return_df=True`. Categories are ordered by decreasing gain
  share, independently of the split-share plot, with consistent colors.
  Undefined shares display an explanatory note.
- Renamed the pooled AGB leaf-score metric `leaf_score_std` to
  `pooled_leaf_score_std`; update callers to use the new key (#1019).

### Fixed

- Decision Analyzer win/loss analysis uses one definition of winning: the best
  action of the comparison group is in the top `win_rank`. The lists of
  actions a group wins from and loses to, and
  `get_winning_or_losing_interactions`, used "any action ranked below or above
  the group" instead. They included decisions the group did not win, ignored
  the winning rank selected in the app, and disagreed with
  `get_win_loss_counts`. `get_winning_or_losing_interactions` has a new
  `win_rank` argument, 1 by default. The private helpers `_winning_from` and
  `_losing_to` are removed; the latter always returned no rows at rank 1.
- `DecisionAnalyzer` treats NaN scores as missing. Actions that were filtered
  out before arbitration can have NaN instead of null for priority and
  propensity. They counted as prioritized and ranked first, which hid most of
  the influence of the prioritization factors and marked stages without scores
  as having propensities. Sensitivity, win/loss, rank and offer quality results
  change for such data, including `sample_eev2.parquet`.
- Decision Analyzer sampling by a number of interactions (`sample_interactions`,
  `prepare_and_save`, `pdstools da --sample`) keeps exactly that number when the
  data has fewer than about 100,000 interactions. It estimated the total from a
  1% slice, so small data could give a far too small sample or none, and the
  result changed with Polars 2.1. `prepare_and_save` no longer returns the full
  data when the sample turns out smaller than requested.
- `ONNXModel.from_sklearn_pipeline` writes opset 22 models with every
  `skl2onnx` version. With `skl2onnx` 1.21 it wrote opset 26, which
  `onnxruntime` 1.24 and older cannot load, so `validate()` failed.
- `ADMDatamart.predictor_data` keeps its row order from one collect to the next;
  three of its joins had no order guarantee when Polars runs on several threads.
- Decision Analyzer no longer marks missing or non-finite priority values as
  mandatory, preventing false warnings and stars in the default sample.
- Sidebar navigation keeps all available pages visible in standalone tools and
  the unified launcher, replacing the CSS workaround that hid the menu's
  expansion button (#1033).
- AGB tree depth now counts edges from the root, and all gain summaries
  include signed and zero split gains. Gain shares and entropy are
  unavailable when the relevant aggregated gains are negative or their total
  is not positive; individual negative splits are retained (#1022).

- Selected example notebooks accept optional environment variables for custom
  input data while retaining their bundled or generated sample data defaults.

## [5.1.1] — 2026-11-16

### Added

- Documentation examples of the ADM Health Check and Naive Bayes Model Report,
  regenerated from the shared synthetic sample during HTML documentation builds.
- Internal canonical-calendar, per-entity random streams and validated immutable
  catalogs for the shared synthetic sample generator (#999). The catalogs include
  explicit action/treatment baselines, predictor policies, model contexts and
  timed stories.
- `pdstools.demo_data()` returns the datamart, prediction and Interaction
  History views of one seeded synthetic world (#999), built lazily and cached
  per process. `demo_data().write_ds_export(path)` writes the model, predictor
  and prediction views as Pega dataset export zips that the readers, the CLI
  and the app upload flows accept.
- `ADMDatamart.from_mock_data()` builds a datamart from the shared synthetic
  sample world (#999). It has daily snapshots for 864 action-level models in
  seven configurations (Naive Bayes and AGB, including a specialized Web model
  for lending offers), plus the predictor binning of the last snapshot. Use
  `seed`, `end` and `scale` like `Prediction.from_mock_data()`.
- `ImpactAnalyzer.from_mock_data()` aggregates the exposures of
  `IH.from_mock_data()` with matching arguments and a fixed seed and window,
  so the counts reconcile exactly with that Interaction History (#999). The
  five experiment types each hold about 1 percent of customers per month,
  with model control split between two arms; small channels and short windows
  can leave arms sparse. Pass `return_df=True` for the aggregated frame.
- `ADMTreesModel.context_key_counts` counts distinct categorical values
  referenced in tree splits for all standard and configured context keys.
  The AGB Explained notebook uses it to compare model configurations.
- `pdstools.utils.cdh_utils.resolve_trend_interval()` and
  `trend_interval_label()` provide shared date-range-based trend cadence
  selection and display labels.
- `ADMDatamart.aggregates.metric_over_time()` returns the data behind
  `plot.over_time()`: the metric per time interval, or its change per
  interval, including the success rate within each interval.
- `plot.action_trends()` shows the number of actions over time: all and
  used actions as lines, with the new and stopped actions per interval as
  bars above and below zero (#1002). The ADM Health Check "Action Trends"
  section uses it.
- `aggregates.overall_summary(every=...)` has a `Stopped Actions` column: the
  actions whose last use was in the previous period.
- `cdh_utils.InsufficientTrendHistoryError` (a `ValueError`) is raised when
  the snapshot history is too short for a success rate trend.

### Changed

- Shared sample action weights spread response volumes across issues, with
  Sales and Service receiving the largest shares in the main channels.
  The ADM, Interaction History and Impact Analyzer views use the same catalog.
- Synthetic customer predictors now appear among interaction history and
  parameter predictors in Naive Bayes and AGB importance plots.
- The synthetic `Param.CallToActionStyle` predictor is deliberately 100% missing
  and inactive, while `Param.CreativeFormat` has some missing values, illustrating
  data-quality issues in the ADM Health Check.
- `ADMDatamart.plot.tree_map(relative_color=True)` can compare response or
  positive counts against the largest sibling. The Health Check response
  overview uses this scale, while hover details retain actual totals.
- `Prediction.from_mock_data()` now samples the shared synthetic world (#999):
  five standard predictions (Web, Mobile, E-mail, Call Center and the
  multi-channel `PredictActionPropensity`) in the real snapshot shape, with
  Daily AUC rows plus Test, Control and NBA rows. New keyword arguments
  `seed`, `end` and `scale`; `days` must be at least 56. By default the window
  ends on the most recent completed Sunday; pass `end="canonical"` for fixed
  dates. The Call Center prediction is deliberately invalid (tiny model-control
  arms), so `is_valid` is `False` for the default mock.

- `IH.from_mock_data()` now samples the shared synthetic world (#999): Web,
  Mobile, Email and a small Call Center, with one exposure per offered
  action and Impact Analyzer control groups in `MktValue`, `MktType` and
  `ModelControlGroup`. New columns include `ExposureID`, `SubjectID`,
  `Treatment`, `ModelPropensity` and `Value`; `BasePropensity` is gone.
  Email uses Pending, Opened and Accepted outcomes; Call Center uses Pending
  and Accepted. `outcome_labels_used` declares the labels per channel. The
  defaults are now `days=182` and `seed=42`, so the data is deterministic;
  pass `seed=None` for a random world. New keyword arguments `end` and `scale`
  behave as in `Prediction.from_mock_data()`. Experiment assignments follow
  actual calendar months, so changing `end` can also change IH decisions and
  Impact Analyzer aggregates.
- `IH.get_sequences()` orders each customer's interactions by `OutcomeTime`
  instead of relying on the input row order.

- ADM Health Check trend plots now use date-range-based daily, weekly, or
  monthly intervals. Success rate and response counts show per-interval
  changes, while performance (AUC) uses the latest value in each interval.
- `plot.over_time()` now applies `every` to all metrics, cumulative or not,
  with the same meaning as in Polars `group_by_dynamic`: each model's last
  snapshot per interval is used and `SnapshotTime` is the interval start.
  Before, `every` was ignored for cumulative trends. `cumulative=False`
  changes of count metrics are now calculated per model before summing, so
  models missing from a snapshot no longer cause negative changes.
- `plot.over_time()` y-axes: cumulative performance uses a fixed 50–100
  range, and success rates start at zero; other metrics keep Plotly's
  automatic range. `add_metric_limit_lines()` (also used by
  `bubble_chart(show_metric_limits=True)`) adds subtle background bands for
  the threshold ranges.
- The legacy CDH sample archives retained for compatibility span 18 days
  (October 13–30, 2026), with aligned model and predictor snapshot times.
  Most actions receive responses every day, so the daily number of used
  actions stays above the Health Check minimum.
- **Breaking:** `Analysis.health_check_maturity_overview()` now returns
  `"Number of Action/Treatment Records"` instead of `"Number of Models"`,
  and its category labels describe action/treatment records. Update callers
  that select the previous column name.

### Changed

- Restored `pdstools.cdh_sample()` and `pdstools.datasets.cdh_sample()` as
  legacy loaders for the historical ADM archives. New reports and notebooks
  use `pdstools.demo_data()` instead. `demo_data(source="snapshot")` loads the
  versioned Pega-format ADM, Prediction Studio and Interaction History zips;
  the Health Check app uses this snapshot while reports and notebooks generate
  data on demand.

### Fixed

- ADM treemap hover details now show correct totals and response-weighted
  metrics at every hierarchy level, including the 50–100 performance scale,
  and display compact rounded response and positive counts.
- AGB configuration-summary rows (#667) are now also removed when model data
  is loaded with `ADMDatamart.from_ds_export()`. `read_ds_export()` no longer
  fills null `Channel`, `Direction`, `Issue`, `Group` and `Name` values with
  "Unknown", because that hid the summary rows from the filter. `ADMDatamart`
  validation now fills them with "Unknown" after the filter, on every load
  path, including `Channel` and `Direction` columns that are missing from the
  data, so data without channels no longer shows empty channel trends and
  summaries. Other readers (IH, Prediction, Impact Analyzer, Value Finder,
  Decision Analyzer) now get those columns as they are in the file.
- AGB predictor importance (`ADMDatamart.aggregates.predictor_importance`,
  `unused_agb_predictors` and the ADM Health Check) now reports the global
  importance per configuration that the platform stores in the configuration
  summary model. Before, it averaged the action-level importances, where the
  context keys are constant and therefore show zero importance (#986). The
  summary model's predictor rows are dropped from `predictor_data`, like the
  summary model itself (#667).
- The ADM context keys (`pyChannel`, `pyDirection`, `pyIssue`, `pyGroup`,
  `pyName`, `pyTreatment`) get their own "Context Keys" predictor category
  instead of "Primary" in `default_predictor_categorization`, ADM plots and
  AGB tree plots (which called it "Model context").
- ADM Health Check "Predictor Performance across Actions" and "Missing values"
  sections now cover Naive Bayes models only, and their headers say so. AGB
  predictors have no individual performance (the heatmap filled them in as
  0.5) and no missing-value bins.
- `ADMDatamart.plot.predictor_performance_heatmap` now shows AUC on the Pega
  50-100 scale (`return_df` still returns 0-1 values), and the Health Check
  heatmap title no longer overlaps the plot.
- ADM Health Check ranks AGB predictors separately per model configuration,
  channel and direction instead of pooling all configurations. Reports with
  more than ten configuration groups fall back to channel/direction and
  modelling technique, matching the Naive Bayes section. Both techniques use
  consistent chart titles naming the actual configuration or identifying
  configurations combined within the displayed channel/direction and technique.
  The Naive Bayes importance section now ignores AGB-only configurations, so
  they no longer trigger its fallback or appear as empty facets.
- The ADM Health Check "Global Predictor Overview" section is renamed to
  "Poor Predictors Globally". Its poor-predictor table now covers Naive Bayes
  models only, because AGB predictors report a performance of 0 (they have no
  univariate AUC), which pulled averages below 50. A new table lists AGB
  predictors that have zero importance in every trained AGB model, with the
  min/max response counts of those models. The section
  now has AGB and Naive Bayes subsections; the former "Number of Active and
  Inactive Predictors" section moves under Naive Bayes and counts Naive Bayes
  models only.
- The same applies to the remaining univariate-AUC summaries: the Health Check
  predictor category performance plot, and the poor-predictor finding and
  "Naive Bayes Predictor Categories" table of the Markdown summary
  (`ADMDatamart.analysis`). The predictor count there still includes AGB.
- Decision Analysis Tool: `--data-path` and file upload now read ZIP archives containing nested Parquet ZIP files.
- `read_data` (and therefore `DecisionAnalyzer` constructors) now reads Pega Action Analysis ZIP exports, whose inner `.zip` chunks are gzipped NDJSON.

## [5.1.0] — 2026-10-09

### Added

- Polars 2 is now supported; the dependency cap is `polars<3`
  ([#961](https://github.com/pegasystems/pega-datascientist-tools/pull/961)).
- Distribution plots in the Decision Analysis Tool and Value Finder take a
  `max_points_per_group` argument (default 250, `None` for no cap). It
  draws a quantile-stratified sample per group so charts and exported HTML
  stay small; the underlying data and all calculations stay complete. This
  applies to `prio_factor_boxplots`, `plot_priority_component_distribution`,
  `plot_component_overview`, `rank_boxplot`,
  `create_parameter_distribution_boxplots` and the Value Finder
  `propensity_distribution` and `propensity_threshold`. The reusable
  helper is public as `pdstools.utils.plot_utils.downsample_distribution`
  ([#966](https://github.com/pegasystems/pega-datascientist-tools/pull/966)).

- ADM Model Reports now show AUC confidence intervals (DeLong-style,
  grouped by bin) for the model and for each predictor's univariate AUC,
  including "safe" bounds reflected onto Pega's 0.5–1.0 AUC scale.
  `model_reports()` takes a `confidence_level` (default `0.95`). The
  underlying helpers are public in
  `cdh_utils`: `auc_ci_from_bincounts`, `auc_variance_delong_grouped`,
  `weighted_auc_ci_from_estimates`, `safe_range_interval` and
  `validate_confidence_level`. Model Reports also show the pdstools version
  and link to the documentation that matches it
  ([#921](https://github.com/pegasystems/pega-datascientist-tools/pull/921),
  [#937](https://github.com/pegasystems/pega-datascientist-tools/pull/937)).
- `ADMDatamart.active_ranges()` returns active-range AUC confidence interval
  columns (`AUC_ActiveRange_CI_Lower` / `_Upper`, the safe bounds, variance
  and estimate) alongside the full-range and active-range AUC
  ([#921](https://github.com/pegasystems/pega-datascientist-tools/pull/921)).
- `ADMTreesModel.predictor_diagnostics()` summarises each AGB predictor's
  split count, gain and encoder-bin usage, and flags high-cardinality or
  numeric-looking symbolic predictors
  ([#940](https://github.com/pegasystems/pega-datascientist-tools/pull/940)).
- Decision Analysis Tool: exclusion-rate analysis — the fraction of an
  interaction's remaining actions lost between two pipeline stages — via
  `aggregates.get_exclusion_rate_data()` and
  `plot.exclusion_rate_distribution()`, shown on the Optionality Analysis
  page with an optional propensity axis
  ([#943](https://github.com/pegasystems/pega-datascientist-tools/pull/943)).
- The metric limits add `ActiveTreatmentCount`
  ([#944](https://github.com/pegasystems/pega-datascientist-tools/pull/944)).

### Changed

- `ADMDatamart.active_ranges()` now derives AGB ranges from occupied
  classifier bins instead of Naive Bayes log odds, and reports one
  configuration-pooled conditional DeLong interval for segments sharing the
  same fitted ensemble. The result explicitly identifies its confidence
  interval scope and exclusion of model-fit uncertainty
  ([#947](https://github.com/pegasystems/pega-datascientist-tools/pull/947),
  [#948](https://github.com/pegasystems/pega-datascientist-tools/pull/948)).
- `active_ranges()` computes its AUC and confidence intervals with native
  Polars expressions instead of grouped Python UDFs, which was 2× faster or
  more in benchmarks
  ([#934](https://github.com/pegasystems/pega-datascientist-tools/pull/934)).
- **Breaking:** metric limits renamed to follow naming conventions, so
  code that looks them up by name (for example
  `MetricLimits.best_practice_min("AverageGroupsPerIssue")`) must use the
  new names. `AverageGroupsPerIssue` is now `GroupsPerIssueAverage` and
  `AverageTreatmentsPerChannelPerAction` is now
  `TreatmentsPerChannelPerActionAverage`. Treatment-count limits now match
  the documented Pega Cloud service limits
  ([#860](https://github.com/pegasystems/pega-datascientist-tools/pull/860),
  [#944](https://github.com/pegasystems/pega-datascientist-tools/pull/944)).
- Decision Analysis Tool plots no longer use a point cap derived from the
  loaded sample size; sampling is controlled by `max_points_per_group`
  (see above). The Win/Loss page only shows blocking warnings, not
  sampling notices
  ([#966](https://github.com/pegasystems/pega-datascientist-tools/pull/966)).
- Requires `plotly>=6.7`; the `healthcheck` extra now also installs
  `packaging`
  ([#921](https://github.com/pegasystems/pega-datascientist-tools/pull/921),
  [#933](https://github.com/pegasystems/pega-datascientist-tools/pull/933)).

### Fixed

- Health Check retains all channels when excluding those with insufficient
  feedback would remove every channel, and shows a prominent insufficient-feedback
  finding before the first chart.
- AGB active ranges no longer double-count malformed classifier-bin rows
  that differ only by `BinIndex`, which skewed AGB AUC and its confidence
  interval
  ([#947](https://github.com/pegasystems/pega-datascientist-tools/pull/947)).
- Health Check configuration and model summaries accept filters that match
  no models; the bubble chart and treemap show an explanatory empty figure
  instead of failing
  ([#959](https://github.com/pegasystems/pega-datascientist-tools/pull/959)).
- Health Check: the action trend chart no longer fails on a duplicate
  `Actions` column with multiple snapshots, and downloadable error logs are
  written as UTF-8 on Windows
  ([#956](https://github.com/pegasystems/pega-datascientist-tools/pull/956)).
- Health Check: the predictor-count-per-category totals no longer fail when
  a configuration has no predictor categories
  ([#921](https://github.com/pegasystems/pega-datascientist-tools/pull/921)).
- Global Explanations reports YAML-escape context values before writing them
  into Quarto front matter and restrict generated file names to safe
  characters
  ([#945](https://github.com/pegasystems/pega-datascientist-tools/pull/945)).
- Fixed the stale link to the Pega documentation on exporting ADM data
  ([#954](https://github.com/pegasystems/pega-datascientist-tools/pull/954)).

## [5.0.0] — 2026-08-04

Major release. **Breaking changes** — see
[`docs/migration-v4-to-v5.md`](docs/migration-v4-to-v5.md) for the upgrade
guide.

### Highlights

- **Four Streamlit apps, one launcher.** pdstools now ships four
  end-to-end apps reachable from a single tile-based landing page
  (`pdstools all`), with a shared sidebar and About section:
  - **ADM Health Check** — the long-standing report builder, now
    with a richer programmatic findings namespace (`dm.analysis`).
  - **Decision Analysis Tool** — substantially refactored and more
    versatile (see below).
  - **Impact Analyzer** — **new in v5** (see below).
  - **Topic Data Quality** — **new in v5**: an NLP-focused app for
    inspecting topic data — text quality, duplicates, adequacy,
    tightness, outliers and confused samples, plus UMAP / TF-IDF
    similarity visualisations and a single "health score" summary.
- **New Markdown ADM Health Check.** Alongside the existing Quarto
  report, `dm.generate.health_check_markdown(...)` now produces a
  compact, Quarto-free Markdown digest of the same findings — ideal
  for piping into an LLM agent, posting in a chat, or embedding in
  another report. The Quarto output (HTML/PDF) remains the polished
  artefact for humans; the Markdown version is the agent-friendly
  counterpart.
- **Impact Analyzer is new.** The app reads **Pega Scenario Planner Actuals**, and lets you
  define the **outcome labels** in the UI so they match the customer
  implementation. Every metric card now carries an explicit
  **formula** expander — engagement lift, accept-rate lift, standard
  errors, confidence intervals (95 % two-sided / 97.5 % one-sided),
  EWMA trend bands — so the math behind every number is visible
  inline. New Channel Performance and Click-Through Rates pages
  (Control Fraction heatmap, CTR trend) replace the old Drill Down
  view.
- **Decision Analysis Tool refactor + Single Decision page.** The
  `DecisionAnalyzer` class is now a namespace facade
  (`da.aggregates.*` / `da.scoring.*`) matching the `ADMDatamart`
  pattern. The app gains a new **Single Decision** debugging page
  that walks through one decision's full pipeline — every action ×
  every stage — showing how many actions passed, how many were
  filtered, and which components did the filtering, so individual
  decisions can be explained end-to-end. Auto-detection of mandatory
  actions (priority ≥ 5M) is on by default and shown in the
  win/loss and Global Sensitivity views. The app now routes through
  `st.navigation()`, hides data-dependent pages until data is
  uploaded, and uses a global category→colour map so legends stay
  consistent across plots.
- **Prediction Studio Python client is now Pydantic-backed.** Models,
  predictions, model instances and notifications all have
  schema-locked data models; `return_df=True` paths emit consistent
  Polars frames even for empty / all-null payloads; the v26.1
  model-instances endpoint is wrapped; and the data models are
  re-exported from `pdstools.infinity` for direct validation /
  schema introspection.
- **New "AGB Explained" notebook.** A bundled walkthrough of Pega's
  Adaptive Gradient Boosting algorithm, end-to-end and grounded in
  the official Pega whitepaper terminology:
  1. how a single decision tree works — nodes, splits, and the
     XGBoost-style gradient split-gain formula with ADWIN-driven
     pruning;
  2. how trees combine into an additive ensemble, with cold-start /
     warm-start behaviour and per-tree gain decay;
  3. tracing a single customer through every tree to reproduce the
     final propensity by hand;
  4. feature importance by total split gain — including
     Predictor-Group breakdowns (Context Keys, IH, Customer,
     External Models), early-vs-late-refiner analysis, and a
     feature role map (depth × coverage × gain);
  5. a model-health diagnostic section aligned with SOP-ADM009 —
     splits-per-tree, saturation, "not developing" signals;
  6. AUC and calibration — PAVA isotonic mapping, test-then-train
     validation, and the pooled-vs-weighted-average AUC distinction.

  New `ADMTreesModel` plots (`gain_per_tree`,
  `cumulative_gain_share`, `training_stream_timeline`,
  `inter_tree_gaps`, `gain_decay_dual_lens`, `early_vs_late_gain`,
  `feature_role_map`, …) back the notebook, and pdstools now ships
  a **bundled local AGB sample** so the notebook runs without
  network access.
- **Other notables.** Python 3.14 support; `ADMDatamart.from_s3`,
  `Prediction.from_s3` / `from_dataflow_export`, and `IH.from_s3`
  are now real implementations (were no-op / `NotImplementedError`
  stubs); `pdstools doctor` and `pdstools list` CLI commands.

See sections below for the full per-area detail.

### Added

- Python 3.14 support (#416). CI now runs against 3.10–3.14.
- Prediction Studio now has a Pydantic-backed data layer for models,
  predictions, model instances, and notifications. `return_df=True`
  paths now emit schema-locked Polars frames even for empty / all-null
  payloads, and the v26.1 model-instances endpoint is wrapped in the
  Python client. The data models are also re-exported from
  `pdstools.infinity` for direct validation / schema introspection
  (#825).
- `ADMDatamart.from_s3` is now implemented (was a no-op stub). Downloads
  model + predictor data from S3 to a temporary directory and delegates
  to `from_ds_export`. `boto3` is gated via `MissingDependenciesException`
  and lives in the existing `pega_io` extras group (#702).
- `ADMDatamart.plot.over_time` (and aggregates equivalent) now accepts a
  list of column names for `by`, in addition to the existing single-string
  form — enables grouping by Channel × Direction etc. in Health Check /
  Model Reports (#700).
- `ImpactAnalyzer.from_excel` classmethod reads the **Pega Infinity Impact
  Analyzer Excel export** (`Data` sheet from the Scenario Planner
  *Actuals* download). Rows are exploded into the long IA format
  (`from_vbd`-style) with NBA test traffic deduplicated across
  NBA-vs-X experiments; date / number parsing is locale-tolerant.
  The Streamlit app and `--data-path` CLI flag accept `.xlsx` uploads
  with auto-detection.
- `pega_io.read_data` now recognises `.xlsx` / `.xls` and owns the
  `fastexcel` optional-dependency shim.
- `Prediction.from_s3(bucket, key, *, region=None, ...)` is now
  implemented (was a no-op stub). Mirrors `ADMDatamart.from_s3` for the
  single-file case; `boto3` is gated via `MissingDependenciesException`
  on the existing `pega_io` extras group.
- `Prediction.from_dataflow_export(prediction_data_files, *, query=None,
  ...)` is now implemented (was a no-op stub). Mirrors
  `ADMDatamart.from_dataflow_export`; thin wrapper around
  `pega_io.read_dataflow_output`.
- `IH.from_s3(bucket, key, *, region=None, ...)` is now implemented
  (previously raised `NotImplementedError`). Mirrors the single-file
  flavour of `ADMDatamart.from_s3`.
- Decision Analyzer auto-detects mandatory actions (priority ≥ 5M) when
  no `mandatory_expr` is passed, and flags them visually in the global
  win/loss distribution pie and on the Global Sensitivity page (#698).
- `ADMDatamart.analysis` adds a programmatic ADM health-check findings
  namespace, reusable preaggregates, and direct Markdown report
  generation via `dm.generate.health_check_markdown(...)` / the thin
  file-writing `health_check_agent(...)` wrapper (#848).
- Health Check `--full-embed` / `--no-full-embed` CLI flag, propagated to
  the Streamlit Reports page as a new "Embed JS/CSS for offline viewing"
  toggle in the Advanced expander. Defaults preserve the previous
  behaviour (#688).
- The CLI now also exposes `pdstools doctor`, `pdstools list`, a unified
  `launcher` app (`pdstools all`), and the Topic Data Quality app
  (`pdstools data_quality` / `dq`).
- `pdstools.valuefinder.__init__` now re-exports `ValueFinder` (was empty).
- `CHANGELOG.md` (this file).
- `docs/migration-v4-to-v5.md`.
- `ADMTreesModel` gains training-timeline / gain-analysis plots backed by
  per-node `sampleCount` data, and pdstools now ships a bundled local AGB
  sample export plus the new **AGB Explained** notebook instead of relying
  on a remote sample URL (#833).
- AppTest-based smoke tests for all four Streamlit apps under
  `python/tests/streamlit_apps/` — covers Decision Analyzer (Home + 10
  sub-pages), Health Check (Home + 3 sub-pages), Impact Analyzer
  (Home + 3 sub-pages) and Topic NLP Data Quality (Home + state
  transitions). Uses seeded fixtures so pages render the populated
  branch, not the upload-prompt branch.
- AppTest state-transition coverage for Streamlit widgets: Decision
  Analyzer threshold sliders and arbitration scope selector, plus Health
  Check report generation and dataframe filter widgets (#823).
- Unit tests for `cdh_utils.get_latest_pdstools_version` covering the
  happy path, network failure and malformed-response paths.
- Added a programmatic Health Check import API for model, predictor, and
  prediction sources, including configurable delimited-text, Excel, timestamp,
  and missing-field repair options.
- `pega_io.read_data` now supports TSV/TXT inputs, reader option forwarding,
  and in-memory Excel uploads.
- `explanations.Schema` narrows and casts the aggregated parquet files on
  read, so downstream aggregations see stable dtypes.
- `ADMTreesModel.sanity_check()` flags underdeveloped or suspicious AGB
  exports, so a model that never grew past stumps is caught before its
  statistics are read as meaningful.

### Changed

- **`Explanations.__init__` no longer loads explanation data.** The
  explanations API now expects pre-aggregated parquet files loaded through
  `Explanations.from_aggregates(...)`. The
  constructor now takes only configuration (`model_name`, `from_date`,
  `to_date`) and performs no I/O — matching the pure-`__init__` pattern
  used by `ADMDatamart`, `IH`, `Prediction`, and other analyzer classes.
  All aggregate path-keyword arguments are now keyword-only on the classmethod.
  **Migration:**
  `Explanations(data_folder="...", model_name="...", from_date=..., to_date=...)`
  → `Explanations.from_aggregates(data_folder="...", model_name="...", from_date=..., to_date=...)`.
  Raw single-file / remote-URL aggregation has been removed from this API;
  provide `BY_CONTEXT.parquet` and `OVERVIEW.parquet` in the aggregate folder.
  Quarto report templates that previously did
  `Explanations(root_dir="...")` followed by manual
  `aggregate.data_folderpath = "..."` should use explicit path configuration
  on `Explanations` (`from_aggregates(root_dir=..., data_folder=...)`).
- **BREAKING:** `IH.from_ds_export`'s `query` parameter is now
  keyword-only. Update positional callers to
  `IH.from_ds_export(path, query=...)`.
- `DecisionAnalyzer` reorganised into a namespace facade (matching the
  `ADMDatamart` pattern): 16 aggregation methods moved to
  `da.aggregates.*` and 12 scoring / ranking / lever methods moved to
  `da.scoring.*`. Data-loading classmethods, properties and lifecycle
  helpers stay on the top-level class. See
  [`docs/migration-v4-to-v5.md`](docs/migration-v4-to-v5.md#namespace-reorganisation)
  for the complete before/after table.
- `DecisionAnalyzer.__init__` keyword arguments are now keyword-only
  (`level`, `sample_size`, `mandatory_expr`, `additional_columns`,
  `num_samples`). Positional usage now raises `TypeError`.
- `DecisionAnalyzer.from_explainability_extract` /
  `from_decision_analyzer` now have explicit keyword-only parameters
  instead of `**kwargs`, matching `__init__`.
- `DecisionAnalyzer.get_available_fields_for_filtering` parameter
  renamed `categoricalOnly` → `categorical_only` (now keyword-only).
- `DecisionAnalyzer.cleanup_raw_data` made private:
  `_cleanup_raw_data`. It was always called internally from `__init__`.
- Decision Analyzer plot helpers: renamed `propensityTH` / `priorityTH`
  keyword arguments to `propensity_th` / `priority_th` on
  `DecisionAnalyzer.get_offer_quality`,
  `pdstools.decision_analyzer.plots.offer_quality_piecharts`, and
  `pdstools.decision_analyzer.plots.offer_quality_single_pie`. See the
  migration guide for before/after examples.
- `pdstools.decision_analyzer.plots` is now a package (split into private
  topical submodules `_sensitivity`, `_winloss`, `_optionality`,
  `_funnel`, `_distribution`, `_components`, `_trend`, `_offer_quality`).
  The public surface (`Plot` class, free helper functions) is unchanged
  apart from the `propensityTH` / `priorityTH` rename above.
- Decision Analyzer app routes through programmatic `st.navigation()`
  instead of Streamlit's auto-discovered `pages/` directory. Pages that
  require loaded data (Overview, Action Distribution, Action Funnel,
  Global Sensitivity, Win/Loss, Optionality, Offer Quality, Thresholding,
  Arbitration Distribution, Single Decision) are hidden from the sidebar
  until data is uploaded — the Home page lists them as "Upload data above
  to unlock these analysis pages" so users still know what's available.
  Hidden pages remain reachable by URL; existing `ensure_data()` guards
  apply unchanged. `standard_page_config()` is now idempotent so per-page
  `st.set_page_config` calls don't conflict with the entry-script call.
- Decision Analyzer Streamlit pages: converted bare
  `from da_streamlit_utils import ...` imports to absolute
  `from pdstools.app.decision_analyzer.da_streamlit_utils import ...`,
  matching the Health Check and Impact Analyzer apps. This removes the
  dependency on `streamlit run`'s `sys.path` mutation and unblocks
  testing DA pages with `streamlit.testing.v1.AppTest` (#724).
- Streamlit apps audited and aligned with `AGENTS.md` "Streamlit apps"
  rules: every page now calls `standard_page_config(...)` before any other
  Streamlit output (Decision Analyzer pages 2–10 + both Health Check
  sub-pages were missing it). Removed deprecated `use_container_width=True`
  / `width="stretch"` arguments (now Streamlit defaults). The single
  remaining `components.html` usage (Decision Analyzer "Single Decision"
  tree-grid) is now documented as the only place without a Streamlit-native
  alternative.
- `Reports.excel_report` `predictor_binning` is now keyword-only. Any
  `print()` calls inside the Reports class have been replaced with
  `logging` — redirect the `pdstools.adm.Reports` logger if you relied
  on stdout output.
- `S3Data` renamed for snake_case compliance: constructor param
  `bucketName` → `bucket_name`; methods `getS3Files` → `get_files`,
  `getDatamartData` → `get_datamart_data`, `get_ADMDatamart` →
  `get_adm_datamart`. The `datamart_folder` parameter is now
  keyword-only on both methods. `DATAMART_TABLE_PREFIXES` is now a
  module-level dict for user extension.
- `pdstools.pega_io.read_ds_export` no longer accepts arbitrary
  `**reading_opts`. Only `infer_schema_length`, `separator`, and
  `ignore_errors` are supported, all keyword-only.
- `pdstools.pega_io.read_multi_zip` parameters `add_original_file_name`
  and `verbose` are now keyword-only. Dead `zip_type` parameter removed
  (only gzip was ever implemented).
- `pdstools.pega_io.read_dataflow_output` dead `extension` and
  `compression` parameters removed (only the defaults were ever
  implemented). `ADMDatamart.from_dataflow_export` and
  `ValueFinder.from_dataflow_export` drop the matching pass-through
  kwargs.
- `pdstools.pega_io.get_latest_file` now raises `ValueError` when
  passed an unknown `target` instead of returning the string sentinel
  `"Target not found"`. Returning `None` still signals "no matching
  file present in the directory".
- `Anonymization` constructor: default `temporary_path` is now `None`
  (lazily creates a fresh `tempfile.mkdtemp` directory on first use)
  instead of the hard-coded `/tmp/anonymisation`. No directory is
  created at construction time. Parameter
  `skip_columns_with_prefix` accepts a tuple too.
- `Anonymization.min_max` parameter `range` renamed to `value_range`
  (shadowed the builtin).
- Internal split of
  `pdstools.infinity.resources.prediction_studio.v24_2.prediction` and
  `prediction_studio` into multi-module packages. Public imports unchanged
  (#732, #735 also splits `champion_challenger`).
- `Infinity(...)` / `AsyncInfinity(...)` now require keyword-only
  `base_url` and `auth` (plus optional `application_name`, `verify`,
  `pega_version`, `timeout`). The catch-all `*args, **kwargs` signature
  is gone; unknown kwargs are rejected. Direct `Infinity()` with no args
  now raises `TypeError` instead of `RuntimeError`. The
  `from_basic_auth` / `from_client_credentials` /
  `from_client_id_and_secret` classmethods are unchanged (#714).
- Explanations: `sort_by`, `display_by`, `descending`, `missing`,
  `remaining`, `include_numeric_single_bin` are now explicit keyword-only
  parameters with literal defaults across
  `Plots.plot_contributions_for_overall`,
  `Plots.plot_contributions_by_context`,
  `Aggregate.get_predictor_contributions`,
  `Aggregate.get_predictor_value_contributions`, and `Reports.generate`.
  New `SortBy` / `DisplayBy` `Literal` type aliases (#714).
- Explanations now validates raw input parquet schemas up front in
  `Preprocess.generate` and raises a descriptive `ValueError` for
  malformed / partially-written files instead of surfacing as a cryptic
  DuckDB SQL error mid-aggregation. New `pdstools.explanations.Schema`
  module (#741).
- `pdstools.adm.Reports` shared options (`title`, `subtitle`,
  `disclaimer`, `output_dir`, `output_type`, `qmd_file`, `full_embed`,
  `keep_temp_files`) are now passed via `**options: Unpack[ReportOptions]`
  (PEP 692 `TypedDict`). Existing keyword call sites
  (`dm.generate.health_check(title=..., output_type='pdf')`) continue to
  work unchanged and now get IDE autocomplete + static type checking.
  Unknown option keys raise `TypeError` (#653).
- `verbose=` parameters that only gated internal noise (subprocess
  output, schema warnings, decoded values, raw `os.listdir`) have been
  dropped on `cdh_utils._apply_schema_types`,
  `report_utils.{get_quarto_with_version, get_pandoc_with_version, run_quarto}`,
  `Reports.{model_reports, health_check}`,
  `pega_io.File.{read_ds_export, read_zipped_file, get_latest_file}`,
  `ADMTrees.{get_agb_models, __new__, get_multi_trees}` and the inner
  `_decode_trees` helpers. Such output now goes through
  `logger.debug` / `logger.info`. The `verbose=` parameter is preserved
  on call sites that drive genuine user-facing progress (S3,
  `read_multi_zip`, `Anonymization`). `Reports.health_check` no longer
  couples `verbose` to cache / error-reporting paths (#647).
- Impact Analyzer Streamlit app: restructured pages into **Channel
  Performance** (was *Overall Summary*) and **Details** (was *Channels*).
  Both pages share a single sidebar **Channel / Direction** filter. The
  Details page is now a flat per-experiment metrics table; previous
  per-channel visuals (lift bar chart, response-rate heatmap, impression
  redistribution) were removed pending a redesign.
- `BinAggregator` constructor parameter renamed `dm=` → `datamart=`,
  matching every other sub-namespace on `ADMDatamart`. No deprecated
  alias — the class is always constructed via
  `ADMDatamart.bin_aggregator` (#675).
- `pdstools.infinity.internal._base_client._infer_version` now logs
  warnings via the module logger (with `exc_info`) instead of `print()`
  (#736).
- `_infer_version` now returns `"26"` (the latest version) for any Pega
  `'25`+ system instead of `"25"`. Both v25 and v26 resource classes
  share the same API surface, so the latest version is always a safe
  default. Users who need the v25 resource explicitly can still pass
  `pega_version="25"` to `Infinity()` / `AsyncInfinity()`.
- Optional-dependency handling tightened: `MissingDependenciesException`
  is now raised consistently across pdstools instead of bare
  `ImportError`s, and the Quarto `standalone` flag is now wired through
  to report generation (#639, closes #436).
- Reorganised `python/tests/` into per-module subfolders mirroring
  `python/pdstools/` (`adm/`, `decision_analyzer/`, `impact_analyzer/`,
  `infinity/`, `pega_io/`, `ih/`, `valuefinder/`, `healthcheck/`,
  `explanations/`, `utils/`). Test paths in CI invocations have been
  updated; `--ignore=` flag values have changed (e.g.
  `python/tests/test_healthcheck.py` →
  `python/tests/healthcheck/test_healthcheck.py`).
- **Breaking (explanations):** the module now follows the same conventions
  as `ADMDatamart` — `Explanations.aggregate` is now `aggregates`, the
  `Aggregate` class is `Aggregates`, `get_` prefixes are dropped from
  accessors, and `plot.plot_contributions_*` becomes
  `plot.contributions_overall` / `plot.contributions_by_context`. See
  [`docs/migration-v4-to-v5.md`](docs/migration-v4-to-v5.md).
- **Breaking (explanations):** `Explanations.__init__` is now pure
  configuration and accepts the two already-scanned `LazyFrame`s; all file
  reading moved into `from_aggregates`, which raises `FileNotFoundError`
  immediately for a missing or empty folder. The frames are plain attributes
  on the parent (`Explanations.overall` / `.contextual`), matching
  `ADMDatamart.model_data` / `.predictor_data`, and are no longer reachable
  via the `aggregates` namespace.
- **Breaking (explanations):** `from_aggregates` now mirrors
  `ADMDatamart.from_ds_export` — `from_aggregates(overall_filename,
  contextual_filename, base_path)` replaces `data_folder` / `root_dir` /
  the mutable `Aggregates.data_pattern` hook. A full path in either filename
  ignores `base_path`. The implicit `.tmp/aggregated_data` default is gone;
  `base_path` defaults to `"."`.
- **Breaking (explanations):** `root_dir` is removed from `Explanations`; the
  report output folder is now `report.generate(output_dir=...)`, defaulting to
  `".tmp/reports"`. `Reports` no longer stores `report_folderpath`,
  `report_output_dir`, `aggregate_folder` or `params_file`.
- **Breaking (explanations):** `Explanations` no longer has a
  `data_folderpath`. It holds only LazyFrames, so the aggregates may live
  anywhere polars can read from — including an `http(s)://` URL via
  `from_aggregates(base_path=...)`. The report pipeline now materialises the
  frames into its own working directory (`<output_dir>/data/`) with the new
  `Explanations.save_data()`, mirroring `ADMDatamart.save_data`, instead of
  writing `unique_contexts.json` and `batches/` back into the source folder.
  `ContextOperations.create_unique_contexts_file()` and
  `create_batch_parquet_files()` are merged into a single
  `write_batches(target_dir)` that produces both artifacts from one batch
  assignment, streaming to disk via `sink_parquet(pl.PartitionBy(...))` so the
  contextual frame is never collected. The `unique_contexts_file` property is
  removed.
- Added `pdstools.sample_explanations()`, a sample set of pre-aggregated AGB
  global explanations, alongside the existing `cdh_sample()` /
  `sample_value_finder()` datasets.
- `pega_io.scan_parquet_path` accepts `http(s)://` URLs; the new
  `pega_io.is_url` helper exempts them from the local-existence check.
- Explanations: `_set_date_range` (four sequential `if`s that assigned to
  `self`, plus an unused `days` knob) is now a pure
  `_resolve_date_range` returning `tuple[datetime, datetime]`. The dates are
  never `None`, so the unreachable `if from_date and to_date` guard in the
  report pipeline is gone.
- ADM and Global Explanations Quarto reports now explicitly set Plotly's
  renderer for CDN-backed vs fully embedded HTML output. Global Explanations
  report generation also accepts ``full_embed`` while preserving CDN output as
  the programmatic default.
- ADM Health Check app data import now shows upload controls immediately,
  keeps file paths as an optional fallback, and uses the new import API for
  advanced parsing and processed parquet cache output.
- ADM Health Check prediction imports now infer the full schema for Prediction
  Table exports so late-arriving prediction fields are recognized, and report,
  Excel, and individual model-report generation default to the import ``HC``
  folder when processed parquet output was kept.
- AGB plots now use the ADM `PredictorCategory` terminology and default
  colours, matching the rest of the ADM tooling, and lay out long labels and
  horizontal category charts more readably.
- AGB weighted AUC and coverage are documented more explicitly, including the
  caveats on interpreting them.

### Removed

- `ADMTrees(...)` polymorphic factory shim. Use `ADMTreesModel.from_file`,
  `ADMTreesModel.from_url`, `ADMTreesModel.from_dict`, or
  `MultiTrees.from_datamart` instead.
- `ADMTreesModel(file)` deprecated polymorphic constructor. Use the
  explicit `from_*` classmethods.
- `ADMTreesModel.parse_split_values` /
  `ADMTreesModel.parse_split_values_with_spaces` deprecated helpers.
  Use `ADMTreesModel.parse_split` instead.
- `pdstools.adm.ADMTrees` re-export module (file). Import from
  `pdstools.adm.trees` directly.
- `pdstools.app.decision_analyzer.da_streamlit_utils.get_current_index`
  back-compat re-export.
- Private `_read_client_credential_file` removed from
  `pdstools.pega_io.__all__`. Still importable for now but no longer a
  documented entry point.
- `pdstools.pega_io.File.import_file` (public helper). It was always
  internal to `read_ds_export`; use `read_ds_export` instead.

### Fixed

- `ADMDatamart` now drops AGB models' empty-context "totals" rows at
  load time (when `ModelTechnique == "GradientBoost"` and all context
  keys are null). Pega reporting filters these rows out — they
  duplicate aggregated data and may carry a miscomputed AUC. Doing the
  filter at the `ADMDatamart` boundary means every downstream consumer
  (Health Check, Model Reports, Streamlit pages, scripts) sees a
  consistent view. Older sources without `ModelTechnique` are
  unaffected — empty-context rows are kept so genuine data-quality
  issues remain visible (#703, closes #667).

- Better diagnostic information when Health Check report generation
  hits a `PermissionDenied` from Quarto on Windows; Infinity API
  client now supports Pega `'25`; Decision Analyzer no longer
  crashes with `ColumnNotFoundError: "Stage Group"` when the dataset
  only contains `Stage` — `__init__` now validates `level` against
  `available_levels` and falls back when needed (#642, closes #439,
  #409, #599).
- `pega_io.File.find_latest_files` no longer raises a silent
  `re.PatternError` on every call (`\d.{0,15}*GMT` had a stray
  repeat). Surfaced while narrowing `except Exception:` blocks across
  the codebase to specific exception types, which also restores
  meaningful error reporting for previously-swallowed bugs (#650).
- Health Check `report_utils` now inlines CSS in CDN-mode HTML output,
  fixing reports that rendered unstyled when opened without network
  access (#679).
- Health Check hides trend plots when only one snapshot is present
  (instead of rendering a misleading single-point line) (#682).
- Decision Analyzer `get_thresholding_data` now works with
  `num_samples > 1` (was incorrectly locked to a single sample) (#683).
- Decision Analyzer Streamlit app: more robust file uploads — META-INF
  entries from zipped exports are filtered out, partial state is
  cleared on upload errors, and error messages are clearer (#687).
- ADM `plot.over_time` and other category-coloured charts now use a
  global category → colour map so legends stay consistent across
  plots within a single report (#689).
- `ADMTreesModel` decoder dispatch converted from chained `try/except`
  to explicit `if/elif`, and its "warn once" path is now thread-safe
  (#690).
- Decision Analyzer `prio_factor_boxplots` no longer mutates
  `self.sample_size` as a side effect of plotting (#691).
- Decision Analyzer column schema now distinguishes Model Propensity
  vs Final Propensity display names so plots that reference one don't
  silently pick up the other (#699).
- Full-embed HealthCheck and Model Report HTML output no longer duplicates the
  embedded Plotly.js bundle once per chart. Because the Quarto renderer wasn't
  told which resource mode to use before figures were drawn, ``full_embed=True``
  reports could balloon to 100+ MB per report (multiple GB across a batch
  run) as each chart inlined its own ~5 MB copy of the Plotly library; embed
  output now contains a single shared copy, as intended. See
  [#909](https://github.com/pegasystems/pega-datascientist-tools/issues/909)
  for the postmortem write-up and manual validation steps.
- AGB: tree statistics and plot data paths no longer fail on stump models
  (a single leaf, no split) or otherwise empty exports.
- CDN-mode HTML reports (``full_embed=False``) are now genuinely
  self-contained single files. Quarto's local JavaScript assets are inlined
  alongside the CSS that #679 already handled, and fonts/images referenced
  from within that CSS are embedded as data URIs. The now-unreferenced
  ``<basename>_files/`` folder is dropped, so ``bundle_quarto_resources``
  no longer has a resources folder to zip and the Health Check returns
  ``HealthCheck.html`` rather than ``HealthCheck.zip``. This gives an
  esbuild-free path to a standalone report, which matters for hardened
  images that strip the esbuild binary for CVE reasons. Remote CDN
  references (Plotly, MathJax) are deliberately left untouched.
- Explanations: `missing=False` had no effect on
  `predictor_contributions` (the exclusion filter compared two literals) and
  was never applied at all on the value-level path.
- Explanations: the `MISSING` bin filter compared against the wrong column,
  and `_label_remaining` compared a column against an enum member rather
  than its value.
- Explanations: `predictor_contributions` /
  `predictor_value_contributions` and the plot methods produced
  non-deterministic row and figure order, because `unique()` does not
  preserve order and the following sort keys had ties.
- Explanations: `top_n=0` was silently accepted and `top_n=1` was rejected;
  both are now validated as "positive integer", and `True` is rejected.
- Explanations: `create_unique_contexts_file` reused an existing
  `unique_contexts.json` as a cache, so a stale mapping from an earlier run
  (or a changed `PDSTOOLS_FILE_BATCH_LIMIT`) silently drove which contexts
  were written to the batch parquet files. It now always rewrites.
- Explanations: context keys appearing only beyond the 100th unique context
  were silently dropped from the context table, because `pl.from_dicts`
  infers its schema from the first 100 rows. Decoding is now vectorised via
  `str.json_decode(infer_schema_length=None)`.
- `pega_io.scan_parquet_path` now raises `FileNotFoundError` for a missing
  non-glob path instead of deferring the failure to a later `collect()`.
- Explanations: the default `report.generate(output_dir=".tmp/reports")` wrote
  a relative `data_folder` into `params.yml`. The Quarto pre-render script runs
  with the report folder as its cwd and resolves a relative `data_folder`
  against that folder's parent, so the report looked for its data in
  `<cwd>/.tmp/.tmp/reports/data` and found nothing. `output_dir` is now
  resolved to an absolute path.
- Explanations: `from_aggregates` mishandled a URL `base_path` combined with an
  absolute local filename, producing `https://host/agg//abs/f.parquet`. A full
  path in either filename now wins in all cases, as documented.
- Explanations: re-running `report.generate()` into a directory used by an
  earlier run left orphaned `batches/BATCH_<n>.parquet` files and by-context
  `.qmd` pages behind, contradicting the documented "rewritten on every call"
  behaviour. Both are now cleared before being regenerated.
- Explanations: an empty contextual dataset raised `StructFieldNotFoundError`
  instead of simply yielding no contexts.
- Explanations: the article notebook loaded its aggregates from a relative
  repository path. `data/` is not shipped in PyPI releases, so the notebook
  could not run from an installed package; it now uses
  `pdstools.sample_explanations()`.

### Performance

- Lazy-import `plotly` across `adm`, `explanations`, `valuefinder`,
  `ih`, `impactanalyzer` and the Decision Analyzer Overview page so
  importing pdstools (or rendering a cold page) no longer pays the
  plotly import cost up front (#676, #686, #692).
- `BinAggregator.accumulate_num_binnings` is now batched, removing a
  per-binning Python-loop hot spot (#747).
- `IH.get_sequences` rewritten for fewer scans / collects (#745).
- `utils.overlap_matrix` and `overlap_lists_polars` vectorised over
  polars expressions, replacing per-row Python work (#746).
- Per-row `map_elements` lookups across the codebase replaced with
  `pl.Expr.replace_strict` (#652).

---

## [4.7.1] and earlier

See git history (`git log --oneline V4.7.1..HEAD`) for pre-CHANGELOG
release notes. Highlights from the 4.x line are summarised in the
migration guide where they matter for v5 users.
