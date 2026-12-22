# Synthetic Sample Data Architecture

**Updated:** November 11, 2026 — Maintainer guide to the intent behind
`python/pdstools/sample_data/`. User-facing behaviour is described in
`python/docs/source/sample_data.rst`; read the source for signatures.

The generator deliberately plants **stories**: patterns that make the ADM
Health Check, Model Report, Prediction Studio, Interaction History and Impact
Analyzer outputs worth reading. Each story exists for a downstream plot or
narrative. Before tuning a constant, find its row below, keep the guarding
test meaningful and re-read the affected report text.

The code is the source of truth. The original v3.2 design document and JSON
specification are historical inputs and are not kept in the repository.

---

## Layers

```
spec (immutable catalog)  →  world (noise-free truth per channel-day)  →  views
_spec, _actions, _treatments,   _world                                   _prediction, _adm, _binning,
_predictors, _configurations,                                            _ih, _impact, _counts,
_stories, _calendar, _random                                             _decisions, _explanations,
                                                                         _distribution, _valuefinder, _actuals,
                                                                         _subjects
                                                                         → _demo.demo_data()
```

- Views never depend on each other; they each sample noise around the same
  world, which is why they tell consistent stories.
- The interaction-level views share one simulation of decisions
  (`_ih.simulate_decisions`): the Interaction History writes the offers
  shown, the decision funnel (`_decisions`) every action considered, and the
  explanations (`_explanations`) the offers a Gradient Boost configuration
  scored. What a view adds comes from its own stream per decision, subject or
  model, so a new view never moves the simulation or another view.
- Each entity draws from its own SHA-256-derived stream (`_random.py`), so
  adding catalog entries does not perturb existing data.
- A channel is its name and direction, so one name can exist inbound and
  outbound. Lookups by name alone work while the name is unambiguous.
- Views read how a channel or configuration behaves from its catalog record
  (`schema.Channel`, `schema.Configuration`), never from a table keyed by a
  built-in name, so a specification with other channels gets every view.
- The public entry point is `demo_data()`. It generates data by default;
  `demo_data(source="snapshot")` loads the fixed, versioned exports used by
  the Health Check app. The historical `cdh_sample()` remains a legacy loader
  for the old ADM archives.

## Story index

Test paths are relative to `python/tests/`.

| Story | Demonstrates | Implemented in | Guarded by |
|---|---|---|---|
| Email feed dip in weeks 17–18 with negative lift, then a three-week recovery | Prediction lift and performance trends, success-rate trend | `_stories.email_feed_dip`, `_world._channel_days` | `sample_data/test_sample_world.py::test_email_lift_is_negative_only_during_feed_dip`, `test_sample_spec.py::test_exact_story_timings_and_effects` |
| Positive-only weeks (Email NB week 3, Mobile NB week 8, Web AGB week 20), then a burst of late negatives | Success-rate anomalies, response-loop guidance | `_stories.*_positive_only`, `_world._NEGATIVE_BURST` | `test_sample_world.py::test_positive_only_days_have_recovery_burst`, `test_sample_adm.py::test_positive_only_weeks` |
| Mobile learns from a 1.2% to about a 2% success rate, and an AGB challenger joins mid-window | Model maturity, NB versus AGB comparison | `Channel.initial_probability` in `_spec.CHANNELS`, `_world._learning`, `ActionChannel.challenger_configuration` in `_actions` | `test_sample_world.py::test_mobile_learns_and_challenger_helps`, `test_sample_adm.py::test_mobile_models_learn_from_zero`, `test_sample_ih.py::test_mobile_challenger_mixes_techniques` |
| Mobile AGB propensity estimates have less noise, giving a modest pooled AUC advantage while weekly curves remain noisy | IH NB versus AGB comparison, without smoothing measured AUC | `_ih._CHALLENGER_NOISE_FACTOR` | `test_sample_ih.py::test_mobile_challenger_has_a_modest_auc_advantage` |
| Three shared predictors lead both Mobile configurations | NB/AGB predictor comparison | `_binning._MOBILE_SHARED`, `_MOBILE_SHARED_AGB_BOOST` | `test_sample_binning.py::test_mobile_shared_predictors_lead` |
| Web and Email weekend dips | Weekly seasonality in trends | `Channel.weekend_rate_multiplier` in `_spec.CHANNELS`, `_prediction._WEEKEND_AUC` | `test_sample_world.py::test_weekend_dips_only_on_web_and_email` |
| Per-channel lift targets; correlated Test/Control arms so the 1% control still shows lift | Prediction overview Lift equals (Test − Control) / Control | `Channel.target_lift` in `_spec.CHANNELS`, `_prediction.ARM_CORRELATION`, `MODEL_CONTROL_SHARE` | `test_sample_prediction.py::test_mock_data_lift_and_validity`, `test_lift_is_test_over_control_and_ignores_nba` |
| Call Center is tiny, has no NBA row and has deliberately invalid arms | Struck-through prediction row, excluded-channel callout | `Channel.nba_arm` and `Channel.interaction_share` in `_spec.CHANNELS` | `test_sample_adm.py::test_call_center_is_not_a_valid_channel`, `test_sample_impact.py::test_call_center_arms_stay_sparse` |
| Specialized Web Loans AGB model: exclusive routing and a deny-by-default predictor allowlist | Specialized-model setup, protected-field policy | `_configurations` `Web_Loans_Click_Through_Rate_GB` (`exclusive_to`), `_spec` validation | `test_sample_spec.py::test_configured_predictor_counts_and_loans_subset`, `test_exclusive_routing_and_context_lifetimes`, `test_reject_baseline_excluded_loans_predictor` |
| Actions launch and retire during the window; new actions get a decaying novelty boost | New/stopped actions plot, response concentration | `_actions` start/stop days, `_adm._NOVELTY_BOOST` | `test_sample_spec.py::test_exact_lifecycle_and_channel_memberships`, `test_sample_adm.py::test_stopped_models_keep_their_last_counts` (no dedicated novelty test) |
| 12 stuck, 12 weak and 4 overfitting models | Bubble chart outliers, model quality sections | `SeededCases` in `_stories.CASES`, `_adm.seeded_cases` | `test_sample_adm.py::test_seeded_quality_cases` |
| Weaker Web Risk and Email Service contexts | A few orange cells in the performance treemap | `Channel.low_signal_issues` in `_spec.CHANNELS`, `_adm._LOW_SIGNAL_PLATEAU` | `test_sample_adm.py::test_health_check_performance_treemap_has_a_few_orange_contexts` |
| Naming defects: zero-width space in a name, no-break space in a group, empty groups | Model Naming Review; whitespace variants collapse in the hierarchy | naming `ModelCase` records in `_stories.CASES`, `_adm.adm_models` (`ZERO_WIDTH_SPACE`, `NO_BREAK_SPACE`) | `test_sample_adm.py::test_naming_review`, `test_naming_cases_use_expected_characters`, `reports/test_healthcheck_sample.py::test_action_hierarchy_collapses_whitespace_group_variants` |
| Sales and Service carry most volume; Retention and Risk carry less | Response counts spread across issues | Action-channel `volume_weight` in `_actions` | `test_sample_spec.py::test_action_volume_weights_by_channel_and_issue`, `test_sample_adm.py::test_health_check_response_counts_are_spread_across_issues` |
| Customer predictors interleave with IH and Param predictors in importance | Predictor importance and category plots | `_binning._FAMILY_BOOST`, `_AGB_CUSTOMER_IMPORTANCE_BOOST` | `test_sample_binning.py::test_customer_predictors_are_mixed_into_each_health_check_importance_plot` |
| `Param.CallToActionStyle` is 100% missing; `Param.CreativeFormat` is partially missing | Missing-predictor diagnostics | `_predictors` distributions | `test_sample_binning.py::test_fully_missing_parameter_is_inactive_and_reconciles`, `test_partially_missing_parameter` |
| `Customer.ChurnRiskModelScore` external score, never in Web Loans | "External Model" predictor category | `_predictors`, `_configurations` | `test_sample_binning.py::test_external_churn_score_*`, `test_sample_spec.py::test_external_churn_score_is_excluded_from_the_loans_policy` |
| Mature Mobile NB `SavingsReview` model with about 30 active predictors, including the week-8 positive-only marker | Default `ModelReport.qmd` render and the docs Model Report example | `showcase` `ModelCase` in `_stories.CASES`, `_adm.default_report_model`, `_DEFAULT_REPORT_ACTIVE` | `test_sample_adm.py::test_default_report_model`, `test_default_model_report_uses_the_generator_default_model` |
| Conversion-Test converts better than Conversion-Control | Conversion Reporting notebook | `_ih._CONVERSION` | `test_sample_ih.py::test_conversions_favour_test_group` |
| Five Impact Analyzer experiments, about 1% each, sharing the NBA test arm; assigned per customer per calendar month | Impact Analyzer comparisons | `_ih.IA_GROUPS`, `IA_TARGET_FRACTION`, `_impact` | `test_sample_impact.py::test_reconciles_exactly_with_ih`, `test_sample_ih.py::test_impact_groups_are_shared_and_stable`, `test_shifted_impact_groups_follow_actual_calendar_months` |
| Optional planted lifts per experiment (`SampleSpec.experiments`, `DEMO_EXPERIMENTS`): only the responses of the steered control arm change | Impact Analyzer demo scenarios | `_ih._steering`, `_spec.DEMO_EXPERIMENTS` | `test_sample_experiment_lifts.py` |

## Story kinds for other catalogs

The built-in catalog uses none of these; `test_sample_stories.py` and
`test_sample_custom.py` guard them on an invented catalog, against a control
world of the same seed.

| Kind | Record | Effect |
|---|---|---|
| Volume outage or surge on a channel | `Story.volume_multiplier` | `ChannelDay.volume` changes during the event and returns over the recovery; rate, lift and performance stay. Every view follows the day's volume. |
| Story on an action | `Story.action_id` with `volume_multiplier` or `ctr_multiplier` | `SampleWorld.action_effects`: the action's share and response probability change in that channel; other actions keep their numbers exactly. |
| Story on a model | `ModelCase` (`stuck`, `weak`, `overfit`) in `SampleSpec.cases` | `_adm.seeded_cases` fixes the performance of the named models; counts do not change. |
| Story on a predictor | `Predictor.missing_probability` in the catalog | The MISSING bin of every Naive Bayes model that uses the predictor. |

## Invariants

- Shifting the end date by whole weeks changes only the timestamps in ADM and
  Prediction views (`test_sample_demo.py::test_adm_and_prediction_views_shift_only_their_timestamps`).
  IH and Impact Analyzer data may change, because experiment assignment follows calendar months.
- Impact Analyzer mock counts reconcile exactly with IH for matching arguments.
- `_counts.interaction_counts` draws daily counts per treatment at full volume;
  it agrees with the model snapshots in expectation, not row by row, and takes
  under a second for the built-in world.
- `_plan.SamplePlan` is an optional field of the world: counts per day,
  channel and action given by the caller. `resolved_plan(world)` matches it to
  the models once; `_counts`, `_adm` and `_prediction` take the given counts on
  covered days. Uncovered days are simulated as without a plan, with other
  random draws than a world without a plan has.
- Predictor bin totals reconcile with model snapshots, and stored Performance is
  the AUC of the emitted bins.
- The `OUTPUT` rows of the decision funnel are exactly the Interaction History
  exposures of the same interactions, and ranking a decision by priority puts
  an offer shown first (`test_sample_decisions.py`). Stage names, groups and
  orders are those of the Next-Best-Action strategy framework; scores are
  empty before the stage that sets them.
- Explained offers are Interaction History exposures with the same propensity;
  only predictors that are active in the binning of the model contribute, with
  a mean size that follows `_binning.feature_importances`
  (`test_sample_explanations.py`). The aggregates follow the rules of the
  product: values of a symbolic input by frequency, deciles of a numeric
  input with equal starts merged, missing values apart.
- The outcome counts (`_actuals`) are `_counts.interaction_counts` per outcome:
  the impression and positive rows carry exactly its counts
  (`test_sample_actuals.py`).
  Each row also has the summed propensity of its events, from the response
  probability of the treatment that day (`_counts.counts_with_rate`) on a
  random stream of its own, so it does not move the counts.
- An interaction, a customer and an action can be followed across the views:
  the decision funnel and the explanations are parts of the Interaction
  History, with the same identifiers (`test_sample_alignment.py`).
- The Value Finder view (`_valuefinder`) has one row per customer of the
  Interaction History and stage reached; its `Arbitration` row is the first
  offer of the customer's last interaction (`test_sample_valuefinder.py`).
- The subjects (`_subjects`) are the population the decisions are drawn for.
  Their attributes come from one random stream per subject identifier, so the
  Subject Profile view and the explanations have the same values
  (`test_sample_subjects.py`).
- The score distribution (`_distribution`) counts, per prediction and day, the
  responses of the prediction snapshots: the labels of an output add up to the
  snapshot total, and the `Control` group is the Control arm
  (`test_sample_distribution.py`). Weeks and months are sums of their days.
- Model IDs are stable UUIDs. The default Model Report hardcodes the
  generator's `default_report_model` ID in `ModelReport.qmd`, the docs example
  generator and the shell example; a test keeps them in sync.
- Windows are at least 56 days, end on a Sunday and preserve weekdays.
- Default `demo_data()` stays under 15 s and 1 GiB; prediction-only generation
  stays under 1 s.
- Snapshot exports are pinned to 182 days ending 2026-11-15, seed 42, scale 1
  and 100000 interactions. Impact Analyzer data is derived from the matching
  Interaction History snapshot.

## When changing a story

1. Update the code and the guarding test in the same change, using exact
   values where possible.
2. Update this table and, if users can see the change, `sample_data.rst`.
3. Re-render the default Health Check and check that the callouts and
   notebook narrative still match the plots.
