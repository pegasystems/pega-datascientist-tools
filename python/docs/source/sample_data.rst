Shared synthetic sample data
============================

:func:`pdstools.demo_data` returns the datamart, prediction, Interaction
History, Decision Analyzer and explanations views of one seeded synthetic
world, generated on demand without customer data:

.. code-block:: python

    from pdstools import demo_data

    demo = demo_data()
    demo.datamart.plot.bubble_chart()
    demo.prediction.plot.performance_trend()
    demo.ih.plot.success_rate()
    demo.decision_analyzer.plot.decision_funnel(scope="Issue")
    demo.explanations.plot.contributions_overall()

Views are built on first access and cached per process for the same
arguments, so treat them as read-only. :meth:`pdstools.ADMDatamart.from_mock_data`,
:meth:`pdstools.Prediction.from_mock_data`, :meth:`pdstools.IH.from_mock_data`,
:meth:`pdstools.ImpactAnalyzer.from_mock_data`,
:meth:`pdstools.decision_analyzer.DecisionAnalyzer.from_mock_data` and
:meth:`pdstools.explanations.Explanations.from_mock_data` return a single view
of the same world.

``demo.write_ds_export(path)`` writes the model, predictor and prediction views
as Pega dataset export zips, for example to try the command line or the
Streamlit upload flows with real files. The specification of the catalog is
public (see `Your own catalog`_); the reproducibility foundations and the
world object are internal.

To include the matching prediction view in a report generated from the bundle,
pass it explicitly:

.. code-block:: python

    demo.datamart.generate.health_check(prediction=demo.prediction)

Rendering the Health Check template without input paths uses all three demo
views. Reports generated from supplied model data do not substitute synthetic
predictions when prediction data is absent.

Source selection
----------------

``demo_data(source="generated")`` is the default and is used by reports and
notebooks. It generates a reproducible world on demand, using the requested
window and seed.

The applications can use the fixed versioned snapshot instead:

.. code-block:: python

    demo = demo_data(source="snapshot")
    demo.datamart
    demo.prediction
    demo.ih

Snapshot mode loads the Pega dataset-export zips under ``data/`` in a source
checkout, or downloads those same files from the repository's ``master/data``
raw-file URL when installed without the source tree. It is fixed at 182 days,
seed 42, scale 1, 100000 interactions, ending November 15, 2026; generation
options cannot be changed in snapshot mode. The filenames preserve the
standard Pega dataset name and timestamp, followed by
``_GeneratedDemoData.zip``.

``DemoData.write_ds_export(path, suffix="GeneratedDemoData")`` regenerates the four
versioned zips (ADM model snapshots, predictor binning, Prediction Studio
snapshots, and Interaction History) in Pega's zip format. Impact Analyzer data
is derived from the matching Interaction History rather than stored separately.

The historical ``cdh_sample()`` function remains available at both
``pdstools.cdh_sample`` and ``pdstools.datasets.cdh_sample`` for compatibility.
It loads the original ADM archives and is not used by current reports,
notebooks, or apps.

Decisions and explanations
--------------------------

The Decision Analyzer and explanations views describe decisions that are also
in the Interaction History, so the three can be read side by side.

``demo.decision_analyzer`` is the decision funnel, in the Explainability
Extract v2 shape, of ``decisions`` (default 5000) of the sampled decisions,
evenly spread over the window. A decision has a row for every action of its
channel, at the stage of the Next-Best-Action strategy framework where the
action left the funnel: action availability for an action that is not live,
an engagement policy or the contact policies for an action that is no
candidate, and the final limits for a candidate that lost on priority. The
``OUTPUT`` rows are exactly the offers the same interaction has in
``demo.ih``. A story that lowers the volume of one action shows as that
action being held back by the contact policies.

``demo.explanations`` explains offers that a Gradient Boost configuration
scored; ``demo.explanations_of(configuration, explained)`` selects another
configuration or sample size, and ``demo.explanation_rows(...)`` returns the
contributions before aggregation: one row per offer and model input with the
value seen, its contribution (``shap_coeff``) and the propensity (``score``).
The contexts are models of the configuration in ``demo.datamart``, only the
predictors that are active in a model contribute, and the size of a
predictor's contribution follows its feature importance in the predictor
binning of that model. As in the product, the contributions of an offer do
not add up to its propensity: they add up to the distance of the score from
the model's usual score on the log-odds scale, averaged over the trees.

``demo.value_finder`` (or :meth:`pdstools.valuefinder.ValueFinder.from_mock_data`)
takes each customer of the Interaction History at its last decision and keeps
the best action left after eligibility, applicability and suitability, and the
offer shown after arbitration. A customer for whom no action is left drops out
from that stage on.

``demo.subject_profiles`` has one row per customer, with ``pySubjectID`` and
the predictors of the specification that describe the subject. A
customer has the same values in the explanations. It also has the fields that
are deliberately no model input, such as age, gender, the contact opt-ins and
the vulnerability flags, for engagement policies and fairness checks. Birth,
start and account opening dates agree with the age and the relationship
lengths. There are no names, addresses or contact details. The identifiers are invented
unless ``SampleSpec.subject_ids`` names those of an existing customer table.
``demo.write_parquet`` writes it as ``subject_profiles.parquet``.

``demo.outcome_counts`` has the daily counts per treatment and outcome in the
shape of the aggregated ``actuals`` table that Customer Decision Hub analytics
read: ``demo.interaction_counts`` with one row per outcome (impressions,
positive responses with their summed value, opens and conversions), in the
outcome names of the Interaction History. Every row has the propensity summed over
the events it counts, as the table has: divided by the count it is close to
the response rate for the impressions, and higher for the customers who
responded. ``demo.write_parquet`` writes it as
``actuals.parquet``.

``demo.score_distribution`` has the score distributions of the predictions in
the shape of the ``Data-DM-Distribution`` table of Prediction Studio: per
prediction and per day, week and month, the responses per tenth of the
propensity and the responses of the model control group. The daily totals
are those of ``demo.prediction``, and a story that lowers the rate or the
model quality of a channel moves the propensities with it.

``demo.write_parquet(path)`` writes the decision funnel as
``decision_analyzer.parquet``, the score distribution as
``score_distribution.parquet`` and, per Gradient Boost configuration, the
contributions and both aggregate tables under
``explanations/<configuration>/``. They read back with
:meth:`pdstools.decision_analyzer.DecisionAnalyzer.from_decision_analyzer` and
:meth:`pdstools.explanations.Explanations.from_aggregates`.

``SampleSpec.application``, ``application_version`` and ``subject_type`` name
the application and the subject class written to these two views.

Your own catalog
----------------

``demo_data(spec=...)`` generates the same views for another catalog: your
own channels, actions, treatments, model configurations and predictors.
Identifiers are yours and pass through: ``DemoData.models`` lists every model
with its ``ModelID`` in the datamart view next to the action and treatment
identifiers of the specification.

The catalog can be a configuration file:

.. code-block:: yaml

    application: Invented
    application_version: 01.01.01
    subject_type: Invented-Data-Subscriber
    channels:
      - {name: Kiosk, direction: Inbound, baseline_probability: 0.05, daily_responses: 4000}
    configurations:
      - {name: Kiosk_Accept, technique: NaiveBayes, predictor_ids: [Subscriber.TenureMonths]}
    predictor_groups:
      - {name: subscription}
    predictors:
      - id: Subscriber.TenureMonths
        family: subscription
        data_type: numeric
        latent_effect_size: 0.3
        distribution: {kind: binned_numeric, weights: [0.5, 0.3, 0.2], edges: [0, 12, 36, 120]}
    treatments:
      - name: Hero
        placement: Hero
        description: Everybody at home on one plan.
        attributes: {tone: warm, keywords: [family, saving]}
    actions:
      - issue: Grow
        group: Plans
        name: FamilyPlan
        rate_multiplier: 1.2
        value: 250
        channels:
          - channel: Kiosk
            direction: Inbound
            configuration: Kiosk_Accept
            treatments:
              - Hero
              - {name: FamilyPlan_Tile, rate_multiplier: 0.9}
      - issue: Grow
        group: Plans
        name: SoloPlan
        channels:
          - {channel: Kiosk, direction: Inbound, configuration: Kiosk_Accept}

.. code-block:: python

    from pdstools.sample_data import SampleSpec

    demo = demo_data(spec=SampleSpec.load("world.yaml"))

A name that ends in ``.json`` is read as JSON with the same fields; YAML needs
the package ``pyyaml``. What can be derived can be left out: identifiers, the
baselines of actions and treatments, and equal volume shares. Nothing is taken
from the built-in catalog, and without ``stories`` and ``cases`` nothing is
planted. An unknown field or a wrong value is an error that names its place in
the file. ``SampleSpec.save`` writes the file, so
``uplus_bank_spec().save("world.json")`` is a full example to start from.

The name of a predictor group is free. Its ``level`` says whether the
predictors describe the ``subject`` (the default: one value per subject in
every view) or the single ``interaction``. The ``description`` of an action or
treatment and the ``attributes`` of a treatment say what the offer is about;
they are not predictors and do not change the generated data.

A treatment that several actions use is described once, in the top-level
``treatments``, and used by name. An action that needs a difference gives the
name with the fields that differ, such as ``{name: Hero, placement: Tile}``.
Each action still has its own treatment with its own identifier in the data.

An action can be offered in a channel without treatments, as ``SoloPlan``
above. Its models are then on action level, and the treatment is empty in
every view.

More fields describe how an application is set up; all are optional:

- ``value`` of an action is the business value of a positive response. It
  ranks the offers and is the value in Value Finder and Impact Analyzer.
  ``weight`` multiplies the generated business lever.
- ``subject_type`` of an action is the class it is offered to, when an
  application has actions for customers and for accounts.
- ``active: false`` keeps an action in the catalog without offering it.
- ``placement`` of a treatment is written as ``PlacementType``.
- ``outcome_labels`` of a channel or a configuration name the outcomes, for
  example ``{positive: [Accept], negative: [Reject]}``. The default is
  ``Clicked`` inbound and ``Accepted`` outbound.
- ``challenger_configuration`` belongs to an action in a channel, so actions
  in one channel can have different challengers or none.
- ``exclusive_to`` reserves parts of the catalog for a configuration, for
  example ``[{channel: Web, issue: Loans}]``.

The same catalog can be built in Python from the immutable records exported by
:mod:`pdstools.sample_data`:

.. code-block:: python

    from pdstools import demo_data
    from pdstools.sample_data import (
        Action,
        ActionChannel,
        Channel,
        Configuration,
        Distribution,
        Predictor,
        PredictorGroup,
        SampleSpec,
        Treatment,
    )

    tags = ("example",)
    kiosk = Channel("Kiosk", "Inbound", 0.05, 4_000, None, "In-store screen.", tags)
    tenure = Predictor(
        "Subscriber.TenureMonths", "customer", "numeric", True, None,
        Distribution("binned_numeric", (0.5, 0.3, 0.2), (0, 12, 36, 120)),
        0.02, "relationship", "tenure", 0.3,
    )
    models = Configuration(
        "Kiosk_Accept", "NaiveBayes", ("Issue", "Group", "Name", "Treatment"),
        (tenure.id,), 0, True, "standard", "Kiosk models.", tags,
    )
    rate = kiosk.baseline_probability * 1.2
    treatment = Treatment(
        "T-1", "A-1", "FamilyPlan_Kiosk", "Kiosk", "Inbound", "Kiosk_Accept", 1.0, 1.0, rate
    )
    action = Action(
        "A-1", "Grow", "Plans", "FamilyPlan", 0, None, 1.2, None,
        (ActionChannel("Kiosk", "Inbound", "Kiosk_Accept", None, rate, 1.0, ("T-1",)),),
        "Example action.", tags,
    )
    spec = SampleSpec(
        channels=(kiosk,),
        configurations=(models,),
        actions=(action,),
        treatments=(treatment,),
        predictors=(tenure,),
        predictor_groups=(PredictorGroup("customer", "Subscriber fields.", tags),),
        stories=(),
        cases=(),
    )
    demo = demo_data(spec=spec)
    demo.models
    demo.datamart.model_data

A worked example is :func:`pdstools.sample_data.uplus_bank_spec`: the channels,
issues, groups, actions and treatments of U+ Bank, the sample application of
Pega Customer Decision Hub, with one Gradient Boost configuration per channel
and two planted stories (a week of outage on the Push channel and one Web
action that is shown less in the last four weeks). It is a configuration file
that comes with pdstools; every number is synthetic.

.. code-block:: python

    from pdstools import demo_data
    from pdstools.sample_data import uplus_bank_spec

    demo = demo_data(spec=uplus_bank_spec())
    demo.datamart, demo.prediction, demo.ih
    demo.decision_analyzer, demo.explanations

In Python, every field of the specification defaults to the built-in catalog,
so pass all of them with your own. Construction validates the references between the
records; a membership's baseline is the channel baseline times the action's
rate multiplier, and a treatment's baseline is that times its own multiplier.

How a channel behaves is part of its record, with neutral defaults: mature
lift and performance, a weekend dip, a learning start for a channel whose
models begin without history, the prediction name and whether it has an NBA
arm, and the Interaction History settings. A channel is identified by its
name and direction, so the same name can exist inbound and outbound. Any
action in a channel can carry a challenger configuration, and a configuration
flagged ``multi_channel`` gets one model per action and channel without a treatment.

What is planted is data. ``stories`` holds the timed effects on a channel and
``cases`` the standing defects on models. With ``stories=()`` and ``cases=()``
nothing is planted: a control world. A ``ModelCase`` plants a ``stuck``,
``weak`` or ``overfit`` model on the action, channel and treatments it names,
and ``SeededCases`` draws a number of mature models per seed. Each entity has
its own random stream, so a case changes the models it names and leaves every
other model as it is in the control world. A predictor that is mostly missing
is part of the catalog: set its ``missing_probability``.

A ``Story`` changes a channel for a time: its response probability, its
negative feedback or, with ``volume_multiplier``, its volume, such as an
outage at a tenth of the usual volume. With ``action_id`` a story changes the
volume or the response probability of one action in that channel and leaves
every other action as it is. In the model snapshots the action is then shown
in proportion; in the Interaction History it is a candidate less often.

Day numbers of actions, configurations and stories refer to the canonical
182-day window and are rescaled to other window lengths by whole weeks.

Maintained specification
------------------------

The package-owned specification contains the fictional action hierarchy,
treatment baselines, channel volumes, model configurations, predictor policies,
distributions and timed stories. Frozen records and tuples make the specification
immutable and hashable. Construction validates references, probability and volume
constraints, exclusive Web Loans routing and its deny-by-default predictor policy.

Catalog model contexts distinguish primary, challenger and derived Omni views.
AGB configuration-summary rows will be generated separately and are not extra
action-level contexts. The internal specification derives a fresh catalog manifest
and Markdown rationale tables from these records; neither is a second maintained
copy of the catalog.

These are synthetic metadata tables, not generated model snapshots or private
source-document audit records. Predictor distributions describe marginal shapes;
they are not instructions to sample correlated fields independently.
Action-channel volume weights give Sales and Service the largest response
shares in the main channels, with smaller Retention and Risk shares. Actual
shares vary with action lifetimes, model histories and sampled decisions.

Calendar contract
-----------------

Notebooks, articles and default reports omit the end date, so their generated
data ends on the most recent completed Sunday in UTC. Windows contain exactly
the requested number of dates (182 by default), with a minimum of 56; a 60-day
window consequently has a partial first week.

An explicit end date is normalized to the Sunday on or before that date.
The optional ``end="canonical"`` pins the reference window to Sunday,
July 2, 2000, for deterministic comparisons and tests; its default 182 dates
start on Monday, January 3. Every timestamp shift is a whole number of weeks,
preserving weekdays and weekly stories. ADM model/predictor and Prediction
views change only their timestamps when the end date shifts.

Interaction History assigns experiment groups and policy decisions by the
actual calendar month of each exposure. Changing the end date can therefore
also change IH decisions and Impact Analyzer aggregates. With matching
arguments, including a fixed seed and window, the Impact Analyzer mock
reconciles with the corresponding IH sample. Separate calls with ``seed=None``
draw independent worlds.

Shared world
------------

One immutable world holds the expected, noise-free behaviour of every channel
on every window day: response volume, model-chosen success rate, lift over
random selection, model AUC and delayed-feedback state. Every view samples
noise around the same world, so Prediction Studio, ADM and Interaction History
tell consistent stories: Mobile learning and its AGB challenger, the Email feed
dip with negative lift, Web and Email weekend dips, and positive-only weeks
followed by a burst of negatives. Story days rescale to shorter windows by whole
weeks, keeping weekdays intact.

The prediction view emits the real snapshot shape: a ``Daily`` AUC row per
prediction at noon with full totals, and ``Test``, ``Control`` and ``NBA`` rows at
midnight. The model-control experiment uses 1 percent of traffic. Same-day arms
share part of their outcome noise, as they see the same customers and context, so
the small arms still show the lift story. Call Center has no ``NBA`` row and its
tiny arms are deliberately invalid.

ADM views
---------

The model snapshot view has one row per model per day for the 864 action-level
models, plus AGB configuration-summary rows that the loader drops after using
their importance. Actions launch and retire during the window; Mobile models
mature from about 1.2 to 2 percent success rate. A few models are seeded as
stuck (no active predictors), weak, or overfitting. Web Risk and Email Service
also have weaker, but generally not failed, models so the Health Check shows a
few lower-performing contexts alongside the stronger ones.

The predictor binning view describes the last snapshot. Its bin totals
reconcile exactly with the model snapshots, and each stored Performance is the
AUC of the emitted bins. Naive Bayes predictors have about five bins and a
median univariate AUC of about 0.56; numeric bins use one cut grid per
predictor, so aggregation can align bins across models. Customer and clickstream
signals appear alongside Interaction History and Param predictors, and three
shared predictors lead both Mobile configurations. ``Param.CallToActionStyle`` is
deliberately missing from every observation, so it remains inactive and appears
as a 100% missing predictor in the Health Check; ``Param.CreativeFormat`` has
some missing values. AGB models carry feature importance only; their context
keys are inactive at model level but ranked in the configuration summary.

Standard configurations also include ``Customer.ChurnRiskModelScore``, a
synthetic, precomputed customer churn-risk score. By default, a naming-pattern
match categorizes names ending in ``ModelScore`` as ``External Model`` in both
Naive Bayes and AGB plots; ordinary fields such as ``Customer.CreditScore`` keep
their ``Customer`` category. Custom categorization can override the default.
The score is not included in the stricter Web Loans configuration; no external
model is downloaded or run.

Interaction History and Impact Analyzer views
---------------------------------------------

The Interaction History view samples decisions from the same world: Web and
Mobile show one or two offers, Email one, and the Call Center a small share of
outbound contacts. Each offered action is an exposure with one impression
(Impression inbound, Pending outbound) followed by its responses: Clicked on
Web and Mobile, Opened then Accepted on Email, or Accepted on Call Center.
Conversion events are also generated for the conversion experiment. Accepts
carry the action's synthetic value.
Channel success rates track the world, and Mobile mixes Naive Bayes and AGB
decisions after its challenger starts. The Mobile AGB challenger has less noise
in its propensity estimates, giving it a modest predictive advantage. AUC is
still calculated from sampled outcomes, so weekly results can overlap or reverse;
no smoothing or post-hoc performance adjustment is applied.

Every customer belongs to one Impact Analyzer control group per month. The
five stock experiments each hold about 1 percent of customers, sharing the NBA
group as their test arm, and each arm changes the arbitration: random
relevance, propensity only, no business levers, no engagement policies, or a
random instead of a model propensity in the model-control arm. The Impact Analyzer view
aggregates these exposures per day, control group, channel and action, so it
reconciles exactly with the Interaction History. Arms on small channels or
short windows can be empty or without accepts; they are never filled in.

By default the lift of each experiment comes out of the simulation. To plant a
scenario, give the specification the lift you want to see: an
``ExperimentLift`` names the experiment, the engagement lift and the value lift
of the test arm over the control arm, and optionally one channel.
``DEMO_EXPERIMENTS`` holds a ready set in which arbitration and adaptive models
show a large gain, while propensity-only, lever and engagement-policy
comparisons show small ones in different directions. The set is provisional: it
becomes one of the scenario presets once those exist:

.. code-block:: python

   from dataclasses import replace
   from pdstools import demo_data
   from pdstools.sample_data import DEFAULT_SPEC, DEMO_EXPERIMENTS, ExperimentLift

   demo = demo_data(spec=replace(DEFAULT_SPEC, experiments=DEMO_EXPERIMENTS))
   hurtful_levers = ExperimentLift("LeverPriority", -0.3, -0.4, channel="Web", direction="Inbound")

Only the responses of the steered control arms change: the decisions, the shown
offers and every other customer's responses are those of the same world without
planted lifts. The planted lift is the expected one per channel. A control arm
holds about 1 percent of the customers, so its positive outcomes are not drawn
at random: each arm of a planted experiment gets its expected number per
channel, spread so that the value follows too. The engagement lift you measure
is then the planted one as closely as whole outcomes allow; the value lift
needs more interactions to settle, because one accept of a valuable action
weighs heavily in a small arm. A
planted world takes about twice as long to generate, because the simulation
runs once to measure and once to steer.

Aggregate interaction counts
----------------------------

``demo.interaction_counts`` is the aggregate counterpart of the Interaction
History view: one row per treatment and day with ``Impressions`` and
``Positives``, keyed by ``ActionID`` and ``TreatmentID`` next to the channel,
direction and action hierarchy. It is drawn from the world at the full channel
volumes rather than from the sampled decisions, without simulating a subject,
so a treatment's daily series is dense enough to see a story in it. A
treatment gets its share of the channel volume of the day among the active
treatments and responds at its own probability; timed stories on the channel
or the action apply. It agrees with the model snapshots in expectation and has
its own noise. The built-in world has about 80000 rows and takes under a
second.

Counts that you give: a plan
----------------------------

By default the volumes come from the specification. ``demo_data(plan=...)``
takes them from you instead: a frame or a parquet or CSV file with one row per
day, channel and action.

.. code-block:: python

   from pdstools import demo_data

   counts = demo_data(days=56).interaction_counts
   demo = demo_data(plan=counts, seed=7)

The required columns are ``Day``, ``Channel``, ``Direction``, ``Issue``,
``Group``, ``Name`` and ``Impressions``. Optional columns: ``Treatment``
(without it, the count of the action is divided over its treatments by their
volume shares), ``Configuration`` (for a model configuration other than that
of the channel's treatments), ``Positives`` (without it, drawn at the rate of
the treatment), ``Performance`` (the AUC of the model on that day) and
``Propensity`` (the average propensity of the row's impressions, which the
outcome counts then carry for that treatment and day).
``demo.interaction_counts`` has these columns, so the counts of one world are
a plan for another.

The plan covers every channel it names from its first to its last day. On
those days ``interaction_counts``, the aggregated outcome counts, the response
counts of the models and the totals of the channel's prediction equal the
plan; an action without a row has no volume that day, a day without any row
is a day without volume, and the stories that change volume or withhold
feedback do not apply. Days before and after the plan, and channels that the
plan does not name, are simulated as without a plan. The window ends on a
Sunday, so it can run a few days past the plan; cut the data at the plan's
last day to compare it with the source of the plan. A model has its first
snapshot on the first day of the window, with the responses of that day
added to its earlier history, so daily differences of the cumulative counts
start on the second day.
The sampled interactions and decisions follow the plan in proportion: the
channel, the day, the candidate actions and their treatments are drawn by the
impressions of the plan, and arbitration still decides which candidate is
shown. The prediction over all channels does not follow the plan. Every action, treatment, channel and configuration in
the plan must exist in the specification; a plan that does not fit is refused
with examples of the rows. Without ``end``, the window ends on the first
Sunday on or after the last day of the plan and is at least 56 days long.

Randomness contract
-------------------

Each entity has a local random stream derived from the root seed and its ordered
identity components using SHA-256. Adding or reordering unrelated catalog entries
does not perturb existing streams. Python's process-randomized ``hash()`` and the
global random state are not used.

The generator will use Polars and the Python standard library. Generated sample
rows are not bundled assets, and the published legacy sample archives remain
unchanged.
