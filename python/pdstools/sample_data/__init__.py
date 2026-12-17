"""Seeded synthetic CDH demo data: one world, many views.

:func:`demo_data` returns the datamart, prediction, Interaction History,
Decision Analyzer and explanations views of one synthetic world. The
``from_mock_data`` methods on :class:`~pdstools.ADMDatamart`,
:class:`~pdstools.Prediction`, :class:`~pdstools.IH`,
:class:`~pdstools.ImpactAnalyzer`,
:class:`~pdstools.decision_analyzer.DecisionAnalyzer` and
:class:`~pdstools.explanations.Explanations` return a single view of the
same world.

By default the world is the built-in retail-banking catalog. Pass a
:class:`SampleSpec` built from the records exported here to
``demo_data(spec=...)`` for the same views of your own channels, actions,
treatments, model configurations and predictors. :func:`uplus_bank_spec` is
such a specification on the catalog of the U+ Bank sample application.
"""

from ._demo import DemoData, demo_data
from ._spec import DEFAULT_SPEC, SampleSpec
from ._uplus_bank import uplus_bank_spec
from .schema import (
    Action,
    ActionChannel,
    Channel,
    Configuration,
    ContactPolicy,
    Distribution,
    EngagementPolicy,
    ModelCase,
    Predictor,
    PredictorGroup,
    SeededCases,
    Story,
    Treatment,
)

__all__ = [
    "DEFAULT_SPEC",
    "Action",
    "ActionChannel",
    "Channel",
    "Configuration",
    "ContactPolicy",
    "DemoData",
    "Distribution",
    "EngagementPolicy",
    "ModelCase",
    "Predictor",
    "PredictorGroup",
    "SampleSpec",
    "SeededCases",
    "Story",
    "Treatment",
    "demo_data",
    "uplus_bank_spec",
]
