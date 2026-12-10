"""Seeded synthetic CDH demo data: one world, many views.

:func:`demo_data` returns the datamart, prediction and Interaction History
views of one synthetic world. The ``from_mock_data`` methods on
:class:`~pdstools.ADMDatamart`, :class:`~pdstools.Prediction`,
:class:`~pdstools.IH` and :class:`~pdstools.ImpactAnalyzer` return a
single view of the same world.

By default the world is the built-in retail-banking catalog. Pass a
:class:`SampleSpec` built from the records exported here to
``demo_data(spec=...)`` for the same views of your own channels, actions,
treatments, model configurations and predictors.
"""

from ._demo import DemoData, demo_data
from ._spec import DEFAULT_SPEC, SampleSpec
from .schema import (
    Action,
    ActionChannel,
    Channel,
    Configuration,
    Distribution,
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
    "DemoData",
    "Distribution",
    "ModelCase",
    "Predictor",
    "PredictorGroup",
    "SampleSpec",
    "SeededCases",
    "Story",
    "Treatment",
    "demo_data",
]
