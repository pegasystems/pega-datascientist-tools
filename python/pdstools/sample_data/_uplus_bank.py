"""The sample application U+ Bank as a reference configuration."""

from __future__ import annotations

from functools import cache
from pathlib import Path

from ._spec import SampleSpec

_FILE = Path(__file__).parent / "configurations" / "uplus_bank.json"


@cache
def uplus_bank_spec() -> SampleSpec:
    """Sample specification on the catalog of the U+ Bank sample application.

    The channels, issues, groups, actions and treatments are those of
    U+ Bank, the sample application of Pega Customer Decision Hub; every
    number is synthetic. Each channel has one Gradient Boost configuration
    with the predictors of the built-in catalog, so the specification gives
    every view of :func:`pdstools.demo_data`, including the explanations.
    Two stories are planted: a week in which the largest outbound channel
    delivers a tenth of its volume, and one action of the largest inbound
    channel that is shown less during the last four weeks.

    It is the configuration file ``configurations/uplus_bank.json`` of this
    package, read with :meth:`SampleSpec.load`. Save it to a file of your own
    with :meth:`SampleSpec.save` to start from it.

    Returns
    -------
    SampleSpec
        Pass it to ``demo_data(spec=...)``.

    Examples
    --------
    >>> from pdstools import demo_data
    >>> from pdstools.sample_data import uplus_bank_spec
    >>> demo = demo_data(spec=uplus_bank_spec())  # doctest: +SKIP
    >>> demo.decision_analyzer  # doctest: +SKIP
    """
    return SampleSpec.load(_FILE)
