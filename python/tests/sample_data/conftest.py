"""Fixtures shared by the sample data tests."""

import pytest
from custom_catalog import custom_specification


@pytest.fixture(scope="session")
def custom_spec():
    """The invented catalog as a control specification without any story."""
    return custom_specification()
