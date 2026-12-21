from __future__ import annotations

from datetime import datetime
from functools import cached_property
from typing import TYPE_CHECKING, Literal

import polars as pl

from ..pega_io import read_dataflow_output, read_ds_export
from ..pega_io.File import cache_to_file
from ..utils import cdh_utils
from . import Schema
from .Aggregates import Aggregates
from .Plots import Plots

if TYPE_CHECKING:
    import os
    from collections.abc import Iterable
    from datetime import date
    from pathlib import Path

    from ..utils.types import QUERY


class ValueFinder:
    """Analyze the Value Finder dataset for detailed insights"""

    def __init__(
        self,
        df: pl.LazyFrame,
        *,
        query: QUERY | None = None,
        n_customers: int | None = None,
        threshold: float | None = None,
    ):
        self.df: pl.LazyFrame = cdh_utils._apply_schema_types(df, Schema.pyValueFinder)
        self.df = cdh_utils._polars_capitalize(self.df)
        self.df = cdh_utils._apply_query(self.df, query)

        self.set_threshold(threshold)
        self.n_customers: int = n_customers or int(
            self.df.select(pl.col("CustomerID").n_unique().cast(pl.UInt32)).collect().item(),
        )

        self.nbad_stages = [
            "Eligibility",
            "Applicability",
            "Suitability",
            "Arbitration",
        ]
        self.aggregates = Aggregates(self)
        self.plot = Plots(self)

    @classmethod
    def from_ds_export(
        cls,
        filename: str | None = None,
        base_path: os.PathLike | str = ".",
        *,
        query: QUERY | None = None,
        n_customers: int | None = None,
        threshold: float | None = None,
    ):
        """From ds export."""
        df = read_ds_export(filename or "value_finder", base_path)
        if df is None:
            raise ValueError(f"Could not find {filename} in {base_path}")

        return cls(df=df, query=query, n_customers=n_customers, threshold=threshold)

    @classmethod
    def from_dataflow_export(
        cls,
        files: Iterable[str] | str,
        *,
        query: QUERY | None = None,
        n_customers: int | None = None,
        threshold: float | None = None,
        cache_file_prefix: str = "",
        cache_directory: os.PathLike | str = "cache",
    ):
        """From dataflow export."""
        df = read_dataflow_output(
            files,
            cache_file_prefix + "value_finder",
            cache_directory=cache_directory,
        )

        return cls(
            df=df,
            query=query,
            n_customers=n_customers,
            threshold=threshold,
        )  # pragma: no cover

    @classmethod
    def from_mock_data(
        cls,
        days: int = 182,
        n: int = 100000,
        *,
        seed: int | None = 42,
        end: date | Literal["canonical"] | None = None,
        scale: float = 1.0,
        query: QUERY | None = None,
        n_customers: int | None = None,
        threshold: float | None = None,
    ):
        """Create a ValueFinder from the shared synthetic sample world.

        The customers are those of :meth:`pdstools.ih.IH.from_mock_data` for
        the same arguments, each at its last decision in the window: the
        best action left after eligibility, applicability and suitability,
        and the offer shown after arbitration, which is the offer the
        Interaction History has for that interaction.

        Parameters
        ----------
        days : int, default 182
            Number of days in the window.
        n : int, default 100000
            Number of decisions simulated, as for the Interaction History.
        seed : int or None, default 42
            Seed for reproducible data; ``None`` draws a random seed.
        end : date, "canonical" or None, default None
            Last day of the window, resolved to the Sunday on or before it.
            ``None`` uses the most recent completed Sunday, ``"canonical"``
            pins Sunday 2000-07-02.
        scale : float, default 1.0
            Multiplier on world response volumes.
        query, n_customers, threshold
            See :meth:`__init__` for details.

        Examples
        --------
        >>> vf = ValueFinder.from_mock_data(n=20000)
        >>> vf.plot.funnel_chart()
        """
        from ..sample_data._valuefinder import value_finder
        from ..sample_data._world import sample_world

        world = sample_world(seed=seed, days=days, end=end, scale=scale)
        return cls(value_finder(world, int(n)), query=query, n_customers=n_customers, threshold=threshold)

    def set_threshold(self, new_threshold: float | None = None):
        """Set threshold."""
        if new_threshold:
            self._th = pl.LazyFrame({"th": new_threshold})
        else:
            self._th = self.df.filter(pl.col("Stage") == "Eligibility").select(
                pl.quantile("ModelPropensity", 0.05).alias("th"),
            )

    @cached_property
    def threshold(self):
        """Threshold."""
        return self._th.collect().item()

    def save_data(self, path: os.PathLike | str = ".") -> Path | None:
        """Cache the pyValueFinder dataset to a Parquet file

        Parameters
        ----------
        path : str
            Where to place the file

        Returns
        -------
        (Optional[Path], Optional[Path]):
            The paths to the model and predictor data files

        """
        time = datetime.now().strftime("%Y%m%dT%H%M%S.%f")[:-3]
        return cache_to_file(
            self.df,
            path,
            name=f"cached_value_finder_data_{time}",
            cache_type="parquet",
        )
