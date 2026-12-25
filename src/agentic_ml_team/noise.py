"""Noise of per-row losses over repeated cross-validation (ADR 0007, planning doc 6.1b).

It works on a table of losses with one row per data row and one column per seed. The same
arithmetic applies to paired gains, which are the difference of two such tables.
"""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Noise:
    mean: float
    # The standard deviation, over rows, of each row's average over the seeds.
    s_row: float
    # The standard deviation, over seeds, of each seed's average over the rows. None with 1 seed.
    s_seed: float | None
    rows: int
    seeds: int

    @property
    def se(self) -> float | None:
        """The standard error of the mean, from both kinds of noise."""
        if self.s_seed is None:
            return None
        return math.sqrt(self.s_row**2 / self.rows + self.s_seed**2 / self.seeds)

    @property
    def reseed_gain(self) -> float | None:
        """How large a mean gain comes from seeds alone (one standard deviation): the difference
        between two runs of the same model, each averaged over its own set of seeds.
        """
        return None if self.s_seed is None else self.s_seed * math.sqrt(2 / self.seeds)


def measure(losses: np.ndarray) -> Noise:
    rows, seeds = losses.shape
    if rows < 2:
        raise ValueError("noise needs at least 2 rows")
    s_seed = float(losses.mean(axis=0).std(ddof=1)) if seeds > 1 else None
    s_row = float(losses.mean(axis=1).std(ddof=1))
    return Noise(float(losses.mean()), s_row, s_seed, rows, seeds)
