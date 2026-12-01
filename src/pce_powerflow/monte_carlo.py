"""Monte Carlo reference-model utilities."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .power_flow import solve_with_loads, voltage_at_node


def evaluate_voltage_samples(dss, load_samples: Iterable[Iterable[float]], node: str) -> np.ndarray:
    """Evaluate the full OpenDSS model for each load realization."""
    outputs: list[float] = []
    for i, sample in enumerate(load_samples):
        converged = solve_with_loads(dss, sample)
        if not converged:
            raise RuntimeError(f"Power flow failed to converge for sample {i}")
        outputs.append(voltage_at_node(dss, node))
    return np.asarray(outputs, dtype=float)
