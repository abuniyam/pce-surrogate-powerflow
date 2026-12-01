"""Sparse Polynomial Chaos surrogate utilities.

This module is intentionally introduced after the deterministic and Monte Carlo
layers have been validated. Keeping it separate prevents PCE implementation
choices from being entangled with the power-flow simulator.
"""

from __future__ import annotations


def project_status() -> str:
    """Return the current implementation milestone."""
    return "PCE implementation starts after deterministic OpenDSS validation."
