"""OpenDSS wrapper used by the surrogate-modelling workflow."""

from __future__ import annotations

from dataclasses import dataclass
from math import acos, isfinite, tan
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class PowerFlowSummary:
    converged: bool
    n_buses: int
    n_nodes: int
    n_loads: int


def _get_dss():
    """Import OpenDSSDirect lazily so helper modules remain importable without it."""
    try:
        from opendssdirect import dss
    except ImportError as exc:  # pragma: no cover - depends on local environment
        raise RuntimeError(
            "OpenDSSDirect.py is not installed. Run `pip install -r requirements.txt`."
        ) from exc
    return dss


def compile_snapshot(master_file: str | Path):
    """Compile a DSS master file and leave the circuit in snapshot mode."""
    master = Path(master_file).expanduser().resolve()
    if not master.exists():
        raise FileNotFoundError(f"OpenDSS master file not found: {master}")

    dss = _get_dss()
    dss.Command("clear")
    dss.Command(f'compile "{master}"')

    # The upstream LV Master.dss performs a yearly simulation during compile.
    # Reset to a clean snapshot for this project's deterministic/stochastic runs.
    dss.Command("set mode=snapshot")
    dss.Command("set number=1")
    dss.Solution.Solve()
    return dss


def circuit_summary(dss) -> PowerFlowSummary:
    """Return a compact sanity-check summary of the active circuit."""
    return PowerFlowSummary(
        converged=bool(dss.Solution.Converged()),
        n_buses=len(dss.Circuit.AllBusNames()),
        n_nodes=len(dss.Circuit.AllNodeNames()),
        n_loads=len(dss.Loads.AllNames()),
    )


def all_node_voltages_pu(dss) -> dict[str, float]:
    """Map OpenDSS node names (e.g. `899.2`) to per-unit voltage magnitude."""
    names = list(dss.Circuit.AllNodeNames())
    values = list(dss.Circuit.AllBusMagPu())
    if len(names) != len(values):
        raise RuntimeError(
            f"OpenDSS returned {len(names)} node names but {len(values)} voltages."
        )
    return {str(name).lower(): float(value) for name, value in zip(names, values)}


def voltage_at_node(dss, node: str) -> float:
    """Return per-unit voltage magnitude at a node such as `899.2`."""
    key = node.strip().lower()
    voltages = all_node_voltages_pu(dss)
    if key not in voltages:
        candidates = [name for name in voltages if name.split(".")[0] == key.split(".")[0]]
        hint = f" Available nodes at this bus: {candidates}." if candidates else ""
        raise KeyError(f"Node {node!r} was not found.{hint}")
    return voltages[key]


def set_load_kw(
    dss,
    load_names: Iterable[str],
    kw_values: Iterable[float],
    *,
    allow_negative: bool = True,
    power_factor: float | None = None,
) -> None:
    """Set active power for a sequence of OpenDSS loads.

    Negative kW values are permitted by default because the published
    reproduction uses untruncated Gaussian load uncertainties. Set
    allow_negative=False for physically constrained sensitivity studies.
    """
    names = list(load_names)
    values = list(kw_values)
    if len(names) != len(values):
        raise ValueError("load_names and kw_values must have equal length")

    if power_factor is not None and not 0 < power_factor <= 1:
        raise ValueError("power_factor must be in (0, 1]")
    q_over_p = tan(acos(power_factor)) if power_factor is not None else None
    available = {str(n).lower(): str(n) for n in dss.Loads.AllNames()}

    for name, kw in zip(names, values):
        if not isfinite(kw):
            raise ValueError(f"Load {name}: kW must be finite")
        if not allow_negative and kw < 0:
            raise ValueError(f"Load {name}: kW must be non-negative, got {kw}")

        key = str(name).lower()
        if key not in available:
            raise KeyError(f"OpenDSS load not found: {name}")

        # Name(...) is a setter in OpenDSSDirect and intentionally returns None.
        # Select the actual OpenDSS name, then assign kW.
        dss.Loads.Name(available[key])
        dss.Loads.kW(float(kw))
        if q_over_p is not None:
            # Explicit signed P/Q relation, including net-injection draws.
            dss.Loads.kvar(float(kw * q_over_p))


def solve_with_loads(dss, kw_values: Iterable[float]) -> bool:
    """Apply one 55-dimensional load vector and solve the snapshot power flow."""
    load_names = list(dss.Loads.AllNames())
    set_load_kw(dss, load_names, kw_values)
    dss.Solution.Solve()
    return bool(dss.Solution.Converged())


def all_node_voltages_v(dss) -> dict[str, float]:
    """Map OpenDSS node names to voltage magnitudes in volts."""
    names = list(dss.Circuit.AllNodeNames())
    raw = list(dss.Circuit.AllBusVolts())
    if len(raw) != 2 * len(names):
        raise RuntimeError(
            f"OpenDSS returned {len(names)} node names but {len(raw)} voltage components."
        )
    magnitudes = [
        (raw[2 * i] ** 2 + raw[2 * i + 1] ** 2) ** 0.5
        for i in range(len(names))
    ]
    return {str(name).lower(): float(value) for name, value in zip(names, magnitudes)}


def voltage_at_node_v(dss, node: str) -> float:
    """Return voltage magnitude in volts at a node such as `899.1`."""
    key = node.strip().lower()
    voltages = all_node_voltages_v(dss)
    if key not in voltages:
        candidates = [name for name in voltages if name.split(".")[0] == key.split(".")[0]]
        hint = f" Available nodes at this bus: {candidates}." if candidates else ""
        raise KeyError(f"Node {node!r} was not found.{hint}")
    return voltages[key]
