"""Independent load, power-factor and PV uncertainties for the LV feeder."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.stats import norm, qmc

N_LOADS = 55
OUTPUTS = ("v899a_v", "vmin_lv_v", "vmax_lv_v", "loss_kw", "import_kw")
LOW_V, HIGH_V = 207.0, 253.0  # illustrative 230 V +/- 10% snapshot screens


@dataclass
class DERScenario:
    names: list
    means: np.ndarray
    pv_indices: np.ndarray
    pv_reference_kw: np.ndarray

    @classmethod
    def create(cls, names, means, n_pv=30, seed=2026):
        if len(names) != N_LOADS or not 1 <= n_pv <= N_LOADS:
            raise ValueError("Expected 55 loads and 1-55 PV installations")
        means = np.asarray(means, dtype=float)
        if means.shape != (N_LOADS,) or not np.isfinite(means).all() or np.any(means < 0):
            raise ValueError("Invalid load means")
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(N_LOADS, n_pv, replace=False))
        return cls(list(names), means, idx, rng.uniform(1, 5, n_pv))

    @property
    def dimension(self):
        return 2*N_LOADS + len(self.pv_indices)

    @property
    def families(self):
        return ("normal",)*N_LOADS + ("uniform",)*(self.dimension-N_LOADS)

    def sample(self, n, seed):
        u = qmc.LatinHypercube(d=self.dimension, seed=seed).random(n)
        z = 2*u - 1
        z[:, :N_LOADS] = norm.ppf(np.clip(u[:, :N_LOADS], 1e-15, 1-1e-15))
        return z

    def physical(self, z):
        z = np.asarray(z, dtype=float)
        if z.shape[-1] != self.dimension or not np.isfinite(z).all():
            raise ValueError("Invalid stochastic coordinates")
        if np.any(np.abs(z[..., N_LOADS:]) > 1+1e-12):
            raise ValueError("Uniform coordinates must be in [-1, 1]")
        p = self.means + 0.1*z[..., :N_LOADS]
        pf = 0.90 + 0.05*z[..., N_LOADS:2*N_LOADS]
        pv = self.pv_reference_kw*(1+0.1*z[..., 2*N_LOADS:])
        q = p*np.sqrt(1-pf**2)/pf
        return p, q, pv


def scenario_tag(n_pv, source_pu):
    """Keep legacy filenames for the original source voltage."""
    if not np.isfinite(source_pu) or not 0.9 <= source_pu <= 1.1:
        raise ValueError("Source voltage must be within 0.9-1.1 pu")
    suffix = "" if source_pu == 1.05 else f"_source{source_pu:.6f}".rstrip("0").rstrip(".")
    return f"der_{n_pv}pv{suffix}"


class DERFeeder:
    """One compiled snapshot, with separate single-phase unity-PF generators."""
    def __init__(self, master, scenario, source_pu=1.05):
        from .power_flow import compile_snapshot
        self.scenario = scenario
        self.dss = dss = compile_snapshot(master)
        dss.Command("set tolerance=1e-9")
        dss.Command("set maxiterations=100")
        scenario_tag(len(scenario.pv_indices), source_pu)
        dss.Command(f"edit Vsource.Source pu={source_pu}")
        dss.Vsources.Name("source")
        if not np.isclose(dss.Vsources.PU(), source_pu, atol=1e-8, rtol=0):
            raise RuntimeError("Source voltage readback mismatch")
        self.load_names = [name.lower() for name in scenario.names]
        self.pv_names, self.pv_buses = [], []
        for j, i in enumerate(scenario.pv_indices):
            name = self.load_names[i]
            dss.Loads.Name(name)
            bus = dss.CktElement.BusNames()[0]
            kv = dss.Loads.kV()
            if dss.CktElement.NumPhases() != 1:
                raise ValueError(f"Expected single-phase load at {name}")
            gen = f"derpv{j+1}"
            # Wide voltage range maintains constant-PQ generator behaviour
            # within the voltage region of interest; no inverter control.
            dss.Command(f"new Generator.{gen} phases=1 bus1={bus} conn=wye "
                        f"kV={kv} kW={scenario.pv_reference_kw[j]} kvar=0 "
                        "model=1 vminpu=0.5 vmaxpu=1.5")
            self.pv_names.append(gen)
            self.pv_buses.append(bus)
        if len(dss.Generators.AllNames()) != len(self.pv_names):
            raise RuntimeError("Unexpected generator count")
        # Solve after adding generators, then identify LV nodes by bus base.
        dss.Solution.Solve()
        if not dss.Solution.Converged():
            raise RuntimeError("Initial PV feeder solve failed")
        lv_buses = set()
        for bus in dss.Circuit.AllBusNames():
            dss.Circuit.SetActiveBus(bus)
            if 0 < dss.Bus.kVBase() < 1:
                lv_buses.add(bus.lower())
        self.nodes = [n.lower() for n in dss.Circuit.AllNodeNames()]
        self.lv = np.array([n.rsplit(".",1)[0] in lv_buses and n.rsplit(".",1)[-1] in ("1","2","3")
                            for n in self.nodes])
        self.target = self.nodes.index("899.1")
        if not self.lv[self.target] or not self.lv.any():
            raise RuntimeError("LV node selection failed")

    def solve(self, p, q, pv):
        dss = self.dss
        for name, pi, qi in zip(self.load_names, p, q):
            dss.Loads.Name(name)
            dss.Loads.kW(float(pi))
            dss.Loads.kvar(float(qi))
        for name, value in zip(self.pv_names, pv):
            dss.Generators.Name(name)
            dss.Generators.kW(float(value))
            dss.Generators.kvar(0.0)
        dss.Solution.Solve()
        if not dss.Solution.Converged():
            raise RuntimeError("DER power flow did not converge")
        v = np.asarray(dss.Circuit.AllBusVMag(), dtype=float)
        if len(v) != len(self.nodes) or not np.isfinite(v).all():
            raise RuntimeError("Invalid voltage output")
        loss = float(dss.Circuit.Losses()[0])/1000  # W -> kW
        if dss.Circuit.SetActiveElement("Transformer.TR1") <= 0:
            raise RuntimeError("Missing substation transformer")
        # Power entering primary terminal; positive = import from MV grid.
        powers = np.asarray(dss.CktElement.Powers(), dtype=float).reshape(-1,2)
        imp = float(powers[:dss.CktElement.NumConductors(),0].sum())
        y = np.array([v[self.target], v[self.lv].min(), v[self.lv].max(), loss, imp])
        if not np.isfinite(y).all():
            raise RuntimeError("Nonfinite output")
        return y

    def evaluate(self, z):
        p,q,pv = self.scenario.physical(z)
        return self.solve(p,q,pv)
