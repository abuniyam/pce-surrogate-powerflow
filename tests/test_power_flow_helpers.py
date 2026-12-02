import pytest

from pce_powerflow.power_flow import set_load_kw


class FakeLoads:
    def __init__(self):
        self.names = {"LOAD1", "LOAD2"}
        self.current = None
        self.values = {}
        self.reactive = {}

    def AllNames(self):
        return sorted(self.names)

    def Name(self, name):
        if name not in self.names:
            raise KeyError(name)
        self.current = name

    def kW(self, value):
        self.values[self.current] = value

    def kvar(self, value):
        self.reactive[self.current] = value


class FakeDSS:
    def __init__(self):
        self.Loads = FakeLoads()


def test_set_load_kw():
    dss = FakeDSS()
    set_load_kw(dss, ["LOAD1", "LOAD2"], [1.2, 2.3])
    assert dss.Loads.values == {"LOAD1": 1.2, "LOAD2": 2.3}


def test_set_load_kw_allows_negative_values_by_default():
    dss = FakeDSS()
    set_load_kw(dss, ["LOAD1"], [-1.0])
    assert dss.Loads.values["LOAD1"] == -1.0


def test_set_load_kw_can_enforce_nonnegative_values():
    dss = FakeDSS()
    with pytest.raises(ValueError):
        set_load_kw(dss, ["LOAD1"], [-1.0], allow_negative=False)


def test_set_load_kw_rejects_mismatched_lengths():
    dss = FakeDSS()
    with pytest.raises(ValueError):
        set_load_kw(dss, ["LOAD1"], [1.0, 2.0])


def test_fixed_power_factor_preserves_signed_q():
    import math
    dss = FakeDSS()
    set_load_kw(dss, ["load1", "load2"], [1.0, -0.2], power_factor=0.95)
    ratio = math.tan(math.acos(0.95))
    assert dss.Loads.reactive["LOAD1"] == pytest.approx(ratio)
    assert dss.Loads.reactive["LOAD2"] == pytest.approx(-0.2 * ratio)
