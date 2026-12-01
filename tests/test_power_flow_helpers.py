import pytest

from pce_powerflow.power_flow import set_load_kw


class FakeLoads:
    def __init__(self):
        self.names = {"LOAD1", "LOAD2"}
        self.current = None
        self.values = {}

    def AllNames(self):
        return sorted(self.names)

    def Name(self, name):
        if name not in self.names:
            raise KeyError(name)
        self.current = name

    def kW(self, value):
        self.values[self.current] = value


class FakeDSS:
    def __init__(self):
        self.Loads = FakeLoads()


def test_set_load_kw():
    dss = FakeDSS()
    set_load_kw(dss, ["LOAD1", "LOAD2"], [1.2, 2.3])
    assert dss.Loads.values == {"LOAD1": 1.2, "LOAD2": 2.3}


def test_set_load_kw_rejects_mismatch_and_negative_values():
    dss = FakeDSS()
    with pytest.raises(ValueError):
        set_load_kw(dss, ["LOAD1"], [1.0, 2.0])
    with pytest.raises(ValueError):
        set_load_kw(dss, ["LOAD1"], [-1.0])
