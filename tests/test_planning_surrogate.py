import numpy as np
import pytest
from pce_powerflow.der_scenario import DERScenario
from pce_powerflow.planning_surrogate import augment, planning_terms


def test_planning_coordinates():
    z=np.zeros((2,140))
    x=augment(z,[1.,1.05],[0.,1.8])
    assert x.shape==(2,142)
    np.testing.assert_allclose(x[:,-2:],[[-1.,-1.],[1.,1.]])
    with pytest.raises(ValueError):
        augment(z,1.06,1.)


def test_planning_dictionary():
    s=DERScenario.create([str(i) for i in range(55)],np.ones(55))
    first=planning_terms(s,1)
    second=planning_terms(s,2)
    assert len(first)==142
    assert len(second)==1115
    assert len(set(second))==len(second)
    assert set(first).issubset(second)
