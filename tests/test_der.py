import numpy as np
from pce_powerflow.der_scenario import DERScenario
from pce_powerflow.mixed_pce import mixed_matrix, terms_for


def scenario():
    return DERScenario.create([f"LOAD{i}" for i in range(1,56)],np.ones(55))


def test_der_sampling_and_mapping():
    s=scenario()
    assert s.dimension==140
    assert len(set(s.pv_indices))==30
    z=s.sample(100,42)
    p,q,pv=s.physical(z)
    assert p.shape==q.shape==(100,55)
    assert pv.shape==(100,30)
    assert np.all((pv>=.9*s.pv_reference_kw)&(pv<=1.1*s.pv_reference_kw))
    pf=np.abs(p)/np.hypot(p,q)
    assert np.all((pf>=.85)&(pf<=.95))
    np.testing.assert_array_equal(z,s.sample(100,42))
    np.testing.assert_array_equal(s.pv_indices,scenario().pv_indices)


def test_mixed_normalization_and_interactions():
    z=np.array([[0.,0.],[1.,1.]])
    terms=[((0,2),),((1,2),),((0,1),(1,1))]
    np.testing.assert_allclose(mixed_matrix(z,terms,("normal","uniform")),
        [[-1/np.sqrt(2),-np.sqrt(5)/2,0],[0,np.sqrt(5),np.sqrt(3)]])
    s=scenario()
    t=terms_for(s,2)
    assert len(t)==830
    assert len(set(t))==len(t)
