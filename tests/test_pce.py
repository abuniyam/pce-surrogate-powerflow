import numpy as np
from pce_powerflow.pce import hyperbolic_basis, design_matrix, fit_sparse_pce


def test_hyperbolic_basis_and_hermite_normalization():
    terms = hyperbolic_basis(55, 3, 0.8)
    assert len(terms) == 1650
    z = np.array([[0.,2.],[1.,3.]])
    np.testing.assert_allclose(design_matrix(z, [((0,2),), ((0,1),(1,1))]),
                               [[-1/np.sqrt(2),0],[0,3]])


def test_sparse_pce_on_known_polynomial():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(250,3))
    y = 10 + 2*z[:,0] + .5*(z[:,1]**2-1)
    model = fit_sparse_pce(z,y)
    unseen = rng.normal(size=(50,3))
    truth = 10 + 2*unseen[:,0] + .5*(unseen[:,1]**2-1)
    np.testing.assert_allclose(model.predict(unseen),truth,atol=1e-5)
    assert abs(model.mean-10) < 1e-5
    assert abs(model.std-np.sqrt(4.5)) < 1e-5
