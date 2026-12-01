import numpy as np
import pytest

from pce_powerflow.uncertainty import gaussian_load_samples


def test_gaussian_load_samples_shape_and_reproducibility():
    means = [1.0, 2.0, 3.0]
    a = gaussian_load_samples(means, 0.1, 25, seed=7)
    b = gaussian_load_samples(means, 0.1, 25, seed=7)
    assert a.shape == (25, 3)
    np.testing.assert_allclose(a, b)
    assert np.all(a >= 0.0)


def test_gaussian_load_samples_rejects_bad_inputs():
    with pytest.raises(ValueError):
        gaussian_load_samples([], 0.1, 10)
    with pytest.raises(ValueError):
        gaussian_load_samples([1.0], -0.1, 10)
    with pytest.raises(ValueError):
        gaussian_load_samples([1.0], 0.1, 0)
