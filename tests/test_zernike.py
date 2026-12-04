import numpy as np
import pytest

from calima.zernike import noll_to_nm, zernike_basis


@pytest.mark.parametrize(
    "j, nm",
    [
        (1, (0, 0)),
        (2, (1, 1)),
        (3, (1, -1)),
        (4, (2, 0)),
        (5, (2, -2)),
        (6, (2, 2)),
        (7, (3, -1)),
        (8, (3, 1)),
        (11, (4, 0)),
        (22, (6, 0)),
    ],
)
def test_noll_ordering(j, nm):
    assert noll_to_nm(j) == nm


def test_basis_is_orthonormal_over_pupil():
    basis, mask = zernike_basis(21, 256)
    flat = basis[:, mask]
    gram = flat @ flat.T / mask.sum()
    np.testing.assert_allclose(gram, np.eye(21), atol=0.02)


def test_basis_is_zero_outside_pupil():
    basis, mask = zernike_basis(6, 32)
    assert np.all(basis[:, ~mask] == 0)


def test_invalid_index():
    with pytest.raises(ValueError):
        noll_to_nm(0)
