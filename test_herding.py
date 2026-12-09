import sys; sys.path.insert(0, '.')
import numpy as np
from herding import herd_index

def test_herd_index_bounds_and_extremes():
    t = np.arange(40) * 0.1
    assert herd_index(t, np.zeros(40, int)) == 1.0                 # everyone to one hospital
    assert abs(herd_index(t, np.arange(40) % 4) - 0.25) < 1e-9     # evenly spread over 4
    assert np.isnan(herd_index([], []))
