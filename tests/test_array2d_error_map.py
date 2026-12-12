import numpy as np
from antarray.ml.round32.array2d_data import THETA, PHI
from antarray.ml.round32.array2d_error_map import masked_errors, maximum, plot_error_map


def test_mask_agrees_with_marker_and_color_scale():
    import matplotlib.pyplot as plt
    ref = np.zeros((len(PHI), len(THETA)))
    ref[0,90] = -24
    ref[1,91] = -23
    pred = ref.copy()
    pred[0,90] += 50
    pred[1,91] += 3
    indices, error = masked_errors(ref, pred, -80, 80, -23)
    assert maximum(indices, error) == (1, 91, 3.)
    fig = plot_error_map(indices, error, "seed13", -23)
    image = fig.axes[0].collections[0]
    assert image.get_clim() == (0, 3)
    assert image.get_array().mask[0,80]
    plt.close(fig)
    indices, error = masked_errors(ref, pred, -80, 80, 1)
    assert maximum(indices, error) is None
