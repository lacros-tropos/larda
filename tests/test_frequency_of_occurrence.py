import numpy as np
import pytest

from pyLARDA.Transformations import plot_frequency_of_occurrence, plt


@pytest.mark.parametrize("ranges, edges", [
    ([100, 200, 400], [50, 150, 300, 500]),
    ([100], [99.5, 100.5]),
])
def test_occurrence_range_edges(ranges, edges):
    values = np.array([[0.5, 1.5, 0.5], [1.5, 1.5, 0.5]])[:, :len(ranges)]
    mask = np.zeros_like(values, dtype=bool)
    mask[1, 0] = True
    data = dict(rg=np.array(ranges), var=values, mask=mask, var_lims=[0, 2],
                system='radar', name='velocity', var_unit='m/s', rg_unit='m')
    sensitivity = np.full(len(ranges), 0.25)
    fig, ax = plot_frequency_of_occurrence(data, n_bins=3, sensitivity_limit=sensitivity)
    try:
        mesh = ax.collections[0]
        np.testing.assert_allclose(mesh.get_coordinates()[:, 0, 1], edges)
        np.testing.assert_allclose(mesh.get_coordinates()[0, :, 0], [0, 1, 2])
        counts = mesh.get_array().filled(0).reshape(len(ranges), 2)
        np.testing.assert_array_equal(counts, [[1, 0], [0, 2], [2, 0]][:len(ranges)])
        np.testing.assert_array_equal(ax.lines[0].get_ydata(), ranges)
        fig.canvas.draw()
    finally:
        plt.close(fig)


def test_occurrence_lin2z_with_custom_limits():
    data = dict(rg=np.array([100, 200]), var=np.array([[0.1, 1.0]]),
                mask=np.zeros((1, 2), dtype=bool), system='radar',
                name='Z', var_unit='mm6/m3', rg_unit='m')
    fig, ax = plot_frequency_of_occurrence(
        data, n_bins=3, x_lim=[-15, 5], y_lim=[75, 225], z_converter='lin2z')
    try:
        np.testing.assert_allclose(ax.get_ylim(), [75, 225])
        counts = ax.collections[0].get_array().filled(0).reshape(2, 2)
        np.testing.assert_array_equal(counts, [[1, 0], [0, 1]])
        fig.canvas.draw()
    finally:
        plt.close(fig)
