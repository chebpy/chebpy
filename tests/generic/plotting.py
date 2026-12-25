"""Generic test functions for plotting operations.

This module contains test functions for plotting operations that can be used
with any type of function object (Bndfun, Chebfun, or Chebtech). These tests
focus on basic plotting functionality and complex function visualization.
"""

import numpy as np
from matplotlib import pyplot as plt

from tests.utilities import assert_line_traces, joukowsky


def test_plot_complex(complexfun):
    """Test plotting complex Chebfun objects.

    Plots Bernstein ellipses by applying the joukowsky function to scaled
    versions of a complex function, then checks that every plotted point lies
    on the expected ellipse. Multiplying by i moves the foci to +i and -i, and
    the distances to the two foci sum to rho + 1/rho.

    Args:
        complexfun: Fixture providing a complex function object.
    """
    _fig, ax = plt.subplots()

    # Plot Bernstein ellipses
    rhos = np.arange(1.1, 2, 0.1)
    for rho in rhos:
        (np.exp(1j * 0.5 * np.pi) * joukowsky(rho * complexfun)).plot(ax=ax)

    assert len(ax.lines) == len(rhos)
    for rho, line in zip(rhos, ax.lines, strict=True):
        x, y = line.get_data()
        w = x + 1j * y
        np.testing.assert_allclose(np.abs(w - 1j) + np.abs(w + 1j), rho + 1 / rho, atol=1e-10)
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("real", "imag")


def test_plot(constfun):
    """Test that plotting a constant draws one line at its value, with the given style."""
    _fig, ax = plt.subplots()
    constfun.plot(ax=ax, color="g", marker="o", markersize=2, linestyle="")

    (line,) = ax.lines
    assert_line_traces(line, constfun, (-1, 1))
    assert (line.get_color(), line.get_marker(), line.get_markersize()) == ("g", "o", 2)
    assert line.get_linestyle() == "None"
