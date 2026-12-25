"""Utility functions for testing chebfun."""

import numpy as np

from chebpy.settings import DefaultPreferences

# aliases
pi = np.pi
sin = np.sin
cos = np.cos
exp = np.exp
eps = DefaultPreferences.eps


def scaled_tol(n: int) -> float:
    """Calculate a scaled tolerance based on the size of the input.

    This function returns a tolerance that increases with the size of the input,
    which is useful for tests where the expected error grows with problem size.

    Args:
        n (int): Size parameter, typically the length of an array.

    Returns:
        float: Scaled tolerance value.
    """
    tol = 5e1 * eps if n < 20 else np.log(n) ** 2.5 * eps
    return tol


def joukowsky(z):
    """Apply the Joukowsky transformation to z.

    The Joukowsky transformation maps the unit circle to an ellipse and is used
    in complex analysis and fluid dynamics. It is defined as f(z) = 0.5 * (z + 1/z).

    Args:
        z (complex or numpy.ndarray): Complex number or array of complex numbers.

    Returns:
        complex or numpy.ndarray: Result of the Joukowsky transformation.
    """
    return 0.5 * (z + 1 / z)


def assert_line_traces(line, f, support, tol=1e-10):
    """Assert that a plotted line samples the real function f across all of support.

    Args:
        line (matplotlib.lines.Line2D): The line drawn by the plotting method.
        f (callable): Reference function the line should follow.
        support (tuple): Expected first and last x-coordinates of the line.
        tol (float): Absolute tolerance on the plotted values.
    """
    x, y = line.get_data()
    assert (x[0], x[-1]) == tuple(support)
    np.testing.assert_allclose(y, f(x), rtol=0, atol=tol)


def assert_line_shows_coeffs(line, coeffs):
    """Assert that a line shows coefficient magnitudes against index on a log y-axis.

    Args:
        line (matplotlib.lines.Line2D): The line drawn by the plotting method.
        coeffs (numpy.ndarray): Coefficients in the order they should be plotted.
    """
    x, y = line.get_data()
    np.testing.assert_array_equal(x, np.arange(len(coeffs)))
    np.testing.assert_array_equal(y, np.abs(coeffs))
    assert line.axes.get_yscale() == "log"
