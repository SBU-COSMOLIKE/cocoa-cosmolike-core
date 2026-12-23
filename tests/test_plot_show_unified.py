"""Representative display controls outside the data-vector plot modules."""

import importlib

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pytest

from cosmolike_notebook_utils import fisher, plot_covariances, plot_diagnostics


def _cases():
    derivative = importlib.import_module(
        "cosmolike_notebook_utils.3pcf.derivative_templates")
    three = importlib.import_module("cosmolike_notebook_utils.3pcf")
    return [
        (plot_covariances.plot_correlation,
         dict(covariance=np.eye(2)), True),
        (plot_diagnostics.plot_response_function,
         dict(k=np.array([1., 2., 4.]), resp=np.ones((3, 1, 1)),
              labels=["one"], ylabel="response"), False),
        (plot_diagnostics.plot_thread_scaling,
         dict(records=[dict(workload="controlled", threads=thread,
                       repetition=point, seconds=float(10 / thread + point / 100))
                       for thread in (1, 4, 8) for point in range(10)]), True),
        (fisher.plot_Fisher_amplitude_cut,
         dict(F=np.eye(2), names=["a", "b"], fiducial={"a": 1., "b": 1.},
              amplitude="a", biases=["b"],
              boxes={"a": (0.1, 2.), "b": (0.1, 2.)}), True),
        (derivative.plot_noise_contributions,
         dict(contributions=[3., 1.], names=["a", "b"],
              selected=np.array([True, False])), False),
        (three.plot_parameter_errors,
         dict(names=["a", "b"], errors=[np.array([0.3, 0.6])],
              errors_ref=np.array([1., 2.]), legend=["joint"]), False),
    ]


@pytest.mark.parametrize(
    "show, displays",
    [(1, True), (True, True), (np.bool_(True), True),
     (0, False), (False, False), (None, False),
     (np.int64(0), False), (np.bool_(False), False)],
)
def test_display_values_call_pyplot_and_keep_returned_figures(
    show, displays, monkeypatch,
):
    calls = []
    monkeypatch.setattr(plt, "show", lambda: calls.append(True))
    monkeypatch.setattr(
        Figure, "show", lambda self, **kwargs: pytest.fail("Figure.show was called"),
    )
    before = set(plt.get_fignums())
    try:
        for draw, kwargs, _ in _cases():
            old = len(calls)
            result = draw(show=show, **kwargs)
            assert len(calls) == old + int(displays), draw.__name__
            if displays:
                assert result is None, draw.__name__
            else:
                fig, axes = result
                assert fig.number in plt.get_fignums(), draw.__name__
                assert axes is not None
                plt.close(fig)
    finally:
        for number in set(plt.get_fignums()) - before:
            plt.close(number)


def test_invalid_display_values_stop_before_figure(capsys, monkeypatch):
    calls = []
    monkeypatch.setattr(plt, "show", lambda: calls.append(True))
    before = set(plt.get_fignums())
    for draw, kwargs, raises in _cases():
        for value in (0.0, 2, np.array([0, 1])):
            if raises:
                with pytest.raises(ValueError, match="show"):
                    draw(show=value, **kwargs)
            else:
                assert 0 == draw(show=value, **kwargs)
                assert "Bad Input" in capsys.readouterr().out
            assert set(plt.get_fignums()) == before, draw.__name__
            assert not calls
