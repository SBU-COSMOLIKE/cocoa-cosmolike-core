"""Cluster data-vector plots shared by the EXAMPLE_EVALUATE notebooks.

The cluster counterpart of plot_datavectors: one function per block
of the cluster data vectors (4x2pt + N, 6x2pt + N).

- Cluster counts, one panel per cluster redshift bin: plot_N_cluster.
- Cluster lensing, a cluster z x source grid: plot_gammat_cluster_tomo
  for gamma_t, plot_sigma_cluster_tomo for Sigma = Y gamma_t (the
  localized form of cluster lensing defined in that function's
  docstring), plot_C_cs_tomo_limber in harmonic space.
- Cluster clustering, one row of cluster z bins: plot_wcc_tomo,
  plot_C_cc_tomo_limber.
- Cluster x galaxy clustering, one row of (cluster z, lens) pairs:
  plot_wcg_tomo, plot_C_cg_tomo_limber.

The module is not part of the package namespace (cnu.*): import it
explicitly,

    from cosmolike_notebook_utils import plot_datavectors_cluster as pdc

The conventions of plot_datavectors hold here unchanged (value, or
value/reference - 1 with a *_ref argument, on glued panels; rescale
= 1 glues the absolute panels with a per-panel power of ten alpha;
tick labels near an interior panel boundary are hidden; an
identically zero panel is drawn "excluded"). The switches
(richnesslegend included), the style cycles, the label sequences
(richnesslabel included) and the nonfinite curve points follow the
rules of its module docstring. The glued-panel and input-check
helpers are imported from there, so cluster and galaxy figures look
alike.

What the cluster blocks add is one more bin index, the richness bin.
Richness (lambda) is the observed galaxy count of a cluster: the mass
proxy the survey uses to select the cluster sample and to bin it,
since halo mass itself is not observable. In the figures:

- A panel is a tomographic bin (or bin pair), as in the galaxy
  plots: (cluster z bin, source bin) for cluster lensing, the
  cluster z bin for cluster clustering and the counts, the
  (cluster z bin, lens bin) pair for cluster x galaxy.
- The richness bins (richness pairs for cluster clustering) are
  curves inside the panel. One panel per richness bin as well would
  need 48 panels for 4 richness x 3 cluster z x 4 source bins; as
  curves, the same grid stays at 12 panels and the dependence on
  richness is read inside each one. The counts are the exception:
  richness is their x axis.
- Two things vary inside a panel, the list entry (the sweep) and
  the richness bin, and two line properties tell them apart. The
  color follows the list entry (the param value, as in the galaxy
  plots) and the line style follows the richness bin.
- With a single list entry there is no sweep to color, so the color
  follows the richness bin too; with a single richness bin drawn,
  the line styles (linestyle, linewidth, marker) follow the list
  entries, exactly as in the galaxy plots.
- richness selects which richness bins a figure draws, e.g.
  richness = 0 for the lowest bin only: a sweep then shows one
  curve per param value in each panel. pairs selects the richness
  pairs of cluster clustering, but the (cluster z bin, lens bin)
  panels of cluster x galaxy.
- data overlays measurements with error bars on the real-space
  blocks and on the counts; NaN entries (the scale cuts) are
  skipped. The errors are per-point standard deviations, drawn as
  symmetric bars: correlations between points are not shown, and
  visual overlap with a curve is not a goodness-of-fit statement.
- The data take the form of their curves. Without a reference a
  panel shows |d| (the counts show d) and only positive values are
  drawn on the log axis; with a reference it shows d/ref - 1 with
  the error err/|ref|, the reference taken as exact. An error that
  is not finite or is negative draws no bar, and the data of an
  excluded panel are not drawn.
- Automatic limits make room for the data. With ylim = None each
  y-range also covers the drawn measurements and their usable error
  bars: d + err when finite, and d - err when finite and, on a log
  axis, positive. With thetashow = None the x range spans the
  positive finite angles of every curve grid and of the drawn
  measurements.
- With rescale, ylim = None and ydecades left out, the four-decade
  cap below the shared ceiling applies to the curves, and the range
  then grows to show the drawn measurements. An explicit ydecades,
  4 included, stays a strict cap; None removes the cap.
- An explicit ylim, thetashow or ydecades is honored as given. When
  drawn measurements fall outside the final limits, one UserWarning
  counts them.
- The entries of a list may sit on different theta grids (a change
  of the angular binning), as in the galaxy plots; a ratio needs
  every entry, and the data, on the reference's grid.

Array layouts: each theta / ell block arrives as its notebook
wrapper returns it, with the richness axis (two of them for cluster
clustering) right after the x axis of n_x theta values (arcmin) or
multipoles. Such an array carries four axes, one more than its
galaxy counterpart:

    cluster lensing     [n_x, n_richness, n_cluster_z, n_source]
    cluster clustering  [n_x, n_richness, n_richness, n_cluster_z]
    cluster x galaxy    [n_x, n_richness, n_cluster_z, n_lens]

The plotter keeps the selected richness bins (or pairs) and
rearranges each array into one panel layout, [n_x, n_curve, n_col,
n_row]: n_curve curves in each of n_col x n_row panels. The counts
are a 2D array, [n_richness, n_cluster_z].

Bin arguments (richness, pairs) count from 0, as the arrays do; the
bin labels printed inside the panels and in the legend count from
1, as in the galaxy plots.

Pure matplotlib and numpy: nothing here touches CAMB or the compiled
cosmolike interface. Figure styling (fonts, usetex, rcParams) stays
in the notebooks; these functions only build the figures.

Reading guide: the eight public ``plot_*`` functions describe their
array layouts and select the requested richness bins. The three
``_lensing_panels``, ``_cc_panels`` and ``_cg_panels`` helpers arrange
four-axis arrays as curves and panels. ``_plot_cluster_panels`` draws
the shared layout; ``plot_N_cluster`` draws counts separately.
``_measurement_data`` and ``_measurement_range`` prepare the data and
the bounds the automatic limits cover, and ``_clipped_points`` counts
the data outside the final limits. The galaxy module supplies shared
curve colors, glued-axis labels and the input checks.
"""

import warnings
from collections.abc import Sequence

import numpy as np
import matplotlib
from matplotlib import pyplot as plt

from .plot_datavectors import (
    _align_log_ticklabels, _angular_curves_match, _angular_range, _bad_panel_limits,
    _curve_labels_match, _entry_colors, _finite_maximum, _finite_plot_data,
    _fractional_difference, _glued_supylabel, _hide_glued_edge_ticklabels,
    _label_sequence, _normalize_styles, _padded_limits, _parse_toggles,
    _positive_minimum, _scaled_panel, _styles_valid, _warn_nonfinite,
)


def _nonempty_entries(value):
    return (isinstance(value, Sequence)
            and not isinstance(value, (str, bytes, np.ndarray))
            and len(value) > 0)


def _strict_integer(value):
    return (isinstance(value, (int, np.integer))
            and not isinstance(value, (bool, np.bool_, np.timedelta64)))


def _selected_pairs(pairs):
    if isinstance(pairs, np.ndarray):
        if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in "iu":
            return None
        selected = pairs.tolist()
    elif isinstance(pairs, Sequence) and not isinstance(pairs, (str, bytes)):
        selected = []
        for pair in pairs:
            if isinstance(pair, np.ndarray):
                if pair.ndim != 1 or pair.shape != (2,) or pair.dtype.kind not in "iu":
                    return None
            elif (not isinstance(pair, Sequence) or isinstance(pair, (str, bytes))
                  or len(pair) != 2 or not all(_strict_integer(x) for x in pair)):
                return None
            selected.append(pair)
    else:
        return None
    if not selected:
        return None
    return [(int(pair[0]), int(pair[1])) for pair in selected]


def _check_unsliced_shapes(
    entries,  # all forecast curves before selecting the requested bins
    reference=None,  # optional common denominator
    data=None,  # optional measurements with their errors
):
    """Check source arrays before a richness or bin selection slices them."""
    if not _nonempty_entries(entries):
        print("Bad Input (curves: supply a nonempty sequence of arrays)")
        return False
    shape = np.shape(entries[0])
    if 4 != len(shape) or 0 in shape or any(
        4 != np.ndim(entry) or 0 in np.shape(entry)
        or np.shape(entry)[1:] != shape[1:] for entry in entries
    ):
        print("Bad Input (curves need matching 4D bin axes)")
        return False
    if reference is not None and np.shape(reference) != shape:
        print(f"Bad Input (reference: shape {np.shape(reference)}; expected {shape})")
        return False
    if data is not None:
        if 3 != len(data) or 1 != np.ndim(data[0]):
            print("Bad Input (data need one angular grid, values and optional errors)")
            return False
        # A measurement may have fewer angles than the smooth model.
        # The richness and redshift axes must still agree before slicing.
        data_shape = (len(data[0]),) + shape[1:]
        if (np.shape(data[1]) != data_shape
                or (data[2] is not None and np.shape(data[2]) != data_shape)):
            print(f"Bad Input (data: values and errors must match shape {data_shape})")
            return False
    return True

# one line style per richness curve of a panel, cycled when a panel
# holds more curves than styles
_RICHNESS_LINESTYLES = [
    'solid',
    'dashed',
    'dashdot',
    'dotted',
]


def _select_bins(
    nbins,  # number of bins on the axis
    which,  # None (every bin), one index, or a sequence of indices
):
    """The list of bin indices a richness selection stands for.

    Arguments:
      nbins = number of bins on the axis.
      which = None (every bin), one index, or a sequence of indices.

    Returns:
      list of int, or None when the selection is empty or an index
      falls outside the axis.
    """
    if which is None:
        return list(range(nbins))
    if _strict_integer(which):
        sel = [int(which)]
    elif isinstance(which, np.ndarray):
        if which.ndim != 1 or which.dtype.kind not in "iu":
            return None
        sel = [int(x) for x in which]
    elif isinstance(which, Sequence) and not isinstance(which, (str, bytes)):
        if not all(_strict_integer(x) for x in which):
            return None
        sel = [int(x) for x in which]
    else:
        return None
    if not sel or min(sel) < 0 or max(sel) >= nbins:
        return None
    return sel


def _sweep_colorbar(
    fig,  # Matplotlib figure containing the panels
    axes,  # Matplotlib axes used for the panels
    param,  # the parameter values coloring the curves
    colorbarlabel,  # its label (LaTeX string), or None
    cmap,  # colormap for the parameter sweep
    colorbarshrink,  # scale factor for the colorbar length
):
    """The colorbar of a parameter sweep, next to the panels.

    Arguments:
      fig, axes            = the figure and the array of its panels.
      param                = the parameter values coloring the curves.
      colorbarlabel        = its label (LaTeX string), or None.
      cmap, colorbarshrink = colormap name and bar length as a fraction of
                             the panels' height.

    Returns:
      the matplotlib Colorbar, from which _entry_colors reads the
      colors of the list entries.
    """
    # the colorbar is not read off the plotted lines: it is drawn
    # from a ScalarMappable, a bare description of "this colormap
    # spans these values", with Normalize mapping the parameter
    # range onto the colormap's 0..1 axis (see _entry_colors)
    cb = fig.colorbar(
        matplotlib.cm.ScalarMappable(
            norm = matplotlib.colors.Normalize(np.min(param), np.max(param)),
            cmap = cmap,
        ),
        ax = np.ravel(axes).tolist(),
        orientation = 'vertical',
        aspect = 50,
        pad = 0.03,
        shrink = colorbarshrink,
    )
    if not (colorbarlabel is None):
        cb.set_label(
            label = colorbarlabel,
            size = 20,
            weight = 'bold',
            labelpad = 2,
        )
    return cb


def _proxy_legend(
    fig,  # Matplotlib figure containing the panels
    axes,  # Matplotlib axes used for the panels
    handles,  # Matplotlib artists used in the legend
    labels,  # text labels associated with the plotted curves
    legendloc,  # None lays the entries in rows right above the panels
    legendfontsize,  # entry font size in points, or None
):
    """One figure legend built from proxy handles.

    A proxy handle is a matplotlib Line2D with no data points: it
    never draws inside a panel and exists only as a legend key, so a
    key can show one line property (a color or a line style) alone.

    Arguments:
      fig, axes       = the figure and the array of its panels.
      handles, labels = the legend keys and their texts.
      legendloc       = None lays the entries in rows right above the
                        panels, centered on them; an (x, y) pair in figure
                        fractions places the lower-left corner anywhere.
      legendfontsize  = entry font size in points, or None.
    """
    # legendloc None (the default) centers the legend on the panels'
    # measured span: np.ravel flattens the axes array, get_position
    # returns each panel's box in figure fractions, and
    # bbox_to_anchor pins the legend's lower-center point
    if legendloc is None:
        pos = [a.get_position() for a in np.ravel(axes)]
        cx = 0.5*(min(q.x0 for q in pos) + max(q.x1 for q in pos))
        ty = max(q.y1 for q in pos)
        legendloc = "lower center"
        legendanchor = (cx, ty + 0.008)
        # up to six keys share one row: four richness bins plus a
        # data key (or two list entries) still fit above the panels
        ncols = min(len(labels), 6)
    else:
        legendanchor = None
        ncols = 1
    fig.legend(
        handles,
        labels,
        loc=legendloc,
        bbox_to_anchor=legendanchor,
        ncols=ncols,
        fontsize=legendfontsize,
        borderpad=0.1,
        handletextpad=0.4,
        handlelength=2.2,
        columnspacing=1.0,
        frameon=False,
    )


# marks an omitted ydecades: the cap is then 4 decades and may grow to
# show the measured points, while an explicit ydecades = 4 stays strict
_DEFAULT_YDECADES = object()


def _measurement_data(
    coordinate, values, errors, reference, factor=1., magnitude=False,
):
    """Put measurements in the form of their curves and mark the drawn points.

    Without a reference the values (their magnitude |d| when magnitude
    is True) and the errors are multiplied by factor, the 10**alpha of
    the panel. With a reference the values become d/ref - 1 and the
    errors err/|ref|: the reference is taken as exact, so no reference
    uncertainty enters. An error that is not finite or is negative
    becomes NaN, and matplotlib draws no bar there.

    The errors are per-point standard deviations; correlations between
    points are not drawn. In magnitude mode the symmetric bar about |d|
    is a display convention: near d = 0 it is not a confidence interval
    for the magnitude of a noisy signed value (that distribution is
    folded and asymmetric). Judge agreement with the signed data and the
    covariance.

    Returns: (values, errors, keep). keep marks the points with a finite
    coordinate and value and, without a reference, a positive value for
    the log axis.
    """
    values = np.asarray(values)
    errors = None if errors is None else np.asarray(errors)
    if reference is None:
        if magnitude:
            values = np.abs(values)
        values = values*factor
        if errors is not None:
            errors = errors*factor
    else:
        values = _fractional_difference(values, reference)
        if errors is not None:
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                errors = errors/np.abs(reference)
    if errors is not None:
        errors = np.where(np.isfinite(errors) & (0. <= errors), errors, np.nan)
    keep = np.isfinite(coordinate) & np.isfinite(values)
    if reference is None:
        keep &= 0 < values
    return values, errors, keep


def _measurement_range(values, errors, keep, log_axis):
    """Range of the kept measurements and of their usable error bounds.

    d + err widens the top when finite. d - err widens the bottom when
    finite and, on a log axis, positive, so a bar that crosses zero
    cannot pull a log limit down to zero.

    Returns: [low, high], or None when no point is kept.
    """
    if not np.any(keep):
        return None
    displayed = values[keep]
    low, high = np.min(displayed), np.max(displayed)
    if errors is not None:
        with np.errstate(over="ignore", invalid="ignore"):
            lower = displayed - errors[keep]
            upper = displayed + errors[keep]
        valid_lower = np.isfinite(lower)
        if log_axis:
            valid_lower &= 0 < lower
        if np.any(valid_lower):
            low = min(low, np.min(lower[valid_lower]))
        valid_upper = np.isfinite(upper)
        if np.any(valid_upper):
            high = max(high, np.max(upper[valid_upper]))
    return [low, high]


def _extend_limits(limits, bounds):
    """Widen the [low, high] list limits in place to cover bounds.

    bounds = None leaves limits unchanged.
    """
    if bounds is not None:
        limits[0] = min(limits[0], bounds[0])
        limits[1] = max(limits[1], bounds[1])


def _clipped_points(coordinate, values, keep, xlim, ylim):
    """Count the kept points that fall outside the final x or y limits."""
    outside = ((coordinate < xlim[0]) | (coordinate > xlim[1])
               | (values < ylim[0]) | (values > ylim[1]))
    return np.count_nonzero(keep & outside)


def _plot_cluster_panels(
    X,  # list of 1D arrays, one per list entry: the x axis of that entry
    Y,  # list of 4D arrays
    X_ref,  # sample coordinates of the reference prediction
    Y_ref,  # None, or one such array used as the ratio reference
    data,  # None, or (x, values, errors) in the layout of one Y entry
    bintext,  # n_col x n_row nested list of the panel labels
    curvelabel,  # one legend label per richness curve
    xlabel,  # horizontal-axis label
    ylabel,  # vertical-axis label
    ylabelglued,  # vertical-axis label for the joined panels
    xlim,  # x-axis range
    param,  # parameter values indexing the plotted curves
    colorbarlabel,  # text labeling the parameter colorbar
    marker,  # marker symbols for the plotted curves
    linestyle,  # line styles for the curves
    linewidth,  # line widths for the curves
    ylim,  # factors on each panel's min and max; with a reference, limits
    cmap,  # colormap for the parameter sweep
    legend,  # curve labels used in the legend
    legendloc,  # position of the legend
    richnesslegend,  # show the legend identifying richness bins
    datalabel,  # legend label for the measured data
    yaxislabelsize,  # vertical-axis label size
    yaxisticklabelsize,  # vertical-axis tick label size
    xaxisticklabelsize,  # horizontal-axis tick label size
    xaxislabelsize,  # horizontal-axis label size
    bintextpos,  # position of the bin annotation in panel coordinates
    bintextsize,  # text size of the bin annotations
    figsize,  # figure dimensions in inches
    show,  # display the finished figure
    colorbar,  # colorbar identifying the parameter values
    colorbarshrink,  # scale factor for the colorbar length
    markersize,  # marker size for the plotted samples
    rescale,  # enable the per-panel power-of-ten scaling
    alphatextpos,  # alpha rescale label position in panel coordinates
    ydecades,  # with rescale, cap on the shared y-range in decades
    legendfontsize,  # legend text size
):
    """The panel grid every theta / ell cluster plotter draws.

    The public functions only slice their arrays into the layout
    below and pick the labels; the figure logic (glued panels,
    rescale, colorbar, styles, legends) lives here once.

    Arguments:
      X            = list of 1D arrays, one per list entry: the x axis of
                     that entry (theta in arcmin, or ell). Entries may
                     differ in their x grid (a change of binning) as long as
                     no reference is given.
      Y            = list of 4D arrays (n_x, n_curve, n_col, n_row), one per
                     list entry: n_curve richness curves inside each of the
                     n_col x n_row panels.
      X_ref, Y_ref = None, or the x axis and one such array used as the
                     ratio reference; every entry must then sit on the
                     reference's x grid.
      data         = None, or (x, values, errors): the x axis of the
                     measurements and arrays in the layout of one Y entry
                     (errors may be None); NaN entries are skipped, and
                     with default limits the drawn points widen the axes.

      bintext      = n_col x n_row nested list of the panel labels.
      curvelabel   = one legend label per richness curve.
      xlabel, ylabel, ylabelglued = axis labels: ylabel on the first column
          of the per-panel layout, ylabelglued once for the rescaled grid.
      xlim         = x-axis range; None spans the positive finite values of
                     every X grid and of the drawn measurements.

      param, colorbarlabel, marker, linestyle, linewidth, ylim, cmap,
      legend, legendloc, richnesslegend, datalabel, yaxislabelsize,
      yaxisticklabelsize, xaxisticklabelsize, xaxislabelsize, bintextpos,
      bintextsize, figsize, show, colorbar, colorbarshrink, markersize,
      rescale, alphatextpos, ydecades, legendfontsize = the options of the
          public functions (documented in plot_gammat_cluster_tomo), passed
          through unchanged. ylim = None and the omitted ydecades
          (_DEFAULT_YDECADES) are resolved here, so the limits can grow
          for the data.

    Returns:
      0 on malformed input, such as a panel without finite values (a
      printed message names the problem), None after drawing, or
      (fig, axes) when show is None, False or 0; axes is
      1D for a single row of panels, 2D (row, column) otherwise.

    Side effects: one UserWarning counts the skipped nonfinite curve
    points, and one counts the drawn measurements outside the final
    limits.
    """
    toggles = _parse_toggles(
        rescale=rescale,
        richnesslegend=richnesslegend,
        show=show,
        colorbar=colorbar,
    )
    if toggles is None:
        return 0
    rescale, richnesslegend, show, colorbar = toggles
    ylim_is_default = ylim is None
    if ylim_is_default:
        ylim = [0.75, 1.25]
    default_ydecades = ydecades is _DEFAULT_YDECADES
    if default_ydecades:
        ydecades = 4

    (
        ncurve,
        ncol,
        nrow,
    ) = Y[0].shape[1:]
    nentry = len(Y)

    # every check runs before a figure exists: malformed input prints
    # a message naming the problem and returns 0. any(test for ...)
    # is True when the test holds for at least one list entry; zip
    # pairs each entry's x axis with its array.
    if any(y.shape[0] != len(x) for (x, y) in zip(X, Y)):
        print("Bad Input (number of theta / ell)")
        return 0
    # shape[1:] drops the x axis: the bins must agree between the
    # entries, the x grid may differ
    if any(y.shape[1:] != Y[0].shape[1:] for y in Y):
        print("Bad Input (list entries with different bins)")
        return 0
    if not (Y_ref is None):
        if Y_ref.shape[1:] != Y[0].shape[1:] or Y_ref.shape[0] != len(X_ref):
            print("Bad Input (reference shape)")
            print(f"shape = {Y[0].shape}, shape_REF = {Y_ref.shape}")
            return 0
        if any(not np.array_equal(x, X_ref) for x in X):
            print("inconsistent theta / ell bins")
            return 0
    if not _curve_labels_match(nentry=nentry, param=param, legend=legend):
        return 0
    if not (data is None):
        if (3 != len(data) or np.shape(data[1]) != (len(data[0]),) + Y[0].shape[1:]
                or (data[2] is not None and np.shape(data[2]) != np.shape(data[1]))):
            print("Bad Input (data shape)")
            return 0
        if not (Y_ref is None) and not np.array_equal(data[0], X_ref):
            print("inconsistent theta / ell bins (data)")
            return 0

    if not _styles_valid(marker=marker, linestyle=linestyle, linewidth=linewidth):
        return 0
    marker, linestyle, linewidth = _normalize_styles(marker, linestyle, linewidth)

    # rescale=1: alpha[i,j] holds the log10 of the per-panel factor;
    # multiplied in, every panel's maximum lands in [1, 10), so one
    # common y-range (yglued) serves the whole glued grid. Panels
    # that are identically zero keep alpha = 0 and are skipped. A
    # reference switches rescale off: the ratios are dimensionless
    # and already share one linear band.
    rescale = Y_ref is None and rescale
    alpha = np.zeros((ncol, nrow))
    excluded = np.zeros((ncol, nrow), dtype=bool)
    panel_limits = {}
    measurements = {}
    yglued = [np.inf, -np.inf]
    measured_glued = [np.inf, -np.inf]
    yratio = [ylim[0]-1., ylim[1]-1.]
    xlim_is_default = xlim is None
    if xlim_is_default:
        # (x,) wraps each grid in the one-entry tuple _angular_range reads
        xlim = _angular_range([(x,) for x in X])
        if xlim is None:
            print("Bad Input (theta / ell: no positive finite coordinates)")
            return 0

    # One pass over the panels before any figure exists. A panel whose
    # curves (or reference) are identically zero holds a pair the
    # dataset does not have: it is drawn as an "excluded" placeholder,
    # since zeros can be neither log scaled nor used as a ratio
    # reference, and its data enter no limit. Every other panel gets
    # the range of its finite model values here.
    for i in range(ncol):
        for j in range(nrow):
            excluded[i,j] = all(not np.any(y[:,:,i,j]) for y in Y)
            if Y_ref is not None:
                excluded[i,j] |= not np.any(Y_ref[:,:,i,j])
            if excluded[i,j]:
                continue
            model = [np.abs(y[:,:,i,j].ravel()) for y in Y]
            if Y_ref is None:
                if rescale:
                    alpha[i,j], low, high = _scaled_panel(model)
                    if low is None:
                        _bad_panel_limits([_finite_maximum(v) for v in model])
                        return 0
                    minima, maxima = [low], [high]
                else:
                    minima = [_positive_minimum(v) for v in model]
                    maxima = [_finite_maximum(v) for v in model]
                limits = _padded_limits(minima, maxima, ylim)
                if limits is None:
                    _bad_panel_limits(maxima)
                    return 0
                panel_limits[i,j] = limits
            else:
                plotted = [_fractional_difference(y[:,:,i,j], Y_ref[:,:,i,j])
                           for y in Y]
                if not any(np.isfinite(v).any() for v in plotted):
                    print("Bad Input (panel values: no finite values)")
                    return 0

            # with default limits the drawn data and their usable error
            # bars widen the x range and the y range. With rescale and the
            # default ydecades they are collected in measured_glued, so the
            # four-decade cap applies to the curves alone.
            if data is not None:
                coordinate = np.asarray(data[0])
                for c in range(ncurve):
                    d = np.asarray(data[1])[:,c,i,j]
                    err = None if data[2] is None else np.asarray(data[2])[:,c,i,j]
                    ref = None if Y_ref is None else Y_ref[:,c,i,j]
                    d, err, keep = _measurement_data(
                        coordinate, d, err, ref, factor=10.0**alpha[i,j],
                        magnitude=True,
                    )
                    keep &= 0 < coordinate
                    measurements[i,j,c] = d, err, keep
                    if xlim_is_default and np.any(keep):
                        _extend_limits(xlim, [np.min(coordinate[keep]),
                                              np.max(coordinate[keep])])
                    if ylim_is_default:
                        bounds = _measurement_range(d, err, keep, Y_ref is None)
                        if bounds is not None:
                            if Y_ref is None:
                                if rescale and default_ydecades:
                                    _extend_limits(measured_glued, bounds)
                                else:
                                    limits = panel_limits[i,j]
                                    if bounds[0] < limits[0] or bounds[1] > limits[1]:
                                        _extend_limits(
                                            limits,
                                            _padded_limits([bounds[0]], [bounds[1]], ylim),
                                        )
                            else:
                                _extend_limits(yratio, bounds)
            if rescale:
                _extend_limits(yglued, panel_limits[i,j])

    # the glued range is the union of the panel ranges; ydecades raises
    # its floor to ydecades below the ceiling, and with the default
    # ydecades and ylim the padded range of the data then widens it
    if rescale:
        if not np.isfinite(yglued).all():
            print("Bad Input (rescale: no positive finite values for log scale)")
            return 0
        if ydecades is not None:
            yglued[0] = max(yglued[0], yglued[1]/10.0**ydecades)
        if default_ydecades and ylim_is_default and np.isfinite(measured_glued).all():
            if measured_glued[0] < yglued[0] or measured_glued[1] > yglued[1]:
                _extend_limits(
                    yglued,
                    _padded_limits([measured_glued[0]], [measured_glued[1]], ylim),
                )

    # sharex/sharey tie the panels' axis limits together; the glued
    # branch also zeroes wspace and hspace, the gaps between panels,
    # so neighbors touch edge to edge. squeeze=False keeps axes 2D
    # even for a single row, so one loop serves rows and grids.
    glued = Y_ref is not None or rescale
    if not glued:
        fig, axes = plt.subplots(
            nrows = nrow,
            ncols = ncol,
            figsize = figsize,
            sharex = True,
            sharey = False,
            squeeze = False,
            gridspec_kw = {'wspace': 0.25, 'hspace': 0.05},
        )
    else:
        fig, axes = plt.subplots(
            nrows = nrow,
            ncols = ncol,
            figsize = figsize,
            sharex = True,
            sharey = True,
            squeeze = False,
            gridspec_kw = {'wspace': 0, 'hspace': 0},
        )

    bar = None
    if param is not None and colorbar:
        bar = _sweep_colorbar(
            fig,
            axes,
            param,
            colorbarlabel,
            cmap,
            colorbarshrink,
        )

    # color follows the list entry, line style the richness curve;
    # with one entry the color follows the richness curve, with one
    # richness curve the styles follow the entries (module docstring)
    cm = plt.get_cmap(cmap)
    entrycolor = _entry_colors(
        nentry,
        param,
        cmap,
        bar,
    )
    curvecolor = [cm(c/ncurve) for c in range(ncurve)]
    if linestyle is None:
        linestyle = _RICHNESS_LINESTYLES if 1 < ncurve else ['solid']
    if linewidth is None:
        linewidth = [1.0]

    def style(
        e,  # index of the parameter-sweep entry
        c,  # index of the richness curve
    ):
        """Returns the line keywords of list entry e, richness curve c.

        A dict with the color and either the line style and width or
        an open marker; ax.plot and Line2D receive it as keywords.
        """
        # k is the index the line styles follow; % wraps it around,
        # so a list shorter than the curves is cycled
        k = c if 1 < ncurve else e
        color = entrycolor[e] if 1 < nentry else curvecolor[c]
        if marker is None:
            return dict(
                color = color,
                linewidth = linewidth[k % len(linewidth)],
                linestyle = linestyle[k % len(linestyle)],
            )
        return dict(
            color = color,
            markerfacecolor = 'None',
            marker = marker[k % len(marker)],
            markeredgecolor = color,
            linestyle = 'None',
            markersize = markersize,
        )

    skipped = 0
    clipped = 0
    # axes[j,i] is the panel at row j and column i
    for i in range(ncol):
        for j in range(nrow):
            ax = axes[j,i]
            ax.set_xlim(xlim)

            if Y_ref is None:
                if rescale:
                    ax.set_ylim(yglued)
                    ax.set_yscale('log')
                elif excluded[i,j]:
                    ax.set_yticks([])
                else:
                    ax.set_ylim(panel_limits[i,j])
                    ax.set_yscale('log')
            else:
                ax.set_ylim(yratio)
                ax.set_yscale('linear')

            ax.set_xscale('log')

            if 0 == i:
                if Y_ref is None:
                    # with rescale the y label is global: one fig.supylabel
                    if not rescale:
                        ax.set_ylabel(ylabel, fontsize=yaxislabelsize)
                else:
                    ax.set_ylabel("frac. diff.", fontsize=yaxislabelsize)
            # which='both' also sizes the minor tick numbers a log
            # axis prints when a panel spans less than a decade
            ax.tick_params(
                axis='y',
                which='both',
                labelsize=yaxisticklabelsize,
            )
            ax.tick_params(
                axis='x',
                which='both',
                labelsize=xaxisticklabelsize,
            )

            if j == nrow-1:
                ax.set_xlabel(xlabel, fontsize=xaxislabelsize)

            # transform=transAxes puts the text in panel fractions: (0, 0)
            # is the panel's lower-left corner, (1, 1) its upper-right
            ax.text(
                bintextpos[0],
                bintextpos[1],
                bintext[i][j],
                horizontalalignment = 'center',
                verticalalignment = 'center',
                fontsize = bintextsize,
                transform = ax.transAxes,
            )

            if excluded[i,j]:
                ax.text(
                    0.5,
                    0.5,
                    "excluded",
                    horizontalalignment = 'center',
                    verticalalignment = 'center',
                    fontsize = bintextsize,
                    transform = ax.transAxes,
                )
                continue

            if rescale:
                expo = int(alpha[i,j])
                ax.text(
                    alphatextpos[0],
                    alphatextpos[1],
                    "$\\alpha=1$" if 0 == expo else f"$\\alpha=10^{{{expo}}}$",
                    horizontalalignment = 'left',
                    verticalalignment = 'center',
                    fontsize = bintextsize,
                    transform = ax.transAxes,
                )

            # 10**alpha = 1 unless rescale is on for this panel
            fac = 10.0**alpha[i,j]
            for c in range(ncurve):
                ref = None if Y_ref is None else Y_ref[:,c,i,j]
                for e, y in enumerate(Y):
                    if Y_ref is None:
                        # nonfinite points are skipped and counted; a zero
                        # is finite but has no place on the log axis, so
                        # NaN breaks the line there without a count
                        tmp = np.abs(y[:,c,i,j])*fac
                        coordinate, tmp, count = _finite_plot_data(X[e], tmp)
                        tmp = np.where(0 < tmp, tmp, np.nan)
                    else:
                        tmp = _fractional_difference(y[:,c,i,j], ref)
                        coordinate, tmp, count = _finite_plot_data(X[e], tmp)
                    skipped += count
                    ax.plot(coordinate, tmp, **style(e, c))

                # only the kept points are drawn (the scale cuts arrive as
                # NaN). With a sweep the data are black, else they take the
                # color of their richness curve.
                if data is not None:
                    d, err, keep = measurements[i,j,c]
                    coordinate = np.asarray(data[0])
                    ax.errorbar(
                        coordinate[keep],
                        d[keep],
                        yerr=None if err is None else err[keep],
                        fmt='o',
                        color='black' if 1 < nentry else curvecolor[c],
                        markersize=markersize,
                        capsize=2,
                        elinewidth=0.8,
                    )
                    clipped += _clipped_points(coordinate, d, keep,
                                               ax.get_xlim(), ax.get_ylim())

    if rescale:
        # the minus sign otherwise staggers the stacked y numbers
        _align_log_ticklabels(axes[:,0])

    if glued:
        # glued panels put a neighbor's edge tick number on the same
        # spot: prune the y labels at interior row boundaries and the
        # x labels at interior column boundaries. matplotlib only
        # computes tick positions when it needs them (at draw time,
        # or when the labels are asked for), and the pruning reads
        # them, so the labels are asked for first.
        for ax in axes[:,0]:
            ax.get_yticklabels()
        for ax in axes[nrow-1,:]:
            ax.get_xticklabels()
        if 1 < nrow:
            if Y_ref is None:
                _hide_glued_edge_ticklabels(
                    [
                        (
                            axes[j,0],
                            j == nrow-1,
                            0 == j,
                        )
                        for j in range(nrow)
                    ],
                    yglued[0],
                    yglued[1],
                )
            else:
                _hide_glued_edge_ticklabels(
                    [
                        (
                            axes[j,0],
                            j == nrow-1,
                            0 == j,
                        )
                        for j in range(nrow)
                    ],
                    yratio[0],
                    yratio[1],
                    log = False,
                )
        if 1 < ncol:
            _hide_glued_edge_ticklabels(
                [
                    (
                        axes[nrow-1,i],
                        0 == i,
                        i == ncol-1,
                    )
                    for i in range(ncol)
                ],
                xlim[0],
                xlim[1],
                axis = "x",
            )

    if rescale:
        _glued_supylabel(fig, axes[:,0], ylabelglued, yaxislabelsize)

    # the legend keys what the line properties mean, not the plotted
    # lines: Line2D([], []) is a line with no data points, it never
    # draws inside a panel and exists only as a legend key (a "proxy
    # handle" in matplotlib terms). One key per list entry when
    # legend is given, then one per richness curve.
    handles, labels = [], []
    if not (legend is None):
        for e in range(nentry):
            handles.append(matplotlib.lines.Line2D(
                [],
                [],
                **style(e, 0),
            ))
            labels.append(legend[e])
    if richnesslegend and 1 < ncurve:
        for c in range(ncurve):
            key = style(0, c)
            if 1 < nentry:
                # the color belongs to the sweep: a black key shows
                # the line style alone
                key['color'] = 'black'
                if not (marker is None):
                    key['markeredgecolor'] = 'black'
            handles.append(matplotlib.lines.Line2D(
                [],
                [],
                **key,
            ))
            labels.append(curvelabel[c])
    if not (data is None or datalabel is None):
        handles.append(
            matplotlib.lines.Line2D(
                [],
                [],
                color = 'black',
                marker = 'o',
                linestyle = 'None',
                markersize = markersize,
            ),
        )
        labels.append(datalabel)
    if handles:
        _proxy_legend(
            fig,
            axes,
            handles,
            labels,
            legendloc,
            legendfontsize,
        )

    # a single row is returned 1D, as the galaxy row plotters do
    axes = axes[0,:] if 1 == nrow else axes
    _warn_nonfinite(skipped)
    if clipped:
        warnings.warn(f"Plot limits clipped {clipped} measured data points.",
                      UserWarning, stacklevel=2)
    # show is a Boolean from _parse_toggles: True displays the figure
    # through plt.show(); False returns the open figure and its axes.
    if show:
        plt.show()
    else:
        return (fig, axes)


def plot_N_cluster(
    N,  # list of 2D arrays (n_richness, n_cluster_z), one per curve
    N_ref = None,  # None, or one 2D array used as the ratio reference
    param = None,  # list of parameter values
    colorbarlabel = None,  # colorbar label (LaTeX string), or None
    richness_edges = None,  # the n_richness + 1 richness-bin edges, or None
    data = None,  # measured data points and their uncertainties
    marker = None,  # list of matplotlib markers cycled across curves
    linestyle = None,  # line styles for the curves
    linewidth = None,  # line widths for the curves
    ylim = None,  # without N_ref, multipliers on the min/max of the counts
    cmap = 'gist_rainbow',  # colormap for the parameter sweep
    legend = None,  # one label per curve, or None
    legendloc = None,  # position of the legend
    datalabel = None,  # legend label for the measured data
    yaxislabelsize = 16,  # vertical-axis label size
    yaxisticklabelsize = 10,  # vertical-axis tick label size
    xaxisticklabelsize = 14,  # horizontal-axis tick label size
    bintextpos = None,  # position of the bin annotation in panel coordinates
    bintextsize = 15,  # text size of the bin annotations
    figsize = (16, 5),  # figure dimensions in inches
    show = 1,  # 1 draws the figure; None returns (fig, axes)
    colorbar = 1,  # None suppresses the colorbar even with param set
    colorbarshrink = 1.0,  # scale factor for the colorbar length
    markersize = 4,  # marker size for the plotted samples
    ylabel = r"$N$",  # y-axis label without N_ref
    legendfontsize = None,  # legend text size in points, or None
    xaxislabelsize = 16,  # horizontal-axis label size
):
    """One panel per cluster redshift bin of the cluster counts.

    The x axis is the richness: each curve is a staircase with one
    step per richness bin. Without N_ref each curve is the count N
    on a log scale; with N_ref each curve is the fractional
    difference N / N_ref - 1.

    The counts of the redshift bins are of the same order, so the row
    is glued in both cases and shares one y-range (no per-panel
    rescale).

    Arguments:
      N                    = list of 2D arrays (n_richness, n_cluster_z),
                             one per curve, as the notebook N_cluster
                             wrapper returns them.
      N_ref                = None, or one 2D array used as the ratio
                             reference.
      param                = list of parameter values (one per curve)
                             coloring the curves and the colorbar, or None.
      data                 = None, or (values, errors): 2D arrays in the
                             layout of one N entry, drawn as points with
                             error bars at the bin centers (errors may be
                             None); NaN entries are skipped, and without
                             N_ref so are counts <= 0 (log axis).
      datalabel            = the data's legend label, or None for no legend
                             entry.

      marker               = one matplotlib marker or a list cycled across curves
                             (points at the bin centers instead of steps),
                             or None for steps.
      linestyle, linewidth = one style or a list cycled across curves, or
                             None (module docstring).
      cmap                 = colormap for the parameter sweep.
      markersize           = marker size in points.

      richness_edges       = the n_richness + 1 edges of the richness bins:
                             the steps then span the bins on a log axis with
                             one tick per edge. None draws the steps against
                             the bin number, counted from 1 (default: None).
      ylim                 = without N_ref, multipliers on the min/max of
                             the counts; with it, the band around 1 (drawn
                             as ylim - 1). None uses [0.75, 1.25] and widens
                             the range to the drawn data and their usable
                             error bars; an explicit ylim is kept, and a
                             warning counts the data it hides
                             (default: None).
      yaxislabelsize       = font size in points of the y-axis label.
      yaxisticklabelsize   = font size in points of the y-axis tick numbers.
      xaxisticklabelsize   = font size in points of the x-axis tick numbers.
      ylabel               = y-axis label without N_ref.
      xaxislabelsize       = font size in points of the x-axis label.

      colorbarlabel        = colorbar label (LaTeX string), or None.
      legend               = one label per curve, or None.
      legendloc            = None lays the legend right above the panels,
                             centered on them; an (x, y) pair in figure
                             fractions places its lower-left corner anywhere
                             (default: None).
      colorbar             = None, False or 0 suppresses the colorbar even with
                             param set.
      colorbarshrink       = scale factor for the colorbar length.
      legendfontsize       = entry font size in points; None follows
                             matplotlib's legend.fontsize rcParam.

      bintextpos           = position of the bin annotation in panel
                             coordinates.
      bintextsize          = text size of the bin annotations.
      figsize              = figure dimensions in inches.
      show                 = 1 or True draws the figure; None, False or 0 returns
                             (fig, axes).

    Returns:
      0 on malformed input, such as a panel without finite values (a
      printed message names the problem), None after drawing, or
      (fig, axes) when show is None, False or 0; axes is
      the 1D array of panels, one per cluster z bin.
    """

    toggles = _parse_toggles(show=show, colorbar=colorbar)
    if toggles is None:
        return 0
    show, colorbar = toggles
    ylim_is_default = ylim is None
    if ylim_is_default:
        ylim = [0.75, 1.25]
    if bintextpos is None:
        bintextpos = [0.8, 0.85]

    if not _nonempty_entries(N):
        print("Bad Input (N: supply a nonempty sequence of count arrays)")
        return 0
    N = [np.asarray(n) for n in N]
    if 2 != N[0].ndim or 0 in N[0].shape:
        print("Bad Input (N: count arrays need nonempty 2D richness and cluster axes)")
        return 0
    nrichness, ncluster = N[0].shape
    nentry = len(N)

    if any(n.shape != N[0].shape for n in N):
        print("Bad Input (list entries of different shapes)")
        return 0
    if not (N_ref is None):
        N_ref = np.asarray(N_ref)
        if N_ref.shape != N[0].shape:
            print(f"Bad Input (N_ref: shape {N_ref.shape}; expected {N[0].shape})")
            return 0
    if richness_edges is not None:
        try:
            edges = np.asarray(richness_edges, dtype=float)
        except (TypeError, ValueError):
            print("Bad Input (richness_edges: require numeric edges)")
            return 0
        if edges.ndim != 1 or len(edges) != nrichness + 1:
            print("Bad Input (number of richness edges)")
            return 0
        if (not np.all(np.isfinite(edges)) or np.any(edges <= 0)
                or np.any(np.diff(edges) <= 0)):
            print("Bad Input (richness_edges: require finite, positive, increasing edges)")
            return 0
    if not _curve_labels_match(nentry=nentry, param=param, legend=legend):
        return 0
    if (data is not None and
            (len(data) != 2 or np.shape(data[0]) != N[0].shape or
             (data[1] is not None and np.shape(data[1]) != N[0].shape))):
        print(f"Bad Input (data: values and errors must match {N[0].shape})")
        return 0

    if not _styles_valid(marker=marker, linestyle=linestyle, linewidth=linewidth):
        return 0
    marker, linestyle, linewidth = _normalize_styles(marker, linestyle, linewidth)

    # the step edges and the points' x positions: the richness edges
    # with geometric bin centers (log axis), or the bin numbers 1 to
    # n_richness (counted from 1, like every label) with the edges
    # halfway between them
    if richness_edges is None:
        edges = np.arange(nrichness + 1) + 0.5
        center = np.arange(nrichness) + 1.0
    else:
        center = np.sqrt(edges[:-1]*edges[1:])

    # the row is glued (zero wspace) and shares its y axis in both
    # modes: without a reference the range covers every redshift bin
    fig, axes = plt.subplots(
        nrows = 1,
        ncols = ncluster,
        figsize = figsize,
        sharex = True,
        sharey = True,
        squeeze = False,
        gridspec_kw = {'wspace': 0, 'hspace': 0},
    )
    axes = axes[0,:]

    bar = None
    if param is not None and colorbar:
        bar = _sweep_colorbar(
            fig,
            axes,
            param,
            colorbarlabel,
            cmap,
            colorbarshrink,
        )

    color = _entry_colors(
        nentry,
        param,
        cmap,
        bar,
    )
    if linestyle is None:
        linestyle = ['solid']
    if linewidth is None:
        linewidth = [1.5]

    if N_ref is None:
        minima = [_positive_minimum(n) for n in N]
        maxima = [_finite_maximum(n) for n in N]
        yrange = _padded_limits(minima, maxima, ylim)
        if yrange is None:
            _bad_panel_limits(maxima)
            plt.close(fig)
            return 0
    else:
        yrange = [ylim[0] - 1., ylim[1] - 1.]
        if not any(np.isfinite(_fractional_difference(n, N_ref)).any() for n in N):
            print("Bad Input (N: no finite values)")
            plt.close(fig)
            return 0

    # with ylim = None the drawn data and their usable error bars widen
    # the shared range: directly on the linear ratio band, padded by ylim
    # on the log axis of the counts
    measured = None
    if data is not None:
        measured = _measurement_data(
            center[:, None], data[0], data[1], N_ref,
        )
        if ylim_is_default:
            bounds = _measurement_range(*measured, log_axis=N_ref is None)
            if bounds is not None:
                if N_ref is not None:
                    _extend_limits(yrange, bounds)
                elif bounds[0] < yrange[0] or bounds[1] > yrange[1]:
                    _extend_limits(
                        yrange,
                        _padded_limits([bounds[0]], [bounds[1]], ylim),
                    )
    skipped = 0
    clipped = 0

    # one panel per cluster redshift bin in a single row: axes[i] is
    # column i, and the [:,i] slices read the counts of that bin
    for i in range(ncluster):
        ax = axes[i]
        ax.set_xlim([edges[0], edges[-1]])
        ax.set_ylim(yrange)
        ax.set_yscale('log' if N_ref is None else 'linear')
        if richness_edges is None:
            ax.set_xticks(center)
        else:
            # one plain number per richness edge instead of the powers
            # of ten of a log axis (the edges span about one decade)
            ax.set_xscale('log')
            ax.set_xticks(edges)
            ax.set_xticklabels(["%g" % x for x in edges])
            ax.minorticks_off()

        if 0 == i:
            ax.set_ylabel(
                ylabel if N_ref is None else "frac. diff.",
                fontsize=yaxislabelsize,
            )
        ax.tick_params(
            axis='y',
            which='both',
            labelsize=yaxisticklabelsize,
        )
        ax.tick_params(
            axis='x',
            which='both',
            labelsize=xaxisticklabelsize,
        )
        ax.set_xlabel(
            "richness bin" if richness_edges is None else r"$\lambda$",
            fontsize=xaxislabelsize,
        )

        # transform=transAxes puts the text in panel fractions: (0, 0)
        # is the panel's lower-left corner, (1, 1) its upper-right
        ax.text(
            bintextpos[0],
            bintextpos[1],
            "$(" + str(i+1) + ")$",
            horizontalalignment = 'center',
            verticalalignment = 'center',
            fontsize = bintextsize,
            transform = ax.transAxes,
        )

        for e, n in enumerate(N):
            tmp = n[:,i] if N_ref is None else _fractional_difference(n[:,i],
                                                                       N_ref[:,i])
            _, tmp, count = _finite_plot_data(center, tmp)
            skipped += count
            if N_ref is None:
                tmp = np.where(0 < tmp, tmp, np.nan)
            if marker is None:
                # stairs draws one horizontal step per bin between
                # consecutive edges; baseline=None leaves out the
                # vertical drops to zero at both ends
                ax.stairs(
                    tmp,
                    edges,
                    baseline = None,
                    color = color[e],
                    linewidth = linewidth[e % len(linewidth)],
                    linestyle = linestyle[e % len(linestyle)],
                )
            else:
                ax.plot(
                    center,
                    tmp,
                    color = color[e],
                    markerfacecolor = 'None',
                    marker = marker[e % len(marker)],
                    markeredgecolor = color[e],
                    linestyle = 'None',
                    markersize = markersize,
                )

        if measured is not None:
            d, err, keep = measured
            d = d[:,i]
            err = None if err is None else err[:,i]
            keep = keep[:,i]
            ax.errorbar(
                center[keep],
                d[keep],
                yerr=None if err is None else err[keep],
                fmt='o',
                color='black',
                markersize=markersize,
                capsize=3,
                elinewidth=0.8,
            )
            clipped += _clipped_points(center, d, keep, ax.get_xlim(), ax.get_ylim())

    if N_ref is None and 3.0 >= np.log10(yrange[1]/yrange[0]):
        # counts read best as plain numbers: ticks at 1, 2 and 5
        # times each power of ten, written out in full (a log axis
        # would otherwise label only the powers of ten, often a
        # single one over the range of the counts).
        #
        # The panels share their y axis, so setting the first one sets
        # them all. Over more than three decades the 1-2-5 ticks would
        # crowd the axis, so the default powers-of-ten labels stay.
        axes[0].yaxis.set_major_locator(
            matplotlib.ticker.LogLocator(
                base = 10.0,
                subs = (
                    1.0,
                    2.0,
                    5.0,
                ),
            ),
        )
        # The formatter writes plain numbers such as 200.
        def count_tick(value, position):
            return "%g" % value

        axes[0].yaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(count_tick),
        )
        axes[0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())

    # the row is glued horizontally, so the clash is between the x
    # tick labels at interior panel boundaries. matplotlib only
    # computes tick positions when it needs them, and the pruning
    # reads them, so the labels are asked for first.
    for ax in axes:
        ax.get_xticklabels()
    _hide_glued_edge_ticklabels(
        [
            (
                axes[i],
                0 == i,
                i == ncluster-1,
            )
            for i in range(ncluster)
        ],
        edges[0],
        edges[-1],
        axis = "x",
        log = not (richness_edges is None),
    )

    # proxy handles (lines without data points) key the curves and
    # the data, since a staircase has no single line to point at
    handles, labels = [], []
    if not (legend is None):
        for e in range(nentry):
            if marker is None:
                handles.append(
                    matplotlib.lines.Line2D(
                        [],
                        [],
                        color = color[e],
                        linewidth = linewidth[e % len(linewidth)],
                        linestyle = linestyle[e % len(linestyle)],
                    ),
                )
            else:
                handles.append(
                    matplotlib.lines.Line2D(
                        [],
                        [],
                        color = color[e],
                        markerfacecolor = 'None',
                        marker = marker[e % len(marker)],
                        linestyle = 'None',
                        markersize = markersize,
                    ),
                )
            labels.append(legend[e])
    if not (data is None or datalabel is None):
        handles.append(
            matplotlib.lines.Line2D(
                [],
                [],
                color = 'black',
                marker = 'o',
                linestyle = 'None',
                markersize = markersize,
            ),
        )
        labels.append(datalabel)
    if handles:
        _proxy_legend(
            fig,
            axes,
            handles,
            labels,
            legendloc,
            legendfontsize,
        )

    _warn_nonfinite(skipped)
    if clipped:
        warnings.warn(f"Plot limits clipped {clipped} measured data points.",
                      UserWarning, stacklevel=2)
    # show is a Boolean from _parse_toggles: True displays the figure
    # through plt.show(); False returns the open figure and its axes.
    if show:
        plt.show()
    else:
        return (fig, axes)


def _lensing_panels(
    theta_y,  # list of (theta, y) pairs, one per list entry
    y_ref,  # None, or one such pair used as the ratio reference
    data,  # None, or (theta, values, errors) in the same layout
    richness,  # cluster richness bins selected for the plot
    richnesslabel,  # labels for the cluster richness bins
    thetashow,  # angular coordinates included in the figure
    ylabel,  # vertical-axis label
    ylabelglued,  # vertical-axis label for the joined panels
    **options,  # every other keyword argument
):
    """Slices cluster lensing arrays into panels and draws them.

    Shared by plot_gammat_cluster_tomo and plot_sigma_cluster_tomo,
    which differ only in their y labels.

    Arguments:
      theta_y             = list of (theta, y) pairs, y a 4D array (n_theta,
                            n_richness, n_cluster_z, n_source).
      y_ref               = None, or one such pair used as the ratio
                            reference.
      data                = None, or (theta, values, errors) in the same
                            layout.
      richness, richnesslabel, thetashow = as in the public functions.
      ylabel, ylabelglued = the y label of the per-panel layout and the
                            single label of the rescaled, glued grid.
      options             = every other keyword argument, gathered by
                            **options into a dict and handed on unchanged to
                            _plot_cluster_panels.

    Returns:
      0 on malformed input caught here (a printed message names the
      problem), otherwise what _plot_cluster_panels returns.
    """

    if not _nonempty_entries(theta_y):
        print("Bad Input (curves: supply a nonempty sequence of arrays)")
        return 0
    if not _angular_curves_match(
        curves=theta_y,
        reference=y_ref,
        ndim=4,
    ):
        print("Bad Input (cluster lensing needs one grid per curve and matching bins)")
        return 0
    reference = None if y_ref is None else y_ref[1]
    if not _check_unsliced_shapes([pair[1] for pair in theta_y], reference, data):
        return 0

    (theta, y) = theta_y[0]
    (
        ntheta,
        nrichness,
        ncluster,
        nsource,
    ) = np.shape(y)

    if ntheta != len(theta):
        print(f"Bad Input (theta: {len(theta)} values for {ntheta} samples; match grids)")
        return 0
    sel = _select_bins(nrichness, richness)
    if sel is None:
        print("Bad Input (richness: use integer bin indices inside the array)")
        return 0
    if richnesslabel is not None and (not _label_sequence(richnesslabel)
                                      or len(richnesslabel) != nrichness):
        print("Bad Input (number of richness labels)")
        return 0


    # the panel layout (n_x, n_curve, n_col, n_row) is the array's
    # own axis order: richness curves, cluster z columns, source
    # rows; only the richness selection is applied
    Y = [np.asarray(g)[:,sel,:,:] for (t, g) in theta_y]
    Y_ref = None if y_ref is None else np.asarray(y_ref[1])[:,sel,:,:]
    if not (data is None):
        data = (
            data[0],
            np.asarray(data[1])[:,sel,:,:],
            None if data[2] is None else np.asarray(data[2])[:,sel,:,:],
        )
    if richnesslabel is None:
        richnesslabel = [r"$\lambda$ bin %d" % (nl+1) for nl in range(nrichness)]

    # bintext[i][j] = "(i+1,j+1)" labels the panel of cluster z bin i
    # (column) and source bin j (row): labels count bins from 1
    return _plot_cluster_panels(
        X = [np.asarray(t) for (t, g) in theta_y],
        Y = Y,
        X_ref = None if y_ref is None else np.asarray(y_ref[0]),
        Y_ref = Y_ref,
        data = data,
        bintext = [
            ["$(" + str(i+1) + "," + str(j+1) + ")$" for j in range(nsource)]
            for i in range(ncluster)
        ],
        curvelabel = [richnesslabel[nl] for nl in sel],
        xlabel = r"$\theta$ [arcmin]",
        ylabel = ylabel,
        ylabelglued = ylabelglued,
        xlim = thetashow,
        **options,
    )


def plot_gammat_cluster_tomo(
    theta_gammat,  # list of (theta, gammat) pairs, one per list entry
    gammat_ref = None,  # None, or one (theta, gammat) pair used as the ratio reference
    param = None,  # list of parameter values
    colorbarlabel = None,  # colorbar label (LaTeX string), or None
    richness = None,  # richness bins drawn, counted from 0; None draws every bin
    data = None,  # measured data points and their uncertainties
    marker = None,  # list of matplotlib markers
    linestyle = None,  # line styles for the curves
    linewidth = None,  # line widths for the curves
    ylim = None,  # without gammat_ref, multipliers on each panel's min/max
    cmap = 'gist_rainbow',  # colormap for the parameter sweep
    legend = None,  # one label per list entry, or None
    legendloc = None,  # None (the default) lays the legend right above the panels
    richnesslabel = None,  # labels for the cluster richness bins
    richnesslegend = 1,  # None suppresses the richness line-style legend
    datalabel = None,  # legend label for the measured data
    yaxislabelsize = 16,  # vertical-axis label size
    yaxisticklabelsize = 10,  # vertical-axis tick label size
    xaxisticklabelsize = 20,  # horizontal-axis tick label size
    bintextpos = None,  # position of the bin annotation in panel coordinates
    bintextsize = 15,  # text size of the bin annotations
    figsize = (16, 13),  # figure dimensions in inches
    show = 1,  # 1 draws the figure; None returns (fig, axes)
    colorbar = 1,  # None suppresses the colorbar even with param set
    colorbarshrink = 0.5,  # scale factor for the colorbar length
    markersize = 3,  # marker size for the plotted samples
    thetashow = None,  # x-axis range in arcmin
    rescale = None,  # 1 multiplies each panel by its own power of ten
    alphatextpos = None,  # alpha rescale label position in panel coordinates
    ydecades = _DEFAULT_YDECADES,  # with rescale, cap on the shared y-range in decades
    ylabel = r"$\alpha\,|\gamma_{t}(\theta)|$",  # with rescale, the single global y-axis label of the glued grid
    legendfontsize = None,  # legend text size
    xaxislabelsize = 16,  # horizontal-axis label size
):
    """Panel grid of the cluster tangential shear gamma_t(theta).

    One panel per (cluster z bin, source bin) pair: columns are
    cluster redshift bins, rows are source bins, and the label
    inside each panel reads (cluster z bin, source bin), counted
    from 1. The richness bins are curves inside each panel, told
    apart by their line style (see the module docstring for why
    they are curves and not panels).

    Without gammat_ref each curve is |gamma_t| on a log scale; with
    gammat_ref each curve is the fractional difference
    gamma_t / ref - 1.

    Arguments:
      theta_gammat         = list of (theta, gammat) pairs, one per list
                             entry, as the notebook gamma_t_cluster wrapper
                             returns them: theta in arcmin, gammat a 4D
                             array (n_theta, n_richness, n_cluster_z,
                             n_source). The entries may sit on different
                             theta grids when no reference is given.
      gammat_ref           = None, or one (theta, gammat) pair used as the
                             ratio reference; every entry (and the data)
                             must then sit on its theta grid.
      param                = list of parameter values (one per list entry)
                             coloring the curves and the colorbar, or None.
      richness             = which richness bins are drawn, counted from 0:
                             None draws every bin, an index draws one bin, a
                             list draws those bins (default: None).
      data                 = None, or (theta, values, errors): measurements
                             in the layout of one gammat array, drawn as
                             points with error bars (errors may be None);
                             NaN entries (the scale cuts) are skipped. The
                             errors are per-point standard deviations drawn
                             as symmetric bars; correlations between points
                             are not shown (module docstring). With the
                             default ylim and thetashow the drawn points
                             widen the axes.
      datalabel            = the data's legend label, or None for no legend
                             entry.

      marker               = one matplotlib marker or a list (points instead of
                             lines), or None for lines.
      linestyle, linewidth = one style or a list cycled across the richness
                             curves of a panel, or None: the default line
                             style is solid, dashed, dashdot, dotted from
                             the lowest richness bin up. With a single
                             richness bin drawn, these styles and marker are
                             cycled across the list entries instead, as in
                             the galaxy plots.
      cmap                 = colormap for the parameter sweep.
      markersize           = marker size in points.

      ylim                 = without gammat_ref, multipliers on each panel's
                             min/max; with it, the band around 1 (drawn as
                             ylim - 1). None uses [0.75, 1.25] and widens
                             each range to the drawn data and their usable
                             error bars; an explicit ylim is kept as given,
                             and a warning counts the data it hides
                             (default: None).
      yaxislabelsize       = font size in points of the y-axis label.
      yaxisticklabelsize   = font size in points of the y-axis tick numbers.
      xaxisticklabelsize   = font size in points of the x-axis tick numbers.
      thetashow            = x-axis range in arcmin; None spans the positive
                             finite angles of every theta grid and of the
                             drawn data (default: None).
      rescale              = 1 multiplies each panel by its own power of
                             ten, chosen so the rescaled maximum lands in
                             [1, 10): every panel then shares one y-range,
                             interior y axes disappear and the panels are
                             glued together, with the factor alpha annotated
                             inside each panel and the y-axis label reading
                             alpha |gamma_t|. Ignored with gammat_ref
                             (already dimensionless and shared). None, False
                             or 0 keeps per-panel y-ranges (default: None).
      alphatextpos         = axes-fraction (x, y) anchoring the left edge of
                             the alpha annotation.
      ydecades             = with rescale, cap on how many decades the
                             shared y-range extends below its ceiling. None
                             keeps the full union of the panel ranges. Left
                             out, the cap is 4 and the range still grows to
                             show the drawn data when ylim is None; a value
                             given here, 4 included, is a strict cap
                             (default: 4).
      ylabel               = with rescale, the single global y-axis label of
                             the glued grid (drawn once with fig.supylabel).
      xaxislabelsize       = font size in points of the x-axis label.

      colorbarlabel        = colorbar label (LaTeX string), or None.
      legend               = one label per list entry, or None.
      legendloc            = None lays the legend right above the panels,
                             centered on them; an (x, y) pair in figure
                             fractions places its lower-left corner anywhere
                             (default: None).
      richnesslabel        = one label per richness bin of the array for the
                             legend of the line styles; None writes "lambda
                             bin n", n counted from 1 (default: None).
      richnesslegend       = None, False or 0 suppresses that legend, which
                             appears only when more than one richness bin is drawn.
      colorbar             = None, False or 0 suppresses the colorbar even with
                             param set.
      colorbarshrink       = scale factor for the colorbar length.
      legendfontsize       = entry font size in points; None follows
                             matplotlib's legend.fontsize rcParam.

      bintextpos           = position of the bin annotation in panel
                             coordinates.
      bintextsize          = text size of the bin annotations.
      figsize              = figure dimensions in inches.
      show                 = 1 or True draws the figure; None, False or 0 returns
                             (fig, axes).

    Returns:
      0 on malformed input, such as a panel without finite values (a
      printed message names the problem), None after drawing, or
      (fig, axes) when show is None, False or 0; axes is
      the 2D array of panels, [source bin, cluster z bin], or 1D
      (one per cluster z bin) with a single source bin.
    """

    if bintextpos is None:
        bintextpos = [0.85, 0.85]
    if alphatextpos is None:
        alphatextpos = [0.05, 0.12]
    return _lensing_panels(
        theta_gammat,
        gammat_ref,
        data,
        richness,
        richnesslabel,
        thetashow,
        ylabel = r"$|\gamma_{t}(\theta)|$",
        ylabelglued = ylabel,
        param = param,
        colorbarlabel = colorbarlabel,
        marker = marker,
        linestyle = linestyle,
        linewidth = linewidth,
        ylim = ylim,
        cmap = cmap,
        legend = legend,
        legendloc = legendloc,
        richnesslegend = richnesslegend,
        datalabel = datalabel,
        yaxislabelsize = yaxislabelsize,
        yaxisticklabelsize = yaxisticklabelsize,
        xaxisticklabelsize = xaxisticklabelsize,
        xaxislabelsize = xaxislabelsize,
        bintextpos = bintextpos,
        bintextsize = bintextsize,
        figsize = figsize,
        show = show,
        colorbar = colorbar,
        colorbarshrink = colorbarshrink,
        markersize = markersize,
        rescale = rescale,
        alphatextpos = alphatextpos,
        ydecades = ydecades,
        legendfontsize = legendfontsize,
    )


def plot_sigma_cluster_tomo(
    theta_sigma,  # list of (theta, sigma) pairs, one per list entry
    sigma_ref = None,  # None, or one (theta, sigma) pair used as the ratio reference
    param = None,  # parameter values indexing the plotted curves
    colorbarlabel = None,  # text labeling the parameter colorbar
    richness = None,  # cluster richness bins selected for the plot
    data = None,  # measured data points and their uncertainties
    marker = None,  # marker symbols for the plotted curves
    linestyle = None,  # line styles for the curves
    linewidth = None,  # line widths for the curves
    ylim = None,  # factors on each panel's min and max; with a reference, limits
    cmap = 'gist_rainbow',  # colormap for the parameter sweep
    legend = None,  # curve labels used in the legend
    legendloc = None,  # position of the legend
    richnesslabel = None,  # labels for the cluster richness bins
    richnesslegend = 1,  # show the legend identifying richness bins
    datalabel = None,  # legend label for the measured data
    yaxislabelsize = 16,  # vertical-axis label size
    yaxisticklabelsize = 10,  # vertical-axis tick label size
    xaxisticklabelsize = 20,  # horizontal-axis tick label size
    bintextpos = None,  # position of the bin annotation in panel coordinates
    bintextsize = 15,  # text size of the bin annotations
    figsize = (16, 13),  # figure dimensions in inches
    show = 1,  # display the finished figure
    colorbar = 1,  # colorbar identifying the parameter values
    colorbarshrink = 0.5,  # scale factor for the colorbar length
    markersize = 3,  # marker size for the plotted samples
    thetashow = None,  # angular coordinates included in the figure
    rescale = None,  # 1 glues the absolute panels with a per-panel power of ten alpha
    alphatextpos = None,  # alpha rescale label position in panel coordinates
    ydecades = _DEFAULT_YDECADES,  # with rescale, cap on the shared y-range in decades
    ylabel = r"$\alpha\,|\Sigma(\theta)|$",  # with rescale, the single global y-axis label
    legendfontsize = None,  # legend text size
    xaxislabelsize = 16,  # horizontal-axis label size
):
    """Panel grid of the cluster lensing statistic Sigma(theta).

    Sigma = Y gamma_t is cluster lensing as the data vector holds
    it: the Y transform of the cluster tangential shear gamma_t,
    times the selection bias and the shear calibration.

    Y is the localization transform of Park, Rozo & Krause (2021,
    arXiv 2004.07504, P21 below; eq. 15 of arXiv 2503.13631): one
    fixed matrix T acting across the angular bins, Sigma_i =
    sum_k T_ik gamma_t(theta_k). Sigma at theta_i then depends only
    on the mass profile between theta_i and the last angular bin, not
    on the mass enclosed inside theta_i that gamma_t itself carries.

    Sigma is dimensionless, like gamma_t: despite the symbol, it is
    not the surface mass density Sigma(R) in mass per area. The
    transform runs in the compiled interface; this plotter receives
    the finished values and applies no transform or unit conversion.

    The layout is the one of plot_gammat_cluster_tomo: one panel
    per (cluster z bin, source bin) pair (columns are cluster
    redshift bins, rows are source bins), the richness bins as
    curves told apart by their line style. Without sigma_ref each
    curve is |Sigma| on a log scale; with sigma_ref each curve is
    the fractional difference Sigma / ref - 1.

    With the Y transform on, the last angular bin of Sigma is
    identically zero by construction. The underlying Y statistic
    subtracts the profile term at the outermost bin from itself,
    Y(R_max) = 0 identically (P21 eq. 9), so the last row of T is
    zero and that entry carries no signal: it is not a measured
    zero. It is left out of every curve and of the ratio.
    This also holds for an entry that contains gamma_t (cluster_ytransform = 0),
    where the last bin is a normal value. Use plot_gammat_cluster_tomo to see it.

    Arguments:
      theta_sigma        = list of (theta, sigma) pairs, one per list entry,
                           as the notebook sigma_cluster wrapper returns
                           them: theta in arcmin, sigma a 4D array (n_theta,
                           n_richness, n_cluster_z, n_source).
      sigma_ref          = None, or one (theta, sigma) pair used as the
                           ratio reference.
      param              = list of parameter values (one per list entry)
                           coloring the curves and the colorbar, or None.
      richness           = which richness bins are drawn, counted from 0:
                           None draws every bin, an index draws one bin, a
                           list draws those bins (default: None).
      data               = None, or (theta, values, errors): the cluster
                           lensing block of the data vector in the layout of
                           one sigma array, drawn as points with error bars
                           (errors may be None); NaN entries (the scale
                           cuts) are skipped.
      datalabel          = the data's legend label, or None for no legend
                           entry.

      marker             = one matplotlib marker or a list (points instead of
                           lines), or None for lines.
      linestyle          = one style or a list cycled across the richness curves
                           of a panel, or None, as in plot_gammat_cluster_tomo.
      linewidth          = one width or a list cycled across the richness curves
                           of a panel, or None, as in plot_gammat_cluster_tomo.
      cmap               = colormap for the parameter sweep.
      markersize         = marker size in points.

      ylim               = without sigma_ref, multipliers on each panel's
                           min/max; with it, the band around 1 (drawn as
                           ylim - 1). None widens the ranges for the drawn
                           data as in plot_gammat_cluster_tomo
                           (default: None).
      yaxislabelsize     = font size in points of the y-axis label.
      yaxisticklabelsize = font size in points of the y-axis tick numbers.
      xaxisticklabelsize = font size in points of the x-axis tick numbers.
      thetashow          = x-axis range in arcmin, its upper end cut at the
                           last retained angle; None spans the positive
                           finite retained angles of every theta grid and of
                           the drawn data (default: None).
      rescale            = 1 glues the absolute panels with a per-panel
                           power of ten alpha, the y-axis label reading
                           alpha |Sigma| (the ylabel argument).
      alphatextpos       = axes-fraction (x, y) anchoring the left edge of
                           the alpha annotation.
      ydecades           = with rescale, cap on how many decades the shared
                           y-range extends below its ceiling. None keeps the
                           full union of the panel ranges; left out, the cap
                           grows for the data as in plot_gammat_cluster_tomo
                           (default: 4).
      ylabel             = with rescale, the single global y-axis label
                           (drawn once with fig.supylabel).
      xaxislabelsize     = font size in points of the x-axis label.

      colorbarlabel      = colorbar label (LaTeX string), or None.
      legend             = one label per list entry, or None.
      legendloc          = None lays the legend right above the panels,
                           centered on them; an (x, y) pair in figure
                           fractions places its lower-left corner anywhere
                           (default: None).
      richnesslabel      = one label per richness bin of the array for the
                           legend of the line styles; None writes "lambda
                           bin n", n counted from 1 (default: None).
      richnesslegend     = None, False or 0 suppresses that legend, which
                           appears only when more than one richness bin is drawn.
      colorbar           = None, False or 0 suppresses the colorbar even with
                           param set.
      colorbarshrink     = scale factor for the colorbar length.
      legendfontsize     = entry font size in points; None follows
                           matplotlib's legend.fontsize rcParam.

      bintextpos         = position of the bin annotation in panel
                           coordinates.
      bintextsize        = text size of the bin annotations.
      figsize            = figure dimensions in inches.
      show               = 1 or True draws the figure; None, False or 0 returns
                           (fig, axes).

    Returns:
      0 on malformed input, such as a panel without finite values (a
      printed message names the problem), None after drawing, or
      (fig, axes) when show is None, False or 0; axes is
      the 2D array of panels, [source bin, cluster z bin], or 1D
      (one per cluster z bin) with a single source bin.
    """

    if bintextpos is None:
        bintextpos = [0.85, 0.85]
    if alphatextpos is None:
        alphatextpos = [0.05, 0.12]

    # The outermost Y row is constructed zero and is not a measurement.
    if not _nonempty_entries(theta_sigma) or not _angular_curves_match(
        curves=theta_sigma,
        reference=sigma_ref,
        ndim=4,
        minimum=2,
    ):
        print("Bad Input (Sigma needs at least two angles per curve and matching bins)")
        return 0
    trimmed = [(theta[:-1], values[:-1]) for theta, values in theta_sigma]
    reference = None
    if sigma_ref is not None:
        reference = (sigma_ref[0][:-1], sigma_ref[1][:-1])
    plotted_data = None
    if data is not None:
        if (not isinstance(data, (tuple, list)) or 3 != len(data)
                or 1 != np.ndim(data[0]) or len(data[0]) < 2
                or not _check_unsliced_shapes(entries=[theta_sigma[0][1]], data=data)):
            print("Bad Input (Sigma data need at least two angles and matching bins)")
            return 0
        errors = None if data[2] is None else data[2][:-1]
        plotted_data = (data[0][:-1], data[1][:-1], errors)
    if thetashow is not None:
        if (2,) != np.shape(thetashow):
            print("Bad Input (thetashow needs two bounds)")
            return 0
        angular_range = _angular_range(trimmed)
        if angular_range is None:
            print("Bad Input (theta: no positive finite angles)")
            return 0
        upper = min(thetashow[1], angular_range[1])
        if not thetashow[0] < upper:
            print("Bad Input (thetashow has no retained angular range)")
            return 0
        thetashow = [thetashow[0], upper]
    return _lensing_panels(
        trimmed,
        reference,
        plotted_data,
        richness,
        richnesslabel,
        thetashow,
        ylabel = r"$|\Sigma(\theta)|$",
        ylabelglued = ylabel,
        param = param,
        colorbarlabel = colorbarlabel,
        marker = marker,
        linestyle = linestyle,
        linewidth = linewidth,
        ylim = ylim,
        cmap = cmap,
        legend = legend,
        legendloc = legendloc,
        richnesslegend = richnesslegend,
        datalabel = datalabel,
        yaxislabelsize = yaxislabelsize,
        yaxisticklabelsize = yaxisticklabelsize,
        xaxisticklabelsize = xaxisticklabelsize,
        xaxislabelsize = xaxislabelsize,
        bintextpos = bintextpos,
        bintextsize = bintextsize,
        figsize = figsize,
        show = show,
        colorbar = colorbar,
        colorbarshrink = colorbarshrink,
        markersize = markersize,
        rescale = rescale,
        alphatextpos = alphatextpos,
        ydecades = ydecades,
        legendfontsize = legendfontsize,
    )


def _richness_pairs(
    nrichness,  # number of richness bins
    pairs,  # richness-bin pairs to draw, or None for the auto pairs
):
    """The richness pairs a cluster-clustering figure draws.

    Arguments:
      nrichness = number of richness bins.
      pairs     = None (the auto pairs (n, n) of every bin), or a sequence
                  of (bin 1, bin 2) index pairs.

    Returns:
      list of (int, int), or None when the sequence is empty or a
      pair falls outside the array.
    """
    if pairs is None:
        return [(nl, nl) for nl in range(nrichness)]
    sel = _selected_pairs(pairs)
    if sel is None or any(i < 0 or j < 0 or i >= nrichness or j >= nrichness
                          for i, j in sel):
        return None
    return sel


def _cc_panels(
    X,  # list of 1D arrays, the x axis (theta or ell) of each list entry
    y,  # list of 4D arrays
    X_ref,  # sample coordinates of the reference prediction
    y_ref,  # None, or one such array used as the ratio reference
    data,  # None, or (x, values, errors) in the same layout
    pairs,  # richness-bin pairs to draw, as in plot_wcc_tomo
    richnesslabel,  # labels for the cluster richness bins
    **options,  # every other keyword argument
):
    """Slices cluster-clustering arrays into one row of panels.

    Shared by plot_wcc_tomo and plot_C_cc_tomo_limber.

    Arguments:
      X                    = list of 1D arrays, the x axis (theta or ell) of
                             each list entry.
      y                    = list of 4D arrays (n_x, n_richness, n_richness,
                             n_cluster_z), one per list entry.
      X_ref, y_ref         = None, or the x axis and one such array used as
                             the ratio reference.
      data                 = None, or (x, values, errors) in the same
                             layout.
      pairs, richnesslabel = as in the public functions.
      options              = every other keyword argument, gathered by
                             **options into a dict and handed on unchanged
                             to _plot_cluster_panels.

    Returns:
      0 on malformed input caught here (a printed message names the
      problem), otherwise what _plot_cluster_panels returns.
    """

    if not _check_unsliced_shapes(y, y_ref, data):
        return 0

    (
        nx,
        nrichness,
        nrichness2,
        ncluster,
    ) = np.shape(y[0])
    if nrichness != nrichness2:
        print("Bad Input (number of richness bins 1/2)")
        return 0
    sel = _richness_pairs(nrichness, pairs)
    if sel is None:
        print("Bad Input (pairs: use integer richness pairs inside the array)")
        return 0
    if richnesslabel is not None and (not _label_sequence(richnesslabel)
                                      or len(richnesslabel) != len(sel)):
        print("Bad Input (number of richness labels)")
        return 0

    def panels(a):
        """Rearranges one cluster-clustering array into the panel layout."""
        # (n_x, n_richness, n_richness, n_cluster_z) to the panel
        # layout (n_x, n_curve, n_col, n_row): np.stack lines the
        # selected richness pairs up on a new axis 1 (the curves),
        # the cluster z bins stay as the columns, and the trailing
        # None adds the single row
        a = np.asarray(a)
        return np.stack([a[:,p,q,:] for (p, q) in sel], axis = 1)[:,:,:,None]

    if not (data is None):
        data = (
            data[0],
            panels(data[1]),
            None if data[2] is None else panels(data[2]),
        )
    if richnesslabel is None:
        richnesslabel = [r"$\lambda$ bins $(%d,%d)$" % (p+1, q+1) for (p, q) in sel]

    # bintext[i] = ["(i+1)"]: the label of cluster z bin i (column),
    # in a list of one because the figure has a single row
    return _plot_cluster_panels(
        X = X,
        Y = [panels(a) for a in y],
        X_ref = X_ref,
        Y_ref = None if y_ref is None else panels(y_ref),
        data = data,
        bintext = [["$(" + str(i+1) + ")$"] for i in range(ncluster)],
        curvelabel = richnesslabel,
        **options,
    )


def plot_wcc_tomo(
    theta_wcc,  # list of (theta, wcc) pairs, one per list entry
    theta_wcc_ref = None,  # None, or one (theta, wcc) pair used as the ratio reference
    param = None,  # parameter values indexing the plotted curves
    colorbarlabel = None,  # text labeling the parameter colorbar
    pairs = None,  # which richness pairs are drawn
    data = None,  # measured data points and their uncertainties
    marker = None,  # marker symbols for the plotted curves
    linestyle = None,  # line styles for the curves
    linewidth = None,  # line widths for the curves
    ylim = None,  # factors on each panel's min and max; with a reference, limits
    cmap = 'gist_rainbow',  # colormap for the parameter sweep
    legend = None,  # curve labels used in the legend
    legendloc = None,  # position of the legend
    richnesslabel = None,  # one label per drawn pair for the legend of the line styles
    richnesslegend = 1,  # None suppresses the richness line-style legend
    datalabel = None,  # legend label for the measured data
    yaxislabelsize = 16,  # vertical-axis label size
    yaxisticklabelsize = 10,  # vertical-axis tick label size
    xaxisticklabelsize = 20,  # horizontal-axis tick label size
    bintextpos = None,  # position of the bin annotation in panel coordinates
    bintextsize = 15,  # text size of the bin annotations
    figsize = (16, 5),  # figure dimensions in inches
    show = 1,  # display the finished figure
    colorbar = 1,  # colorbar identifying the parameter values
    colorbarshrink = 1.0,  # scale factor for the colorbar length
    markersize = 3,  # marker size for the plotted samples
    thetashow = None,  # x-axis range in arcmin
    rescale = None,  # 1 multiplies each panel by its own power of ten
    alphatextpos = None,  # alpha rescale label position in panel coordinates
    ydecades = _DEFAULT_YDECADES,  # with rescale, cap on the shared y-range in decades
    ylabel = r"$\alpha\,|w_{cc}(\theta)|$",  # with rescale, the single global y-axis label
    legendfontsize = None,  # legend text size
    xaxislabelsize = 16,  # horizontal-axis label size
):
    """One panel per cluster z bin of the cluster clustering w_cc.

    The panels show the auto-correlation of each cluster redshift
    bin; the richness pairs are curves inside each panel, told
    apart by their line style. Without theta_wcc_ref each curve is
    |w_cc| on a log scale; with it each curve is the fractional
    difference w_cc / ref - 1.

    Arguments:
      theta_wcc          = list of (theta, wcc) pairs, one per list entry,
                           as the notebook w_cc wrapper returns them: theta
                           in arcmin, wcc a 4D array (n_theta, n_richness,
                           n_richness, n_cluster_z).
      theta_wcc_ref      = None, or one (theta, wcc) pair used as the ratio
                           reference.
      param              = list of parameter values (one per list entry)
                           coloring the curves and the colorbar, or None.
      pairs              = which richness pairs are drawn, as (bin 1, bin 2)
                           index pairs counted from 0: None draws the auto
                           pair (n, n) of every richness bin
                           (default: None).
      data               = None, or (theta, values, errors): the cluster
                           clustering block of the data vector in the layout
                           of one wcc array, drawn as points with error bars
                           (errors may be None); NaN entries (the scale
                           cuts) are skipped.
      datalabel          = the data's legend label, or None for no legend
                           entry.

      linestyle, linewidth, marker = one style or a list cycled across the
          richness pairs of a panel, or None; with a single pair drawn they
          are cycled across the list entries instead.
      cmap               = colormap for the parameter sweep.
      markersize         = marker size in points.

      ylim               = without theta_wcc_ref, multipliers on each
                           panel's min/max; with it, the band around 1
                           (drawn as ylim - 1). None widens the ranges for
                           the drawn data as in plot_gammat_cluster_tomo
                           (default: None).
      yaxislabelsize     = font size in points of the y-axis label.
      yaxisticklabelsize = font size in points of the y-axis tick numbers.
      xaxisticklabelsize = font size in points of the x-axis tick numbers.
      thetashow          = x-axis range in arcmin; None spans the positive
                           finite angles of every theta grid and of the
                           drawn data (default: None).
      rescale            = 1 multiplies each panel by its own power of ten,
                           chosen so the rescaled maximum lands in [1, 10):
                           the row then shares one y-range and is glued,
                           with the factor alpha annotated inside each panel
                           and one global y label (the ylabel argument).
                           Ignored with theta_wcc_ref. None, False or 0
                           keeps per-panel y-ranges (default: None).
      alphatextpos       = axes-fraction (x, y) anchoring the left edge of
                           the alpha annotation.
      ydecades           = with rescale, cap on how many decades the shared
                           y-range extends below its ceiling. None keeps the
                           full union of the panel ranges; left out, the cap
                           grows for the data as in plot_gammat_cluster_tomo
                           (default: 4).
      ylabel             = with rescale, the single global y-axis label
                           (drawn once with fig.supylabel).
      xaxislabelsize     = font size in points of the x-axis label.

      colorbarlabel      = colorbar label (LaTeX string), or None.
      legend             = one label per list entry, or None.
      legendloc          = None lays the legend right above the panels,
                           centered on them; an (x, y) pair in figure
                           fractions places its lower-left corner anywhere
                           (default: None).
      richnesslabel      = one label per drawn pair for the legend of the
                           line styles; None writes "lambda bins (n, m)",
                           counted from 1 (default: None).
      richnesslegend     = None, False or 0 suppresses that legend, which
                           appears only when more than one pair is drawn.
      colorbar           = None, False or 0 suppresses the colorbar even with
                           param set.
      colorbarshrink     = scale factor for the colorbar length.
      legendfontsize     = entry font size in points; None follows
                           matplotlib's legend.fontsize rcParam.

      bintextpos         = position of the bin annotation in panel
                           coordinates.
      bintextsize        = text size of the bin annotations.
      figsize            = figure dimensions in inches.
      show               = 1 or True draws the figure; None, False or 0 returns
                           (fig, axes).

    Returns:
      0 on malformed input, such as a panel without finite values (a
      printed message names the problem), None after drawing, or
      (fig, axes) when show is None, False or 0; axes is
      the 1D array of panels, one per cluster z bin.
    """

    if bintextpos is None:
        bintextpos = [0.85, 0.85]
    if alphatextpos is None:
        alphatextpos = [0.05, 0.12]
    if not _nonempty_entries(theta_wcc):
        print("Bad Input (theta_wcc: supply at least one curve)")
        return 0

    if not _angular_curves_match(
        curves=theta_wcc,
        reference=theta_wcc_ref,
        ndim=4,
    ):
        print("Bad Input (theta_wcc needs one grid per curve and matching bins)")
        return 0

    return _cc_panels(
        [np.asarray(t) for (t, w) in theta_wcc],
        [w for (t, w) in theta_wcc],
        None if theta_wcc_ref is None else np.asarray(theta_wcc_ref[0]),
        None if theta_wcc_ref is None else theta_wcc_ref[1],
        data,
        pairs,
        richnesslabel,
        xlabel = r"$\theta$ [arcmin]",
        ylabel = r"$|w_{cc}(\theta)|$",
        ylabelglued = ylabel,
        xlim = thetashow,
        param = param,
        colorbarlabel = colorbarlabel,
        marker = marker,
        linestyle = linestyle,
        linewidth = linewidth,
        ylim = ylim,
        cmap = cmap,
        legend = legend,
        legendloc = legendloc,
        richnesslegend = richnesslegend,
        datalabel = datalabel,
        yaxislabelsize = yaxislabelsize,
        yaxisticklabelsize = yaxisticklabelsize,
        xaxisticklabelsize = xaxisticklabelsize,
        xaxislabelsize = xaxislabelsize,
        bintextpos = bintextpos,
        bintextsize = bintextsize,
        figsize = figsize,
        show = show,
        colorbar = colorbar,
        colorbarshrink = colorbarshrink,
        markersize = markersize,
        rescale = rescale,
        alphatextpos = alphatextpos,
        ydecades = ydecades,
        legendfontsize = legendfontsize,
    )


def _cg_pairs(
    y,  # list of 4D arrays
    pairs,  # None (every pair that is not identically zero in every entry)
):
    """The (cluster z bin, lens bin) pairs a cluster x galaxy figure draws.

    Arguments:
      y     = list of 4D arrays (n_x, n_richness, n_cluster_z, n_lens), one
              per list entry.
      pairs = None (every pair that is not identically zero in every entry),
              or a sequence of (cluster z bin, lens bin) index pairs.

    Returns:
      list of (int, int), or None when no pair is left or a pair
      falls outside the array.
    """
    (
        nx,
        nrichness,
        ncluster,
        nlens,
    ) = np.shape(y[0])
    if pairs is None:
        # the wrappers fill only the pairs of the dataset (its
        # cg_lens_bins) and leave the others identically zero. The
        # comprehension runs i over cluster z bins (outer loop) and g
        # over lens bins (inner loop), and keeps (i, g) when at least
        # one list entry is nonzero somewhere in that pair.
        sel = [
            (i, g)
            for i in range(ncluster)
            for g in range(nlens)
            if any(np.any(np.asarray(a)[:,:,i,g]) for a in y)
        ]
    else:
        sel = _selected_pairs(pairs)
        if sel is None or any(i < 0 or i >= ncluster or g < 0 or g >= nlens
                              for i, g in sel):
            return None
    return sel if 0 < len(sel) else None


def _cg_panels(
    X,  # list of 1D arrays, the x axis (theta or ell) of each list entry
    y,  # list of 4D arrays
    X_ref,  # sample coordinates of the reference prediction
    y_ref,  # None, or one such array used as the ratio reference
    data,  # None, or (x, values, errors) in the same layout
    richness,  # cluster richness bins selected for the plot
    pairs,  # tomographic bin pairs to display
    richnesslabel,  # labels for the cluster richness bins
    **options,  # every other keyword argument
):
    """Slices cluster x galaxy arrays into one row of panels.

    Shared by plot_wcg_tomo and plot_C_cg_tomo_limber.

    Arguments:
      X            = list of 1D arrays, the x axis (theta or ell) of each
                     list entry.
      y            = list of 4D arrays (n_x, n_richness, n_cluster_z,
                     n_lens), one per list entry.
      X_ref, y_ref = None, or the x axis and one such array used as the
                     ratio reference.
      data         = None, or (x, values, errors) in the same layout.
      richness, pairs, richnesslabel = as in the public functions.
      options      = every other keyword argument, gathered by **options
                     into a dict and handed on unchanged to
                     _plot_cluster_panels.

    Returns:
      0 on malformed input caught here (a printed message names the
      problem), otherwise what _plot_cluster_panels returns.
    """

    if not _check_unsliced_shapes(y, y_ref, data):
        return 0

    (
        nx,
        nrichness,
        ncluster,
        nlens,
    ) = np.shape(y[0])
    sel = _select_bins(nrichness, richness)
    if sel is None:
        print("Bad Input (richness: use integer bin indices inside the array)")
        return 0
    if richnesslabel is not None and (not _label_sequence(richnesslabel)
                                      or len(richnesslabel) != nrichness):
        print("Bad Input (number of richness labels)")
        return 0
    cg = _cg_pairs(y, pairs)
    if cg is None:
        print("Bad Input (pairs: use integer (cluster z bin, lens bin) pairs inside the array)")
        return 0

    def panels(a):
        """Rearranges one cluster x galaxy array into the panel layout."""
        # (n_x, n_richness, n_cluster_z, n_lens) to the panel layout
        # (n_x, n_curve, n_col, n_row): after the richness selection,
        # np.stack lines the selected (cluster z, lens) pairs up on a
        # new last axis (the columns), and the trailing None adds the
        # single row
        a = np.asarray(a)[:,sel,:,:]
        return np.stack([a[:,:,i,g] for (i, g) in cg], axis = 2)[:,:,:,None]

    if not (data is None):
        data = (
            data[0],
            panels(data[1]),
            None if data[2] is None else panels(data[2]),
        )
    if richnesslabel is None:
        richnesslabel = [r"$\lambda$ bin %d" % (nl+1) for nl in range(nrichness)]

    # bintext[k] = ["(i+1,g+1)"] for the k-th drawn pair (i, g): one
    # label per column, in a list of one because there is one row
    return _plot_cluster_panels(
        X = X,
        Y = [panels(a) for a in y],
        X_ref = X_ref,
        Y_ref = None if y_ref is None else panels(y_ref),
        data = data,
        bintext = [["$(" + str(i+1) + "," + str(g+1) + ")$"] for (i, g) in cg],
        curvelabel = [richnesslabel[nl] for nl in sel],
        **options,
    )


def plot_wcg_tomo(
    theta_wcg,  # list of (theta, wcg) pairs, one per list entry
    theta_wcg_ref = None,  # None, or one (theta, wcg) pair used as the ratio reference
    param = None,  # parameter values indexing the plotted curves
    colorbarlabel = None,  # text labeling the parameter colorbar
    richness = None,  # richness bins drawn, counted from 0; None draws every bin
    pairs = None,  # which (cluster z bin, lens bin) pairs get a panel
    data = None,  # measured data points and their uncertainties
    marker = None,  # marker symbols for the plotted curves
    linestyle = None,  # line styles for the curves
    linewidth = None,  # line widths for the curves
    ylim = None,  # factors on each panel's min and max; with a reference, limits
    cmap = 'gist_rainbow',  # colormap for the parameter sweep
    legend = None,  # curve labels used in the legend
    legendloc = None,  # position of the legend
    richnesslabel = None,  # labels for the cluster richness bins
    richnesslegend = 1,  # show the legend identifying richness bins
    datalabel = None,  # legend label for the measured data
    yaxislabelsize = 16,  # vertical-axis label size
    yaxisticklabelsize = 10,  # vertical-axis tick label size
    xaxisticklabelsize = 20,  # horizontal-axis tick label size
    bintextpos = None,  # position of the bin annotation in panel coordinates
    bintextsize = 15,  # text size of the bin annotations
    figsize = (16, 5),  # figure dimensions in inches
    show = 1,  # display the finished figure
    colorbar = 1,  # colorbar identifying the parameter values
    colorbarshrink = 1.0,  # scale factor for the colorbar length
    markersize = 3,  # marker size for the plotted samples
    thetashow = None,  # x-axis range in arcmin
    rescale = None,  # 1 multiplies each panel by its own power of ten
    alphatextpos = None,  # alpha rescale label position in panel coordinates
    ydecades = _DEFAULT_YDECADES,  # with rescale, cap on the shared y-range in decades
    ylabel = r"$\alpha\,|w_{cg}(\theta)|$",  # with rescale, the single global y-axis label
    legendfontsize = None,  # legend text size
    xaxislabelsize = 16,  # horizontal-axis label size
):
    """One panel per (cluster z, lens) pair of cluster x galaxy w_cg.

    Only the pairs the dataset holds get a panel (one row), and the
    label inside each panel reads (cluster z bin, lens bin), counted
    from 1. The richness bins are curves inside each panel, told
    apart by their line style. Without theta_wcg_ref each curve is
    |w_cg| on a log scale; with it each curve is the fractional
    difference w_cg / ref - 1.

    Arguments:
      theta_wcg          = list of (theta, wcg) pairs, one per list entry,
                           as the notebook w_cg wrapper returns them: theta
                           in arcmin, wcg a 4D array (n_theta, n_richness,
                           n_cluster_z, n_lens).
      theta_wcg_ref      = None, or one (theta, wcg) pair used as the ratio
                           reference.
      param              = list of parameter values (one per list entry)
                           coloring the curves and the colorbar, or None.
      richness           = which richness bins are drawn, counted from 0:
                           None draws every bin, an index draws one bin, a
                           list draws those bins (default: None).
      pairs              = which (cluster z bin, lens bin) pairs get a
                           panel, as index pairs counted from 0 (the rows of
                           the interface's get_cg_redshift_bins): None takes
                           every pair that is not identically zero
                           (default: None).
      data               = None, or (theta, values, errors): the cluster x
                           galaxy block of the data vector in the layout of
                           one wcg array, drawn as points with error bars
                           (errors may be None); NaN entries (the scale
                           cuts) are skipped.
      datalabel          = the data's legend label, or None for no legend
                           entry.

      marker             = one matplotlib marker or a list (points instead of
                           lines), or None for lines.
      linestyle          = one style or a list cycled across the richness curves
                           of a panel, or None, as in plot_gammat_cluster_tomo.
      linewidth          = one width or a list cycled across the richness curves
                           of a panel, or None, as in plot_gammat_cluster_tomo.
      cmap               = colormap for the parameter sweep.
      markersize         = marker size in points.

      ylim               = without theta_wcg_ref, multipliers on each
                           panel's min/max; with it, the band around 1
                           (drawn as ylim - 1). None widens the ranges for
                           the drawn data as in plot_gammat_cluster_tomo
                           (default: None).
      yaxislabelsize     = font size in points of the y-axis label.
      yaxisticklabelsize = font size in points of the y-axis tick numbers.
      xaxisticklabelsize = font size in points of the x-axis tick numbers.
      thetashow          = x-axis range in arcmin; None spans the positive
                           finite angles of every theta grid and of the
                           drawn data (default: None).
      rescale            = 1 multiplies each panel by its own power of ten,
                           chosen so the rescaled maximum lands in [1, 10):
                           the row then shares one y-range and is glued,
                           with the factor alpha annotated inside each panel
                           and one global y label (the ylabel argument).
                           Ignored with theta_wcg_ref. None, False or 0
                           keeps per-panel y-ranges (default: None).
      alphatextpos       = axes-fraction (x, y) anchoring the left edge of
                           the alpha annotation.
      ydecades           = with rescale, cap on how many decades the shared
                           y-range extends below its ceiling. None keeps the
                           full union of the panel ranges; left out, the cap
                           grows for the data as in plot_gammat_cluster_tomo
                           (default: 4).
      ylabel             = with rescale, the single global y-axis label
                           (drawn once with fig.supylabel).
      xaxislabelsize     = font size in points of the x-axis label.

      colorbarlabel      = colorbar label (LaTeX string), or None.
      legend             = one label per list entry, or None.
      legendloc          = None lays the legend right above the panels,
                           centered on them; an (x, y) pair in figure
                           fractions places its lower-left corner anywhere
                           (default: None).
      richnesslabel      = one label per richness bin of the array for the
                           legend of the line styles; None writes "lambda
                           bin n", n counted from 1 (default: None).
      richnesslegend     = None, False or 0 suppresses that legend, which
                           appears only when more than one richness bin is drawn.
      colorbar           = None, False or 0 suppresses the colorbar even with
                           param set.
      colorbarshrink     = scale factor for the colorbar length.
      legendfontsize     = entry font size in points; None follows
                           matplotlib's legend.fontsize rcParam.

      bintextpos         = position of the bin annotation in panel
                           coordinates.
      bintextsize        = text size of the bin annotations.
      figsize            = figure dimensions in inches.
      show               = 1 or True draws the figure; None, False or 0 returns
                           (fig, axes).

    Returns:
      0 on malformed input, such as a panel without finite values (a
      printed message names the problem), None after drawing, or
      (fig, axes) when show is None, False or 0; axes is
      the 1D array of panels, one per (cluster z, lens) pair.
    """

    if bintextpos is None:
        bintextpos = [0.85, 0.85]
    if alphatextpos is None:
        alphatextpos = [0.05, 0.12]
    if not _nonempty_entries(theta_wcg):
        print("Bad Input (theta_wcg: supply a nonempty sequence of curves)")
        return 0

    if not _angular_curves_match(
        curves=theta_wcg,
        reference=theta_wcg_ref,
        ndim=4,
    ):
        print("Bad Input (theta_wcg needs one grid per curve and matching bins)")
        return 0

    return _cg_panels(
        [np.asarray(t) for (t, w) in theta_wcg],
        [w for (t, w) in theta_wcg],
        None if theta_wcg_ref is None else np.asarray(theta_wcg_ref[0]),
        None if theta_wcg_ref is None else theta_wcg_ref[1],
        data,
        richness,
        pairs,
        richnesslabel,
        xlabel = r"$\theta$ [arcmin]",
        ylabel = r"$|w_{cg}(\theta)|$",
        ylabelglued = ylabel,
        xlim = thetashow,
        param = param,
        colorbarlabel = colorbarlabel,
        marker = marker,
        linestyle = linestyle,
        linewidth = linewidth,
        ylim = ylim,
        cmap = cmap,
        legend = legend,
        legendloc = legendloc,
        richnesslegend = richnesslegend,
        datalabel = datalabel,
        yaxislabelsize = yaxislabelsize,
        yaxisticklabelsize = yaxisticklabelsize,
        xaxisticklabelsize = xaxisticklabelsize,
        xaxislabelsize = xaxislabelsize,
        bintextpos = bintextpos,
        bintextsize = bintextsize,
        figsize = figsize,
        show = show,
        colorbar = colorbar,
        colorbarshrink = colorbarshrink,
        markersize = markersize,
        rescale = rescale,
        alphatextpos = alphatextpos,
        ydecades = ydecades,
        legendfontsize = legendfontsize,
    )


def plot_C_cs_tomo_limber(
    ell,  # 1D array of multipoles, shared by every C_cs entry
    C_cs,  # list of 4D arrays
    C_cs_ref = None,  # None, or one such array used as the ratio reference
    param = None,  # parameter values indexing the plotted curves
    colorbarlabel = None,  # text labeling the parameter colorbar
    lmin = 30,  # minimum multipole shown
    lmax = 1500,  # maximum multipole shown
    richness = None,  # cluster richness bins selected for the plot
    marker = None,  # marker symbols for the plotted curves
    linestyle = None,  # line styles for the curves
    linewidth = None,  # line widths for the curves
    ylim = None,  # factors on each panel's min and max; with a reference, limits
    cmap = 'gist_rainbow',  # colormap for the parameter sweep
    legend = None,  # curve labels used in the legend
    legendloc = None,  # position of the legend
    richnesslabel = None,  # labels for the cluster richness bins
    richnesslegend = 1,  # show the legend identifying richness bins
    yaxislabelsize = 16,  # vertical-axis label size
    yaxisticklabelsize = 10,  # vertical-axis tick label size
    xaxisticklabelsize = 20,  # horizontal-axis tick label size
    bintextpos = None,  # position of the bin annotation in panel coordinates
    bintextsize = 15,  # text size of the bin annotations
    figsize = (16, 13),  # figure dimensions in inches
    show = 1,  # display the finished figure
    colorbar = 1,  # colorbar identifying the parameter values
    colorbarshrink = 0.5,  # scale factor for the colorbar length
    markersize = 3,  # marker size for the plotted samples
    rescale = None,  # 1 glues the absolute panels with a per-panel power of ten alpha
    alphatextpos = None,  # alpha rescale label position in panel coordinates
    ydecades = _DEFAULT_YDECADES,  # with rescale, cap on the shared y-range in decades
    ylabel = r"$\alpha\,|C_{\ell}^{cs}|$",  # with rescale, the single global y-axis label
    legendfontsize = None,  # legend text size
    xaxislabelsize = 16,  # horizontal-axis label size
):
    """Panel grid of the cluster-lensing angular power spectra C_cs.

    The harmonic-space counterpart of plot_gammat_cluster_tomo, on
    the same grid: one panel per (cluster z bin, source bin) pair
    (columns are cluster redshift bins, rows are source bins), the
    richness bins as curves told apart by their line style. Without
    C_cs_ref each curve is |C_ell| on a log scale; with C_cs_ref
    each curve is the fractional difference C / C_ref - 1.

    Arguments:
      ell                = 1D array of multipoles, shared by every C_cs
                           entry.
      C_cs               = list of 4D arrays (n_ell, n_richness,
                           n_cluster_z, n_source), one per list entry, as
                           the notebook C_cs_tomo_limber wrapper returns
                           them.
      C_cs_ref           = None, or one such array used as the ratio
                           reference.
      param              = list of parameter values (one per list entry)
                           coloring the curves and the colorbar, or None.
      richness           = which richness bins are drawn, counted from 0:
                           None draws every bin, an index draws one bin, a
                           list draws those bins (default: None).

      marker             = one matplotlib marker or a list (points instead of
                           lines), or None for lines.
      linestyle          = one style or a list cycled across the richness curves
                           of a panel, or None, as in plot_gammat_cluster_tomo.
      linewidth          = one width or a list cycled across the richness curves
                           of a panel, or None, as in plot_gammat_cluster_tomo.
      cmap               = colormap for the parameter sweep.
      markersize         = marker size in points.

      lmin, lmax         = x-axis range in ell.
      ylim               = without C_cs_ref, multipliers on each panel's
                           min/max; with it, the band around 1 (drawn as
                           ylim - 1).
      yaxislabelsize     = font size in points of the y-axis label.
      yaxisticklabelsize = font size in points of the y-axis tick numbers.
      xaxisticklabelsize = font size in points of the x-axis tick numbers.
      rescale            = 1 glues the absolute panels with a per-panel
                           power of ten alpha, the y-axis label reading
                           alpha |C^cs| (the ylabel argument).
      alphatextpos       = axes-fraction (x, y) anchoring the left edge of
                           the alpha annotation.
      ydecades           = with rescale, cap on how many decades the shared
                           y-range extends below its ceiling. None keeps the
                           full union of the panel ranges (default: 4).
      ylabel             = with rescale, the single global y-axis label
                           (drawn once with fig.supylabel).
      xaxislabelsize     = font size in points of the x-axis label.

      colorbarlabel      = colorbar label (LaTeX string), or None.
      legend             = one label per list entry, or None.
      legendloc          = None lays the legend right above the panels,
                           centered on them; an (x, y) pair in figure
                           fractions places its lower-left corner anywhere
                           (default: None).
      richnesslabel      = one label per richness bin of the array for the
                           legend of the line styles; None writes "lambda
                           bin n", n counted from 1 (default: None).
      richnesslegend     = None, False or 0 suppresses that legend, which
                           appears only when more than one richness bin is drawn.
      colorbar           = None, False or 0 suppresses the colorbar even with
                           param set.
      colorbarshrink     = scale factor for the colorbar length.
      legendfontsize     = entry font size in points; None follows
                           matplotlib's legend.fontsize rcParam.

      bintextpos         = position of the bin annotation in panel
                           coordinates.
      bintextsize        = text size of the bin annotations.
      figsize            = figure dimensions in inches.
      show               = 1 or True draws the figure; None, False or 0 returns
                           (fig, axes).

    Returns:
      0 on malformed input, such as a panel without finite values (a
      printed message names the problem), None after drawing, or
      (fig, axes) when show is None, False or 0; axes is
      the 2D array of panels, [source bin, cluster z bin], or 1D
      (one per cluster z bin) with a single source bin.
    """

    if bintextpos is None:
        bintextpos = [0.85, 0.85]
    if alphatextpos is None:
        alphatextpos = [0.05, 0.12]

    if not _check_unsliced_shapes(C_cs, C_cs_ref):
        return 0

    (
        nell,
        nrichness,
        ncluster,
        nsource,
    ) = np.shape(C_cs[0])
    if nell != len(ell):
        print("Bad Input (number of ell)")
        return 0
    sel = _select_bins(nrichness, richness)
    if sel is None:
        print("Bad Input (richness: use integer bin indices inside the array)")
        return 0
    if richnesslabel is not None and (not _label_sequence(richnesslabel)
                                      or len(richnesslabel) != nrichness):
        print("Bad Input (number of richness labels)")
        return 0
    if richnesslabel is None:
        richnesslabel = [r"$\lambda$ bin %d" % (nl+1) for nl in range(nrichness)]

    # the panel layout (n_x, n_curve, n_col, n_row) is the array's
    # own axis order: richness curves, cluster z columns, source
    # rows; only the richness selection is applied. bintext[i][j]
    # labels column i and row j as "(i+1,j+1)", counted from 1.
    ell = np.asarray(ell)
    return _plot_cluster_panels(
        X = [ell for Cl in C_cs],
        Y = [np.asarray(Cl)[:,sel,:,:] for Cl in C_cs],
        X_ref = None if C_cs_ref is None else ell,
        Y_ref = None if C_cs_ref is None else np.asarray(C_cs_ref)[:,sel,:,:],
        data = None,
        bintext = [
            ["$(" + str(i+1) + "," + str(j+1) + ")$" for j in range(nsource)]
            for i in range(ncluster)
        ],
        curvelabel = [richnesslabel[nl] for nl in sel],
        xlabel = r"$\ell$",
        ylabel = r"$|C_{\ell}^{cs}|$",
        ylabelglued = ylabel,
        xlim = [lmin, lmax],
        param = param,
        colorbarlabel = colorbarlabel,
        marker = marker,
        linestyle = linestyle,
        linewidth = linewidth,
        ylim = ylim,
        cmap = cmap,
        legend = legend,
        legendloc = legendloc,
        richnesslegend = richnesslegend,
        datalabel = None,
        yaxislabelsize = yaxislabelsize,
        yaxisticklabelsize = yaxisticklabelsize,
        xaxisticklabelsize = xaxisticklabelsize,
        xaxislabelsize = xaxislabelsize,
        bintextpos = bintextpos,
        bintextsize = bintextsize,
        figsize = figsize,
        show = show,
        colorbar = colorbar,
        colorbarshrink = colorbarshrink,
        markersize = markersize,
        rescale = rescale,
        alphatextpos = alphatextpos,
        ydecades = ydecades,
        legendfontsize = legendfontsize,
    )


def plot_C_cc_tomo_limber(
    ell,  # 1D array of multipoles, shared by every C_cc entry
    C_cc,  # list of 4D arrays
    C_cc_ref = None,  # None, or one such array used as the ratio reference
    param = None,  # parameter values indexing the plotted curves
    colorbarlabel = None,  # text labeling the parameter colorbar
    lmin = 30,  # minimum multipole shown
    lmax = 1500,  # maximum multipole shown
    pairs = None,  # which richness pairs are drawn
    marker = None,  # marker symbols for the plotted curves
    linestyle = None,  # line styles for the curves
    linewidth = None,  # line widths for the curves
    ylim = None,  # factors on each panel's min and max; with a reference, limits
    cmap = 'gist_rainbow',  # colormap for the parameter sweep
    legend = None,  # curve labels used in the legend
    legendloc = None,  # position of the legend
    richnesslabel = None,  # one label per drawn pair for the legend of the line styles
    richnesslegend = 1,  # show the legend identifying richness bins
    yaxislabelsize = 16,  # vertical-axis label size
    yaxisticklabelsize = 10,  # vertical-axis tick label size
    xaxisticklabelsize = 20,  # horizontal-axis tick label size
    bintextpos = None,  # position of the bin annotation in panel coordinates
    bintextsize = 15,  # text size of the bin annotations
    figsize = (16, 5),  # figure dimensions in inches
    show = 1,  # display the finished figure
    colorbar = 1,  # colorbar identifying the parameter values
    colorbarshrink = 1.0,  # scale factor for the colorbar length
    markersize = 3,  # marker size for the plotted samples
    rescale = None,  # enable the per-panel power-of-ten scaling
    alphatextpos = None,  # alpha rescale label position in panel coordinates
    ydecades = _DEFAULT_YDECADES,  # with rescale, cap on the shared y-range in decades
    ylabel = r"$\alpha\,|C_{\ell}^{cc}|$",  # with rescale, the single global y-axis label
    legendfontsize = None,  # legend text size
    xaxislabelsize = 16,  # horizontal-axis label size
):
    """One panel per cluster z bin of the cluster-clustering spectra.

    The harmonic-space counterpart of plot_wcc_tomo: the panels
    show the auto-correlation C_cc of each cluster redshift bin,
    the richness pairs as curves told apart by their line style.
    Without C_cc_ref each curve is |C_ell| on a log scale; with
    C_cc_ref each curve is the fractional difference C / C_ref - 1.

    Arguments:
      ell                = 1D array of multipoles, shared by every C_cc
                           entry.
      C_cc               = list of 4D arrays (n_ell, n_richness, n_richness,
                           n_cluster_z), one per list entry, as the notebook
                           C_cc_tomo_limber wrapper returns them.
      C_cc_ref           = None, or one such array used as the ratio
                           reference.
      param              = list of parameter values (one per list entry)
                           coloring the curves and the colorbar, or None.
      pairs              = which richness pairs are drawn, as (bin 1, bin 2)
                           index pairs counted from 0: None draws the auto
                           pair (n, n) of every richness bin
                           (default: None).

      marker             = one matplotlib marker or a list (points instead of
                           lines), or None for lines.
      linestyle          = one style or a list cycled across the richness pairs
                           of a panel, or None, as in plot_wcc_tomo.
      linewidth          = one width or a list cycled across the richness pairs
                           of a panel, or None, as in plot_wcc_tomo.
      cmap               = colormap for the parameter sweep.
      markersize         = marker size in points.

      lmin, lmax         = x-axis range in ell.
      ylim               = without C_cc_ref, multipliers on each panel's
                           min/max; with it, the band around 1 (drawn as
                           ylim - 1).
      yaxislabelsize     = font size in points of the y-axis label.
      yaxisticklabelsize = font size in points of the y-axis tick numbers.
      xaxisticklabelsize = font size in points of the x-axis tick numbers.
      rescale            = 1 glues the absolute panels with a per-panel
                           power of ten alpha and one global y label (the
                           ylabel argument).
      alphatextpos       = axes-fraction (x, y) anchoring the left edge of
                           the alpha annotation.
      ydecades           = with rescale, cap on how many decades the shared
                           y-range extends below its ceiling. None keeps the
                           full union of the panel ranges (default: 4).
      ylabel             = with rescale, the single global y-axis label
                           (drawn once with fig.supylabel).
      xaxislabelsize     = font size in points of the x-axis label.

      colorbarlabel      = colorbar label (LaTeX string), or None.
      legend             = one label per list entry, or None.
      legendloc          = None lays the legend right above the panels,
                           centered on them; an (x, y) pair in figure
                           fractions places its lower-left corner anywhere
                           (default: None).
      richnesslabel      = one label per drawn pair for the legend of the
                           line styles; None writes "lambda bins (n, m)",
                           counted from 1 (default: None).
      richnesslegend     = None, False or 0 suppresses that legend, which
                           appears only when more than one pair is drawn.
      colorbar           = None, False or 0 suppresses the colorbar even with
                           param set.
      colorbarshrink     = scale factor for the colorbar length.
      legendfontsize     = entry font size in points; None follows
                           matplotlib's legend.fontsize rcParam.

      bintextpos         = position of the bin annotation in panel
                           coordinates.
      bintextsize        = text size of the bin annotations.
      figsize            = figure dimensions in inches.
      show               = 1 or True draws the figure; None, False or 0 returns
                           (fig, axes).

    Returns:
      0 on malformed input, such as a panel without finite values (a
      printed message names the problem), None after drawing, or
      (fig, axes) when show is None, False or 0; axes is
      the 1D array of panels, one per cluster z bin.
    """

    if bintextpos is None:
        bintextpos = [0.85, 0.85]
    if alphatextpos is None:
        alphatextpos = [0.05, 0.12]
    if not _nonempty_entries(C_cc):
        print("Bad Input (C_cc: supply at least one curve)")
        return 0

    if (1 != np.ndim(ell) or 0 == len(ell) or 1 > np.ndim(C_cc[0])
            or np.shape(C_cc[0])[0] != len(ell)):
        print("Bad Input (number of ell)")
        return 0

    ell = np.asarray(ell)
    return _cc_panels(
        [ell for Cl in C_cc],
        C_cc,
        None if C_cc_ref is None else ell,
        C_cc_ref,
        None,
        pairs,
        richnesslabel,
        xlabel = r"$\ell$",
        ylabel = r"$|C_{\ell}^{cc}|$",
        ylabelglued = ylabel,
        xlim = [lmin, lmax],
        param = param,
        colorbarlabel = colorbarlabel,
        marker = marker,
        linestyle = linestyle,
        linewidth = linewidth,
        ylim = ylim,
        cmap = cmap,
        legend = legend,
        legendloc = legendloc,
        richnesslegend = richnesslegend,
        datalabel = None,
        yaxislabelsize = yaxislabelsize,
        yaxisticklabelsize = yaxisticklabelsize,
        xaxisticklabelsize = xaxisticklabelsize,
        xaxislabelsize = xaxislabelsize,
        bintextpos = bintextpos,
        bintextsize = bintextsize,
        figsize = figsize,
        show = show,
        colorbar = colorbar,
        colorbarshrink = colorbarshrink,
        markersize = markersize,
        rescale = rescale,
        alphatextpos = alphatextpos,
        ydecades = ydecades,
        legendfontsize = legendfontsize,
    )


def plot_C_cg_tomo_limber(
    ell,  # 1D array of multipoles, shared by every C_cg entry
    C_cg,  # list of 4D arrays
    C_cg_ref = None,  # None, or one such array used as the ratio reference
    param = None,  # parameter values indexing the plotted curves
    colorbarlabel = None,  # text labeling the parameter colorbar
    lmin = 30,  # minimum multipole shown
    lmax = 1500,  # maximum multipole shown
    richness = None,  # richness bins drawn, counted from 0; None draws every bin
    pairs = None,  # which (cluster z bin, lens bin) pairs get a panel
    marker = None,  # marker symbols for the plotted curves
    linestyle = None,  # line styles for the curves
    linewidth = None,  # line widths for the curves
    ylim = None,  # factors on each panel's min and max; with a reference, limits
    cmap = 'gist_rainbow',  # colormap for the parameter sweep
    legend = None,  # curve labels used in the legend
    legendloc = None,  # position of the legend
    richnesslabel = None,  # labels for the cluster richness bins
    richnesslegend = 1,  # show the legend identifying richness bins
    yaxislabelsize = 16,  # vertical-axis label size
    yaxisticklabelsize = 10,  # vertical-axis tick label size
    xaxisticklabelsize = 20,  # horizontal-axis tick label size
    bintextpos = None,  # position of the bin annotation in panel coordinates
    bintextsize = 15,  # text size of the bin annotations
    figsize = (16, 5),  # figure dimensions in inches
    show = 1,  # display the finished figure
    colorbar = 1,  # colorbar identifying the parameter values
    colorbarshrink = 1.0,  # scale factor for the colorbar length
    markersize = 3,  # marker size for the plotted samples
    rescale = None,  # enable the per-panel power-of-ten scaling
    alphatextpos = None,  # alpha rescale label position in panel coordinates
    ydecades = _DEFAULT_YDECADES,  # with rescale, cap on the shared y-range in decades
    ylabel = r"$\alpha\,|C_{\ell}^{cg}|$",  # with rescale, the single global y-axis label
    legendfontsize = None,  # legend text size
    xaxislabelsize = 16,  # horizontal-axis label size
):
    """One panel per (cluster z, lens) pair of the cluster x galaxy spectra.

    The harmonic-space counterpart of plot_wcg_tomo: only the pairs
    the dataset holds get a panel (one row), the label inside each
    panel reads (cluster z bin, lens bin) counted from 1, and the
    richness bins are curves told apart by their line style.
    Without C_cg_ref each curve is |C_ell| on a log scale; with
    C_cg_ref each curve is the fractional difference C / C_ref - 1.

    Arguments:
      ell                = 1D array of multipoles, shared by every C_cg
                           entry.
      C_cg               = list of 4D arrays (n_ell, n_richness,
                           n_cluster_z, n_lens), one per list entry, as the
                           notebook C_cg_tomo_limber wrapper returns them.
      C_cg_ref           = None, or one such array used as the ratio
                           reference.
      param              = list of parameter values (one per list entry)
                           coloring the curves and the colorbar, or None.
      richness           = which richness bins are drawn, counted from 0:
                           None draws every bin, an index draws one bin, a
                           list draws those bins (default: None).
      pairs              = which (cluster z bin, lens bin) pairs get a
                           panel, as index pairs counted from 0: None takes
                           every pair that is not identically zero
                           (default: None).

      marker             = one matplotlib marker or a list (points instead of
                           lines), or None for lines.
      linestyle          = one style or a list cycled across the richness curves
                           of a panel, or None, as in plot_gammat_cluster_tomo.
      linewidth          = one width or a list cycled across the richness curves
                           of a panel, or None, as in plot_gammat_cluster_tomo.
      cmap               = colormap for the parameter sweep.
      markersize         = marker size in points.

      lmin, lmax         = x-axis range in ell.
      ylim               = without C_cg_ref, multipliers on each panel's
                           min/max; with it, the band around 1 (drawn as
                           ylim - 1).
      yaxislabelsize     = font size in points of the y-axis label.
      yaxisticklabelsize = font size in points of the y-axis tick numbers.
      xaxisticklabelsize = font size in points of the x-axis tick numbers.
      rescale            = 1 glues the absolute panels with a per-panel
                           power of ten alpha and one global y label (the
                           ylabel argument).
      alphatextpos       = axes-fraction (x, y) anchoring the left edge of
                           the alpha annotation.
      ydecades           = with rescale, cap on how many decades the shared
                           y-range extends below its ceiling. None keeps the
                           full union of the panel ranges (default: 4).
      ylabel             = with rescale, the single global y-axis label
                           (drawn once with fig.supylabel).
      xaxislabelsize     = font size in points of the x-axis label.

      colorbarlabel      = colorbar label (LaTeX string), or None.
      legend             = one label per list entry, or None.
      legendloc          = None lays the legend right above the panels,
                           centered on them; an (x, y) pair in figure
                           fractions places its lower-left corner anywhere
                           (default: None).
      richnesslabel      = one label per richness bin of the array for the
                           legend of the line styles; None writes "lambda
                           bin n", n counted from 1 (default: None).
      richnesslegend     = None, False or 0 suppresses that legend, which
                           appears only when more than one richness bin is drawn.
      colorbar           = None, False or 0 suppresses the colorbar even with
                           param set.
      colorbarshrink     = scale factor for the colorbar length.
      legendfontsize     = entry font size in points; None follows
                           matplotlib's legend.fontsize rcParam.

      bintextpos         = position of the bin annotation in panel
                           coordinates.
      bintextsize        = text size of the bin annotations.
      figsize            = figure dimensions in inches.
      show               = 1 or True draws the figure; None, False or 0 returns
                           (fig, axes).

    Returns:
      0 on malformed input, such as a panel without finite values (a
      printed message names the problem), None after drawing, or
      (fig, axes) when show is None, False or 0; axes is
      the 1D array of panels, one per (cluster z, lens) pair.
    """

    if bintextpos is None:
        bintextpos = [0.85, 0.85]
    if alphatextpos is None:
        alphatextpos = [0.05, 0.12]
    if not _nonempty_entries(C_cg):
        print("Bad Input (C_cg: supply at least one curve)")
        return 0

    if (1 != np.ndim(ell) or 0 == len(ell) or 1 > np.ndim(C_cg[0])
            or np.shape(C_cg[0])[0] != len(ell)):
        print("Bad Input (number of ell)")
        return 0

    ell = np.asarray(ell)
    return _cg_panels(
        [ell for Cl in C_cg],
        C_cg,
        None if C_cg_ref is None else ell,
        C_cg_ref,
        None,
        richness,
        pairs,
        richnesslabel,
        xlabel = r"$\ell$",
        ylabel = r"$|C_{\ell}^{cg}|$",
        ylabelglued = ylabel,
        xlim = [lmin, lmax],
        param = param,
        colorbarlabel = colorbarlabel,
        marker = marker,
        linestyle = linestyle,
        linewidth = linewidth,
        ylim = ylim,
        cmap = cmap,
        legend = legend,
        legendloc = legendloc,
        richnesslegend = richnesslegend,
        datalabel = None,
        yaxislabelsize = yaxislabelsize,
        yaxisticklabelsize = yaxisticklabelsize,
        xaxisticklabelsize = xaxisticklabelsize,
        xaxislabelsize = xaxislabelsize,
        bintextpos = bintextpos,
        bintextsize = bintextsize,
        figsize = figsize,
        show = show,
        colorbar = colorbar,
        colorbarshrink = colorbarshrink,
        markersize = markersize,
        rescale = rescale,
        alphatextpos = alphatextpos,
        ydecades = ydecades,
        legendfontsize = legendfontsize,
    )
