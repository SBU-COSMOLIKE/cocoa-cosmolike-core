"""Data-vector plots shared by the EXAMPLE_EVALUATE notebooks.

One function per probe, each drawing one panel per tomographic bin
(or bin pair):

- cosmic shear as a lower triangle: plot_C_ss_tomo_limber in harmonic
  space, plot_xi for xi_plus/minus in real space;
- galaxy-galaxy lensing as a full lens x source grid:
  plot_C_gs_tomo_limber, plot_gammat_tomo_limber;
- galaxy clustering as one row of lens-bin auto-correlations:
  plot_C_gg_tomo, plot_wtheta_tomo;
- baryonic feedback suppression curves for bfmt parameter sweeps, in
  one flat panel: plot_baryon_suppression.

The observables, in brief: cosmic shear correlates the weak-lensing
shape distortions (the shear) of the galaxies of two source bins;
galaxy-galaxy lensing correlates the galaxy positions of a lens bin
with the tangential shear gamma_t of a source bin behind it; galaxy
clustering correlates the galaxy positions (the overdensity) of one
lens bin with themselves.

C_ell is the harmonic-space angular power spectrum at multipole ell;
xi_pm(theta), gamma_t(theta) and w(theta) are the real-space
correlations at angular separation theta in arcmin. These functions
draw the arrays they are given and compute no physics.

Conventions every panel plotter shares:

- Without a reference, each panel shows the quantity itself with its
  own y-range; with a *_ref argument it shows the fractional
  difference (value/reference - 1) on one shared linear band, and
  the panels are glued edge to edge (zero subplot spacing).
- A fractional difference compares shapes and amplitudes point by
  point, nothing more. The reference is taken as exact and the
  ratio divides by it directly: a zero of the reference makes that
  point nonfinite (infinity for a nonzero numerator, NaN for 0/0),
  and a nonfinite reference gives NaN. Such a point is not a finite
  residual; it is skipped like every other nonfinite point. The
  cluster plotters form their ratios the same way.
- No covariance enters a fractional difference: a large excursion
  near a zero of the reference need not be statistically
  significant, and the visual separation of curves does not measure
  a parameter constraint. That weighing happens in the Fisher and
  likelihood code, which folds in the correlations between entries.
- rescale = 1 glues the absolute panels too: each panel is
  multiplied by its own power of ten, chosen so its maximum lands in
  [1, 10), one y-range serves the whole grid, the factor is
  annotated as alpha inside the panel, and one global y label
  replaces the per-row labels. ydecades caps how far the shared
  range extends below its ceiling.
- Glued panels put a neighbor's edge tick number on the same spot,
  so tick labels within 10% of an interior panel boundary are
  hidden (y boundaries on grids and triangles, x boundaries on the
  one-row plots).
- A (lens, source) pair dropped via cosmolike's init_ggl_exclude
  arrives as an identically zero array; its panel is drawn empty
  with an "excluded" placeholder instead of log scaling zeros.
- Bin labels inside the panels count from 1, while array indices
  count from 0: the panel labeled (1,2) draws the slice [:, 0, 1],
  and the panel labeled (1) of a one-row plot draws [:, 0, 0].

How the inputs are read and checked:

- The switches (show, colorbar, rescale, and the forcelinearxscale
  and forcelinearyscale of plot_C_gg_tomo) accept None, a Boolean
  or the integer 0 or 1. None, False and 0 mean off. Any other
  value, such as 2, 0.0 or an array, is malformed input.
- marker, linestyle and linewidth take one style or a nonempty
  sequence of styles, cycled across the curves. One string is one
  style: linestyle = "--" dashes every curve.
- A linestyle tuple (offset, on_off) is one dash pattern: offset is
  None or a finite number, on_off a sequence of finite nonnegative
  lengths with at least one positive length.
- A marker tuple (numsides, style) or (numsides, style, angle) is
  one polygon marker (style 0 a regular polygon, 1 a star, 2 an
  asterisk) with a positive number of sides. A list such as [0, 1]
  is a sequence of two markers.
- A linewidth is a finite number >= 0. Matplotlib checks every
  style on a line that belongs to no figure, so a bad style fails
  before a figure exists.
- param holds one finite number per curve and legend one label per
  curve. Each is a list, a tuple or an array with at least one
  axis, never a single string or a 0-D array.
- Nonfinite curve points (NaN, infinity, or a ratio at a zero of
  the reference) are left out of the axis limits and break the
  drawn line, and one UserWarning counts them. A log axis takes its
  limits from the positive finite values only.
- When a panel that is not excluded has no value to set its own
  y-range (no finite value, or no positive finite value on a log
  axis), or no finite point remains in the figure, the function
  prints a Bad Input message, closes any figure it opened and
  returns 0.

Pure matplotlib and numpy: nothing here touches CAMB or the compiled
cosmolike interface, so every project shares these functions
unchanged. Figure styling (fonts, usetex, rcParams) stays in the
notebooks; these functions only build the figures.

Reading guide: start with the seven public ``plot_*`` functions below.
Each validates its observable, chooses the panel layout and draws its
curves. ``_entry_colors`` maps parameter values to the same colors as
the colorbar; ``_line_styles`` resets line choices in every panel. The
three glued-axis helpers above the public functions handle shared
labels and ticks. ``_parse_toggles`` reads the switches,
``_normalize_styles`` checks the style cycles, and
``_finite_plot_data`` with ``_curve_warning`` leaves nonfinite points
out and counts them.
"""

import math
import warnings
from collections.abc import Sequence
from numbers import Real

import numpy as np
import matplotlib
from matplotlib import pyplot as plt


def _angular_curves_match(
    curves,  # (theta, values) pairs or (theta, xi_plus, xi_minus) triples
    reference,  # a common denominator, if plotting ratios
    ndim,  # number of axes including the angular grid
    components=1,  # two for xi_plus and xi_minus
    minimum=1,  # Sigma loses the final angular node
):
    """Check each angular grid before using it to size or limit a panel.

    Absolute curves can have different angular resolutions. They must
    describe the same tomographic bins. Ratios also require coincident
    angular samples, so no interpolation is implicit in a figure.
    """
    entries = list(curves)
    if reference is not None:
        entries.append(reference)
    bins = None
    for entry in entries:
        if not isinstance(entry, (list, tuple)) or len(entry) != 1 + components:
            return False
        grid = entry[0]
        if 1 != np.ndim(grid) or len(grid) < minimum:
            return False
        for values in entry[1:]:
            shape = np.shape(values)
            if ndim != len(shape) or len(grid) != shape[0] or 0 in shape:
                return False
            if bins is None:
                bins = shape[1:]
            elif bins != shape[1:]:
                return False
        if reference is not None and not np.array_equal(grid, curves[0][0]):
            return False
    return bool(curves)


def _finite_minimum(values):
    """Smallest finite entry of values, or NaN when no entry is finite."""
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    return np.min(finite) if finite.size else np.nan


def _finite_maximum(values):
    """Largest finite entry of values, or NaN when no entry is finite."""
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    return np.max(finite) if finite.size else np.nan


def _angular_range(curves):
    """Cover every model grid, including curves with more bins than the first.

    Only positive finite angles count, since the angular axis is
    logarithmic. Returns [smallest, largest], or None when no such
    angle exists.
    """
    angles = np.concatenate([np.asarray(curve[0]) for curve in curves])
    valid = angles[np.isfinite(angles) & (0 < angles)]
    if 0 == valid.size:
        return None
    return [np.min(valid), np.max(valid)]


def _parse_toggle(value):
    """Read one on/off switch: None, a Boolean, or the integer 0 or 1.

    None counts as off. Python and NumPy Booleans, and the integers 0
    and 1 of either kind, are accepted. A NumPy timedelta subclasses
    the NumPy integer type and is rejected.

    Returns: True or False, or None for any other value (2, 0.0, an
    array), which the caller reports as Bad Input.
    """
    if value is None or isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and not isinstance(value, np.timedelta64):
        if int(value) in (0, 1):
            return bool(int(value))
    return None


def _parse_toggles(**options):
    """Read named switches before any figure exists.

    **options gathers the keyword arguments into a dict whose order is
    the call order.

    Returns: the list of Booleans in that order, or None after printing
    a Bad Input message that names the first invalid switch.
    """
    result = []
    for name, value in options.items():
        toggle = _parse_toggle(value)
        if toggle is None:
            print(f"Bad Input ({name}: use None, a Boolean or integer 0/1)")
            return None
        result.append(toggle)
    return result


def _label_sequence(value):
    """True for a list, a tuple or an array with at least one axis.

    A string or bytes object counts as one value, not as a sequence of
    characters, and a 0-D array has no length.
    """
    if isinstance(value, np.ndarray):
        return 0 < value.ndim
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def _curve_labels_match(
    nentry,  # number of curves supplied to the plot
    param,  # parameter value per curve, if given
    legend=None,  # optional sequence of curve labels
):
    """Validate curve labels before creating a figure.

    Arguments:
      nentry = number of curves.
      param  = None, or a 1D sequence of nentry finite numbers.
      legend = None, or a sequence of nentry labels.

    Returns: True on success. Otherwise print the problem and return False.
    """
    for name, entries in (("param", param), ("legend", legend)):
        if entries is None:
            continue
        if not _label_sequence(entries):
            print(f"Bad Input ({name}: supply a sequence with {nentry} entries)")
            return False
        if len(entries) != nentry:
            print(f"Bad Input ({name}: {len(entries)} entries for {nentry} curves)")
            return False
        if name == "param":
            values = np.asarray(entries)
            if (values.ndim != 1 or values.dtype.kind not in "bfiu"
                    or not np.isfinite(values).all()):
                print("Bad Input (param: supply finite numeric curve values)")
                return False
    return True


def _finite_real(value):
    """True for a finite real number that is not a Boolean.

    Python counts True and False as the integers 1 and 0, so a Boolean
    would otherwise pass as a length, a width or a side count.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _single_linestyle(value):
    """True for one line style: a name such as "--", or one dash pattern.

    A dash pattern is a tuple (offset, on_off): offset is None or a
    finite number, on_off is None or a sequence of finite nonnegative
    on/off lengths. Matplotlib checks the name later.
    """
    if isinstance(value, str):
        return True
    if not isinstance(value, tuple) or 2 != len(value):
        return False
    offset, dashes = value
    if offset is not None and not _finite_real(offset):
        return False
    return dashes is None or (
        _label_sequence(dashes) and
        all(_finite_real(dash) and 0 <= dash for dash in dashes)
    )


def _single_marker(value):
    """True for one marker: a name, a marker integer, or one polygon tuple.

    A tuple (numsides, style) or (numsides, style, angle) of finite
    numbers is one polygon marker. A list such as [0, 1] is not a
    single marker: it is a sequence of two markers. Matplotlib checks
    names, integers and the polygon geometry later.
    """
    if isinstance(value, (bool, np.bool_)):
        return False
    if isinstance(value, (str, int, np.integer)):
        return True
    return (isinstance(value, tuple) and len(value) in (2, 3)
            and all(_finite_real(item) for item in value))


def _single_linewidth(value):
    """True for one finite, nonnegative, non-Boolean line width."""
    return _finite_real(value) and 0 <= value


def _normalize_styles(marker, linestyle, linewidth):
    """Turn each style argument into the list cycled across the curves.

    Arguments:
      marker, linestyle, linewidth = None, one style, or a nonempty
          sequence of styles.

    One style becomes a list of one entry. A dash pattern gets offset
    0.0 in place of None and its lengths as a tuple; a width becomes a
    float.

    Returns: (markers, linestyles, linewidths), each a list or None.

    Raises: ValueError naming the argument for an empty sequence, a
    Boolean, a polygon marker without a positive number of sides, a
    dash pattern without a positive length, or a value matplotlib
    rejects.
    """
    result = []
    for name, value, single in (
        ("marker", marker, _single_marker),
        ("linestyle", linestyle, _single_linestyle),
        ("linewidth", linewidth, _single_linewidth),
    ):
        if value is None:
            result.append(None)
            continue
        # one valid style is a cycle of one entry; otherwise all(...) asks
        # every entry of a nonempty sequence to be one valid style
        if single(value):
            cycle = [value]
        elif _label_sequence(value) and len(value) and all(single(item) for item in value):
            cycle = list(value)
        else:
            raise ValueError(f"{name}: supply one valid style or a nonempty style sequence")
        # Matplotlib also checks names, marker polygon geometry and dash
        # patterns. A detached line validates those without creating a figure.
        normalized = []
        for item in cycle:
            # Matplotlib divides a full turn by the number of marker sides.
            if name == "marker" and isinstance(item, tuple) and item[0] <= 0:
                raise ValueError("marker: the number of sides must be positive")
            if name == "linewidth":
                item = float(item)
            if name == "linestyle" and isinstance(item, tuple):
                offset, dashes = item
                pattern = None if dashes is None else tuple(dashes)
                if pattern and not any(0. < length for length in pattern):
                    raise ValueError("linestyle: the dash sequence needs a positive length")
                item = (0.0 if offset is None else offset, pattern)
            try:
                matplotlib.lines.Line2D([], [], **{name: item})
            except (TypeError, ValueError, OverflowError, IndexError) as error:
                raise ValueError(f"{name}: {error}") from error
            normalized.append(item)
        result.append(normalized)
    return tuple(result)


def _line_styles(
    marker,  # one marker or a marker sequence in curve order
    linestyle,  # line patterns, or None for solid lines
    linewidth,  # widths, or None for the probe default
    default_width=1.0,  # width in points
):
    """Return the style lists indexed by the curve number in each panel.

    _normalize_styles turns one style into a list of one entry; None
    gives solid lines of default_width points.
    """
    marker, linestyle, linewidth = _normalize_styles(marker, linestyle, linewidth)
    linestyles = ['solid'] if linestyle is None else linestyle
    linewidths = [default_width] if linewidth is None else linewidth
    return marker, linestyles, linewidths


def _finite_plot_data(coordinate, values):
    """Replace each point with a nonfinite coordinate or value by NaN.

    Matplotlib breaks a line at NaN, so the finite points keep their
    places. Returns (coordinate, values, skipped), where skipped counts
    the replaced points.
    """
    coordinate = np.asarray(coordinate)
    values = np.asarray(values)
    finite = np.isfinite(coordinate) & np.isfinite(values)
    skipped = finite.size - np.count_nonzero(finite)
    if skipped:
        coordinate = np.where(finite, coordinate, np.nan)
        values = np.where(finite, values, np.nan)
    return coordinate, values, skipped


def _warn_nonfinite(skipped):
    """Issue one UserWarning with the number of skipped nonfinite points."""
    if skipped:
        warnings.warn(f"Skipped {skipped} non-finite curve points.", UserWarning,
                      stacklevel=2)


def _curve_warning(figure, skipped):
    """Warn about skipped points, or reject a figure with no finite point.

    Returns: True when nothing was skipped, or when some line still has
    a finite point (one warning then counts the skipped points).
    Otherwise prints Bad Input, closes the figure and returns False.
    """
    if skipped:
        for axis in figure.axes:
            for line in axis.lines:
                x, y = line.get_data()
                if np.any(np.isfinite(x) & np.isfinite(y)):
                    _warn_nonfinite(skipped)
                    return True
        print("Bad Input (panel values: no finite values)")
        plt.close(figure)
        return False
    return True


def _fractional_difference(values, reference):
    """Return values/reference - 1, the reference taken as exact.

    A zero of the reference gives infinity, or NaN for 0/0, and a
    nonfinite reference gives NaN; the plotters skip such points.
    np.errstate silences the floating-point warnings of the division.
    """
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return np.where(np.isfinite(reference), values/reference - 1., np.nan)


def _plot_curve(
    axis,  # one Matplotlib panel
    coordinate,  # multipoles or angles
    values,  # one prediction or residual
    color,  # color of the current curve
    index,  # position within the parameter sweep
    styles,  # marker, line style and width cycles
    markersize,  # marker diameter in points
):
    """Draw the selected line or unfilled marker using its spot in the style cycle.

    Nonfinite points are left out (_finite_plot_data). Returns their
    number, which the caller adds up for one warning per figure.
    """
    coordinate, values, skipped = _finite_plot_data(coordinate, values)
    markers, linestyles, linewidths = styles
    if markers is None:
        axis.plot(
            coordinate, values, color=color,
            linewidth=linewidths[index % len(linewidths)],
            linestyle=linestyles[index % len(linestyles)],
        )
    else:
        axis.plot(
            coordinate, values, color=color, markerfacecolor='None',
            marker=markers[index % len(markers)], markeredgecolor=color,
            linestyle='None', markersize=markersize,
        )
    return skipped


def _styles_valid(marker, linestyle, linewidth):
    """Check the style cycles before creating a grid of axes.

    Returns: True, or False after printing Bad Input with the reason
    _normalize_styles gives.
    """
    try:
        _normalize_styles(marker, linestyle, linewidth)
    except ValueError as error:
        print(f"Bad Input ({error})")
        return False
    return True


def _positive_minimum(values):
    """Smallest positive finite entry, or NaN when there is none.

    A zero has no position on a logarithmic axis.
    """
    values = np.asarray(values)
    positive = values[np.isfinite(values) & (0 < values)]
    if 0 == positive.size:
        return np.nan
    return np.min(positive)


def _padded_limits(
    minima,  # smallest displayed values
    maxima,  # largest displayed values
    padding,  # lower and upper scale factors
    log_axis=True,  # restrict bounds to positive values
):
    """Pad signed linear curves outwards and use positive bounds for log axes.

    Nonfinite extremes, and on a log axis nonpositive ones, are left
    out. Returns [lower, upper], or None when no extreme remains, the
    padded range is not finite, or a log range is not positive and
    increasing.
    """
    minima = [value for value in minima if np.isfinite(value)]
    maxima = [value for value in maxima if np.isfinite(value)]
    if log_axis:
        minima = [value for value in minima if 0 < value]
        maxima = [value for value in maxima if 0 < value]
    if not minima or not maxima:
        return None
    minimum, maximum = min(minima), max(maxima)
    lower = padding[1]*minimum if minimum < 0 else padding[0]*minimum
    upper = padding[0]*maximum if maximum < 0 else padding[1]*maximum
    if not np.isfinite(lower) or not np.isfinite(upper):
        return None
    if log_axis and (0 >= lower or upper <= lower):
        return None
    return [lower, upper]


def _bad_panel_limits(maxima, log_axis=True):
    """Print why a panel has no y-range.

    The message names one of three causes: no finite value, no
    positive finite value for a log axis, or limits that cannot be
    formed from the values.
    """
    if not any(np.isfinite(value) for value in maxima):
        print("Bad Input (panel values: no finite values)")
    elif log_axis and not any(np.isfinite(value) and 0 < value for value in maxima):
        print("Bad Input (panel values: no positive finite values for log scale)")
    else:
        print("Bad Input (panel values: invalid limits)")


def _scaled_panel(
    curves,  # values of every curve in this panel
    linear=False,  # allow negative values on a linear scale
):
    """Find the power of ten and the range of plotted values in one panel.

    Only finite values count. Returns (exponent, low, high), with low
    and high already multiplied by 10**exponent, or (0., None, None)
    for a panel without a finite value, with only zeros, or (log
    scale) without a positive value.
    """
    values = np.concatenate(curves)
    values = values[np.isfinite(values)]
    if not values.size:
        return 0., None, None
    maximum = np.max(np.abs(values))
    if 0 == maximum:
        return 0., None, None
    exponent = -np.floor(np.log10(maximum))
    if linear:
        low, high = np.min(values), np.max(values)
    else:
        low, high = _positive_minimum(values), maximum
        if not np.isfinite(low):
            return 0., None, None
    factor = 10.0**exponent
    return exponent, low*factor, high*factor


def _entry_colors(
    nentry,  # number of curves
    param,  # optional parameter value for each curve
    cmap,  # colormap name
    bar=None,  # shared colorbar when displayed
):
    """Color each curve from its parameter value, including without a bar."""
    cm = plt.get_cmap(cmap)
    if param is None:
        return [cm(index/nentry) for index in range(nentry)]
    if bar is not None:
        return [bar.mappable.to_rgba(value) for value in param]
    norm = matplotlib.colors.Normalize(np.min(param), np.max(param))
    return [cm(norm(value)) for value in param]


def _sweep_colors(
    count,  # number of curves
    figure,  # parent Matplotlib figure
    axes,  # panels sharing the scale
    param,  # parameter values in curve order
    cmap,  # colormap name
    colorbar,  # False (or None) suppresses the bar
    label,  # text beside the bar
    shrink,  # fraction of the axes height
    aspect,  # bar length divided by width
    pad,  # gap to the axes
    size,  # label size in points
):
    """Use one normalization for the bar and all curves, including uneven sweeps."""
    bar = None
    if param is not None and colorbar:
        normalization = matplotlib.colors.Normalize(np.min(param), np.max(param))
        bar = figure.colorbar(
            matplotlib.cm.ScalarMappable(norm=normalization, cmap=cmap),
            ax=axes, orientation='vertical', aspect=aspect, pad=pad, shrink=shrink,
        )
        if label is not None:
            bar.set_label(label=label, size=size, weight='bold', labelpad=2)
    return _entry_colors(count, param, cmap, bar)


def _hide_glued_edge_ticklabels(
    panels,  # axes corresponding to the observable panels
    lo,  # lower limit of the displayed range
    hi,  # upper limit of the displayed range
    axis = "y",  # "y" (default) or "x": which axis the glue direction runs along
    log = True,  # True measures the 10% fraction in log10 of the tick value
):
    """Hides tick labels near interior boundaries of a glued grid.

    Glued panels put a neighbor's edge tick label on the same spot,
    so labels within 10% of an interior boundary disappear.

    Arguments:
      panels = sequence of (axes, free_lo, free_hi): free_lo and free_hi say
               whether that panel's low / high edge sits on the outer figure
               boundary (labels there stay) instead of on a neighbor.
      lo, hi = the shared axis limits the fractions are measured in.
      axis   = "y" or "x": which axis the glue direction runs along
               (default: "y").
      log    = True measures the 10% fraction in log10 of the tick value
               (log-scaled axes); False measures it linearly.
    """
    span = (np.log10(hi) - np.log10(lo)) if log else (hi - lo)
    for (
        ax,
        free_lo,
        free_hi,
    ) in panels:
        axis_obj = ax.yaxis if "y" == axis else ax.xaxis
        for t in axis_obj.get_major_ticks():
            v = t.get_loc()
            if log:
                if 0 >= v:
                    continue
                frac = (np.log10(v) - np.log10(lo))/span
            else:
                frac = (v - lo)/span
            # the tolerance keeps ticks sitting exactly on a limit,
            # where float dust puts them a hair outside [lo, hi]
            if -1e-6 > frac or frac > 1 + 1e-6:
                continue
            if (0.1 > frac and not free_lo) or (0.9 < frac and not free_hi):
                t.label1.set_visible(False)


def _glued_supylabel(
    fig,  # Matplotlib figure containing the panels
    leftcol,  # the panels whose tick labels set the clearance
    ylabel,  # the label text
    yaxislabelsize,  # its font size in points
):
    """One global y label placed against the measured tick-label edge.

    A draw realizes the tick labels of the leftmost panels so their
    extent can be measured; supylabel anchors the rotated text's
    left edge (ha='left'), so the label's own width is measured too
    and its right edge is placed a small pad left of the tick labels.

    Arguments:
      fig            = the figure the label is drawn on.
      leftcol        = the panels whose tick labels set the clearance (the
                       leftmost column, the only one that shows y numbers on a
                       shared axis).
      ylabel         = the label text.
      yaxislabelsize = its font size in points.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    xmin = min(a.get_tightbbox(renderer).x0 for a in leftcol)
    xmin = fig.transFigure.inverted().transform((xmin, 0))[0]
    lab = fig.supylabel(ylabel, fontsize=yaxislabelsize)
    labw = lab.get_window_extent(renderer).width/fig.bbox.width
    # x positions are figure fractions: the pad is 0.004 of the figure
    # width, and 0.001 keeps the label inside the figure's left edge
    lab.set_x(max(xmin - 0.004 - labw, 0.001))


def _align_log_ticklabels(axs):
    """Left-aligns y tick labels so the "10" bases stack vertically.

    matplotlib right-aligns y tick labels, so "10^-1" (whose box is
    wider by the minus sign) pushes its "10" base left of its
    neighbors' and stacked labels zig-zag.

    Every label is anchored instead by its left edge on one common
    column: the tick pad grows to the widest label's width (plus a
    small gap), and the labels' text then runs from that column toward
    the axis. The bases align exactly, and the leftover width shows up
    as ragged space next to the axis, where it reads naturally.

    Arguments:
      axs = the panels whose y tick labels are aligned (the leftmost column of
            a glued grid, the only one showing y numbers).
    """
    for ax in axs:
        fig = ax.figure
        # a draw realizes the labels so their widths can be measured
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        labels = [
            t
            for t in ax.get_yticklabels()
            if t.get_text() and t.get_visible()
        ]
        if not labels:
            continue
        widest = max(t.get_window_extent(renderer).width for t in labels)
        # the tick pad is in points; window extents are in pixels,
        # and 72 points make an inch, so pixels * 72 / dpi converts;
        # the extra 3.5 points are the gap between the widest label
        # and its tick mark
        pad_points = widest*72.0/fig.dpi + 3.5
        ax.yaxis.set_tick_params(pad=pad_points)
        for t in ax.get_yticklabels():
            t.set_horizontalalignment('left')


def plot_C_ss_tomo_limber(
    ell,  # 1D array of multipoles, shared by every C_ss entry
    C_ss,  # list of 3D arrays (n_ell, n_bins, n_bins), one per curve
    C_ss_ref = None,  # None, or one 3D array used as the ratio reference
    param = None,  # list of parameter values
    colorbarlabel = None,  # colorbar label (LaTeX string), or None
    lmin = 30,  # minimum multipole shown
    lmax = 1500,  # maximum multipole shown
    colorbarshrink=0.3,  # scale factor for the colorbar length
    cmap = 'gist_rainbow',  # colormap for the parameter sweep
    ylim = None,  # without C_ss_ref, multipliers on each panel's min/max
    linestyle = None,  # line styles for the curves
    linewidth = None,  # line widths for the curves
    legend = None,  # one label per curve, or None
    legendloc = None,  # position of the legend
    yaxislabelsize = 16,  # vertical-axis label size
    yaxisticklabelsize = 10,  # vertical-axis tick label size
    xaxisticklabelsize = 20,  # horizontal-axis tick label size
    bintextpos = None,  # position of the bin annotation in panel coordinates
    bintextsize = 13,  # text size of the bin annotations
    figsize = (18, 18),  # figure dimensions in inches
    show = 1,  # 1 draws the figure; None returns (fig, axes)
    colorbar=1,  # None suppresses the colorbar even with param set
    wspace=0.25,  # horizontal space between neighboring panels
    hspace=0.05,  # vertical space between neighboring panels
    marker = None,  # marker symbols for the plotted curves
    markersize = 3,  # marker size for the plotted samples
    rescale = None,  # 1 multiplies each panel by its own power of ten
    alphatextpos = None,  # alpha rescale label position in panel coordinates
    ydecades = 4,  # with rescale, cap on the shared y-range in decades
    ylabel = r"$\alpha\,\ell (\ell+1) C_{\ell}^{EE}/(2 \pi)$",  # with rescale, the single global y-axis label of the glued grid
    legendfontsize = None,  # legend text size
    xaxislabelsize = 16,  # horizontal-axis label size
):
    """Triangle plot of tomographic angular power spectra.

    One panel per tomographic bin pair (i, j), lower triangle only.
    Without C_ss_ref each curve is ell(ell+1) C_ell / 2 pi on a log
    scale; with C_ss_ref each curve is the fractional difference
    C / C_ref - 1 on a linear scale.

    Arguments:
      ell                  = 1D array of multipoles, shared by every C_ss
                             entry.
      C_ss                 = list of 3D arrays (n_ell, n_bins, n_bins), one
                             per curve.
      C_ss_ref             = None, or one 3D array used as the ratio
                             reference.
      param                = list of parameter values (one per curve) coloring
                             the curves and the colorbar, or None.

      cmap                 = colormap for the parameter sweep.
      linestyle, linewidth = one style or a list cycled across curves, or
                             None (module docstring).
      marker               = point markers drawn instead of lines: one
                             marker or a list cycled across curves, at
                             markersize points.
      markersize           = marker size in points of the point markers.

      lmin, lmax           = x-axis range in ell.
      ylim                 = without C_ss_ref, multipliers on each panel's
                             min/max; with it, the band around 1 (drawn as
                             ylim - 1).
      yaxislabelsize       = font size in points of the y-axis label.
      yaxisticklabelsize   = font size in points of the y-axis tick numbers.
      xaxisticklabelsize   = font size in points of the x-axis tick numbers.
      rescale              = 1 multiplies each panel by its own power of ten,
                             chosen so the rescaled maximum lands in [1, 10):
                             every panel then shares one y-range, interior y
                             axes disappear and the panels are glued together,
                             with the factor alpha annotated inside each panel
                             and one global y label (the ylabel argument).
                             Ignored with C_ss_ref (already dimensionless and
                             shared). None, False or 0 keeps per-panel
                             y-ranges (default: None).
      alphatextpos         = axes-fraction (x, y) anchoring the left edge of
                             the alpha annotation.
      ydecades             = with rescale, cap on how many decades the shared
                             y-range extends below its ceiling. None keeps the
                             full union of the panel ranges (default: 4).
      ylabel               = with rescale, the single global y-axis label of
                             the glued grid (drawn once with fig.supylabel).
      xaxislabelsize       = font size in points of the x-axis label.

      colorbarlabel        = colorbar label (LaTeX string), or None.
      colorbarshrink       = scale factor for the colorbar length.
      legend               = one label per curve, or None.
      legendloc            = None puts the legend inside the empty upper
                             triangle; an (x, y) pair in figure fractions
                             places its lower-left corner anywhere
                             (default: None).
      colorbar             = None, False or 0 suppresses the colorbar even with
                             param set.
      legendfontsize       = entry font size in points; None follows
                             matplotlib's legend.fontsize rcParam.

      bintextpos           = position of the bin annotation in panel
                             coordinates.
      bintextsize          = text size of the bin annotations.
      figsize              = figure dimensions in inches.
      show                 = 1 or True draws the figure; None, False or 0 returns
                             (fig, axes).
      wspace               = horizontal space between neighboring panels.
      hspace               = vertical space between neighboring panels.

    Returns:
      0 on malformed input, such as a panel without finite values (a
      printed message names the problem), None after drawing, or
      (fig, axes) when show is None, False or 0.
    """

    toggles = _parse_toggles(
        show=show,
        colorbar=colorbar,
        rescale=rescale,
    )
    if toggles is None:
        return 0
    show, colorbar, rescale = toggles

    if ylim is None:
        ylim = [0.75,1.25]
    if bintextpos is None:
        bintextpos = [0.2, 0.85]
    if alphatextpos is None:
        alphatextpos = [0.05, 0.12]

    if 0 == len(C_ss):
        print("Bad Input (C_ss: at least one curve is required)")
        return 0
    if any(np.shape(curve) != np.shape(C_ss[0]) for curve in C_ss):
        print("Bad Input (C_ss: curve shapes differ; use matching bins)")
        return 0
    if not _curve_labels_match(
        nentry=len(C_ss),
        param=param,
        legend=legend,
    ):
        return 0


    # each C_ss entry is a 3D array; unpacking .shape reads its three
    # sizes (number of ell values, bins, bins) in one line
    (
        nell,
        ntomo,
        ntomo2,
    ) = C_ss[0].shape
    if ntomo != ntomo2:
        print("Bad Input (ntomo)")
        return 0
      
    if nell != len(ell):
        print("Bad Input (number of ell)")
        return 0
    if not (C_ss_ref is None):
        (
            nell2,
            ntomo3,
            ntomo4,
        ) = C_ss_ref.shape
        if ntomo3 != ntomo4 or ntomo != ntomo3 or nell != nell2:
            print(
                f"Bad Input (ntomo: {ntomo} bins, reference {ntomo3}; "
                "use matching bins)"
            )
            print(f"Nell = {nell}, Nell_REF = {nell2}")
            return 0   
        
    # rescale=1: alpha[i,j] holds the log10 of the per-panel factor;
    # multiplied in, every panel's maximum lands in [1, 10), so one
    # common y-range (yglued) serves the whole glued grid. The
    # plotted quantity is ell(ell+1) C / 2 pi, as in the panels.
    rescale = C_ss_ref is None and rescale
    alpha = np.zeros((ntomo, ntomo))
    if rescale:
        panlo, panhi = [], []
        for i in range(ntomo):
            for j in range(i, ntomo):
                D = [ell*(ell + 1)*Cl[:,i,j]/(2*math.pi) for Cl in C_ss]
                try:
                    alpha[i,j], low, high = _scaled_panel(
                        curves=D, linear=False,
                    )
                except ValueError as error:
                    print(f"Bad Input (rescale: {error})")
                    return 0
                if low is not None:
                    panlo.append(low)
                    panhi.append(high)
        if not panhi:
            _bad_panel_limits([_finite_maximum(Cl) for Cl in C_ss], log_axis=True)
            return 0
        yglued = _padded_limits(
            minima=panlo,
            maxima=panhi,
            padding=ylim,
            log_axis=True,
        )
        if yglued is None:
            print("Bad Input (rescale: invalid log limits)")
            return 0
        if not (ydecades is None):
            yglued[0] = max(yglued[0], yglued[1]/10.0**ydecades)

    # sharex/sharey tie the panels' axis limits together; the glued
    # branch also zeroes wspace and hspace, the gaps between panels,
    # so neighbors touch edge to edge (see the module docstring)
    if not _styles_valid(marker=marker, linestyle=linestyle, linewidth=linewidth):
        return 0

    if C_ss_ref is None and not rescale:
        fig, axes = plt.subplots(
            nrows = ntomo,
            ncols = ntomo,
            figsize = figsize,
            sharex = True,
            sharey = False,
            squeeze = False,
            gridspec_kw = {'wspace': wspace, 'hspace': hspace},
        )
    else:
        fig, axes = plt.subplots(
            nrows = ntomo,
            ncols = ntomo,
            figsize = figsize,
            sharex = True,
            sharey = True,
            squeeze = False,
            gridspec_kw = {'wspace': 0, 'hspace': 0},
        )
    
    curvecolor = _sweep_colors(
        count=len(C_ss),
        figure=fig,
        axes=axes.ravel().tolist(),
        param=param,
        cmap=cmap,
        colorbar=colorbar,
        label=colorbarlabel,
        shrink=colorbarshrink,
        aspect=50,
        pad=-0.16,
        size=18,
    )

    styles = _line_styles(marker, linestyle, linewidth)
    skipped = 0
    
    # axes is the 2D array of panels plt.subplots returned; [j, i]
    # is row j, column i, and the upper triangle is switched off
    for i in range(ntomo):
        for j in range(ntomo):
            if i>j:                
                axes[j,i].axis('off')
            else:
                # collect each curve's extremes in this panel: without rescale
                # the per-panel y-range is [ylim[0]*min, ylim[1]*max]
                clmin = []
                clmax = []
                for Cl in C_ss:  
                    tmp = ell * (ell + 1) * Cl[:,i,j] / (2 * math.pi)
                    clmin.append(_positive_minimum(tmp))
                    clmax.append(_finite_maximum(tmp))
     
                axes[j,i].set_xlim([lmin, lmax])
                
                if C_ss_ref is None:
                    if rescale:
                        axes[j,i].set_ylim(yglued)
                        axes[j,i].set_yscale('log')
                    else:
                        limits = _padded_limits(
                            minima=clmin,
                            maxima=clmax,
                            padding=ylim,
                        )
                        if limits is None:
                            _bad_panel_limits(clmax)
                            plt.close(fig)
                            return 0
                        axes[j,i].set_ylim(limits)
                        axes[j,i].set_yscale('log')
                else:
                    # with a reference every curve is value/reference - 1, so ylim
                    # (multipliers around 1) is drawn as the band ylim - 1 around 0
                    tmp = np.array(ylim) - 1
                    axes[j,i].set_ylim(tmp.tolist())
                    axes[j,i].set_yscale('linear')

                axes[j,i].set_xscale('log')

                if 0 == i:
                    if C_ss_ref is None:
                        # with rescale the y label is global: one fig.supylabel
                        if not rescale:
                            axes[j,i].set_ylabel(
                                r"$\ell (\ell+1) C_{\ell}^{EE}/(2 \pi)$",
                                fontsize=yaxislabelsize,
                            )
                    else:
                        axes[j,i].set_ylabel("frac. diff.", fontsize=yaxislabelsize)
                for item in (axes[j,i].get_yticklabels()):
                    item.set_fontsize(yaxisticklabelsize)
                for item in (axes[j,i].get_xticklabels()):
                    item.set_fontsize(xaxisticklabelsize)
                
                if j == ntomo-1:
                    axes[j,i].set_xlabel(r"$\ell$", fontsize=xaxislabelsize)
                
                # transform=transAxes puts the text in panel fractions: (0, 0)
                # is the panel's lower-left corner, (1, 1) its upper-right
                axes[j,i].text(
                    bintextpos[0],
                    bintextpos[1],
                    "$(" +  str(i+1) + "," +  str(j+1) + ")$",
                    horizontalalignment = 'center',
                    verticalalignment = 'center',
                    fontsize = bintextsize,
                    transform = axes[j,i].transAxes,
                )
                
                if rescale:
                    expo = int(alpha[i,j])
                    axes[j,i].text(
                        alphatextpos[0],
                        alphatextpos[1],
                        "$\\alpha=1$" if 0 == expo else f"$\\alpha=10^{{{expo}}}$",
                        horizontalalignment = 'left',
                        verticalalignment = 'center',
                        fontsize = bintextsize,
                        transform = axes[j,i].transAxes,
                    )

                for x, Cl in enumerate(C_ss):
                    if C_ss_ref is None:
                        # 10**alpha = 1 unless rescale is on
                        tmp = (
                            ell * (ell + 1) * Cl[:,i,j] / (2 * math.pi) * 10.0**alpha[i,j]
                        )
                    else:
                        tmp = _fractional_difference(Cl[:,i,j], C_ss_ref[:,i,j])
                    skipped += _plot_curve(
                        axis=axes[j, i],
                        coordinate=ell,
                        values=tmp,
                        color=curvecolor[x],
                        index=x,
                        styles=styles,
                        markersize=markersize,
                    )
    
    if rescale:
        # the minus sign otherwise staggers the stacked y numbers
        _align_log_ticklabels(axes[:,0])
        _hide_glued_edge_ticklabels(
            [
                (
                    axes[j,0],
                    j == ntomo-1,
                    0 == j,
                )
                for j in range(ntomo)
            ],
            yglued[0],
            yglued[1],
        )
        _glued_supylabel(
            fig,
            axes[:,0],
            ylabel,
            yaxislabelsize,
        )

    if not (C_ss_ref is None):
        # the ratio triangle is glued too: same boundary-label
        # pruning, on the shared linear range ylim - 1
        _hide_glued_edge_ticklabels(
            [
                (
                    axes[j,0],
                    j == ntomo-1,
                    0 == j,
                )
                for j in range(ntomo)
            ],
            ylim[0]-1.0,
            ylim[1]-1.0,
            log = False,
        )

    if not (legend is None):
        # legendloc None (the default) puts the legend inside the
        # empty upper triangle; an (x, y) pair places it anywhere
        fig.legend(
            legend,
            loc=(0.6, 0.78) if legendloc is None else legendloc,
            ncols=2 if legendloc is None and 4 < len(legend) else 1,
            fontsize=legendfontsize,
            borderpad=0.1,
            handletextpad=0.4,
            handlelength=1.5,
            columnspacing=0.35,
            scatteryoffsets=[0],
            frameon=False,
        )

    # warn=False: outside a notebook, showing a figure on a
    # non-interactive backend would otherwise warn
    if not _curve_warning(fig, skipped):
        return 0
    if show:
        fig.show(warn=False)
    else:
        return (fig, axes)

def _place_shear_labels(
    figure,  # shear triangle with final axis limits
    allow_headroom,  # only for independently scaled absolute panels
):
    """Keep the bin pair off the peak of theta xi and off the scale label.

    Arguments:
      figure         = completed shear triangle with its final axis limits.
      allow_headroom = True for absolute, independently scaled panels: a
                       panel with no clear place then gains one label
                       height above its data.

    Returns: None. A clear requested position stays unchanged.

    Raises: ValueError if the panel is too small for an unobscured bin
    label; the figure is closed first.
    """
    figure.draw_without_rendering()
    for axis in figure.axes:
        if not axis.lines or not axis.texts:
            continue
        label = axis.texts[0]
        if not label.get_text().startswith("$("):
            continue

        candidates = [label.get_position()]
        # A fixed fractional margin can either waste a free corner or cut
        # off a label in a small panel. Measure the actual typeset bin pair.
        bounds = label.get_window_extent().padded(5)
        dx = 0.5*bounds.width/axis.bbox.width
        dy = 0.5*bounds.height/axis.bbox.height
        for y in (1.-dy, dy, .85, .15, .65, .35, .5):
            for x in (1.-dx, dx, .78, .22, .5):
                candidates.append((x, y))
        def place_label():
            # The logarithmic x transformation and the current y limits
            # both enter the display coordinates of each curve.
            paths = []
            for line in axis.lines:
                paths.append(line.get_path().transformed(line.get_transform()))
            for position in candidates:
                label.set_position(position)
                box = label.get_window_extent().padded(3)
                if not axis.bbox.contains(box.x0, box.y0):
                    continue
                if not axis.bbox.contains(box.x1, box.y1):
                    continue
                if any(box.overlaps(t.get_window_extent()) for t in axis.texts[1:]):
                    continue
                if not any(path.intersects_bbox(box, filled=False) for path in paths):
                    return True
            return False

        if place_label():
            continue
        # A dense sweep can cover every corner. Leave a band one label
        # high above the data without altering shared or residual scales.
        if allow_headroom and 0.5 > 2*dy:
            low, high = axis.get_ylim()
            axis.set_ylim(low, low + (high-low)/(1.-2*dy))
            if place_label():
                continue
        plt.close(figure)
        raise ValueError(
            f"No clear position for shear bin {label.get_text()}. "
            "Increase figsize or reduce bintextsize."
        )


def plot_xi(
    pm,  # +1 for xi_plus, -1 for xi_minus
    xi,  # list of (theta, xi_plus, xi_minus) tuples, one per curve
    xi_ref = None,  # None, or one such tuple used as the ratio reference
    param = None,  # list of parameter values
    colorbarlabel = None,  # colorbar label (LaTeX string), or None
    marker = None,  # list of matplotlib markers cycled across curves
    colorbarshrink=0.3,  # scale factor for the colorbar length
    linestyle = None,  # line styles for the curves
    linewidth = None,  # line widths for the curves
    ylim = None,  # without xi_ref, multipliers on each panel's min/max
    cmap = 'gist_rainbow',  # colormap for the parameter sweep
    legend = None,  # one label per curve, or None
    legendloc = None,  # position of the legend
    yaxislabelsize = 16,  # vertical-axis label size
    yaxisticklabelsize = 10,  # vertical-axis tick label size
    xaxisticklabelsize = 20,  # horizontal-axis tick label size
    bintextpos = None,  # bin-label positions for xi_plus and xi_minus
    bintextsize = 15,  # text size of the bin annotations
    figsize = (18, 18),  # figure dimensions in inches
    show = 1,  # 1 draws the figure; None returns (fig, axes)
    thetashow=None,  # x-axis range in arcmin
    colorbar=1,  # None suppresses the colorbar even with param set
    wspace=0.25,  # horizontal space between neighboring panels
    hspace=0.05,  # vertical space between neighboring panels
    markersize = 3,  # marker size in points, used with marker
    rescale = None,  # 1 multiplies each panel by its own power of ten
    alphatextpos = None,  # alpha rescale label position in panel coordinates
    ydecades = None,  # accepted for a uniform signature
    ylabel = None,  # with rescale, the single global y-axis label
    legendfontsize = None,  # legend text size
    xaxislabelsize = 16,  # horizontal-axis label size
):
    """Triangle plot of the real-space shear correlation functions.

    One panel per tomographic bin pair (i, j), lower triangle only.
    pm > 0 plots xi_plus, pm <= 0 plots xi_minus. Without xi_ref each
    curve is theta * xi * 10^4; with xi_ref each curve is the
    fractional difference xi / xi_ref - 1.

    Arguments:
      pm                   = +1 for xi_plus, -1 for xi_minus.
      xi                   = list of (theta, xi_plus, xi_minus) tuples, one
                             per curve, as the notebook xi wrapper returns
                             them: theta in arcmin, the xi arrays 3D (n_theta,
                             n_bins, n_bins).
      xi_ref               = None, or one such tuple used as the ratio
                             reference.
      param                = list of parameter values (one per curve) coloring
                             the curves and the colorbar, or None.

      marker               = one matplotlib marker or a list cycled across curves
                             (points instead of lines), or None for lines.
      linestyle, linewidth = one style or a list cycled across curves, or
                             None (module docstring).
      cmap                 = colormap for the parameter sweep.
      markersize           = marker size in points, used with marker.

      ylim                 = without xi_ref, multipliers on each panel's
                             min/max; with it, the band around 1 (drawn as
                             ylim - 1), or one such [lo, hi] band per row (a
                             list of n_bins pairs, ylim[j] for row j): each
                             row then keeps its own y-range.
      yaxislabelsize       = font size in points of the y-axis label.
      yaxisticklabelsize   = font size in points of the y-axis tick numbers.
      xaxisticklabelsize   = font size in points of the x-axis tick numbers.
      thetashow            = x-axis range in arcmin; None spans the positive
                             finite angles of every curve's theta grid
                             (default: None).
      rescale              = 1 multiplies each panel by its own power of ten,
                             chosen so the rescaled maximum lands in [1, 10):
                             every panel then shares one y-range and the
                             panels are glued together, with the factor alpha
                             annotated inside each panel and one global y
                             label. Ignored with xi_ref. None, False or 0
                             keeps per-panel ranges (default: None).
      alphatextpos         = axes-fraction (x, y) anchoring the left edge of
                             the alpha annotation.
      ydecades             = accepted for a uniform signature; the xi panels
                             are linear, so it has no effect here.
      ylabel               = with rescale, the single global y-axis label;
                             None picks the theta xi_pm 10^4 label with an
                             alpha prefix, following pm (default: None).
      xaxislabelsize       = font size in points of the x-axis label.

      colorbarlabel        = colorbar label (LaTeX string), or None.
      colorbarshrink       = scale factor for the colorbar length.
      legend               = one label per curve, or None.
      legendloc            = None puts the legend inside the empty upper
                             triangle; an (x, y) pair in figure fractions
                             places its lower-left corner anywhere
                             (default: None).
      colorbar             = None, False or 0 suppresses the colorbar even with
                             param set.
      legendfontsize       = entry font size in points; None follows
                             matplotlib's legend.fontsize rcParam.

      bintextpos           = two axes-fraction (x, y) positions of the bin
                             label, one for xi_plus and one for xi_minus:
                             [[x_plus, y_plus], [x_minus, y_minus]].
      bintextsize          = text size of the bin annotations.
      figsize              = figure dimensions in inches.
      show                 = 1 or True draws the figure; None, False or 0 returns
                             (fig, axes).
      wspace               = horizontal space between neighboring panels.
      hspace               = vertical space between neighboring panels.

    Returns:
      0 on malformed input, such as a panel without finite values (a
      printed message names the problem), None after drawing, or
      (fig, axes) when show is None, False or 0.

    Raises:
      ValueError when a panel has no free place for its label. Increase
      figsize, reduce bintextsize or widen ylim.
    """

    toggles = _parse_toggles(
        show=show,
        colorbar=colorbar,
        rescale=rescale,
    )
    if toggles is None:
        return 0
    show, colorbar, rescale = toggles

    if ylim is None:
        ylim = [0.88,1.12]
    if bintextpos is None:
        bintextpos = [[0.8, 0.875],[0.2,0.875]]
    if alphatextpos is None:
        alphatextpos = [0.05, 0.12]

    if 0 == len(xi):
        print("Bad Input (xi: at least one curve is required)")
        return 0
    if not _curve_labels_match(
        nentry=len(xi),
        param=param,
        legend=legend,
    ):
        return 0
    if not _angular_curves_match(
        curves=xi,
        reference=xi_ref,
        ndim=3,
        components=2,
    ):
        print("Bad Input (xi needs matching bins and a grid for each curve)")
        return 0
    if xi_ref is not None:
        theta_ref, xip_ref, xim_ref = xi_ref

    # The first curve sets the panel count. Each curve has its own grid.
    (
        theta,
        xip,
        xim,
    ) = xi[0]
    (
        ntheta,
        ntomo,
        ntomo2,
    ) = xip.shape

    if ntomo != ntomo2:
        print("Bad Input (ntomo)")
        return 0
            
    if ntheta != len(theta):
        print("Bad Input (theta)")
        return 0

    if thetashow is None:
        thetashow = _angular_range(xi)
    if thetashow is None:
        print("Bad Input (theta: no positive finite angles)")
        return 0

    # with a reference, ylim may hold one band per row of panels
    rowylim = not (xi_ref is None) and 2 == np.ndim(ylim)
    if rowylim and len(ylim) != ntomo:
        print("Bad Input (ylim)")
        return 0

    # rescale=1: alpha[i,j] holds the log10 of the per-panel factor;
    # multiplied in, every panel's maximum lands in [1, 10), so one
    # common y-range (yglued) serves the whole glued grid. The
    # plotted quantity is theta xi 10^4 on a linear scale, so
    # ydecades does not apply here (kept for a uniform signature).
    rescale = xi_ref is None and rescale
    alpha = np.zeros((ntomo, ntomo))
    if rescale:
        panlo, panhi = [], []
        for i in range(ntomo):
            for j in range(i, ntomo):
                D = [
                    theta*(xip if 0 < pm else xim)[:,i,j]*10**4
                    for (
                        theta,
                        xip,
                        xim,
                    ) in xi
                ]
                alpha[i,j], low, high = _scaled_panel(D, linear=True)
                if low is not None:
                    panlo.append(low)
                    panhi.append(max(abs(low), abs(high)))
        if not panhi:
            _bad_panel_limits([_finite_maximum(xip if 0 < pm else xim) for _, xip, xim in xi], log_axis=False)
            return 0
        lower = np.min(panlo)
        yglued = [
            (ylim[1] if lower < 0 else ylim[0])*lower,
            ylim[1]*np.max(panhi),
        ]

    # sharex/sharey tie the panels' axis limits together; the glued
    # branch also zeroes wspace and hspace, the gaps between panels,
    # so neighbors touch edge to edge (see the module docstring)
    if not _styles_valid(marker=marker, linestyle=linestyle, linewidth=linewidth):
        return 0

    if xi_ref is None and not rescale:
        fig, axes = plt.subplots(
            nrows = ntomo,
            ncols = ntomo,
            figsize = figsize,
            sharex = True,
            sharey = False,
            squeeze = False,
            gridspec_kw = {'wspace': wspace, 'hspace': hspace},
        )
    else:
        fig, axes = plt.subplots(
            nrows = ntomo,
            ncols = ntomo,
            figsize = figsize,
            sharex = True,
            sharey = "row" if rowylim else True,
            squeeze = False,
            gridspec_kw = {'wspace': 0.0, 'hspace': 0.0},
        )

    curvecolor = _sweep_colors(
        count=len(xi),
        figure=fig,
        axes=axes.ravel().tolist(),
        param=param,
        cmap=cmap,
        colorbar=colorbar,
        label=colorbarlabel,
        shrink=colorbarshrink,
        aspect=50,
        pad=-0.16,
        size=20,
    )

    styles = _line_styles(marker, linestyle, linewidth)
    skipped = 0
        
    # axes is the 2D array of panels plt.subplots returned; [j, i]
    # is row j, column i, and the upper triangle is switched off
    for i in range(ntomo):
        for j in range(ntomo):
            if i>j:                
                axes[j,i].axis('off')
            else:
                # collect each curve's extremes in this panel: without rescale
                # the per-panel y-range is [ylim[0]*min, ylim[1]*max]
                ximin = []
                ximax = []
                for (
                    theta,
                    xip,
                    xim,
                ) in xi:
                    if 0 < pm:
                        ximin.append(_finite_minimum(theta*xip[:,i,j]*10**4))
                        ximax.append(_finite_maximum(theta*xip[:,i,j]*10**4))
                    else:
                        ximin.append(_finite_minimum(theta*xim[:,i,j]*10**4))
                        ximax.append(_finite_maximum(theta*xim[:,i,j]*10**4))
                        
                axes[j,i].set_xlim(thetashow)
                
                if xi_ref is None:
                    if rescale:
                        axes[j,i].set_ylim(yglued)
                    else:
                        limits = _padded_limits(
                            minima=ximin,
                            maxima=ximax,
                            padding=ylim,
                            log_axis=False,
                        )
                        if limits is None:
                            _bad_panel_limits(ximax, log_axis=False)
                            plt.close(fig)
                            return 0
                        axes[j,i].set_ylim(limits)
                else:
                    # with a reference every curve is value/reference - 1, so ylim
                    # (multipliers around 1) is drawn as the band ylim - 1 around 0
                    tmp = np.array(ylim[j] if rowylim else ylim) - 1
                    axes[j,i].set_ylim(tmp.tolist())
                axes[j,i].set_xscale('log')
                axes[j,i].set_yscale('linear')

                if 0 == i:
                    if xi_ref is None:
                        # with rescale the y label is global: one fig.supylabel
                        if rescale:
                            pass
                        elif 0 < pm:
                            axes[j,i].set_ylabel(
                                r"$\theta \xi_{+} \times 10^4$",
                                fontsize=yaxislabelsize,
                            )
                        else:
                            axes[j,i].set_ylabel(
                                r"$\theta \xi_{-} \times 10^4$",
                                fontsize=yaxislabelsize,
                            )
                    else:
                        if 0 < pm:
                            axes[j,i].set_ylabel(
                                r"frac. diff. ($\xi_{+})$",
                                fontsize=yaxislabelsize,
                            )
                        else:
                            axes[j,i].set_ylabel(
                                r"frac. diff. ($\xi_{-})$",
                                fontsize=yaxislabelsize,
                            )

                if j == ntomo-1:
                    axes[j,i].set_xlabel(r"$\theta$ [arcmin]", fontsize=xaxislabelsize)
                for item in (axes[j,i].get_yticklabels()):
                    item.set_fontsize(yaxisticklabelsize)
                for item in (axes[j,i].get_xticklabels()):
                    item.set_fontsize(xaxisticklabelsize)

                # transform=transAxes puts the text in panel fractions:
                # (0, 0) is the panel's lower-left corner, (1, 1) its
                # upper-right; xi_plus and xi_minus carry their own
                # positions in the nested bintextpos list
                if 0 < pm:
                    axes[j,i].text(
                        bintextpos[0][0],
                        bintextpos[0][1],
                        "$(" +  str(i+1) + "," +  str(j+1) + ")$",
                        horizontalalignment='center',
                        verticalalignment='center',
                        fontsize=bintextsize,
                        transform=axes[j,i].transAxes,
                    )
                else:
                    axes[j,i].text(
                        bintextpos[1][0],
                        bintextpos[1][1],
                        "$(" +  str(i+1) + "," +  str(j+1) + ")$",
                        horizontalalignment='center',
                        verticalalignment='center',
                        fontsize=bintextsize,
                        transform=axes[j,i].transAxes,
                    )

                if rescale:
                    expo = int(alpha[i,j])
                    axes[j,i].text(
                        alphatextpos[0],
                        alphatextpos[1],
                        "$\\alpha=1$" if 0 == expo else f"$\\alpha=10^{{{expo}}}$",
                        horizontalalignment = 'left',
                        verticalalignment = 'center',
                        fontsize = bintextsize,
                        transform = axes[j,i].transAxes,
                    )

                # 10**alpha = 1 unless rescale is on for this panel
                fac = 10.0**alpha[i,j]

                if xi_ref is None:
                    for x, (
                        theta,
                        xip,
                        xim,
                    ) in enumerate(xi):
                        if 0 < pm:
                            skipped += _plot_curve(
                                axis=axes[j, i],
                                coordinate=theta,
                                values=theta * xip[:, i, j] * 10 ** 4 * fac,
                                color=curvecolor[x],
                                index=x,
                                styles=styles,
                                markersize=markersize,
                            )
                        else:
                            skipped += _plot_curve(
                                axis=axes[j, i],
                                coordinate=theta,
                                values=theta * xim[:, i, j] * 10 ** 4 * fac,
                                color=curvecolor[x],
                                index=x,
                                styles=styles,
                                markersize=markersize,
                            )
                else:
                    (
                        theta_ref,
                        xip_ref,
                        xim_ref,
                    ) = xi_ref
                    for x, (
                        theta,
                        xip,
                        xim,
                    ) in enumerate(xi):
                        if 0 < pm:
                            skipped += _plot_curve(
                                axis=axes[j, i],
                                coordinate=theta,
                                values=_fractional_difference(xip[:, i, j], xip_ref[:, i, j]),
                                color=curvecolor[x],
                                index=x,
                                styles=styles,
                                markersize=markersize,
                            )
                        else:
                            skipped += _plot_curve(
                                axis=axes[j, i],
                                coordinate=theta,
                                values=_fractional_difference(xim[:, i, j], xim_ref[:, i, j]),
                                color=curvecolor[x],
                                index=x,
                                styles=styles,
                                markersize=markersize,
                            )
    if rescale:
        _hide_glued_edge_ticklabels(
            [
                (
                    axes[j,0],
                    j == ntomo-1,
                    0 == j,
                )
                for j in range(ntomo)
            ],
            yglued[0],
            yglued[1],
            log = False,
        )
        if ylabel is None:
            ylabel = (r"$\alpha\,\theta \xi_{+} \times 10^4$" if 0 < pm
                      else r"$\alpha\,\theta \xi_{-} \times 10^4$")
        _glued_supylabel(
            fig,
            axes[:,0],
            ylabel,
            yaxislabelsize,
        )

    if not (xi_ref is None):
        # the ratio triangle is glued too: same boundary-label
        # pruning, on the shared linear range ylim - 1
        if rowylim:
            for j in range(ntomo):
                _hide_glued_edge_ticklabels(
                    [(
                        axes[j,0],
                        j == ntomo-1,
                        0 == j,
                    )],
                    ylim[j][0]-1.0,
                    ylim[j][1]-1.0,
                    log = False,
                )
        else:
            _hide_glued_edge_ticklabels(
                [
                    (
                        axes[j,0],
                        j == ntomo-1,
                        0 == j,
                    )
                    for j in range(ntomo)
                ],
                ylim[0]-1.0,
                ylim[1]-1.0,
                log = False,
            )

    if not (legend is None):
        # legendloc None (the default) puts the legend inside the
        # empty upper triangle; an (x, y) pair places it anywhere
        fig.legend(
            legend,
            loc=(0.6, 0.78) if legendloc is None else legendloc,
            ncols=2 if legendloc is None and 4 < len(legend) else 1,
            fontsize=legendfontsize,
            borderpad=0.1,
            handletextpad=0.4,
            handlelength=1.5,
            columnspacing=0.35,
            scatteryoffsets=[0],
            frameon=False,
        )
    _place_shear_labels(figure=fig, allow_headroom=xi_ref is None and not rescale)
    if not _curve_warning(fig, skipped):
        return 0
    if not show:
        return (fig, axes)
    fig.show(warn=False)


def plot_C_gs_tomo_limber(
    ell,  # 1D array of multipoles, shared by every C_gs entry
    C_gs,  # list of 3D arrays (n_ell, n_lens, n_source), one per curve
    C_gs_ref = None,  # None, or one 3D array used as the ratio reference
    param = None,  # parameter values indexing the plotted curves
    colorbarlabel = None,  # text labeling the parameter colorbar
    lmin = 30,  # minimum multipole shown
    lmax = 1500,  # maximum multipole shown
    cmap = 'gist_rainbow',  # colormap for the parameter sweep
    ylim = None,  # factors on each panel's min and max; with a reference, limits
    linestyle = None,  # line styles for the curves
    linewidth = None,  # line widths for the curves
    legend = None,  # curve labels used in the legend
    legendloc = None,  # None (the default) lays the legend right above the panels
    yaxislabelsize = 16,  # vertical-axis label size
    yaxisticklabelsize = 10,  # vertical-axis tick label size
    xaxisticklabelsize = 20,  # horizontal-axis tick label size
    bintextpos = None,  # position of the bin annotation in panel coordinates
    bintextsize = 15,  # text size of the bin annotations
    figsize = (20, 12),  # figure dimensions in inches
    show = 1,  # 1 draws the figure; None returns (fig, axes)
    colorbar=1,  # None suppresses the colorbar even with param set
    colorbarshrink = 0.5,  # scale factor for the colorbar length
    marker = None,  # marker symbols for the plotted curves
    markersize = 3,  # marker size for the plotted samples
    rescale = None,  # 1 multiplies each panel by its own power of ten
    alphatextpos = None,  # alpha rescale label position in panel coordinates
    ydecades = 4,  # with rescale, cap on the shared y-range in decades
    ylabel = r"$\alpha\,|C_{\ell}^{gs}|$",  # with rescale, the single global y-axis label of the glued grid
    legendfontsize = None,  # legend text size
    xaxislabelsize = 16,  # horizontal-axis label size
):
    """Panel grid of galaxy-galaxy lensing angular power spectra.

    One panel per (lens, source) bin pair: rows are source bins,
    columns are lens bins, and the panel label reads (lens, source).

    Without C_gs_ref each curve is the magnitude |C_ell| (no
    ell(ell+1)/2 pi factor) on a log scale, the convention of
    plot_gammat_tomo_limber and the cluster plotters and what the
    default axis labels read. Where magnification drives C_gs
    negative the curve stays visible, with a dip at each sign
    crossing (the sign itself is not shown).

    With C_gs_ref each curve is the fractional difference
    C / C_ref - 1 of the signed spectra.

    Arguments:
      ell                = 1D array of multipoles, shared by every C_gs entry.
      C_gs               = list of 3D arrays (n_ell, n_lens, n_source), one
                           per curve.
      C_gs_ref           = None, or one 3D array used as the ratio reference.
      param              = list of parameter values (one per curve) coloring
                           the curves and the colorbar, or None.

      cmap               = colormap for the parameter sweep.
      linestyle          = one line style or a list cycled across curves, or None.
      linewidth          = one line width or a list cycled across curves, or None.
      marker             = point markers drawn instead of lines: one marker or
                           a list cycled across curves, at markersize points.
      markersize         = marker size in points of the point markers.

      lmin               = minimum multipole shown.
      lmax               = maximum multipole shown.
      ylim               = without C_gs_ref, multipliers on each panel's
                           min/max; with it, the band around 1 (drawn as ylim
                           - 1).
      yaxislabelsize     = font size in points of the y-axis label.
      yaxisticklabelsize = font size in points of the y-axis tick numbers.
      xaxisticklabelsize = font size in points of the x-axis tick numbers.
      rescale            = 1 multiplies each panel by its own power of ten,
                           chosen so the rescaled maximum lands in [1, 10):
                           every panel then shares one y-range, interior y
                           axes disappear and the panels are glued together,
                           with the factor alpha annotated inside each panel
                           and the y-axis label reading alpha |C^gs|. Ignored
                           with C_gs_ref (already dimensionless and shared).
                           None, False or 0 keeps per-panel y-ranges
                           (default: None).
      alphatextpos       = axes-fraction (x, y) anchoring the left edge of the
                           alpha annotation.
      ydecades           = with rescale, cap on how many decades the shared
                           y-range extends below its ceiling: deep |C| dips at
                           sign crossings otherwise drag the common floor down
                           and compress every panel. None keeps the full union
                           of the panel ranges (default: 4).
      ylabel             = with rescale, the single global y-axis label of the
                           glued grid (drawn once with fig.supylabel).
      xaxislabelsize     = font size in points of the x-axis label.

      colorbarlabel      = colorbar label (LaTeX string), or None.
      legend             = one label per curve, or None.
      legendloc          = None lays the legend right above the panels,
                           centered on them, with up to four entries per row;
                           an (x, y) pair in figure fractions places its
                           lower-left corner anywhere (default: None).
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
      (fig, axes) when show is None, False or 0.
    """

    toggles = _parse_toggles(
        show=show,
        colorbar=colorbar,
        rescale=rescale,
    )
    if toggles is None:
        return 0
    show, colorbar, rescale = toggles

    if ylim is None:
        ylim = [0.75,1.25]
    if bintextpos is None:
        bintextpos = [0.2, 0.85]
    if alphatextpos is None:
        alphatextpos = [0.05, 0.12]

    if 0 == len(C_gs):
        print("Bad Input (C_gs: at least one curve is required)")
        return 0
    if any(np.shape(curve) != np.shape(C_gs[0]) for curve in C_gs):
        print("Bad Input (C_gs: curve shapes differ; use matching bins)")
        return 0
    if not _curve_labels_match(
        nentry=len(C_gs),
        param=param,
        legend=legend,
    ):
        return 0


    (
        nell,
        nlens,
        nsource,
    ) = C_gs[0].shape
    if nell != len(ell):
        print("Bad Input (number of ell)")
        return 0
    
    if not (C_gs_ref is None):
        (
            nell2,
            nlens2,
            nsource2,
        ) = C_gs_ref.shape
        if (nlens != nlens2) or (nell != nell2) or (nsource != nsource2):
            print("Bad Input")
            print(f"Nlens = {nlens}, Nlens_REF = {nlens2}")
            print(f"Nsource = {nsource}, Nsource_REF = {nsource2}")
            print(f"Nell = {nell}, Nell_REF = {nell2}")
            return 0   

    # rescale=1: alpha[i,j] holds the log10 of the per-panel factor;
    # multiplied in, every panel's maximum lands in [1, 10), so one
    # common y-range (yglued) serves the whole glued grid. Panels
    # zeroed by init_ggl_exclude keep alpha = 0 and are skipped.
    rescale = C_gs_ref is None and rescale
    alpha = np.zeros((nlens, nsource))
    if rescale:
        panlo, panhi = [], []
        for i in range(nlens):
            for j in range(nsource):
                try:
                    alpha[i,j], low, high = _scaled_panel(
                        curves=[np.abs(Cl[:,i,j]) for Cl in C_gs], linear=False,
                    )
                except ValueError as error:
                    print(f"Bad Input (rescale: {error})")
                    return 0
                if low is not None:
                    panlo.append(low)
                    panhi.append(high)
        if not panhi:
            _bad_panel_limits([_finite_maximum(np.abs(Cl)) for Cl in C_gs], log_axis=True)
            return 0
        yglued = _padded_limits(
            minima=panlo,
            maxima=panhi,
            padding=ylim,
            log_axis=True,
        )
        if yglued is None:
            print("Bad Input (rescale: invalid log limits)")
            return 0
        if not (ydecades is None):
            yglued[0] = max(yglued[0], yglued[1]/10.0**ydecades)

    # sharex/sharey tie the panels' axis limits together; the glued
    # branch also zeroes wspace and hspace, the gaps between panels,
    # so neighbors touch edge to edge (see the module docstring)
    if not _styles_valid(marker=marker, linestyle=linestyle, linewidth=linewidth):
        return 0

    if C_gs_ref is None and not rescale:
        fig, axes = plt.subplots(
            nrows = nsource,
            ncols = nlens,
            figsize = figsize,
            sharex = True,
            sharey = False,
            squeeze = False,
            gridspec_kw = {'wspace': 0.275, 'hspace': 0.135},
        )
    else:
        fig, axes = plt.subplots(
            nrows = nsource,
            ncols = nlens,
            figsize = figsize,
            sharex = True,
            sharey = True,
            squeeze = False,
            gridspec_kw = {'wspace': 0, 'hspace': 0},
        )

    curvecolor = _sweep_colors(
        count=len(C_gs),
        figure=fig,
        axes=axes.ravel().tolist(),
        param=param,
        cmap=cmap,
        colorbar=colorbar,
        label=colorbarlabel,
        shrink=colorbarshrink,
        aspect=50,
        pad=0.03,
        size=20,
    )

    styles = _line_styles(marker, linestyle, linewidth)
    skipped = 0
    
    # axes[j,i] is the panel at row j (source bin) and column i
    # (lens bin): every (lens, source) pair gets one panel
    for i in range(nlens):
        for j in range(nsource):
            # collect each curve's extremes in this panel: without rescale
            # the per-panel y-range is [ylim[0]*min, ylim[1]*max]
            clmin = []
            clmax = []
            for Cl in C_gs:
                tmp = np.abs(Cl[:,i,j])
                clmin.append(_positive_minimum(tmp))
                clmax.append(_finite_maximum(tmp))
 
            axes[j,i].set_xlim([lmin, lmax])
            
            # (lens, source) pairs dropped via init_ggl_exclude come back as
            # identically zero: such panels get an "excluded" placeholder,
            # since zeros can be neither log scaled nor used as a ratio ref.
            # (all(...) over a generator is True only when every curve
            # in the panel is identically zero)
            excluded = all(not np.any(Cl[:,i,j]) for Cl in C_gs)
            if not (C_gs_ref is None):
                excluded = excluded or not np.any(C_gs_ref[:,i,j])

            if C_gs_ref is None:
                if rescale:
                    axes[j,i].set_ylim(yglued)
                    axes[j,i].set_yscale('log')
                elif excluded:
                    axes[j,i].set_yticks([])
                else:
                    limits = _padded_limits(
                        minima=clmin,
                        maxima=clmax,
                        padding=ylim,
                    )
                    if limits is None:
                        _bad_panel_limits(clmax)
                        plt.close(fig)
                        return 0
                    axes[j,i].set_ylim(limits)
                    axes[j,i].set_yscale('log')
            else:
                # with a reference every curve is value/reference - 1, so ylim
                # (multipliers around 1) is drawn as the band ylim - 1 around 0
                tmp = np.array(ylim) - 1
                axes[j,i].set_ylim(tmp.tolist())
                axes[j,i].set_yscale('linear')

            axes[j,i].set_xscale('log')

            if 0 == i:
                if C_gs_ref is None:
                    # with rescale the y label is global: one fig.supylabel
                    if not rescale:
                        axes[j,i].set_ylabel(
                            r"$|C_{\ell}^{gs}|$",
                            fontsize=yaxislabelsize,
                        )
                else:
                    axes[j,i].set_ylabel("frac. diff.", fontsize=yaxislabelsize)
            for item in (axes[j,i].get_yticklabels()):
                item.set_fontsize(yaxisticklabelsize)
            for item in (axes[j,i].get_xticklabels()):
                item.set_fontsize(xaxisticklabelsize)
            
            if j == nsource-1:
                axes[j,i].set_xlabel(r"$\ell$", fontsize=xaxislabelsize)
            
            # transform=transAxes puts the text in panel fractions: (0, 0)
            # is the panel's lower-left corner, (1, 1) its upper-right
            axes[j,i].text(
                bintextpos[0],
                bintextpos[1],
                "$(" +  str(i+1) + "," +  str(j+1) + ")$",
                horizontalalignment = 'center',
                verticalalignment = 'center',
                fontsize = bintextsize,
                transform = axes[j,i].transAxes,
            )
            
            if excluded:
                axes[j,i].text(
                    0.5,
                    0.5,
                    "excluded",
                    horizontalalignment = 'center',
                    verticalalignment = 'center',
                    fontsize = bintextsize,
                    transform = axes[j,i].transAxes,
                )
                continue

            if rescale:
                expo = int(alpha[i,j])
                axes[j,i].text(
                    alphatextpos[0],
                    alphatextpos[1],
                    "$\\alpha=1$" if 0 == expo else f"$\\alpha=10^{{{expo}}}$",
                    horizontalalignment = 'left',
                    verticalalignment = 'center',
                    fontsize = bintextsize,
                    transform = axes[j,i].transAxes,
                )

            for x, Cl in enumerate(C_gs):
                if C_gs_ref is None:
                    # 10**alpha = 1 unless rescale is on for this panel.
                    # The magnitude is drawn (docstring): a log axis
                    # cannot show the sign, so a sign crossing appears
                    # as a dip of |C| instead of a gap in the curve.
                    tmp = np.abs(Cl[:,i,j]) * 10.0**alpha[i,j]
                else:
                    tmp = _fractional_difference(Cl[:,i,j], C_gs_ref[:,i,j])
                skipped += _plot_curve(
                    axis=axes[j, i],
                    coordinate=ell,
                    values=tmp,
                    color=curvecolor[x],
                    index=x,
                    styles=styles,
                    markersize=markersize,
                )

    if rescale:
        # the minus sign otherwise staggers the stacked y numbers
        _align_log_ticklabels(axes[:,0])
        _hide_glued_edge_ticklabels(
            [
                (
                    axes[j,0],
                    j == nsource-1,
                    0 == j,
                )
                for j in range(nsource)
            ],
            yglued[0],
            yglued[1],
        )
        _glued_supylabel(
            fig,
            axes[:,0],
            ylabel,
            yaxislabelsize,
        )

    if not (C_gs_ref is None):
        # the ratio grid is glued too: same boundary-label pruning,
        # on the shared linear range ylim - 1
        _hide_glued_edge_ticklabels(
            [
                (
                    axes[j,0],
                    j == nsource-1,
                    0 == j,
                )
                for j in range(nsource)
            ],
            ylim[0]-1.0,
            ylim[1]-1.0,
            log = False,
        )

    if not (legend is None):
        # legendloc None (the default) lays the entries, up to four
        # per row, right above the panels, centered on their measured
        # span: np.ravel flattens the axes array into one flat list,
        # get_position returns each panel's box in figure fractions,
        # and bbox_to_anchor pins the legend's lower-center point
        if legendloc is None:
            pos = [a.get_position() for a in np.ravel(axes)]
            cx = 0.5*(min(q.x0 for q in pos) + max(q.x1 for q in pos))
            ty = max(q.y1 for q in pos)
            legendloc = "lower center"
            legendanchor = (cx, ty + 0.008)
            ncols = min(len(legend), 4)
        else:
            legendanchor = None
            ncols = 1
        fig.legend(
            legend,
            loc=legendloc,
            bbox_to_anchor=legendanchor,
            ncols=ncols,
            fontsize=legendfontsize,
            borderpad=0.1,
            handletextpad=0.4,
            handlelength=1.5,
            columnspacing=0.35,
            scatteryoffsets=[0],
            frameon=False,
        )

    if not _curve_warning(fig, skipped):
        return 0
    if show:
        fig.show(warn=False)
    else:
        return (fig, axes)


def plot_C_gg_tomo(
    ell,  # 1D array of multipoles, shared by every C_gg entry
    C_gg,  # list of 3D arrays (n_ell, n_lens, n_lens), one per curve
    C_gg_ref = None,  # None, or one 3D array used as the ratio reference
    param = None,  # parameter values indexing the plotted curves
    colorbarlabel = None,  # text labeling the parameter colorbar
    lmin = 30,  # minimum multipole shown
    lmax = 1500,  # maximum multipole shown
    cmap = 'gist_rainbow',  # colormap for the parameter sweep
    ylim = None,  # factors on each panel's min and max; with a reference, limits
    linestyle = None,  # line styles for the curves
    linewidth = None,  # line widths for the curves
    legend = None,  # curve labels used in the legend
    legendloc = None,  # None (the default) lays the legend right above the panels
    yaxislabelsize = 16,  # vertical-axis label size
    yaxisticklabelsize = 10,  # vertical-axis tick label size
    xaxisticklabelsize = 20,  # horizontal-axis tick label size
    bintextpos = None,  # position of the bin annotation in panel coordinates
    bintextsize = 15,  # text size of the bin annotations
    figsize = (20, 12),  # figure dimensions in inches
    show = 1,  # 1 draws the figure; None returns (fig, axes)
    forcelinearyscale=False,  # use a linear vertical axis
    overwriteylabel=None,  # y-axis label replacing the default
    forcelinearxscale=False,  # use a linear horizontal axis
    marker = None,  # marker symbols for the plotted curves
    markersize=3,  # marker size for the plotted samples
    colorbar=1,  # None suppresses the colorbar even with param set
    colorbarshrink = 1.0,  # scale factor for the colorbar length
    rescale = None,  # 1 multiplies each panel by its own power of ten
    alphatextpos = None,  # alpha rescale label position in panel coordinates
    ydecades = 4,  # with rescale, cap on the shared y-range in decades
    ylabel = r"$\alpha\,C_{\ell}^{gg}$",  # with rescale, the single global y-axis label of the glued row
    legendfontsize = None,  # legend text size
    xaxislabelsize = 16,  # horizontal-axis label size
):
    """One panel per lens bin of galaxy-clustering angular spectra.

    The panels show the auto-correlation C_gg of each lens bin.
    Without C_gg_ref each curve is C_ell itself (no ell(ell+1)/2 pi
    factor) on a log scale, linear with forcelinearyscale; with
    C_gg_ref each curve is the fractional difference C / C_ref - 1.

    Arguments:
      ell                = 1D array of multipoles, shared by every C_gg entry.
      C_gg               = list of 3D arrays (n_ell, n_lens, n_lens), one per
                           curve; the panels read the diagonal.
      C_gg_ref           = None, or one 3D array used as the ratio reference.
      param              = list of parameter values (one per curve) coloring
                           the curves and the colorbar, or None.

      cmap               = colormap for the parameter sweep.
      linestyle          = one line style or a list cycled across curves, or None.
      linewidth          = one line width or a list cycled across curves, or None.
      marker             = point markers drawn instead of lines: one marker or
                           a list cycled across curves, at markersize points.
      markersize         = marker size in points of the point markers.

      lmin               = minimum multipole shown.
      lmax               = maximum multipole shown.
      ylim               = without C_gg_ref, multipliers on each panel's
                           min/max; with it, the band around 1 (drawn as ylim
                           - 1).
      yaxislabelsize     = font size in points of the y-axis label.
      yaxisticklabelsize = font size in points of the y-axis tick numbers.
      xaxisticklabelsize = font size in points of the x-axis tick numbers.
      forcelinearyscale, forcelinearxscale = True or 1 switches that axis to
          linear even without a reference; None, False or 0 keeps the
          default scale.
      overwriteylabel    = y-axis label replacing the default.
      rescale            = 1 multiplies each panel by its own power of ten,
                           chosen so the rescaled maximum lands in [1, 10):
                           the row then shares one y-range and is glued, with
                           the factor alpha annotated inside each panel and
                           one global y label (ylabel, or overwriteylabel when
                           given). Ignored with C_gg_ref. None, False or 0
                           keeps per-panel y-ranges (default: None).
      alphatextpos       = axes-fraction (x, y) anchoring the left edge of the
                           alpha annotation.
      ydecades           = with rescale, cap on how many decades the shared
                           y-range extends below its ceiling. None keeps the
                           full union of the panel ranges (default: 4).
      ylabel             = with rescale, the single global y-axis label of the
                           glued row (drawn once with fig.supylabel).
      xaxislabelsize     = font size in points of the x-axis label.

      colorbarlabel      = colorbar label (LaTeX string), or None.
      legend             = one label per curve, or None.
      legendloc          = None lays the legend right above the panels,
                           centered on them, with up to four entries per row;
                           an (x, y) pair in figure fractions places its
                           lower-left corner anywhere (default: None).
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
      (fig, axes) when show is None, False or 0.
    """

    toggles = _parse_toggles(
        show=show,
        forcelinearyscale=forcelinearyscale,
        forcelinearxscale=forcelinearxscale,
        colorbar=colorbar,
        rescale=rescale,
    )
    if toggles is None:
        return 0
    show, forcelinearyscale, forcelinearxscale, colorbar, rescale = toggles

    if ylim is None:
        ylim = [0.75,1.25]
    if bintextpos is None:
        bintextpos = [0.2, 0.85]
    if alphatextpos is None:
        alphatextpos = [0.05, 0.12]

    if 0 == len(C_gg):
        print("Bad Input (C_gg: at least one curve is required)")
        return 0
    if any(np.shape(curve) != np.shape(C_gg[0]) for curve in C_gg):
        print("Bad Input (C_gg: curve shapes differ; use matching bins)")
        return 0
    if not _curve_labels_match(
        nentry=len(C_gg),
        param=param,
        legend=legend,
    ):
        return 0


    (
        nell,
        nlens1,
        nlens2,
    ) = C_gg[0].shape
    if nlens1 != nlens2:
        print("Bad Input (number of nlens1/nlens2)")
        return 0
    if nell != len(ell):
        print("Bad Input (number of ell)")
        return 0
    if not (C_gg_ref is None):
        (
            nell2,
            nlens3,
            nlens4,
        ) = C_gg_ref.shape
        if nlens3 != nlens4:
            print("Bad Input (number of nlens3/nlens4)")
            return 0
        if (nlens1 != nlens3) or (nell != nell2):
            print("Bad Input")
            print(f"Nlens  = {nlens1}, Nlens_REF = {nlens3}")
            print(f"Nell = {nell}, Nell_REF = {nell2}")
            return 0   
    
    # rescale=1: alpha[i] holds the log10 of the per-panel factor;
    # multiplied in, every panel's maximum lands in [1, 10), so one
    # common y-range (yglued) serves the whole glued row.
    rescale = C_gg_ref is None and rescale
    alpha = np.zeros(nlens1)
    if rescale:
        panlo, panhi = [], []
        for i in range(nlens1):
            try:
                alpha[i], low, high = _scaled_panel(
                    curves=[Cl[:,i,i] for Cl in C_gg], linear=forcelinearyscale,
                )
            except ValueError as error:
                print(f"Bad Input (rescale: {error})")
                return 0
            if low is not None:
                panlo.append(low)
                panhi.append(high)
        if not panhi:
            _bad_panel_limits([_finite_maximum(Cl) for Cl in C_gg], log_axis=not forcelinearyscale)
            return 0
        yglued = _padded_limits(
            minima=panlo,
            maxima=panhi,
            padding=ylim,
            log_axis=not forcelinearyscale,
        )
        if yglued is None:
            print("Bad Input (rescale: invalid log limits)")
            return 0
        if not (ydecades is None) and not forcelinearyscale:
            yglued[0] = max(yglued[0], yglued[1]/10.0**ydecades)

    # sharex/sharey tie the panels' axis limits together; the glued
    # branch also zeroes wspace and hspace, the gaps between panels,
    # so neighbors touch edge to edge (see the module docstring)
    if not _styles_valid(marker=marker, linestyle=linestyle, linewidth=linewidth):
        return 0

    if C_gg_ref is None and not rescale:
        fig, axes = plt.subplots(
            nrows = 1,
            ncols = nlens1,
            figsize = figsize,
            sharex = True,
            sharey = False,
            squeeze = False,
            gridspec_kw = {'wspace': 0.275, 'hspace': 0.135},
        )
    else:
        fig, axes = plt.subplots(
            nrows = 1,
            ncols = nlens1,
            figsize = figsize,
            sharex = True,
            sharey = True,
            squeeze = False,
            gridspec_kw = {'wspace': 0, 'hspace': 0},
        )
    axes = axes[0,:]
    
    curvecolor = _sweep_colors(
        count=len(C_gg),
        figure=fig,
        axes=axes.ravel().tolist(),
        param=param,
        cmap=cmap,
        colorbar=colorbar,
        label=colorbarlabel,
        shrink=colorbarshrink,
        aspect=50,
        pad=0.03,
        size=20,
    )

    styles = _line_styles(marker, linestyle, linewidth)
    skipped = 0
    
    # one panel per lens bin in a single row: axes[i] is column i,
    # and the [:,i,i] slices below read the (i, i) diagonal, the
    # auto-correlation of lens bin i with itself
    for i in range(nlens1):
        # collect each curve's extremes in this panel: without rescale
        # the per-panel y-range is [ylim[0]*min, ylim[1]*max]
        clmin = []
        positive_minima = []
        clmax = []
        for Cl in C_gg:  
            tmp = Cl[:,i,i]
            clmin.append(_finite_minimum(tmp))
            positive_minima.append(_positive_minimum(tmp))
            clmax.append(_finite_maximum(tmp))

        axes[i].set_xlim([lmin, lmax])
        
        if C_gg_ref is None:
            if rescale:
                axes[i].set_ylim(yglued)
            else:
                limits = _padded_limits(
                    minima=clmin if forcelinearyscale else positive_minima,
                    maxima=clmax,
                    padding=ylim,
                    log_axis=not forcelinearyscale,
                )
                if limits is None:
                    _bad_panel_limits(clmax, log_axis=not forcelinearyscale)
                    plt.close(fig)
                    return 0
                axes[i].set_ylim(limits)
            axes[i].set_yscale('linear' if forcelinearyscale else 'log')
        else:
            # with a reference every curve is value/reference - 1, so ylim
            # (multipliers around 1) is drawn as the band ylim - 1 around 0
            tmp = np.array(ylim) - 1
            axes[i].set_ylim(tmp.tolist())
            axes[i].set_yscale('linear')

        axes[i].set_xscale('log')
        if forcelinearxscale:
            axes[i].set_xscale('linear')

        if 0 == i:
            if C_gg_ref is None:
                # with rescale the y label is global: one fig.supylabel
                if not rescale:
                    axes[i].set_ylabel(r"$C_{\ell}^{gg}$",fontsize=yaxislabelsize)
                    if not (overwriteylabel is None):
                        axes[i].set_ylabel(overwriteylabel,fontsize=yaxislabelsize)
            else:
                axes[i].set_ylabel("frac. diff.",fontsize=yaxislabelsize)
                if not (overwriteylabel is None):
                    axes[i].set_ylabel(overwriteylabel,fontsize=yaxislabelsize)
        
        for item in (axes[i].get_yticklabels()):
            item.set_fontsize(yaxisticklabelsize)
        for item in (axes[i].get_xticklabels()):
            item.set_fontsize(xaxisticklabelsize)
        
        axes[i].set_xlabel(r"$\ell$", fontsize=xaxislabelsize)
        
        # transform=transAxes puts the text in panel fractions: (0, 0)
        # is the panel's lower-left corner, (1, 1) its upper-right
        axes[i].text(
            bintextpos[0],
            bintextpos[1],
            "$(" +  str(i+1) + ")$",
            horizontalalignment = 'center',
            verticalalignment = 'center',
            fontsize = bintextsize,
            transform = axes[i].transAxes,
        )
        
        if rescale:
            expo = int(alpha[i])
            axes[i].text(
                alphatextpos[0],
                alphatextpos[1],
                "$\\alpha=1$" if 0 == expo else f"$\\alpha=10^{{{expo}}}$",
                horizontalalignment = 'left',
                verticalalignment = 'center',
                fontsize = bintextsize,
                transform = axes[i].transAxes,
            )

        for x, Cl in enumerate(C_gg):
            if C_gg_ref is None:
                # 10**alpha = 1 unless rescale is on for this panel
                tmp = Cl[:,i,i] * 10.0**alpha[i]
            else:
                tmp = _fractional_difference(Cl[:,i,i], C_gg_ref[:,i,i])
            
            skipped += _plot_curve(
                axis=axes[i],
                coordinate=ell,
                values=tmp,
                color=curvecolor[x],
                index=x,
                styles=styles,
                markersize=markersize,
            )
    
    if rescale:
        if not forcelinearyscale:
            # the minus sign otherwise staggers the stacked y numbers
            _align_log_ticklabels([axes[0]])
        # the row is glued horizontally, so the clash is between the
        # x tick labels at interior panel boundaries
        _hide_glued_edge_ticklabels(
            [
                (
                    axes[i],
                    0 == i,
                    i == nlens1-1,
                )
                for i in range(nlens1)
            ],
            lmin,
            lmax,
            axis = "x",
            log = (not forcelinearxscale),
        )
        _glued_supylabel(
            fig,
            [axes[0]],
            ylabel if overwriteylabel is None else overwriteylabel,
            yaxislabelsize,
        )

    if not (C_gg_ref is None):
        # the ratio row is glued too: prune the x tick labels at
        # interior panel boundaries
        _hide_glued_edge_ticklabels(
            [
                (
                    axes[i],
                    0 == i,
                    i == nlens1-1,
                )
                for i in range(nlens1)
            ],
            lmin,
            lmax,
            axis = "x",
            log = (not forcelinearxscale),
        )

    if not (legend is None):
        # legendloc None (the default) lays the entries, up to four
        # per row, right above the panels, centered on their measured
        # span: np.ravel flattens the axes array into one flat list,
        # get_position returns each panel's box in figure fractions,
        # and bbox_to_anchor pins the legend's lower-center point
        if legendloc is None:
            pos = [a.get_position() for a in np.ravel(axes)]
            cx = 0.5*(min(q.x0 for q in pos) + max(q.x1 for q in pos))
            ty = max(q.y1 for q in pos)
            legendloc = "lower center"
            legendanchor = (cx, ty + 0.008)
            ncols = min(len(legend), 4)
        else:
            legendanchor = None
            ncols = 1
        fig.legend(
            legend,
            loc=legendloc,
            bbox_to_anchor=legendanchor,
            ncols=ncols,
            fontsize=legendfontsize,
            borderpad=0.1,
            handletextpad=0.4,
            handlelength=1.5,
            columnspacing=0.35,
            scatteryoffsets=[0],
            frameon=False,
        )

    if not _curve_warning(fig, skipped):
        return 0
    if show:
        fig.show(warn=False)
    else:
        return (fig, axes)


def plot_gammat_tomo_limber(
    theta_gammat,  # list of (theta, gammat) pairs, one per curve
    gammat_ref = None,  # None, or one (theta, gammat) pair used as the ratio reference
    param = None,  # parameter values indexing the plotted curves
    colorbarlabel = None,  # text labeling the parameter colorbar
    marker = None,  # list of matplotlib markers cycled across curves
    linestyle = None,  # line styles for the curves
    linewidth = None,  # line widths for the curves
    ylim = None,  # factors on each panel's min and max; with a reference, limits
    cmap = 'gist_rainbow',  # colormap for the parameter sweep
    legend = None,  # curve labels used in the legend
    legendloc = None,  # None (the default) lays the legend right above the panels
    yaxislabelsize = 16,  # vertical-axis label size
    yaxisticklabelsize = 10,  # vertical-axis tick label size
    xaxisticklabelsize = 20,  # horizontal-axis tick label size
    bintextpos = None,  # position of the bin annotation in panel coordinates
    bintextsize = 15,  # text size of the bin annotations
    figsize = (12, 12),  # figure dimensions in inches
    show = 1,  # 1 draws the figure; None returns (fig, axes)
    colorbar=1,  # None suppresses the colorbar even with param set
    colorbarshrink = 0.5,  # scale factor for the colorbar length
    markersize = 3,  # marker size for the plotted samples
    thetashow = None,  # x-axis range in arcmin
    rescale = None,  # 1 multiplies each panel by its own power of ten
    alphatextpos = None,  # alpha rescale label position in panel coordinates
    ydecades = 4,  # with rescale, cap on the shared y-range in decades
    ylabel = r"$\alpha\,|\gamma_{t}(\theta)|$",  # with rescale, the single global y-axis label of the glued grid
    legendfontsize = None,  # legend text size
    xaxislabelsize = 16,  # horizontal-axis label size
):
    """Panel grid of the real-space tangential shear gamma_t(theta).

    One panel per (lens, source) bin pair: rows are source bins,
    columns are lens bins, and the panel label reads (lens, source).
    Without gammat_ref each curve is |gamma_t| on a log scale; with
    gammat_ref each curve is the fractional difference
    gamma_t / ref - 1.

    Arguments:
      theta_gammat       = list of (theta, gammat) pairs, one per curve: theta
                           in arcmin, gammat a 3D array (n_theta, n_lens,
                           n_source).
      gammat_ref         = None, or one (theta, gammat) pair used as the ratio
                           reference.
      param              = list of parameter values (one per curve) coloring
                           the curves and the colorbar, or None.

      marker             = one matplotlib marker or a list cycled across curves
                           (points instead of lines), or None for lines.
      linestyle          = one line style or a list cycled across curves, or None.
      linewidth          = one line width or a list cycled across curves, or None.
      cmap               = colormap for the parameter sweep.
      markersize         = marker size in points of the point markers.

      ylim               = without gammat_ref, multipliers on each panel's
                           min/max; with it, the band around 1 (drawn as ylim
                           - 1), or one [lo, hi] band per row (a list of
                           n_source pairs, ylim[j] for source row j): each row
                           then keeps its own y-range.
      yaxislabelsize     = font size in points of the y-axis label.
      yaxisticklabelsize = font size in points of the y-axis tick numbers.
      xaxisticklabelsize = font size in points of the x-axis tick numbers.
      thetashow          = x-axis range in arcmin; None spans the positive
                           finite angles of the theta arrays (default: None).
      rescale            = 1 multiplies each panel by its own power of ten,
                           chosen so the rescaled maximum lands in [1, 10):
                           every panel then shares one y-range, interior y
                           axes disappear and the panels are glued together,
                           with the factor alpha annotated inside each panel
                           and the y-axis label reading alpha |gamma_t|.
                           Ignored with gammat_ref (already dimensionless and
                           shared). None, False or 0 keeps per-panel y-ranges
                           (default: None).
      alphatextpos       = axes-fraction (x, y) anchoring the left edge of the
                           alpha annotation.
      ydecades           = with rescale, cap on how many decades the shared
                           y-range extends below its ceiling: deep |gamma_t|
                           dips at sign crossings otherwise drag the common
                           floor down and compress every panel. None keeps the
                           full union of panel ranges (default: 4).
      ylabel             = with rescale, the single global y-axis label of the
                           glued grid (drawn once with fig.supylabel).
      xaxislabelsize     = font size in points of the x-axis label.

      colorbarlabel      = colorbar label (LaTeX string), or None.
      legend             = one label per curve, or None.
      legendloc          = None lays the legend right above the panels,
                           centered on them, with up to four entries per row;
                           an (x, y) pair in figure fractions places its
                           lower-left corner anywhere (default: None).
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
      (fig, axes) when show is None, False or 0.
    """

    toggles = _parse_toggles(
        show=show,
        colorbar=colorbar,
        rescale=rescale,
    )
    if toggles is None:
        return 0
    show, colorbar, rescale = toggles

    if ylim is None:
        ylim = [0.75,1.25]
    if bintextpos is None:
        bintextpos = [0.2, 0.85]
    if alphatextpos is None:
        alphatextpos = [0.05, 0.12]

    if 0 == len(theta_gammat):
        print("Bad Input (theta_gammat: at least one curve is required)")
        return 0
    if not _angular_curves_match(
        curves=theta_gammat,
        reference=gammat_ref,
        ndim=3,
    ):
        print("Bad Input (theta_gammat needs matching bins and a grid for each curve)")
        return 0
    if not _curve_labels_match(
        nentry=len(theta_gammat),
        param=param,
        legend=legend,
    ):
        return 0


    (theta, gammat) = theta_gammat[0]
    (
        ntheta,
        nlens,
        nsource,
    ) = gammat.shape

    if ntheta != len(theta):
        print("Bad Input (theta)")
        print(f"theta has {len(theta)} samples; expected {ntheta}; use matching grids")
        return 0

    if thetashow is None:
        thetashow = _angular_range(theta_gammat)
    if thetashow is None:
        print("Bad Input (theta: no positive finite angles)")
        return 0

    if not (gammat_ref is None):
        (theta1, gammat2) = gammat_ref
        (
            ntheta2,
            nlens2,
            nsource2,
        ) = gammat2.shape
        if (nlens != nlens2) or (ntheta != ntheta2) or (nsource != nsource2):
            print("Bad Input")
            print(f"Nlens = {nlens}, Nlens_REF = {nlens2}")
            print(f"Nsource = {nsource}, Nsource_REF = {nsource2}")
            print(f"Ntheta = {ntheta}, Ntheta_REF = {ntheta2}")
            return 0   

    # with a reference, ylim may hold one band per row of panels
    rowylim = not (gammat_ref is None) and 2 == np.ndim(ylim)
    if rowylim and len(ylim) != nsource:
        print("Bad Input (ylim)")
        return 0
        
    # rescale=1: alpha[i,j] holds the log10 of the per-panel factor;
    # multiplied in, every panel's maximum lands in [1, 10), so one
    # common y-range (yglued) serves the whole glued grid. Panels
    # zeroed by init_ggl_exclude keep alpha = 0 and are skipped.
    rescale = gammat_ref is None and rescale
    alpha = np.zeros((nlens, nsource))
    if rescale:
        panlo, panhi = [], []
        for i in range(nlens):
            for j in range(nsource):
                try:
                    alpha[i,j], low, high = _scaled_panel(
                        curves=[np.abs(g[:,i,j]) for _, g in theta_gammat], linear=False,
                    )
                except ValueError as error:
                    print(f"Bad Input (rescale: {error})")
                    return 0
                if low is not None:
                    panlo.append(low)
                    panhi.append(high)
        if not panhi:
            _bad_panel_limits([_finite_maximum(np.abs(g)) for _, g in theta_gammat], log_axis=True)
            return 0
        yglued = _padded_limits(
            minima=panlo,
            maxima=panhi,
            padding=ylim,
            log_axis=True,
        )
        if yglued is None:
            print("Bad Input (rescale: invalid log limits)")
            return 0
        if not (ydecades is None):
            yglued[0] = max(yglued[0], yglued[1]/10.0**ydecades)

    # sharex/sharey tie the panels' axis limits together; the glued
    # branch also zeroes wspace and hspace, the gaps between panels,
    # so neighbors touch edge to edge (see the module docstring)
    if not _styles_valid(marker=marker, linestyle=linestyle, linewidth=linewidth):
        return 0

    if gammat_ref is None and not rescale:
        fig, axes = plt.subplots(
            nrows = nsource,
            ncols = nlens,
            figsize = figsize,
            sharex = True,
            sharey = False,
            squeeze = False,
            gridspec_kw = {'wspace': 0.25, 'hspace': 0.05},
        )
    else:
        fig, axes = plt.subplots(
            nrows = nsource,
            ncols = nlens,
            figsize = figsize,
            sharex = True,
            sharey = "row" if rowylim else True,
            squeeze = False,
            gridspec_kw = {'wspace': 0, 'hspace': 0},
        )
    
    curvecolor = _sweep_colors(
        count=len(theta_gammat),
        figure=fig,
        axes=axes.ravel().tolist(),
        param=param,
        cmap=cmap,
        colorbar=colorbar,
        label=colorbarlabel,
        shrink=colorbarshrink,
        aspect=50,
        pad=0.03,
        size=20,
    )

    styles = _line_styles(marker, linestyle, linewidth)
    skipped = 0

    # axes[j,i] is the panel at row j (source bin) and column i
    # (lens bin): every (lens, source) pair gets one panel
    for i in range(nlens):
        for j in range(nsource):
            # collect each curve's extremes in this panel: without rescale
            # the per-panel y-range is [ylim[0]*min, ylim[1]*max]
            ximin = []
            ximax = []
            for (theta, gammat) in theta_gammat:  
                ximin.append(_positive_minimum(np.abs(gammat[:,i,j])))
                ximax.append(_finite_maximum(np.abs(gammat[:,i,j])))
 
            axes[j,i].set_xlim(thetashow)
            
            # (lens, source) pairs dropped via init_ggl_exclude come back as
            # identically zero: such panels get an "excluded" placeholder,
            # since zeros can be neither log scaled nor used as a ratio ref.
            # (all(...) over a generator is True only when every curve
            # in the panel is identically zero)
            excluded = all(not np.any(g[:,i,j]) for (t, g) in theta_gammat)
            if not (gammat_ref is None):
                excluded = excluded or not np.any(gammat_ref[1][:,i,j])

            if gammat_ref is None:
                if rescale:
                    axes[j,i].set_ylim(yglued)
                    axes[j,i].set_yscale('log')
                elif excluded:
                    axes[j,i].set_yticks([])
                else:
                    limits = _padded_limits(
                        minima=ximin,
                        maxima=ximax,
                        padding=ylim,
                    )
                    if limits is None:
                        _bad_panel_limits(ximax)
                        plt.close(fig)
                        return 0
                    axes[j,i].set_ylim(limits)
                    axes[j,i].set_yscale('log')
            else:
                # with a reference every curve is value/reference - 1, so ylim
                # (multipliers around 1) is drawn as the band ylim - 1 around 0
                tmp = np.array(ylim[j] if rowylim else ylim) - 1
                axes[j,i].set_ylim(tmp.tolist())
                axes[j,i].set_yscale('linear')
                
            axes[j,i].set_xscale('log')
            
            if 0 == i:
                if gammat_ref is None:
                    # with rescale the y label is global: one fig.supylabel
                    if not rescale:
                        axes[j,i].set_ylabel(
                            r"$|\gamma_{t}(\theta)|$",
                            fontsize=yaxislabelsize,
                        )
                else:
                    axes[j,i].set_ylabel("frac. diff.", fontsize=yaxislabelsize)
            for item in (axes[j,i].get_yticklabels()):
                item.set_fontsize(yaxisticklabelsize)
            for item in (axes[j,i].get_xticklabels()):
                item.set_fontsize(xaxisticklabelsize)
            
            if j == nsource-1:
                axes[j,i].set_xlabel(r"$\theta$ [arcmin]", fontsize=xaxislabelsize)
            
            # transform=transAxes puts the text in panel fractions: (0, 0)
            # is the panel's lower-left corner, (1, 1) its upper-right
            axes[j,i].text(
                bintextpos[0],
                bintextpos[1],
                "$(" +  str(i+1) + "," +  str(j+1) + ")$",
                horizontalalignment = 'center',
                verticalalignment = 'center',
                fontsize = bintextsize,
                transform = axes[j,i].transAxes,
            )

            if excluded:
                axes[j,i].text(
                    0.5,
                    0.5,
                    "excluded",
                    horizontalalignment = 'center',
                    verticalalignment = 'center',
                    fontsize = bintextsize,
                    transform = axes[j,i].transAxes,
                )
                continue

            if rescale:
                expo = int(alpha[i,j])
                axes[j,i].text(
                    alphatextpos[0],
                    alphatextpos[1],
                    "$\\alpha=1$" if 0 == expo else f"$\\alpha=10^{{{expo}}}$",
                    horizontalalignment = 'left',
                    verticalalignment = 'center',
                    fontsize = bintextsize,
                    transform = axes[j,i].transAxes,
                )

            for x, (theta, gammat) in enumerate(theta_gammat):
                if gammat_ref is None:
                    # 10**alpha = 1 unless rescale is on for this panel
                    tmp = np.abs(gammat[:,i,j]) * 10.0**alpha[i,j]
                else:
                    (theta1, gammat2) = gammat_ref
                    tmp = _fractional_difference(gammat[:,i,j], gammat2[:,i,j])
                
                skipped += _plot_curve(
                    axis=axes[j, i],
                    coordinate=theta,
                    values=tmp,
                    color=curvecolor[x],
                    index=x,
                    styles=styles,
                    markersize=markersize,
                )
    
    if rescale:
        # the minus sign otherwise staggers the stacked y numbers
        _align_log_ticklabels(axes[:,0])
        _hide_glued_edge_ticklabels(
            [
                (
                    axes[j,0],
                    j == nsource-1,
                    0 == j,
                )
                for j in range(nsource)
            ],
            yglued[0],
            yglued[1],
        )
        _glued_supylabel(
            fig,
            axes[:,0],
            ylabel,
            yaxislabelsize,
        )

    if not (gammat_ref is None):
        # the ratio grid is glued too: same boundary-label pruning,
        # on the shared linear range ylim - 1
        if rowylim:
            for j in range(nsource):
                _hide_glued_edge_ticklabels(
                    [(
                        axes[j,0],
                        j == nsource-1,
                        0 == j,
                    )],
                    ylim[j][0]-1.0,
                    ylim[j][1]-1.0,
                    log = False,
                )
        else:
            _hide_glued_edge_ticklabels(
                [
                    (
                        axes[j,0],
                        j == nsource-1,
                        0 == j,
                    )
                    for j in range(nsource)
                ],
                ylim[0]-1.0,
                ylim[1]-1.0,
                log = False,
            )

    if not (legend is None):
        # legendloc None (the default) lays the entries, up to four
        # per row, right above the panels, centered on their measured
        # span: np.ravel flattens the axes array into one flat list,
        # get_position returns each panel's box in figure fractions,
        # and bbox_to_anchor pins the legend's lower-center point
        if legendloc is None:
            pos = [a.get_position() for a in np.ravel(axes)]
            cx = 0.5*(min(q.x0 for q in pos) + max(q.x1 for q in pos))
            ty = max(q.y1 for q in pos)
            legendloc = "lower center"
            legendanchor = (cx, ty + 0.008)
            ncols = min(len(legend), 4)
        else:
            legendanchor = None
            ncols = 1
        fig.legend(
            legend,
            loc=legendloc,
            bbox_to_anchor=legendanchor,
            ncols=ncols,
            fontsize=legendfontsize,
            borderpad=0.1,
            handletextpad=0.4,
            handlelength=1.5,
            columnspacing=0.35,
            scatteryoffsets=[0],
            frameon=False,
        )

    if not _curve_warning(fig, skipped):
        return 0
    if show:
        fig.show(warn=False)
    else:
        return (fig, axes)


def plot_wtheta_tomo(
    theta_wtheta,  # list of (theta, wtheta) pairs, one per curve
    theta_wtheta_ref = None,  # optional reference (theta, wtheta) pair
    param = None,  # parameter values indexing the plotted curves
    colorbarlabel = None,  # text labeling the parameter colorbar
    marker = None,  # list of matplotlib markers cycled across curves
    linestyle = None,  # line styles for the curves
    linewidth = None,  # line widths for the curves
    ylim = None,  # factors on each panel's min and max; with a reference, limits
    cmap = 'gist_rainbow',  # colormap for the parameter sweep
    legend = None,  # curve labels used in the legend
    legendloc = None,  # None (the default) lays the legend right above the panels
    yaxislabelsize = 16,  # vertical-axis label size
    yaxisticklabelsize = 10,  # vertical-axis tick label size
    xaxisticklabelsize = 20,  # horizontal-axis tick label size
    bintextpos = None,  # position of the bin annotation in panel coordinates
    bintextsize = 15,  # text size of the bin annotations
    figsize = (12, 12),  # figure dimensions in inches
    show = 1,  # 1 draws the figure; None returns (fig, axes)
    colorbar=1,  # None suppresses the colorbar even with param set
    colorbarshrink = 1.0,  # scale factor for the colorbar length
    markersize = 3,  # marker size for the plotted samples
    thetashow = None,  # x-axis range in arcmin
    rescale = None,  # 1 multiplies each panel by its own power of ten
    alphatextpos = None,  # alpha rescale label position in panel coordinates
    ydecades = 4,  # with rescale, cap on the shared y-range in decades
    ylabel = r"$\alpha\,|w(\theta)|$",  # global y label with rescale
    legendfontsize = None,  # legend text size
    xaxislabelsize = 16,  # horizontal-axis label size
):
    """One panel per lens bin of the clustering correlation w(theta).

    Without theta_wtheta_ref each curve is |w(theta)| on a log scale;
    with it each curve is the fractional difference w / ref - 1.

    Arguments:
      theta_wtheta       = list of (theta, wtheta) pairs, one per curve: theta
                           in arcmin, wtheta a 3D array (n_theta, n_lens,
                           n_lens); the panels read the diagonal.
      theta_wtheta_ref   = None, or one (theta, wtheta) pair used as the ratio
                           reference.
      param              = list of parameter values (one per curve) coloring
                           the curves and the colorbar, or None.

      marker             = one matplotlib marker or a list cycled across curves
                           (points instead of lines), or None for lines.
      linestyle          = one line style or a list cycled across curves, or None.
      linewidth          = one line width or a list cycled across curves, or None.
      cmap               = colormap for the parameter sweep.
      markersize         = marker size in points of the point markers.

      ylim               = without theta_wtheta_ref, multipliers on each
                           panel's min/max; with it, the band around 1 (drawn
                           as ylim - 1).
      yaxislabelsize     = font size in points of the y-axis label.
      yaxisticklabelsize = font size in points of the y-axis tick numbers.
      xaxisticklabelsize = font size in points of the x-axis tick numbers.
      thetashow          = x-axis range in arcmin; None spans the positive
                           finite angles of the theta arrays (default: None).
      rescale            = 1 multiplies each panel by its own power of ten,
                           chosen so the rescaled maximum lands in [1, 10):
                           the row then shares one y-range and is glued, with
                           the factor alpha annotated inside each panel and
                           one global y label (the ylabel argument). Ignored
                           with theta_wtheta_ref. None, False or 0 keeps
                           per-panel y-ranges (default: None).
      alphatextpos       = axes-fraction (x, y) anchoring the left edge of the
                           alpha annotation.
      ydecades           = with rescale, cap on how many decades the shared
                           y-range extends below its ceiling. None keeps the
                           full union of the panel ranges (default: 4).
      ylabel             = with rescale, the single global y-axis label of the
                           glued row (drawn once with fig.supylabel).
      xaxislabelsize     = font size in points of the x-axis label.

      colorbarlabel      = colorbar label (LaTeX string), or None.
      legend             = one label per curve, or None.
      legendloc          = None lays the legend right above the panels,
                           centered on them, with up to four entries per row;
                           an (x, y) pair in figure fractions places its
                           lower-left corner anywhere (default: None).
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
      (fig, axes) when show is None, False or 0.
    """

    toggles = _parse_toggles(
        show=show,
        colorbar=colorbar,
        rescale=rescale,
    )
    if toggles is None:
        return 0
    show, colorbar, rescale = toggles

    if ylim is None:
        ylim = [0.75,1.25]
    if bintextpos is None:
        bintextpos = [0.2, 0.85]
    if alphatextpos is None:
        alphatextpos = [0.05, 0.12]

    if 0 == len(theta_wtheta):
        print("Bad Input (theta_wtheta: at least one curve is required)")
        return 0
    if not _angular_curves_match(
        curves=theta_wtheta,
        reference=theta_wtheta_ref,
        ndim=3,
    ):
        print("Bad Input (theta_wtheta needs matching bins and a grid for each curve)")
        return 0
    if not _curve_labels_match(
        nentry=len(theta_wtheta),
        param=param,
        legend=legend,
    ):
        return 0


    (theta, wtheta) = theta_wtheta[0]
    (
        ntheta,
        nlens1,
        nlens2,
    ) = wtheta.shape
    if nlens1 != nlens2:
        print("Bad Input (number of nlens1/nlens2)")
        return 0

    if ntheta != len(theta):
        print("Bad Input (theta)")
        print(f"theta has {len(theta)} samples; expected {ntheta}; use matching grids")
        return 0

    if thetashow is None:
        thetashow = _angular_range(theta_wtheta)
    if thetashow is None:
        print("Bad Input (theta: no positive finite angles)")
        return 0

    if not (theta_wtheta_ref is None):
        (theta1, wtheta2) = theta_wtheta_ref
        (
            ntheta2,
            nlens3,
            nlens4,
        ) = wtheta2.shape
        if nlens3 != nlens4:
            print("Bad Input (number of nlens3/nlens4)")
            return 0
        if (nlens1 != nlens3) or (ntheta != ntheta2):
            print("Bad Input")
            print(f"Nlens = {nlens1}, Nlens_REF = {nlens3}")
            print(f"Ntheta = {ntheta}, Ntheta_REF = {ntheta2}")
            return 0   
        
    # rescale=1: alpha[i] holds the log10 of the per-panel factor;
    # multiplied in, every panel's maximum lands in [1, 10), so one
    # common y-range (yglued) serves the whole glued row.
    rescale = theta_wtheta_ref is None and rescale
    alpha = np.zeros(nlens1)
    if rescale:
        panlo, panhi = [], []
        for i in range(nlens1):
            try:
                alpha[i], low, high = _scaled_panel(
                    curves=[np.abs(w[:,i,i]) for _, w in theta_wtheta], linear=False,
                )
            except ValueError as error:
                print(f"Bad Input (rescale: {error})")
                return 0
            if low is not None:
                panlo.append(low)
                panhi.append(high)
        if not panhi:
            _bad_panel_limits([_finite_maximum(np.abs(w)) for _, w in theta_wtheta], log_axis=True)
            return 0
        yglued = _padded_limits(
            minima=panlo,
            maxima=panhi,
            padding=ylim,
            log_axis=True,
        )
        if yglued is None:
            print("Bad Input (rescale: invalid log limits)")
            return 0
        if not (ydecades is None):
            yglued[0] = max(yglued[0], yglued[1]/10.0**ydecades)

    # sharex/sharey tie the panels' axis limits together; the glued
    # branch also zeroes wspace and hspace, the gaps between panels,
    # so neighbors touch edge to edge (see the module docstring)
    if not _styles_valid(marker=marker, linestyle=linestyle, linewidth=linewidth):
        return 0

    if theta_wtheta_ref is None and not rescale:
        fig, axes = plt.subplots(
            nrows = 1,
            ncols = nlens1,
            figsize = figsize,
            sharex = True,
            sharey = False,
            squeeze = False,
            gridspec_kw = {'wspace': 0.25, 'hspace': 0.05},
        )
    else:
        fig, axes = plt.subplots(
            nrows = 1,
            ncols = nlens1,
            figsize = figsize,
            sharex = True,
            sharey = True,
            squeeze = False,
            gridspec_kw = {'wspace': 0, 'hspace': 0},
        )
    axes = axes[0,:]
    
    curvecolor = _sweep_colors(
        count=len(theta_wtheta),
        figure=fig,
        axes=axes.ravel().tolist(),
        param=param,
        cmap=cmap,
        colorbar=colorbar,
        label=colorbarlabel,
        shrink=colorbarshrink,
        aspect=50,
        pad=0.03,
        size=20,
    )

    styles = _line_styles(marker, linestyle, linewidth)
    skipped = 0

    # one panel per lens bin in a single row: axes[i] is column i,
    # and the [:,i,i] slices below read the (i, i) diagonal, the
    # auto-correlation of lens bin i with itself
    for i in range(nlens1):
        # collect each curve's extremes in this panel: without rescale
        # the per-panel y-range is [ylim[0]*min, ylim[1]*max]
        ximin = []
        ximax = []
        for (theta, wtheta) in theta_wtheta:  
            ximin.append(_positive_minimum(np.abs(wtheta[:,i,i])))
            ximax.append(_finite_maximum(np.abs(wtheta[:,i,i])))

        axes[i].set_xlim(thetashow)
        
        if theta_wtheta_ref is None:
            if rescale:
                axes[i].set_ylim(yglued)
                axes[i].set_yscale('log')
            else:
                limits = _padded_limits(
                    minima=ximin,
                    maxima=ximax,
                    padding=ylim,
                )
                if limits is None:
                    _bad_panel_limits(ximax)
                    plt.close(fig)
                    return 0
                axes[i].set_ylim(limits)
                axes[i].set_yscale('log')
        else:
            # with a reference every curve is value/reference - 1, so ylim
            # (multipliers around 1) is drawn as the band ylim - 1 around 0
            tmp = np.array(ylim) - 1
            axes[i].set_ylim(tmp.tolist())
            axes[i].set_yscale('linear')

        axes[i].set_xscale('log')

        if 0 == i:
            if theta_wtheta_ref is None:
                # with rescale the y label is global: one fig.supylabel
                if not rescale:
                    axes[i].set_ylabel(r"$|w(\theta)|$", fontsize=yaxislabelsize)
            else:
                axes[i].set_ylabel("frac. diff.", fontsize=yaxislabelsize)
        for item in (axes[i].get_yticklabels()):
            item.set_fontsize(yaxisticklabelsize)
        for item in (axes[i].get_xticklabels()):
            item.set_fontsize(xaxisticklabelsize)

        axes[i].set_xlabel(r"$\theta$ [arcmin]", fontsize=xaxislabelsize)
        
        # transform=transAxes puts the text in panel fractions: (0, 0)
        # is the panel's lower-left corner, (1, 1) its upper-right
        axes[i].text(
            bintextpos[0],
            bintextpos[1],
            "$(" +  str(i+1) + ")$",
            horizontalalignment = 'center',
            verticalalignment = 'center',
            fontsize = bintextsize,
            transform = axes[i].transAxes,
        )

        if rescale:
            expo = int(alpha[i])
            axes[i].text(
                alphatextpos[0],
                alphatextpos[1],
                "$\\alpha=1$" if 0 == expo else f"$\\alpha=10^{{{expo}}}$",
                horizontalalignment = 'left',
                verticalalignment = 'center',
                fontsize = bintextsize,
                transform = axes[i].transAxes,
            )

        for x, (theta, wtheta) in enumerate(theta_wtheta):
            if theta_wtheta_ref is None:
                # 10**alpha = 1 unless rescale is on for this panel
                tmp = np.abs(wtheta[:,i,i]) * 10.0**alpha[i]
            else:
                (theta1, wtheta2) = theta_wtheta_ref
                tmp = _fractional_difference(wtheta[:,i,i], wtheta2[:,i,i])
            
            skipped += _plot_curve(
                axis=axes[i],
                coordinate=theta,
                values=tmp,
                color=curvecolor[x],
                index=x,
                styles=styles,
                markersize=markersize,
            )
    
    if rescale:
        # the minus sign otherwise staggers the stacked y numbers
        _align_log_ticklabels([axes[0]])
        # the row is glued horizontally, so the clash is between the
        # x tick labels at interior panel boundaries
        _hide_glued_edge_ticklabels(
            [
                (
                    axes[i],
                    0 == i,
                    i == nlens1-1,
                )
                for i in range(nlens1)
            ],
            thetashow[0],
            thetashow[1],
            axis = "x",
        )
        _glued_supylabel(
            fig,
            [axes[0]],
            ylabel,
            yaxislabelsize,
        )

    if not (theta_wtheta_ref is None):
        # the ratio row is glued too: prune the x tick labels at
        # interior panel boundaries
        _hide_glued_edge_ticklabels(
            [
                (
                    axes[i],
                    0 == i,
                    i == nlens1-1,
                )
                for i in range(nlens1)
            ],
            thetashow[0],
            thetashow[1],
            axis = "x",
        )

    if not (legend is None):
        # legendloc None (the default) lays the entries, up to four
        # per row, right above the panels, centered on their measured
        # span: np.ravel flattens the axes array into one flat list,
        # get_position returns each panel's box in figure fractions,
        # and bbox_to_anchor pins the legend's lower-center point
        if legendloc is None:
            pos = [a.get_position() for a in np.ravel(axes)]
            cx = 0.5*(min(q.x0 for q in pos) + max(q.x1 for q in pos))
            ty = max(q.y1 for q in pos)
            legendloc = "lower center"
            legendanchor = (cx, ty + 0.008)
            ncols = min(len(legend), 4)
        else:
            legendanchor = None
            ncols = 1
        fig.legend(
            legend,
            loc=legendloc,
            bbox_to_anchor=legendanchor,
            ncols=ncols,
            fontsize=legendfontsize,
            borderpad=0.1,
            handletextpad=0.4,
            handlelength=1.5,
            columnspacing=0.35,
            scatteryoffsets=[0],
            frameon=False,
        )
    if not _curve_warning(fig, skipped):
        return 0
    if show:
        fig.show(warn=False)
    else:
        return (fig, axes)


def plot_baryon_suppression(
    log10k,  # 1D array, log10 of k (the block's own unit, 1/Mpc)
    sup,  # list of 2D arrays (n_z, n_k), one per parameter value
    param = None,  # list of parameter values
    colorbarlabel = None,  # colorbar label, or None
    zlabels = None,  # one label per redshift slice for the linestyle legend
    cmap = 'gist_rainbow',  # colormap for the parameter sweep
    ylim = None,  # explicit (lo, hi), or None for matplotlib's choice
    linewidth = None,  # list cycled across curves, or None
    legendloc = None,  # position of the legend
    title = None,  # panel title (e.g. "method: vary parameter"), or None
    titlesize = 16,  # panel title text size
    yaxislabelsize = 16,  # vertical-axis label size
    yaxisticklabelsize = 14,  # vertical-axis tick label size
    xaxisticklabelsize = 14,  # horizontal-axis tick label size
    xaxislabelsize = 16,  # horizontal-axis label size
    legendfontsize = None,  # legend text size
    figsize = (10, 6),  # figure dimensions in inches
    show = 1,  # 1 draws the figure; None returns (fig, ax)
    colorbar = 1,  # None suppresses the colorbar even with param set
    colorbarshrink = 1.0,  # scale factor for the colorbar length
):
    """One panel of baryonic feedback suppression curves S(k).

    Made for parameter sweeps of the bfmt theory block: each entry of
    sup is one curve set (one parameter value), colored by param, and
    each of its rows is one redshift slice, drawn with its own
    linestyle (solid, dashed, dashdot, dotted, cycling).

    Arguments:
      log10k             = 1D array, log10 of k (the block's own unit, 1/Mpc).
      sup                = list of 2D arrays (n_z, n_k), one per parameter
                           value.
      param              = list of parameter values (one per curve) coloring
                           the curves and the colorbar, or None.

      cmap               = colormap for the parameter sweep.
      linewidth          = one width or a list cycled across curves, or None.

      ylim               = explicit (lo, hi), or None for matplotlib's choice.
      yaxislabelsize     = font size in points of the y-axis label.
      yaxisticklabelsize = font size in points of the y-axis tick numbers.
      xaxisticklabelsize = font size in points of the x-axis tick numbers.
      xaxislabelsize     = font size in points of the x-axis label.

      colorbarlabel      = colorbar label, or None.
      zlabels            = a sequence with one label per redshift slice for
                           the linestyle legend (not a single string), or
                           None for no legend.
      legendloc          = places the linestyle legend; None picks
                           matplotlib's best corner.
      legendfontsize     = sizes the legend entries in points.
      colorbar           = None, False or 0 suppresses the colorbar even with
                           param set.
      colorbarshrink     = scale factor for the colorbar length.

      title              = panel title (e.g. "method: vary parameter"), or
                           None.
      titlesize          = panel title text size.
      figsize            = figure dimensions in inches.
      show               = 1 or True draws the figure; None, False or 0 returns
                           (fig, ax).

    Returns:
      0 on malformed input, such as a panel without finite values (a
      printed message names the problem), None after drawing, or
      (fig, ax) when show is None, False or 0.
    """

    toggles = _parse_toggles(
        show=show,
        colorbar=colorbar,
    )
    if toggles is None:
        return 0
    show, colorbar = toggles

    if 0 == len(sup):
        print("Bad Input (sup: at least one curve is required)")
        return 0
    if any(np.shape(curve) != np.shape(sup[0]) for curve in sup):
        print("Bad Input (sup: curve shapes differ; use matching redshifts and k bins)")
        return 0
    if not _curve_labels_match(
        nentry=len(sup),
        param=param,
    ):
        return 0


    # sup arrives as a python list whose entries may themselves be
    # nested lists; np.asarray converts the first entry to a numpy
    # array so .shape can be read, and the (rows, columns) tuple
    # unpacks into the number of redshift slices and of k points
    nz, nk = np.asarray(sup[0]).shape
    # validate before building anything: a size mismatch caught here
    # names the problem, instead of surfacing later as a matplotlib
    # broadcast error deep inside ax.plot
    if nk != len(log10k):
        print("Bad Input (number of k)")
        return 0
    if zlabels is not None and (not _label_sequence(zlabels) or len(zlabels) != nz):
        print("Bad Input (number of zlabels)")
        return 0

    # plt.subplots builds one figure and one drawing area (the axes)
    # in a single call and returns them as a pair
    if not _styles_valid(marker=None, linestyle=None, linewidth=linewidth):
        return 0

    fig, ax = plt.subplots(figsize = figsize)
    curvecolor = _sweep_colors(
        count=len(sup),
        figure=fig,
        axes=ax,
        param=param,
        cmap=cmap,
        colorbar=colorbar,
        label=colorbarlabel,
        shrink=colorbarshrink,
        aspect=30,
        pad=0.02,
        size=18,
    )

    _, _, linewidths = _line_styles(None, None, linewidth, default_width=1.5)
    skipped = 0

    # np.power works elementwise: one call turns the whole log10 grid
    # back into k values, no loop needed
    k = np.power(10.0, log10k)
    # one linestyle per redshift slice; iz % len(zstyles) is the
    # remainder of the division, so a fifth slice wraps around and
    # reuses the solid style
    zstyles = [
        'solid',
        'dashed',
        'dashdot',
        'dotted',
    ]
    # enumerate yields (position, entry) pairs, so x counts the
    # curves and curvecolor[x] is the color of curve x
    for x, S in enumerate(sup):
        S = np.asarray(S)
        lw = linewidths[x % len(linewidths)]
        for iz in range(nz):
            # S[iz] is row iz of the 2D array: this parameter value's
            # suppression at one redshift, over all k
            wave, suppression, count = _finite_plot_data(k, S[iz])
            skipped += count
            ax.plot(
                wave,
                suppression,
                color = curvecolor[x],
                linewidth = lw,
                linestyle = zstyles[iz % len(zstyles)],
            )

    # feedback acts over decades in k, so the x axis is logarithmic;
    # S is of order one, so the y axis stays linear
    ax.set_xscale('log')
    positive = k[np.isfinite(k) & (0 < k)]
    if not positive.size or skipped == len(sup)*nz*nk:
        print("Bad Input (suppression: no finite values)")
        plt.close(fig)
        return 0
    ax.set_xlim([positive[0], positive[-1]])
    if not (ylim is None):
        # set_ylim accepts any two-element sequence; list(...) turns
        # the (lo, hi) tuple into one
        ax.set_ylim(list(ylim))
    ax.set_xlabel(r"$k$ [1/Mpc]", fontsize = xaxislabelsize)
    ax.set_ylabel(r"$S(k) = P_{\rm feedback}/P_{\rm DM}$", fontsize = yaxislabelsize)
    # the tick numbers are matplotlib Text objects, one per tick;
    # each is resized on its own
    for item in ax.get_yticklabels():
        item.set_fontsize(yaxisticklabelsize)
    for item in ax.get_xticklabels():
        item.set_fontsize(xaxisticklabelsize)
    if not (title is None):
        ax.set_title(title, fontsize = titlesize)

    if not (zlabels is None):
        # the legend must key the linestyles, not the plotted lines:
        # every curve of one redshift shares a style but has its own
        # color.
        #
        # Line2D([], []) is a line with no data points: it never draws
        # inside the panel and exists only as a black legend key for one
        # style (a "proxy handle" in matplotlib terms). The comprehension
        # builds one such key per redshift slice, in slice order.
        handles = [
            matplotlib.lines.Line2D(
                [],
                [],
                color = 'black',
                linestyle = zstyles[iz % len(zstyles)],
            )
            for iz in range(nz)
        ]
        # ax.legend pairs handles with labels position by position;
        # the conditional expression falls back to matplotlib's
        # 'best' corner search when no location was passed
        ax.legend(
            handles,
            zlabels,
            loc = 'best' if legendloc is None else legendloc,
            fontsize = legendfontsize,
            frameon = False,
        )

    # warn=False: outside a notebook, showing a figure on a
    # non-interactive backend would otherwise warn
    if not _curve_warning(fig, skipped):
        return 0
    if show:
        fig.show(warn=False)
    else:
        return (fig, ax)
