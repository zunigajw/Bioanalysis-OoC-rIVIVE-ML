"""The figures a model stage draws while it fits, shared with the figure scripts that redraw everything else.

The algorithm grid (one column per algorithm; train, validation, test as rows) is drawn by qsrr_model.py the moment
a method's models come back from the pool, and by fu_model.py the moment a set's algorithms are in, so the figures
appear as the calculations complete instead of after the whole stage. The
figure scripts (qsrr_figures.py, fu_figures.py) call the same function for everything they draw themselves and keep
the grids the model stage left on disk, so a grid is never drawn twice and is the same whichever script drew it.

Each endpoint passes every algorithm it fits, so the grid is seven columns wide for retention and six for the
fraction unbound; the count differs only because the Window model needs a peak width, which a fraction unbound
has not.
"""
import re
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np   # noqa: E402
from chemometrics import ALGORITHMS, ALGORITHM_COLORS, CLUSTER_COLORS, SPLITS, STYLE   # noqa: E402
from matplotlib.lines import Line2D   # noqa: E402

GRID_SUFFIX = " - algorithm grid.png"   # how every grid file ends: what the figure scripts keep rather than redraw.
#   Not a count any more: the grid is as wide as the endpoint has algorithms (seven for retention, six for the
#   fraction unbound), so one name serves both instead of each endpoint spelling its own number into its filenames.


def method_file_name(method_id, name):
    """A method's name usable as a file name: "M07 BiP 150 mm, 20 min"."""
    return re.sub(r'[<>:"/\\|?*]', "", f"M{method_id:02d} " + name.replace(" | ", ", "))


def panel(ax, title):
    """The heading of one panel of a multi-panel figure, in the single style they all share."""
    ax.set_title(title, loc="left", fontsize=12, weight="bold")


def headline(fig, title, note=None, pad=0.012, size=19, note_size=12.5):
    """Draws a figure's title, and the note below it, above everything the figure already holds.

    Both are placed from the measured top of the panels rather than from a y chosen by hand, so a panel heading
    that runs to one more line moves the pair up instead of being overwritten by it, and the note is broken into
    lines that measure narrower than the figure instead of running off its edge. Call it once the panels are
    drawn and save with bbox_inches="tight", which trims the canvas back to what is on it.
    """
    r = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted().transform
    page = fig.get_window_extent()
    y = max((float(to_fig((0, ax.get_tightbbox(r).y1))[1]) for ax in fig.axes), default=1.0)
    if note:
        note = " ".join(note.split())   # the breaks are measured here, so any the caller typed are not kept
        width = max(len(note), 25)
        while True:
            drawn = fig.text(0.5, y + pad, textwrap.fill(note, width), ha="center", va="bottom", fontsize=note_size,
                             color="0.25")
            if drawn.get_window_extent(r).width <= 0.94 * page.width or width <= 24:
                break
            drawn.remove()
            width = int(width * 0.82)
        y = float(to_fig((0, drawn.get_window_extent(r).y1))[1])
    fig.text(0.5, y + pad, title, ha="center", va="bottom", fontsize=size, weight="bold")


def algorithm_grid(path, title, data, metrics_of, xlabel, ylabel, axis=None, point=42, bar_width=1.0, bar_alpha=0.9,
                   bars="Lowest to highest injection", none="samples", spines=False, algorithms=None):
    """The grid: one column per algorithm x train, validation, test (rows): filled circles colored by cluster, dashed
    1:1 line, bold title with R2, RMSE and MAE; bars span the repeated measurements.
    data[split] = (observed, {algorithm: predicted}, lowest, highest, repeats, clusters);
    metrics_of(algorithm, split) -> that panel's metrics. Each panel takes its own axis range unless `axis` fixes one
    for all (a prediction beyond it is drawn at its edge); `spines` colors each panel's frame in its algorithm's color.

    `algorithms` names the columns and defaults to chemometrics.ALGORITHMS. Every endpoint passes every algorithm it
    fits (20261207): retention seven, fraction unbound six, rather than the four this grid used to show with the rest
    visible only in the bar charts - an algorithm that is scored but never drawn against the observations cannot be
    read for curvature, spread or the points it misses."""
    plt.rcParams.update(STYLE)
    algorithms = ALGORITHMS if algorithms is None else list(algorithms)
    # One x-label and one y-label for the whole grid (every panel shares them): a label under each panel at the
    # slide-ready type size ran into its neighbours, as did the bold metrics line, which is why it is 12.5 pt.
    # 4.25 in per column and 12.5 in for the three rows are the approved four-column figure's own panel geometry, so
    # a wider grid adds columns at that size instead of shrinking the panels and the type inside them.
    fig, axes = plt.subplots(len(SPLITS), len(algorithms), figsize=(4.25 * len(algorithms), 12.5), squeeze=False)
    shown = set()
    for row, p_ in enumerate(SPLITS):
        obs, preds, low, high, n, clusters = data[p_]
        for col, algorithm in enumerate(algorithms):
            ax = axes[row, col]
            p = preds[algorithm]
            m = metrics_of(algorithm, p_)
            head = f"{algorithm} - {p_.capitalize()}"
            color_a = ALGORITHM_COLORS[algorithm] if spines else "black"
            if spines:
                for side in ("top", "bottom", "left", "right"):
                    ax.spines[side].set_visible(True)
                    ax.spines[side].set_color(color_a)
                    ax.spines[side].set_linewidth(1.8)
            if len(obs) == 0 or not m["n"]:
                ax.set_title(f"{head}\n(no {p_} {none})", fontsize=12.5, weight="bold", color=color_a)
                ax.set_box_aspect(1)
                continue
            if axis is None:
                lo, hi = float(min(obs.min(), p.min())), float(max(obs.max(), p.max()))
                pad = 0.06 * (hi - lo or 1)
            else:
                lo, hi = axis
                pad = 0.0
                p = np.clip(p, lo, hi)   # drawn at the edge of the frame, not off it
            ax.plot([lo, hi], [lo, hi], "k--", lw=1.4, zorder=1)
            rep = n > 1
            for c in sorted(np.unique(clusters)):
                sel = clusters == c
                color = CLUSTER_COLORS[c - 1]
                ax.errorbar(obs[sel & rep], p[sel & rep],
                            xerr=[obs[sel & rep] - low[sel & rep], high[sel & rep] - obs[sel & rep]],
                            fmt="none", ecolor=color, elinewidth=bar_width, alpha=bar_alpha, zorder=2)
                ax.scatter(obs[sel], p[sel], s=point, c=[color], marker="o", edgecolors="none", zorder=3)
                shown.add(int(c))
            r2 = "n/a" if m["R2"] is None else f"{m['R2']:.3f}"
            ax.set_title(f"{head}\nR²={r2}   RMSE={m['RMSE']:.3f}   MAE={m['MAE']:.3f}", fontsize=12.5,
                         weight="bold", color=color_a)
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_box_aspect(1)
    fig.supxlabel(xlabel, fontsize=14)
    fig.supylabel(ylabel, fontsize=14)
    handles = [Line2D([], [], ls="", marker="o", mfc=CLUSTER_COLORS[c - 1], mec="none", ms=9, label=f"Cluster {c}")
               for c in sorted(shown)] + [Line2D([], [], color="black", ls="--", lw=1.4, label="1:1"),
                                          Line2D([], [], color="0.35", lw=1.0, label=bars)]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.995, 0.5), frameon=False, fontsize=12)
    fig.suptitle(title, fontsize=16, weight="bold")
    fig.tight_layout(rect=(0.01, 0.01, 1, 0.965))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def clear_but_grids(folder):
    """Empties a figure folder except the grids the model stage drew (files ending in GRID_SUFFIX), and removes the
    folders that end up empty. The figure script then redraws everything else."""
    if not folder.exists():
        return
    for p in folder.rglob("*"):
        if p.is_file() and not p.name.endswith(GRID_SUFFIX):
            p.unlink()
    for d in sorted((p for p in folder.rglob("*") if p.is_dir()), key=lambda p: -len(p.parts)):
        if not any(d.iterdir()):
            d.rmdir()
