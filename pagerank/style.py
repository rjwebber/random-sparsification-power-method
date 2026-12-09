"""Shared paper-size IBM figure style."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterMathtext, LogLocator, NullFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent
WIDTH = 5.125
FONT = 10 * 72 / 72.27
COLORS = dict(blue="#648FFF", purple="#785EF0", orange="#FE6100",
              yellow="#FFB000", magenta="#DC267F")
STYLES = {
    "deterministic_raw": (COLORS["blue"], "-", "^", "Deterministic"),
    "deterministic_average": (COLORS["purple"], "--", "v", "Deterministic\n+ averaging"),
    "random_raw": (COLORS["orange"], "-", "o", "Randomized"),
    "random_average": (COLORS["yellow"], "-", "D", "Randomized\n+ averaging"),
    "baseline": (COLORS["magenta"], "--", None, "Best $m$-sparse"),
}


def read_csv(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def first(row, *names):
    for name in names:
        if name in row and row[name] != "":
            return row[name]
    raise KeyError(f"None of {names} in {sorted(row)}")


def numeric(row, *names):
    return float(first(row, *names))


def key(row):
    method = first(row, "method").replace("randomized", "random")
    estimate = first(row, "estimate").replace("averaged", "average")
    return method + "_" + estimate


def styles():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": FONT,
        "axes.labelsize": FONT, "axes.titlesize": FONT,
        "xtick.labelsize": FONT, "ytick.labelsize": FONT,
        "legend.fontsize": FONT, "axes.linewidth": .65,
        "lines.linewidth": 1.35, "lines.markersize": 3.5,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.facecolor": "white", "figure.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False,
    })


def positive(values):
    return np.where(np.asarray(values) > 0, values, np.nan)


def log_band(values):
    # A zero lower certificate extends below the visible log-axis boundary.
    # Keep its polygon rather than dropping the band through a NaN endpoint.
    return np.maximum(values, np.finfo(float).tiny)


def curve(ax, xs, groups, name, markers):
    color, line, marker, _ = STYLES[name]
    means, lows, highs, counts, mean_lows, mean_highs = [], [], [], [], [], []
    for x in xs:
        rows = groups[x]
        if {int(numeric(r, "seed_index")) for r in rows} != set(range(10)) or len(rows) != 10:
            raise ValueError(f"Expected each preselected seed exactly once for {name}, x={x}")
        point = np.array([numeric(r, "l1_error", "l1") for r in rows])
        lo = np.array([numeric(r, "l1_lower", "lower") for r in rows])
        hi = np.array([numeric(r, "l1_upper", "upper") for r in rows])
        valid = np.isfinite(point)
        if valid.sum() != 10:
            raise ValueError(f"Expected all 10 seeds for {name}, x={x}; found {valid.sum()}")
        means.append(point.mean())
        mean_lows.append(lo.mean())
        mean_highs.append(hi.mean())
        lows.append(np.quantile(lo, .2))
        highs.append(np.quantile(hi, .8))
        counts.append(int(valid.sum()))
    ax.plot(xs, positive(means), color=color, linestyle=line,
            marker=marker if markers else None, markevery=None if markers else 10,
            markeredgewidth=.4, markeredgecolor="white", zorder=4)
    ax.fill_between(xs, log_band(lows), log_band(highs), color=color,
                    alpha=.06, linewidth=0, zorder=1)
    return dict(x=list(map(float, xs)), mean=means, q20_lower=lows,
                q80_upper=highs, mean_lower=mean_lows, mean_upper=mean_highs,
                target_counts=counts)


def decorate(ax, xlabel, title):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10, numticks=4))
    ax.xaxis.set_major_formatter(LogFormatterMathtext())
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=5))
    ax.yaxis.set_major_formatter(LogFormatterMathtext())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(which="major", length=3, width=.6, pad=2)
    ax.tick_params(which="minor", length=1.5, width=.45)
    ax.grid(axis="y", which="major", color=".88", linewidth=.45, zorder=0)
    ax.set_xlabel(xlabel, labelpad=3)
    ax.set_title(title, loc="center", pad=7, fontweight="normal")


def panel_layout(fig, axes):
    left, legend_left, bottom, top, gap = .11, .78, .22, .94, .045
    for _ in range(6):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        boxes = [ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted()) for ax in axes]
        pos = [ax.get_position() for ax in axes]
        r0 = max(0., boxes[0].x1-pos[0].x1)
        l1 = max(0., pos[1].x0-boxes[1].x0)
        r1 = max(0., boxes[1].x1-pos[1].x1)
        width = (legend_left-left-r0-l1-r1-2*gap)/2
        axes[0].set_position([left, bottom, width, top-bottom])
        axes[1].set_position([left+width+r0+gap+l1, bottom, width, top-bottom])
    ratio = 2.3/2.45
    fig.set_figheight(2.45)
    for ax in axes:
        p = ax.get_position()
        ax.set_position([p.x0, p.y0*ratio, p.width, p.height*ratio])
    return legend_left, (bottom+top)/2*ratio

