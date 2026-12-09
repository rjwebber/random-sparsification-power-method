"""Recreate the paper's Ising figure using the original plot geometry and IBM palette.

All configured runs must be present; no incomplete plot is silently accepted.
PDF width is 5.125 inches and plot text matches 10 TeX points.
"""

from pathlib import Path
import argparse
import json
import warnings
import zipfile

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, LogFormatterMathtext


ROOT = Path(__file__).resolve().parent
WIDTH = 5.125
# Matplotlib/PDF points are 1/72 inch; TeX points are 1/72.27 inch.
BODY_TEXT_SIZE = 10 * 72 / 72.27
IBM = dict(blue="#648FFF", purple="#785EF0", magenta="#DC267F",
           orange="#FE6100", yellow="#FFB000")
STYLES = {
    "deterministic": dict(color=IBM["blue"], linestyle="-", marker="^", label="Deterministic"),
    "deterministic_avg": dict(color=IBM["purple"], linestyle="--", marker="v", label="Deterministic\n+ averaging"),
    "random": dict(color=IBM["orange"], linestyle="-", marker="o", label="Randomized"),
    "random_avg": dict(color=IBM["yellow"], linestyle="-", marker="D", label="Randomized\n+ averaging"),
    "baseline": dict(color=IBM["magenta"], linestyle="--", marker=None, label="Best $m$-sparse"),
}
LABELS = {0: r"$\ell^2$ error", 1: "Total variation", 2: "Magnetization error"}


def set_style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": BODY_TEXT_SIZE,
        "axes.labelsize": BODY_TEXT_SIZE, "axes.titlesize": BODY_TEXT_SIZE,
        "xtick.labelsize": BODY_TEXT_SIZE, "ytick.labelsize": BODY_TEXT_SIZE,
        "legend.fontsize": BODY_TEXT_SIZE, "axes.linewidth": .65,
        "lines.linewidth": 1.35, "lines.markersize": 3.5,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.facecolor": "white", "figure.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False,
    })


def load_model(name, draft, folder=None):
    folder = ROOT / "data" / name if folder is None else Path(folder)
    cfg = json.loads((folder / "config.json").read_text())
    checkpoints = np.load(folder / "checkpoints.npy")
    target = np.load(folder / "target.npy")
    runs = {}
    missing = []
    counts = {}
    for m in cfg["mgrid"]:
        runs[m] = {}
        counts[str(m)] = {}
        for method in ["deterministic", "random"]:
            expected = cfg["runs"] if method == "random" or name == "ising" else 1
            arrays = []
            for run in range(expected):
                path = folder / f"m{m}_r{run}_{method}.npz"
                try:
                    with np.load(path) as record:
                        data = record["result"].copy()
                        mass_error = float(record["max_mass_error"])
                    if data.shape != (len(checkpoints), 2, 3):
                        raise ValueError(f"unexpected result shape {data.shape}")
                    if not np.isfinite(mass_error) or mass_error > 1e-8:
                        raise ValueError(f"mass error {mass_error:g}")
                    if np.any(~np.isfinite(data[:, 0])):
                        raise ValueError("nonfinite raw errors")
                    if np.any(~np.isfinite(data[checkpoints > cfg["burn"], 1])):
                        raise ValueError("nonfinite post-burn average errors")
                    arrays.append(data)
                except (FileNotFoundError, OSError, ValueError, EOFError, zipfile.BadZipFile) as error:
                    missing.append(f"{path.name}: {error}")
            runs[m][method] = np.stack(arrays) if arrays else np.empty((0, len(checkpoints), 2, 3))
            counts[str(m)][method] = dict(loaded=len(arrays), expected=expected)
    if missing and not draft:
        examples = "\n".join(missing[:8])
        raise RuntimeError(f"{name}: {len(missing)} missing or invalid runs. Use --draft only for previews.\n{examples}")
    return dict(name=name, cfg=cfg, checkpoints=checkpoints, target=target,
                runs=runs, counts=counts, incomplete=bool(missing))


def tail_baselines(target):
    descending = np.sort(target)[::-1]
    tail_mass = np.r_[np.cumsum(descending[::-1])[::-1], 0.]
    tail_sq = np.r_[np.cumsum((descending[::-1] ** 2))[::-1], 0.]
    m = np.arange(len(target) + 1, dtype=float)
    probability_l2 = np.full(len(m), np.nan)
    probability_l2[1:] = np.sqrt(tail_sq[1:] + tail_mass[1:] ** 2 / m[1:])
    return dict(l2=probability_l2, tv=tail_mass,
                unconstrained_l2=np.sqrt(tail_sq), entries=descending)


def stats(values):
    if len(values) == 0:
        shape = values.shape[1:]
        return np.full(shape, np.nan), np.full(shape, np.nan), np.full(shape, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(values, axis=0)
        lo, hi = np.nanquantile(values, [.2, .8], axis=0)
    return mean, lo, hi


def positive(values):
    result = np.asarray(values, dtype=float).copy()
    result[result <= 0] = np.nan
    return result


def draw_curve(ax, x, values, key, markers, band=True):
    mean, lo, hi = stats(values)
    style = STYLES[key]
    ax.plot(x, positive(mean), color=style["color"], linestyle=style["linestyle"],
            marker=style["marker"] if markers else None, markevery=None if markers else 12,
            markeredgewidth=.4, markeredgecolor="white", zorder=4)
    if band and len(values) >= 2:
        ax.fill_between(x, positive(lo), positive(hi), color=style["color"], alpha=.12,
                        linewidth=0, zorder=1)


def decorate(ax, xlabel, title, logx):
    ax.set_yscale("log")
    if logx:
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=4))
        ax.xaxis.set_major_formatter(LogFormatterMathtext())
    else:
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:g}k" if abs(value) >= 1000 else f"{value:g}"))
        ax.locator_params(axis="x", nbins=3)
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=5))
    ax.yaxis.set_major_formatter(LogFormatterMathtext())
    ax.tick_params(which="major", length=3, width=.6, pad=2)
    ax.tick_params(which="minor", length=1.5, width=.45)
    ax.grid(axis="y", which="major", color=".88", linewidth=.45, zorder=0)
    ax.set_xlabel(xlabel, labelpad=3)
    ax.set_title(title, loc="left", pad=7)


def common_legend(fig, baseline=True, labelspacing=.15, loc="upper left",
                  anchor=(.76, .94)):
    keys = ["deterministic", "deterministic_avg", "random", "random_avg"]
    if baseline:
        keys.append("baseline")
    handles = [Line2D([], [], color=STYLES[key]["color"],
                      linestyle=STYLES[key]["linestyle"], marker=STYLES[key]["marker"],
                      label=STYLES[key]["label"], markersize=3.5, linewidth=1.35)
               for key in keys]
    legend = fig.legend(handles=handles, loc=loc, bbox_to_anchor=anchor,
                        ncol=1, frameon=False, handlelength=1.3, fontsize=BODY_TEXT_SIZE,
                        handletextpad=.35, labelspacing=labelspacing, borderaxespad=0., borderpad=0.)
    for text in legend.get_texts():
        text.set_linespacing(1.0)


def figure_pair(sharey=True):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.3), sharey=sharey)
    fig.subplots_adjust(left=.11, right=.74, bottom=.22, top=.86,
                        wspace=.27 if sharey else .48)
    return fig, axes



def main_comparison_layout(axes):
    """Apply one visible whitespace gap, including space needed by axis labels."""
    fig = axes[0].figure
    left, legend_left = .11, .78
    bottom, top, gap = .22, .94, .045
    # Measure after plotting so the independent Ising y-axis labels are included.
    for _ in range(6):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        boxes = [ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted())
                 for ax in axes]
        positions = [ax.get_position() for ax in axes]
        # Tiny custom smoke cases can reach much smaller errors, giving longer
        # exponent labels. Keep the paper geometry unless more room is needed.
        if boxes[0].x0 < -1. / fig.canvas.get_width_height()[0]:
            left += .005 - boxes[0].x0
        first_right = max(0., boxes[0].x1 - positions[0].x1)
        second_left = max(0., positions[1].x0 - boxes[1].x0)
        second_right = max(0., boxes[1].x1 - positions[1].x1)
        width = (legend_left - left - first_right - second_left
                 - second_right - 2 * gap) / 2
        second_start = left + width + first_right + gap + second_left
        axes[0].set_position([left, bottom, width, top - bottom])
        axes[1].set_position([second_start, bottom, width, top - bottom])
    return legend_left, (bottom + top) / 2


def plot_budget(ax, model, metric, scale=1.):
    grid = np.array(model["cfg"]["mgrid"])
    for method in ["deterministic", "random"]:
        # A missing run at one budget must not change the meaning of the
        # ensemble at a different budget. Aggregate each budget independently.
        for average in [False, True]:
            means, lows, highs, sizes = [], [], [], []
            for m in grid:
                values = model["runs"][int(m)][method][:, -1, int(average), metric]
                if scale != 1.:
                    values = scale * values
                sizes.append(len(values))
                if len(values):
                    means.append(np.mean(values))
                    lows.append(np.quantile(values, .2))
                    highs.append(np.quantile(values, .8))
                else:
                    means.append(np.nan); lows.append(np.nan); highs.append(np.nan)
            key = method + ("_avg" if average else "")
            style = STYLES[key]
            ax.plot(grid, positive(means), color=style["color"], linestyle=style["linestyle"],
                    marker=style["marker"], markeredgewidth=.4, markeredgecolor="white", zorder=4)
            if max(sizes, default=0) >= 2:
                ax.fill_between(grid, positive(lows), positive(highs), color=style["color"],
                                alpha=.12, linewidth=0, zorder=1)
    if metric in [0, 1]:
        baseline = tail_baselines(model["target"])["l2" if metric == 0 else "tv"][grid]
        if scale != 1.:
            baseline = scale * baseline
        ax.plot(grid, positive(baseline), color=STYLES["baseline"]["color"], linestyle="--", linewidth=1.5)
    ax.set_xlim(grid[0] / 1.12, grid[-1] * 1.12)


def plot_time(ax, model, metric, scale=1.):
    m = model["cfg"]["time_m"]
    if m not in model["runs"]:
        raise ValueError(f"time budget {m} is not in {model['name']}'s configured mgrid")
    steps = model["checkpoints"]
    for method in ["deterministic", "random"]:
        for average in [False, True]:
            data = model["runs"][m][method][:, :, int(average), metric]
            if scale != 1.:
                data = scale * data
            draw_curve(ax, steps, data, method + ("_avg" if average else ""), markers=False)
    if metric in [0, 1]:
        baseline = tail_baselines(model["target"])["l2" if metric == 0 else "tv"][m]
        if scale != 1.:
            baseline = scale * baseline
        if baseline > 0:
            ax.axhline(baseline, color=STYLES["baseline"]["color"], linestyle="--", linewidth=1.5)
    ax.set_xlim(0, model["cfg"]["end"])
    burn = model["cfg"]["burn"]
    ax.axvline(burn, color=".45", linestyle=":", linewidth=.8, zorder=0)
    burn_on_right = burn / model["cfg"]["end"] > .3
    burn_label_x = burn + model["cfg"]["end"] * (-.015 if burn_on_right else .015)
    ax.text(burn_label_x, .025, "burn-in",
            transform=ax.get_xaxis_transform(), ha="right" if burn_on_right else "left", va="bottom", fontsize=BODY_TEXT_SIZE,
            color=".35", bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=.5))


def save_figure(fig, name, models, output, manifest):
    incomplete = any(model["incomplete"] for model in models)
    if incomplete:
        fig.text(.5, .975, "DRAFT - incomplete runs", ha="center", va="top", fontsize=BODY_TEXT_SIZE, color="#9C2F20")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, height = fig.canvas.get_width_height()
    clipped = []
    # Locators also create labels beyond the view limits. Matplotlib does
    # not draw those labels, although their Text objects remain visible.
    outside_ticks = set()
    for ax in fig.axes:
        for axis, bounds in [(ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())]:
            low, high = sorted(bounds)
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if tick.get_loc() < low or tick.get_loc() > high:
                    outside_ticks.update([tick.label1, tick.label2])
    for text in fig.findobj(matplotlib.text.Text):
        if not text.get_visible() or not text.get_text() or text in outside_ticks:
            continue
        extent = text.get_window_extent(renderer)
        if extent.x0 < -1 or extent.y0 < -1 or extent.x1 > width + 1 or extent.y1 > height + 1:
            clipped.append(text.get_text())
    if clipped:
        raise RuntimeError(f"{name}: text outside the fixed page canvas: {clipped}")
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / f"{name}.pdf", metadata={"Title": name.replace("_", " "), "Creator": "Reproducible sparsification experiments"})
    fig.savefig(output / f"{name}.png", dpi=300)
    manifest[name] = dict(width_inches=WIDTH, height_inches=fig.get_figheight(),
                          font_points=BODY_TEXT_SIZE, equivalent_tex_font_points=10,
                          incomplete=incomplete,
                          models={model["name"]: model["counts"] for model in models},
                          experiment_configs={model["name"]: model["cfg"] for model in models})
    plt.close(fig)


def l1_figures(models, output, manifest, only=None):
    """Plot full l1 errors: the saved total variation is exactly l1/2."""
    label = r"$\ell^1$ error"
    if "ising" in models and (only is None or "ising_l1" in only):
        model = models["ising"]
        fig, axes = figure_pair(sharey=False)
        fig.subplots_adjust(top=.94)
        plot_budget(axes[0], model, 1, scale=2.)
        plot_time(axes[1], model, 1, scale=2.)
        decorate(axes[0], "Sparsity budget $m$", "", True)
        decorate(axes[1], "Iteration $t$", "", False)
        axes[0].set_ylabel(label, labelpad=4)
        legend_anchor = main_comparison_layout(axes)
        common_legend(fig, labelspacing=.4, loc="center left", anchor=legend_anchor)
        save_figure(fig, "ising_l1", [model], output, manifest)
        manifest["ising_l1"]["legend_labelspacing"] = .4
        manifest["ising_l1"]["layout"] = dict(visible_panel_gap=.045, visible_legend_gap=.045, legend_anchor=legend_anchor, legend_location="center left")
        manifest["ising_l1"]["error_metric"] = "full l1 = 2 * total variation"


def main():
    parser = argparse.ArgumentParser(description="Recreate the paper's Ising comparison from saved individual-run errors.")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "ising")
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    parser.add_argument("--l2", action="store_true", help="also export the alternative l2 comparison")
    args = parser.parse_args()
    set_style()
    model = load_model("ising", False, folder=args.data)
    manifest = {}
    l1_figures({"ising": model}, args.output, manifest)
    if args.l2:
        fig, axes = figure_pair(sharey=False)
        fig.subplots_adjust(top=.94)
        plot_budget(axes[0], model, 0)
        plot_time(axes[1], model, 0)
        decorate(axes[0], "Sparsity budget $m$", "", True)
        decorate(axes[1], "Iteration $t$", "", False)
        axes[0].set_ylabel(r"$\ell^2$ error", labelpad=4)
        common_legend(fig, labelspacing=.4, loc="center left", anchor=main_comparison_layout(axes))
        save_figure(fig, "ising_l2", [model], args.output, manifest)
    (args.output / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Wrote", args.output)

if __name__ == "__main__":
    main()
