"""Charts for the walkthrough: drawn in the terminal with plotext, optionally saved as PNG with matplotlib."""

from __future__ import annotations

from typing import Any

import numpy as np

COLORS = ("cyan+", "orange+", "green+", "magenta+", "blue+", "red+", "yellow+", "white")
MPL_COLORS = ("#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3", "#937860", "#da8bc3", "#8c8c8c")
ASCII_MARKS = ("*", "+", "o", "x", "#", "%", "@", "=")


def _plt(ui: Any, height: int, title: str, width: int | None = None) -> Any:
    import plotext as plt

    plt.clf()
    plt.theme("clear" if ui.plain else "pro")
    plt.limit_size(False, False)  # the walkthrough has a fixed width; do not shrink to a piped "terminal"
    plt.plotsize(width or ui.width - 2, height)
    plt.title(ui.text(title))
    return plt


def _save(ctx: Any, name: str, draw: Any, size: tuple[float, float] = (7.5, 3.6)) -> None:
    """Write ``research/results/figures/demo/<name>.png`` when ``--save-figures`` is on."""
    if not ctx.save_figures:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as mpl

    fig, ax = mpl.subplots(figsize=size)
    draw(ax)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = ctx.figures_dir / f"{name}.png"
    fig.savefig(path, dpi=200)
    mpl.close(fig)
    ctx.ui.print(f" [dim]saved {path}[/]")


def hourly(ctx: Any, series: dict[str, np.ndarray]) -> None:
    """Requests per hour over the week for a few volumes (shows how bursty the load is)."""
    ui = ctx.ui
    plt = _plt(ui, 14, "Requests per hour over the week (three volumes): the load is bursty")
    for i, (name, y) in enumerate(series.items()):
        plt.plot(list(range(len(y))), [float(v) for v in y], label=name,
                 color=None if ui.plain else COLORS[i], marker=ASCII_MARKS[i] if ui.plain else "hd")
    plt.xlabel("hour of the week")
    plt.ylabel("requests / hour")
    ui.chart(plt.build())

    def draw(ax: Any) -> None:
        for i, (name, y) in enumerate(series.items()):
            ax.plot(np.arange(len(y)), y, label=name, color=MPL_COLORS[i], lw=1)
        ax.set(xlabel="hour of the week", ylabel="requests per hour", title="MSR volumes: requests per hour")
        ax.legend()

    _save(ctx, "requests_per_hour", draw)


def per_window(ctx: Any, changes: np.ndarray, label: str) -> None:
    """Sorted per-window change of latency-critical P99 against plain mq-deadline."""
    ui = ctx.ui
    y = np.sort(np.asarray(changes, dtype=float))
    x = list(range(1, len(y) + 1))
    plt = _plt(ui, 16, f"Latency-critical P99 change vs plain mq-deadline, one bar per busy window ({label}), sorted")
    better = [float(v) if v < 0 else 0.0 for v in y]
    worse = [float(v) if v >= 0 else 0.0 for v in y]
    plt.bar(x, better, color=None if ui.plain else "green+", marker="#" if ui.plain else "sd", label="faster")
    plt.bar(x, worse, color=None if ui.plain else "red+", marker="X" if ui.plain else "sd", label="slower")
    plt.ylabel("change in %")
    plt.xlabel("window (sorted best to worst)")
    plt.xticks([1, *range(10, len(y) + 1, 10)])
    ui.chart(plt.build())

    def draw(ax: Any) -> None:
        ax.bar(x, y, color=[MPL_COLORS[2] if v < 0 else MPL_COLORS[3] for v in y])
        ax.axhline(0, color="k", lw=0.8)
        ax.set(xlabel="busy window (sorted)", ylabel="P99 change vs mq-deadline (%)",
               title=f"Latency-critical P99, {label}: {int((y < 0).sum())} of {len(y)} windows faster")

    _save(ctx, f"per_window_change_{label.lower().replace(' ', '_')}", draw)


def cdf(ctx: Any, curves: dict[str, tuple[np.ndarray, np.ndarray]], where: str, tail: float = 0.8) -> None:
    """Latency CDF of the slowest ``1 - tail`` of one window's latency-critical requests (where schedulers differ)."""
    ui = ctx.ui
    curves = {k: (np.asarray(x)[np.asarray(y) >= tail], np.asarray(y)[np.asarray(y) >= tail])
              for k, (x, y) in curves.items() if len(x)}
    curves = {k: v for k, v in curves.items() if len(v[0])}
    if not curves:
        ui.note("no latency-critical requests in this window: no CDF to draw")
        return
    plt = _plt(ui, 15, f"Latency CDF, slowest {100 * (1 - tail):.0f}% of latency-critical requests, {where}; "
                       "left = faster")
    for i, (name, (xv, yv)) in enumerate(curves.items()):
        plt.plot([float(np.log10(max(v, 1e-3))) for v in xv], [float(v) for v in yv], label=name,
                 color=None if ui.plain else COLORS[i], marker=ASCII_MARKS[i] if ui.plain else "hd")
    lo = min(float(np.log10(max(v[0].min(), 1e-3))) for v in curves.values())
    hi = max(float(np.log10(max(v[0].max(), 1e-3))) for v in curves.values())
    ticks = [t for t in range(int(np.floor(lo)), int(np.ceil(hi)) + 1)]
    plt.xticks(ticks, [f"{10.0 ** t:g} ms" for t in ticks])
    plt.ylabel("share of requests finished")
    ui.chart(plt.build())

    def draw(ax: Any) -> None:
        for i, (name, (xv, yv)) in enumerate(curves.items()):
            ax.plot(xv, yv, label=name, color=MPL_COLORS[i])
        ax.set(xscale="log", xlabel="latency (ms)", ylabel="share of requests finished",
               title=f"Latency-critical requests (slowest {100 * (1 - tail):.0f}%), {where}")
        ax.legend()

    _save(ctx, "latency_cdf_window", draw)


def grouped(ctx: Any, labels: list[str], series: dict[str, list[float]], title: str, name: str, ylabel: str) -> None:
    """Grouped bars (one group per label, one bar per series)."""
    ui = ctx.ui
    plt = _plt(ui, 14, title)
    names = list(series)
    if len(names) == 1:
        plt.bar(labels, series[names[0]], color=None if ui.plain else COLORS[0],
                marker="#" if ui.plain else "sd")
    else:
        plt.multiple_bar(labels, [series[n] for n in names], labels=names,
                         color=None if ui.plain else list(COLORS[:len(names)]),
                         marker=list(ASCII_MARKS[:len(names)]) if ui.plain else "sd")
    plt.ylabel(ylabel)
    ui.chart(plt.build())

    def draw(ax: Any) -> None:
        w = 0.8 / len(names)
        for i, n in enumerate(names):
            ax.bar(np.arange(len(labels)) + i * w - 0.4 + w / 2, series[n], w, label=n, color=MPL_COLORS[i])
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(np.arange(len(labels)), labels, rotation=15)
        ax.set(ylabel=ylabel, title=title)
        if len(names) > 1:
            ax.legend()

    _save(ctx, name, draw)


def diverging(ctx: Any, labels: list[str], values: list[float], title: str, name: str) -> None:
    """Horizontal bars around a zero axis: faster (negative) to the left in green, slower to the right in red."""
    ui = ctx.ui
    vals = [float(v) for v in values]
    neg = max((-v for v in vals if v < 0), default=0.0)
    pos = max((v for v in vals if v > 0), default=0.0)
    width = max(len(s) for s in labels)
    span = ui.width - width - 18
    scale = (neg + pos) / span if neg + pos > 0 else 1.0
    left = max(1, int(round(neg / scale))) if neg else 0
    ui.print(f" [bold]{ui.esc(title)}[/]")
    for label, v in zip(labels, vals, strict=True):
        n = max(1, int(round(abs(v) / scale))) if v else 0
        if v < 0:
            n = min(n, left)
            bar = " " * (left - n) + f"[green]{ui.sym('bar') * n}[/]|"
        else:
            bar = " " * left + f"|[red]{ui.sym('bar') * n}[/]"
        ui.print(f"   {label:<{width}} {bar} {v:+.1f}%")
    ui.print(f"   {'':<{width}} {' ' * left}0 = plain mq-deadline; left of it = faster, right = slower", style="dim")

    def draw(ax: Any) -> None:
        ax.barh(np.arange(len(vals)), vals, color=[MPL_COLORS[2] if v < 0 else MPL_COLORS[3] for v in vals])
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(np.arange(len(vals)), labels)
        ax.invert_yaxis()
        ax.set(xlabel="median change in %", title=title)

    _save(ctx, name, draw)


def scatter(ctx: Any, xy: np.ndarray, cluster: np.ndarray, current: np.ndarray | None, explained: float) -> None:
    """2-D projection of fingerprints, one marker per cluster, the current cycle highlighted."""
    ui = ctx.ui
    plt = _plt(ui, 16, f"Fingerprints of {len(xy):,} saved cycles, PCA to 2-D ({100 * explained:.0f}% of variance); "
                       "one colour per known load pattern")
    for i, c in enumerate(sorted(set(cluster.tolist()))):
        m = cluster == c
        plt.scatter([float(v) for v in xy[m, 0]], [float(v) for v in xy[m, 1]], label=f"pattern {c}",
                    color=None if ui.plain else COLORS[i % len(COLORS)],
                    marker=str(c) if ui.plain else "dot")
    if current is not None:
        plt.scatter([float(current[0])], [float(current[1])], label="this cycle",
                    color=None if ui.plain else "white", marker="@" if ui.plain else "x")
    ui.chart(plt.build())

    def draw(ax: Any) -> None:
        for i, c in enumerate(sorted(set(cluster.tolist()))):
            m = cluster == c
            ax.scatter(xy[m, 0], xy[m, 1], s=4, color=MPL_COLORS[i % len(MPL_COLORS)], label=f"pattern {c}")
        if current is not None:
            ax.scatter([current[0]], [current[1]], s=120, marker="*", color="k", label="this cycle")
        ax.set(xlabel="PC 1", ylabel="PC 2", title="beta-VAE fingerprints (PCA)")
        ax.legend(fontsize=6, ncol=2)

    _save(ctx, "fingerprint_pca", draw)
