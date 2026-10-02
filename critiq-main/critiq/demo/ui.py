"""Terminal layout for the walkthrough: headers, the INPUT → PROCESS → OUTPUT block, tables, charts.

Everything is printed through one :class:`UI`, so the look is the same in every
section and ``--plain`` (ASCII only, no colour) is handled in one place.
"""

from __future__ import annotations

import re
import sys
from typing import Any

WIDTH = 118
MISSING_LIBS = "the walkthrough needs two extra packages:  python -m pip install \"rich>=13\" \"plotext>=5.2,<6\""

SYMBOLS = {
    "rule": ("━", "="), "thin": ("─", "-"), "arrow": ("➜", "->"), "to": ("→", "->"), "sep": ("▸", ">"),
    "ok": ("✓", "OK"), "bad": ("✗", "X"), "warn": ("▲", "!"), "dot": ("·", "-"), "bar": ("█", "#"),
    "half": ("▌", "|"), "skip": ("○", "o"), "pad": ("·", "."),
}
ASCII_MAP = str.maketrans({
    "─": "-", "│": "|", "┌": "+", "┐": "+", "└": "+", "┘": "+", "┤": "+", "├": "+", "┬": "+", "┴": "+", "┼": "+",
    "█": "#", "▄": "#", "▀": "#", "▌": "#", "▐": "#", "•": "*", "━": "=", "→": ">", "−": "-", "×": "x", "≥": ">=",
    "≤": "<=", "▼": "v", "▶": ">", "◀": "<", "▲": "^", "✓": "OK", "✗": "X", "➜": "->", "▸": ">", "·": "-",
    "β": "beta", "µ": "u", "²": "^2", "⁻": "-", "⁶": "6", "⁸": "8", "…": "...", "–": "-", "—": "-",
})
ANSI = re.compile(r"\x1b\[[0-9;]*m")


class UI:
    """Console wrapper used by every section."""

    def __init__(self, plain: bool = False, step: bool = False, width: int = WIDTH) -> None:
        from rich import box
        from rich.console import Console

        if not plain:
            for stream in (sys.stdout, sys.stderr):
                if hasattr(stream, "reconfigure"):
                    try:
                        stream.reconfigure(encoding="utf-8", errors="replace")
                    except (ValueError, OSError):  # a replaced or closed stream: leave it as it is
                        pass
        self.plain = plain
        self.step = step
        self.width = width
        self.console = Console(width=width, no_color=plain, highlight=False, emoji=False, soft_wrap=False,
                               force_terminal=None if not plain else False, safe_box=True)
        # same column widths in both modes: a header rule only, drawn with "-" in plain mode
        self.box = box.Box("    \n    \n -- \n    \n    \n    \n    \n    \n", ascii=True) if plain \
            else box.SIMPLE_HEAD
        self.heavy_box = box.ASCII if plain else box.ROUNDED

    # ---------------------------------------------------------- primitives
    def sym(self, name: str) -> str:
        return SYMBOLS[name][1 if self.plain else 0]

    def text(self, s: str) -> str:
        """Make a string safe for the current mode (ASCII in plain mode)."""
        return s.translate(ASCII_MAP).encode("ascii", "replace").decode("ascii") if self.plain else s

    def print(self, *args: Any, **kwargs: Any) -> None:
        args = tuple(self.text(a) if isinstance(a, str) else a for a in args)
        self.console.print(*args, **kwargs)

    def para(self, text: str, indent: int = 3, style: str | None = None) -> None:
        """A line that may wrap: continuation lines keep the indent."""
        from rich.padding import Padding
        from rich.text import Text

        self.console.print(Padding(Text.from_markup(self.text(text), style=style or ""), (0, 0, 0, indent)))

    def blank(self) -> None:
        self.console.print()

    def rule(self, heavy: bool = True, style: str = "cyan") -> None:
        self.console.print(self.sym("rule" if heavy else "thin") * self.width, style=style if heavy else "dim")

    # -------------------------------------------------------------- layout
    def header(self, number: int, total: int, title: str, trail: list[str], current: int) -> None:
        """Progress trail + the STEP n / N banner."""
        from rich.text import Text

        self.blank()
        line = Text()
        sep = f" {self.sym('sep')} "
        for i, name in enumerate(trail):
            if i:
                line.append(sep, style="dim")
            if i == current:
                line.append(f"[{name}]", style="bold black on cyan" if not self.plain else "")
            else:
                line.append(name, style="dim" if i > current else "green")
        self.console.print(line, no_wrap=True, overflow="crop")
        self.rule()
        self.print(f" STEP {number} / {total} {self.sym('dot')} {title}", style="bold cyan")
        self.rule()

    def _grid(self, rows: list[tuple[str, str]], sep: str = ":") -> None:
        """Label / text rows; long text wraps under the text column, not under the label."""
        from rich.table import Table

        g = Table.grid(padding=(0, 1))
        g.add_column(no_wrap=True)
        if sep:
            g.add_column(no_wrap=True)
        g.add_column(overflow="fold")
        for label, text in rows:
            g.add_row(*([self.text(label), sep, self.text(text)] if sep else [self.text(label), self.text(text)]))
        self.console.print(g)

    @staticmethod
    def esc(text: Any) -> str:
        """Keep square brackets such as ``[n, 12]`` literal (rich would read them as colour tags)."""
        from rich.markup import escape

        return escape(str(text))

    def io(self, what: str, inp: str, process: list[str], out: str) -> None:
        """The fixed What / INPUT / PROCESS / OUTPUT block of a section."""
        e = self.esc
        self._grid([(" [bold]What it does[/]", e(what)), (" [bold green]INPUT[/]", e(inp)),
                    *[(" [bold yellow]PROCESS[/]" if i == 0 else "", e(p)) for i, p in enumerate(process)],
                    (" [bold magenta]OUTPUT[/]", e(out))])
        self.rule(heavy=False)

    def sub(self, title: str) -> None:
        self.blank()
        self.print(f" [bold]{self.esc(title)}[/]")

    def next(self, text: str) -> None:
        self.rule(heavy=False)
        self.print(f" [bold cyan]{self.sym('arrow')} Next:[/] {self.esc(text)}")

    def note(self, text: str) -> None:
        """An honest caveat, shown in amber."""
        self._grid([(f" [yellow]{self.sym('warn')}[/]", f"[yellow]{self.esc(text)}[/]")], sep="")

    def missing(self, path: Any, stage: str | None = None) -> None:
        hint = f"; run `python -m critiq.cli run-all --restart-from {stage}`" if stage else ""
        self.note(f"not found: {path}{hint}")

    def table(self, columns: list[str], rows: list[list[Any]], title: str | None = None, left: int = 1,
              styles: dict[int, str] | None = None, heavy: bool = False) -> None:
        """Aligned table; the first ``left`` columns are left-aligned, the rest right-aligned."""
        from rich.table import Table

        t = Table(title=self.text(title) if title else None, box=self.heavy_box if heavy else self.box,
                  show_edge=heavy, pad_edge=False, title_justify="left", title_style="bold", header_style="bold")
        for i, c in enumerate(columns):
            t.add_column(self.text(str(c)), justify="left" if i < left else "right", no_wrap=True,
                         style=(styles or {}).get(i))
        for r in rows:
            t.add_row(*[self.text(c) if isinstance(c, str) else c for c in r])
        self.console.print(t)

    def panel(self, body: Any, title: str | None = None, style: str = "cyan") -> None:
        from rich.panel import Panel

        if isinstance(body, str):
            body = self.text(body)
        self.console.print(Panel(body, title=self.text(title) if title else None, border_style=style,
                                 box=self.heavy_box, expand=False, padding=(0, 2)))

    def chart(self, rendered: str) -> None:
        """Print a chart built by plotext (ANSI colours kept, or stripped to ASCII in plain mode)."""
        from rich.text import Text

        if self.plain:
            self.console.print(ANSI.sub("", rendered).translate(ASCII_MAP).rstrip(), markup=False)
        else:
            self.console.print(Text.from_ansi(rendered.rstrip()))

    def hbar(self, value: float, vmax: float, width: int = 24) -> str:
        n = 0 if vmax <= 0 else int(round(width * max(0.0, min(1.0, value / vmax))))
        return self.sym("bar") * n + " " * (width - n)

    def pause(self) -> None:
        if self.step and sys.stdin is not None and sys.stdin.isatty():
            try:
                input(self.text("\n  Press Enter to continue ... "))
            except (EOFError, KeyboardInterrupt):
                self.step = False


def libs_available() -> bool:
    try:
        import plotext  # noqa: F401
        import rich  # noqa: F401
    except ImportError:
        return False
    return True
