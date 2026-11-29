"""Publication style for the assembly figure."""

from __future__ import annotations

import matplotlib as mpl
from matplotlib import font_manager


PALETTE = {
    "WT_rep1": "#2166AC",
    "WT_rep2": "#67A9CF",
    "WT_rep3": "#A2BEDF",
    "CS_rep1": "#B2182B",
    "CS_rep2": "#EF8A62",
    "CS_rep3": "#E9A0B4",
}


def genuine_times_new_roman_paths() -> list[str]:
    return sorted(
        {
            font.fname
            for font in font_manager.fontManager.ttflist
            if font.name.strip().casefold() == "times new roman"
        }
    )


def configure_style() -> None:
    paths = genuine_times_new_roman_paths()
    if not paths:
        raise RuntimeError(
            "Genuine Times New Roman is unavailable. Final plotting is intentionally stopped; "
            "no fallback font is permitted."
        )
    resolved = font_manager.findfont(
        font_manager.FontProperties(family="Times New Roman"), fallback_to_default=False
    )
    if resolved not in paths:
        raise RuntimeError(f"Times New Roman resolved unexpectedly to {resolved}")
    mpl.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.serif": ["Times New Roman"],
            "font.size": 8.0,
            "axes.labelsize": 9.0,
            "axes.titlesize": 9.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 8.0,
            "axes.linewidth": 0.9,
            "lines.linewidth": 1.4,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "axes.grid": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def panel_label(axis, label: str) -> None:
    if label not in "abcdefghijklmnopqrstuvwxyz" or len(label) != 1:
        raise ValueError("panel labels must be one lowercase letter")
    axis.text(
        -0.16,
        1.05,
        label,
        transform=axis.transAxes,
        fontsize=10.5,
        fontweight="bold",
        va="top",
        ha="left",
    )


def verify_figure_text(figure) -> None:
    failures = []
    for text in figure.findobj(
        match=lambda obj: hasattr(obj, "get_text") and hasattr(obj, "get_fontproperties")
    ):
        if not text.get_text():
            continue
        path = font_manager.findfont(text.get_fontproperties(), fallback_to_default=False)
        name = font_manager.FontProperties(fname=path).get_name()
        if name.casefold() != "times new roman":
            failures.append((text.get_text(), name, path))
    if failures:
        raise RuntimeError(f"non-Times-New-Roman figure text detected: {failures[:5]}")
