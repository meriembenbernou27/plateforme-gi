"""Style de figure unique pour toute la plateforme, export 600 dpi."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cycler import cycler

from pgi.config import DPI_PUBLICATION, FIGURES, FORMATS_FIGURE, PALETTE

STYLE = {
    "figure.dpi": 150,
    "savefig.dpi": DPI_PUBLICATION,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
    "savefig.transparent": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "semibold",
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "lines.linewidth": 1.4,
    "lines.markersize": 4,
    "axes.prop_cycle": cycler(color=PALETTE),
}


def appliquer_style() -> None:
    plt.rcParams.update(STYLE)


appliquer_style()


def enregistrer(
    fig: plt.Figure,
    nom: str,
    dossier: Path | None = None,
    formats: tuple[str, ...] = FORMATS_FIGURE,
    fermer: bool = True,
) -> dict[str, Path]:
    """Enregistre une figure dans tous les formats demandés, à 600 dpi.

    Renvoie le dictionnaire format -> chemin.
    """
    dossier = Path(dossier) if dossier else FIGURES
    dossier.mkdir(parents=True, exist_ok=True)
    nom = nom.replace(" ", "_")
    sorties: dict[str, Path] = {}
    for ext in formats:
        chemin = dossier / f"{nom}.{ext}"
        fig.savefig(chemin, dpi=DPI_PUBLICATION, format=ext)
        sorties[ext] = chemin
    if fermer:
        plt.close(fig)
    return sorties


def annoter_significativite(
    ax: plt.Axes,
    x1: float,
    x2: float,
    y: float,
    p: float,
    hauteur: float = 0.02,
) -> None:
    """Trace la barre de comparaison et l'étoile correspondant à p."""
    if p < 0.001:
        texte = "***"
    elif p < 0.01:
        texte = "**"
    elif p < 0.05:
        texte = "*"
    else:
        texte = "ns"
    etendue = ax.get_ylim()[1] - ax.get_ylim()[0]
    h = hauteur * etendue
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=0.8, c="black")
    ax.text(
        (x1 + x2) / 2,
        y + h,
        texte,
        ha="center",
        va="bottom",
        fontsize=9 if texte != "ns" else 7,
    )


def etoiles(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"
