"""Diagramme 2D des interactions entre une molécule et sa cible.

Dans l'esprit de LigPlot+ (Laskowski & Swindells, *J Chem Inf Model* 2011) :
la molécule au centre, les résidus en contact disposés en couronne, reliés
par un trait dont le style dit la nature du contact.

La vue 3D sert à comprendre la géométrie ; ce diagramme sert à publier. Il
sort en 600 dpi, dans les trois formats.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pgi.utils.figures import appliquer_style, enregistrer

#: Les mêmes couleurs que la vue 3D, pour qu'on passe de l'une à l'autre
#: sans avoir à réapprendre un code.
STYLE_CONTACT = {
    "liaison hydrogène": ("#2dd4bf", "--", 2.0),
    "contact hydrophobe": ("#fb923c", "-", 1.5),
    "contact polaire": ("#22d3ee", "-.", 1.6),
    "contact de van der Waals": ("#a78bfa", ":", 1.3),
}

COULEUR_LIGAND = "#ec4899"


def figure_interactions(
    resultat: dict[str, Any],
    maximum: int = 14,
) -> Any:
    """Trace la couronne des résidus en contact autour de la molécule."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyBboxPatch

    appliquer_style()

    contacts = resultat["contacts"]
    pose = resultat["meilleure_pose"]
    ligand = resultat["ligand"]
    cible = resultat["cible"]

    if contacts is None or len(contacts) == 0:
        figure, axes = plt.subplots(figsize=(7.2, 7.2))
        axes.text(0.5, 0.5, "Aucun contact détecté", ha="center", va="center")
        axes.axis("off")
        return figure

    retenus = contacts.head(maximum).reset_index(drop=True)
    n = len(retenus)

    figure, axes = plt.subplots(figsize=(8.0, 8.0))
    axes.set_xlim(-1.42, 1.42)
    axes.set_ylim(-1.42, 1.42)
    axes.set_aspect("equal")
    axes.axis("off")

    # La molécule, au centre
    axes.add_patch(
        Circle((0, 0), 0.30, facecolor=COULEUR_LIGAND, alpha=0.16,
               edgecolor=COULEUR_LIGAND, linewidth=2.2, zorder=3)
    )
    axes.text(0, 0.055, ligand["nom"], ha="center", va="center",
              fontsize=12, fontweight="bold", color=COULEUR_LIGAND, zorder=4)
    axes.text(0, -0.085, f"{pose.energie:.2f} kcal/mol", ha="center",
              va="center", fontsize=9, color="#5a6b85", zorder=4)

    # Les résidus, en couronne. On part du haut et on tourne dans le sens
    # horaire, par distance croissante : le plus proche en premier.
    angles = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, n, endpoint=False)
    rayon = 1.0

    for i, (angle, ligne) in enumerate(zip(angles, retenus.itertuples())):
        x, y = rayon * np.cos(angle), rayon * np.sin(angle)
        nature = ligne._3 if hasattr(ligne, "_3") else ligne[4]
        nature = retenus.loc[i, "Nature du contact"]
        distance = retenus.loc[i, "Distance minimale (Å)"]
        couleur, tiret, epaisseur = STYLE_CONTACT.get(
            nature, ("#9ca3af", "-", 1.2)
        )

        # Le trait s'arrête au bord du cercle central, pas en son centre
        xd, yd = 0.30 * np.cos(angle), 0.30 * np.sin(angle)
        xf, yf = (rayon - 0.17) * np.cos(angle), (rayon - 0.17) * np.sin(angle)
        axes.plot([xd, xf], [yd, yf], color=couleur, linestyle=tiret,
                  linewidth=epaisseur, zorder=2, solid_capstyle="round")

        # La distance, posée sur le trait
        xm, ym = (xd + xf) / 2, (yd + yf) / 2
        axes.text(xm, ym, f"{distance:.2f}", ha="center", va="center",
                  fontsize=7, color=couleur, zorder=5,
                  bbox=dict(boxstyle="round,pad=0.17", facecolor="white",
                            edgecolor="none", alpha=0.92))

        axes.add_patch(
            FancyBboxPatch(
                (x - 0.165, y - 0.072), 0.33, 0.144,
                boxstyle="round,pad=0.022",
                facecolor=couleur, alpha=0.17,
                edgecolor=couleur, linewidth=1.5, zorder=3,
            )
        )
        axes.text(x, y, retenus.loc[i, "Résidu"], ha="center", va="center",
                  fontsize=9.5, fontweight="bold", color="#0f1f3d", zorder=4)

    # Légende : seulement les natures effectivement présentes
    from matplotlib.lines import Line2D

    presentes = list(dict.fromkeys(retenus["Nature du contact"]))
    poignees = [
        Line2D([0], [0], color=STYLE_CONTACT.get(nat, ("#9ca3af", "-", 1.2))[0],
               linestyle=STYLE_CONTACT.get(nat, ("#9ca3af", "-", 1.2))[1],
               linewidth=2, label=nat)
        for nat in presentes
    ]
    axes.legend(handles=poignees, loc="lower center",
                bbox_to_anchor=(0.5, -0.045), ncol=min(len(poignees), 2),
                frameon=False, fontsize=8.5)

    axes.set_title(
        f"{ligand['nom']} — {cible['gene']}\n"
        f"{pose.liaisons_h} liaison(s) hydrogène · "
        f"{pose.contacts_hydrophobes} contact(s) hydrophobe(s) · "
        f"{len(contacts)} résidus au total",
        fontsize=11.5, fontweight="bold", pad=16,
    )

    figure.tight_layout()
    return figure


def figure_profil_energie(resultat: dict[str, Any]) -> Any:
    """Décompose l'énergie de la meilleure pose, terme par terme.

    Utile pour savoir *d'où vient* le score : une pose portée par le seul
    terme hydrophobe ne se lit pas comme une pose portée par des liaisons
    hydrogène.
    """
    import matplotlib.pyplot as plt

    appliquer_style()

    pose = resultat["meilleure_pose"]
    poids = {
        "gauss1": -0.035579, "gauss2": -0.005156, "repulsion": 0.840245,
        "hydrophobe": -0.035069, "liaison_h": -0.587439,
    }
    libelles = {
        "gauss1": "Gauss 1\n(contact rapproché)",
        "gauss2": "Gauss 2\n(contact étendu)",
        "repulsion": "Répulsion\n(chevauchement)",
        "hydrophobe": "Hydrophobe",
        "liaison_h": "Liaison H",
    }

    termes = [t for t in poids if t in pose.energie_par_terme]
    contributions = [pose.energie_par_terme[t] * poids[t] for t in termes]

    figure, axes = plt.subplots(figsize=(7.4, 4.0))
    couleurs = ["#2dd4bf" if c < 0 else "#ef4444" for c in contributions]
    barres = axes.barh([libelles[t] for t in termes], contributions,
                       color=couleurs, alpha=0.85, edgecolor="none")

    for barre, valeur in zip(barres, contributions):
        decalage = 0.012 * max(abs(min(contributions)), abs(max(contributions)))
        axes.text(
            valeur + (decalage if valeur >= 0 else -decalage),
            barre.get_y() + barre.get_height() / 2,
            f"{valeur:+.3f}", va="center",
            ha="left" if valeur >= 0 else "right",
            fontsize=8.5, fontweight="bold",
        )

    axes.axvline(0, color="#0f1f3d", linewidth=1)
    axes.set_xlabel("Contribution à l'énergie (kcal/mol)")
    axes.set_title(
        f"D'où vient le score — {resultat['ligand']['nom']} sur "
        f"{resultat['cible']['gene']}\n"
        f"total {pose.energie:.2f} kcal/mol "
        "(négatif = favorable)",
        fontsize=11, fontweight="bold", pad=12,
    )
    axes.invert_yaxis()
    figure.tight_layout()
    return figure


def exporter(resultat: dict[str, Any], dossier, prefixe: str) -> dict[str, dict]:
    """Écrit les deux figures en PNG, SVG et PDF à 600 dpi."""
    sorties = {}
    sorties["interactions"] = enregistrer(
        figure_interactions(resultat), f"{prefixe}_interactions", dossier
    )
    sorties["energie"] = enregistrer(
        figure_profil_energie(resultat), f"{prefixe}_energie", dossier
    )
    return sorties
