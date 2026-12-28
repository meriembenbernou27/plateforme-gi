"""Évaluation des modèles d'imagerie : métriques, figures, calibration.

Toutes les figures sortent à 600 dpi, prêtes pour une publication.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pgi.config import FIGURES, PALETTE
from pgi.imagerie.donnees import groupe_clinique, libelle
from pgi.utils.figures import enregistrer


def rapport_par_classe(
    vraies: np.ndarray,
    predites: np.ndarray,
    classes: Sequence[str],
    probabilites: np.ndarray | None = None,
) -> pd.DataFrame:
    """Sensibilité, spécificité, VPP et AUC pour chaque classe."""
    from sklearn.metrics import roc_auc_score

    lignes = []
    for i, classe in enumerate(classes):
        vp = int(((predites == i) & (vraies == i)).sum())
        fp = int(((predites == i) & (vraies != i)).sum())
        fn = int(((predites != i) & (vraies == i)).sum())
        vn = int(((predites != i) & (vraies != i)).sum())
        sensibilite = vp / (vp + fn) if (vp + fn) else float("nan")
        specificite = vn / (vn + fp) if (vn + fp) else float("nan")
        vpp = vp / (vp + fp) if (vp + fp) else float("nan")
        vpn = vn / (vn + fn) if (vn + fn) else float("nan")
        f1 = (
            2 * vpp * sensibilite / (vpp + sensibilite)
            if vpp and sensibilite and np.isfinite(vpp + sensibilite)
            else float("nan")
        )
        auc = float("nan")
        if probabilites is not None and len(np.unique(vraies == i)) > 1:
            try:
                auc = float(roc_auc_score((vraies == i).astype(int),
                                          probabilites[:, i]))
            except ValueError:
                pass
        lignes.append(
            {
                "Classe": classe,
                "Libellé": libelle(classe),
                "Groupe clinique": groupe_clinique(classe),
                "n (test)": vp + fn,
                "Sensibilité": round(sensibilite, 4),
                "Spécificité": round(specificite, 4),
                "VPP": round(vpp, 4) if np.isfinite(vpp) else None,
                "VPN": round(vpn, 4) if np.isfinite(vpn) else None,
                "F1": round(f1, 4) if np.isfinite(f1) else None,
                "AUC": round(auc, 4) if np.isfinite(auc) else None,
                "Vrais positifs": vp,
                "Faux positifs": fp,
                "Faux négatifs": fn,
            }
        )
    return pd.DataFrame(lignes).sort_values("F1", ascending=False,
                                            na_position="last").reset_index(drop=True)


def metriques_globales(
    vraies: np.ndarray,
    predites: np.ndarray,
    classes: Sequence[str],
    probabilites: np.ndarray | None = None,
) -> dict[str, Any]:
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        cohen_kappa_score,
        f1_score,
        matthews_corrcoef,
        roc_auc_score,
    )

    m = {
        "Exactitude": round(float(accuracy_score(vraies, predites)), 4),
        "Exactitude équilibrée": round(
            float(balanced_accuracy_score(vraies, predites)), 4
        ),
        "F1 macro": round(float(f1_score(vraies, predites, average="macro",
                                         zero_division=0)), 4),
        "F1 pondéré": round(float(f1_score(vraies, predites, average="weighted",
                                           zero_division=0)), 4),
        "Kappa de Cohen": round(float(cohen_kappa_score(vraies, predites)), 4),
        "Coefficient de Matthews": round(float(matthews_corrcoef(vraies, predites)), 4),
    }
    if probabilites is not None:
        try:
            m["AUC macro (un contre tous)"] = round(
                float(roc_auc_score(vraies, probabilites, multi_class="ovr",
                                    average="macro")), 4
            )
        except ValueError:
            pass
    return m


def matrice_confusion(
    vraies: np.ndarray,
    predites: np.ndarray,
    classes: Sequence[str],
    normaliser: bool = True,
) -> plt.Figure:
    """Matrice de confusion, normalisée par ligne (sensibilité par classe)."""
    from sklearn.metrics import confusion_matrix

    mc = confusion_matrix(vraies, predites, labels=range(len(classes)))
    brut = mc.copy()
    if normaliser:
        somme = mc.sum(axis=1, keepdims=True)
        mc = np.divide(mc, somme, out=np.zeros_like(mc, dtype=float),
                       where=somme != 0)

    cote = max(5.0, 0.42 * len(classes) + 2.6)
    fig, ax = plt.subplots(figsize=(cote, cote * 0.92))
    im = ax.imshow(mc, cmap="Blues", vmin=0, vmax=1 if normaliser else None)

    etiquettes = [
        libelle(c)[:34] + ("…" if len(libelle(c)) > 34 else "") for c in classes
    ]
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(etiquettes, rotation=55, ha="right", fontsize=6.5)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(etiquettes, fontsize=6.5)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title(
        "Matrice de confusion"
        + (" (normalisée par ligne)" if normaliser else " (effectifs)")
    )
    ax.grid(False)

    seuil = 0.5 if normaliser else brut.max() / 2
    for i in range(len(classes)):
        for j in range(len(classes)):
            v = mc[i, j]
            if v > 0.004:
                ax.text(
                    j, i,
                    f"{v:.2f}" if normaliser else f"{brut[i, j]}",
                    ha="center", va="center", fontsize=5.5,
                    color="white" if v > seuil else "#1a1a1a",
                )
    fig.colorbar(im, ax=ax, shrink=0.72,
                 label="Proportion de la classe réelle" if normaliser
                 else "Effectif")
    fig.tight_layout()
    return fig


def courbes_roc(
    vraies: np.ndarray,
    probabilites: np.ndarray,
    classes: Sequence[str],
    maximum: int = 10,
) -> plt.Figure:
    """Courbes ROC par classe, limitées aux classes les mieux représentées."""
    from sklearn.metrics import auc, roc_curve

    effectifs = pd.Series(vraies).value_counts()
    retenues = [i for i in effectifs.index[:maximum]]

    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    for rang, i in enumerate(retenues):
        y = (vraies == i).astype(int)
        if len(np.unique(y)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y, probabilites[:, i])
        a = auc(fpr, tpr)
        nom = libelle(classes[i])
        ax.plot(
            fpr, tpr, lw=1.2, color=PALETTE[rang % len(PALETTE)],
            label=f"{nom[:28]} (AUC {a:.3f})",
        )
    ax.plot([0, 1], [0, 1], ls="--", lw=0.8, color="#888888")
    ax.set_xlabel("1 − spécificité (taux de faux positifs)")
    ax.set_ylabel("Sensibilité (taux de vrais positifs)")
    ax.set_title("Courbes ROC par classe")
    ax.legend(fontsize=5.8, loc="lower right")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    fig.tight_layout()
    return fig


def courbes_apprentissage(resultats: Sequence[dict[str, Any]]) -> plt.Figure:
    """Compare l'apprentissage des différentes architectures."""
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))
    for i, r in enumerate(resultats):
        h = r["historique"]
        couleur = PALETTE[i % len(PALETTE)]
        axes[0].plot(h["epoque"], h["perte_appr"], color=couleur, lw=1.2,
                     label=r["nom"])
        axes[0].plot(h["epoque"], h["perte_val"], color=couleur, lw=1.0, ls="--")
        axes[1].plot(h["epoque"], h["exactitude_val"], color=couleur, lw=1.2,
                     label=r["nom"])
        axes[2].plot(h["epoque"], h["f1_macro_val"], color=couleur, lw=1.2,
                     label=r["nom"])
    axes[0].set_title("Perte (trait plein : apprentissage ; pointillé : validation)")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("Perte")
    axes[1].set_title("Exactitude (validation)")
    axes[1].set_xlabel("Époque")
    axes[1].set_ylabel("Exactitude")
    axes[2].set_title("F1 macro (validation)")
    axes[2].set_xlabel("Époque")
    axes[2].set_ylabel("F1 macro")
    axes[2].legend(fontsize=6.5)
    fig.tight_layout()
    return fig


def comparaison_architectures(tableau: pd.DataFrame) -> plt.Figure:
    """Performance en fonction du coût : F1 macro contre nombre de paramètres."""
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))

    t = tableau.sort_values("F1 macro (test)")
    y = np.arange(len(t))
    axes[0].barh(y, t["F1 macro (test)"], color=PALETTE[0], alpha=0.65,
                 edgecolor="black", linewidth=0.6, height=0.6, label="F1 macro")
    axes[0].barh(y + 0.0, t["Exactitude (test)"], color=PALETTE[1], alpha=0.0)
    axes[0].scatter(t["Exactitude (test)"], y, color=PALETTE[1], s=22, zorder=3,
                    label="Exactitude")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(t["Architecture"], fontsize=7.5)
    axes[0].set_xlabel("Score sur le jeu de test")
    axes[0].set_title("Performance par architecture")
    axes[0].legend(fontsize=7)
    axes[0].set_xlim(0, 1.0)

    for i, (_, l) in enumerate(tableau.iterrows()):
        axes[1].scatter(l["Paramètres (M)"], l["F1 macro (test)"],
                        s=60, color=PALETTE[i % len(PALETTE)], zorder=3,
                        edgecolor="white", linewidth=0.5)
        axes[1].annotate(l["Architecture"], (l["Paramètres (M)"],
                                             l["F1 macro (test)"]),
                         xytext=(5, 4), textcoords="offset points", fontsize=6.5)
    axes[1].set_xlabel("Paramètres (millions)")
    axes[1].set_ylabel("F1 macro (test)")
    axes[1].set_title("Performance et coût")
    fig.tight_layout()
    return fig


def repartition_classes(resume: pd.DataFrame) -> plt.Figure:
    """Montre le déséquilibre du jeu — l'argument qui justifie le F1 macro."""
    t = resume.sort_values("images", ascending=True)
    couleurs = {
        "normal": PALETTE[2], "inflammation": PALETTE[1],
        "precancereux": PALETTE[6], "autre": PALETTE[4],
    }
    fig, ax = plt.subplots(figsize=(6.6, max(3.2, 0.26 * len(t) + 1.4)))
    ax.barh(
        np.arange(len(t)), t["images"],
        color=[couleurs.get(g, PALETTE[4]) for g in t["groupe_clinique"]],
        alpha=0.8, edgecolor="black", linewidth=0.5, height=0.72,
    )
    ax.set_yticks(np.arange(len(t)))
    ax.set_yticklabels(
        [f"{l[:38]}" for l in t["libelle"]], fontsize=6.5
    )
    ax.set_xlabel("Nombre d'images")
    ax.set_title("Répartition des classes du jeu HyperKvasir")
    for i, v in enumerate(t["images"]):
        ax.annotate(f"{v}", (v, i), xytext=(3, 0), textcoords="offset points",
                    va="center", fontsize=6)
    poignees = [
        plt.Line2D([0], [0], marker="s", color="none", markerfacecolor=c,
                   markersize=7, label=g)
        for g, c in couleurs.items()
    ]
    ax.legend(handles=poignees, fontsize=7, title="Groupe clinique",
              title_fontsize=7, loc="lower right")
    fig.tight_layout()
    return fig


def calibration(
    vraies: np.ndarray, probabilites: np.ndarray, paniers: int = 10
) -> plt.Figure:
    """Diagramme de fiabilité : la confiance annoncée correspond-elle au réel ?

    Un modèle sur-confiant est dangereux en recherche comme en clinique : il
    annonce 95 % de certitude là où il se trompe une fois sur trois.
    """
    confiance = probabilites.max(axis=1)
    predites = probabilites.argmax(axis=1)
    correct = (predites == vraies).astype(float)

    bords = np.linspace(0, 1, paniers + 1)
    xs, ys, effectifs = [], [], []
    for b in range(paniers):
        masque = (confiance > bords[b]) & (confiance <= bords[b + 1])
        if masque.sum() < 2:
            continue
        xs.append(float(confiance[masque].mean()))
        ys.append(float(correct[masque].mean()))
        effectifs.append(int(masque.sum()))

    ece = sum(
        n * abs(x - y) for x, y, n in zip(xs, ys, effectifs)
    ) / max(1, sum(effectifs))

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3))
    axes[0].plot([0, 1], [0, 1], ls="--", lw=0.9, color="#888888",
                 label="Calibration parfaite")
    axes[0].plot(xs, ys, marker="o", lw=1.3, color=PALETTE[0],
                 label="Modèle")
    axes[0].set_xlabel("Confiance moyenne annoncée")
    axes[0].set_ylabel("Exactitude observée")
    axes[0].set_title(f"Diagramme de fiabilité (ECE = {ece:.4f})")
    axes[0].legend(fontsize=7)

    axes[1].hist(confiance, bins=20, color=PALETTE[0], alpha=0.65,
                 edgecolor="white")
    axes[1].set_xlabel("Confiance de la prédiction")
    axes[1].set_ylabel("Nombre d'images")
    axes[1].set_title("Distribution de la confiance")
    fig.tight_layout()
    return fig


def produire_figures(
    comparaison: dict[str, Any],
    resume_classes: pd.DataFrame | None = None,
    dossier: Path | None = None,
) -> dict[str, dict[str, Path]]:
    """Produit toutes les figures d'évaluation à 600 dpi."""
    dossier = Path(dossier) if dossier else FIGURES / "imagerie"
    dossier.mkdir(parents=True, exist_ok=True)
    meilleur = comparaison["meilleur"]
    classes = meilleur["classes"]
    test = meilleur["test"]
    sorties = {}

    sorties["matrice_confusion"] = enregistrer(
        matrice_confusion(test["vraies"], test["predites"], classes),
        "matrice_confusion", dossier,
    )
    sorties["roc"] = enregistrer(
        courbes_roc(test["vraies"], test["probabilites"], classes), "courbes_roc",
        dossier,
    )
    sorties["apprentissage"] = enregistrer(
        courbes_apprentissage(comparaison["resultats"]), "courbes_apprentissage",
        dossier,
    )
    sorties["architectures"] = enregistrer(
        comparaison_architectures(comparaison["tableau"]),
        "comparaison_architectures", dossier,
    )
    sorties["calibration"] = enregistrer(
        calibration(test["vraies"], test["probabilites"]), "calibration", dossier,
    )
    if resume_classes is not None:
        sorties["repartition"] = enregistrer(
            repartition_classes(resume_classes), "repartition_classes", dossier,
        )
    return sorties


def exporter_excel(
    comparaison: dict[str, Any],
    resume_classes: pd.DataFrame | None = None,
    chemin: Path | None = None,
) -> Path:
    """Classeur Excel des performances du modèle."""
    import datetime as dt

    from pgi.config import TABLEAUX
    from pgi.statistiques.rapport import _ecrire_feuille

    chemin = Path(chemin) if chemin else TABLEAUX / (
        f"imagerie_{dt.datetime.now():%Y%m%d_%H%M%S}.xlsx"
    )
    meilleur = comparaison["meilleur"]
    test = meilleur["test"]
    classes = meilleur["classes"]

    globales = metriques_globales(
        test["vraies"], test["predites"], classes, test["probabilites"]
    )
    df_globales = pd.DataFrame(
        list(globales.items()), columns=["Métrique", "Valeur"]
    )
    df_globales.loc[len(df_globales)] = [
        "Modèle retenu", meilleur["nom"]
    ]
    df_globales.loc[len(df_globales)] = [
        "Raison du choix", comparaison["justification"]
    ]
    df_globales.loc[len(df_globales)] = [
        "Périphérique", meilleur["peripherique"]
    ]
    df_globales.loc[len(df_globales)] = [
        "Images de test", int(len(test["vraies"]))
    ]

    with pd.ExcelWriter(chemin, engine="xlsxwriter") as writer:
        _ecrire_feuille(writer, df_globales, "Synthèse",
                        "Performance du modèle retenu")
        _ecrire_feuille(writer, comparaison["tableau"], "Architectures",
                        "Comparaison des architectures entraînées")
        _ecrire_feuille(
            writer,
            rapport_par_classe(test["vraies"], test["predites"], classes,
                               test["probabilites"]),
            "Par classe", "Performance détaillée par classe",
        )
        if resume_classes is not None:
            _ecrire_feuille(writer, resume_classes, "Jeu de données",
                            "Composition du jeu HyperKvasir")
        for r in comparaison["resultats"]:
            _ecrire_feuille(
                writer, r["historique"],
                f"Hist {r['architecture'][:22]}",
                f"Historique d'entraînement — {r['nom']}",
            )
    return chemin
