"""Graphiques statistiques, exportés à 600 dpi.

Le graphique est choisi en fonction du test exécuté : l'agent n'a rien à dire,
chaque test sait ce qu'il faut montrer.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from pgi.config import PALETTE
from pgi.statistiques import tests as T
from pgi.utils.figures import annoter_significativite, enregistrer, etoiles


def _nuage_decale(n: int, largeur: float = 0.09) -> np.ndarray:
    """Petit décalage horizontal pour éviter la superposition des points."""
    rng = np.random.default_rng(7)
    return rng.uniform(-largeur, largeur, n)


def boite_et_points(
    df: pd.DataFrame,
    reponse: str,
    facteur: str,
    resultat: T.Resultat | None = None,
    titre: str | None = None,
) -> plt.Figure:
    """Boîte à moustaches avec tous les points et les barres de significativité.

    C'est la figure attendue en physiologie et en immunologie : on voit la
    dispersion réelle, pas seulement une moyenne et un écart-type.
    """
    sous = df[[reponse, facteur]].dropna()
    noms = list(pd.unique(sous[facteur]))
    donnees = [
        pd.to_numeric(sous.loc[sous[facteur] == n, reponse], errors="coerce")
        .dropna()
        .to_numpy()
        for n in noms
    ]
    fig, ax = plt.subplots(figsize=(max(3.2, 1.25 * len(noms) + 1.2), 3.4))

    bp = ax.boxplot(
        donnees,
        positions=range(len(noms)),
        widths=0.55,
        showfliers=False,
        patch_artist=True,
        medianprops=dict(color="black", lw=1.2),
        whiskerprops=dict(lw=0.8),
        capprops=dict(lw=0.8),
        boxprops=dict(lw=0.8),
    )
    for i, boite in enumerate(bp["boxes"]):
        boite.set_facecolor(PALETTE[i % len(PALETTE)])
        boite.set_alpha(0.28)

    for i, d in enumerate(donnees):
        ax.scatter(
            i + _nuage_decale(len(d)),
            d,
            s=12,
            color=PALETTE[i % len(PALETTE)],
            edgecolor="white",
            linewidth=0.3,
            zorder=3,
            alpha=0.9,
        )

    ax.set_xticks(range(len(noms)))
    ax.set_xticklabels([str(n) for n in noms], rotation=0 if len(noms) <= 4 else 30,
                       ha="center" if len(noms) <= 4 else "right")
    ax.set_ylabel(reponse)
    ax.set_xlabel(facteur)
    ax.set_title(titre or f"{reponse} selon {facteur}")

    # Barres de significativité issues du post-hoc, ou du test global si k = 2
    if resultat is not None:
        hauteur = max(d.max() for d in donnees if len(d))
        etendue = hauteur - min(d.min() for d in donnees if len(d))
        pas = 0.10 * max(etendue, 1e-9)
        niveau = hauteur + pas * 0.6
        paires: list[tuple[int, int, float]] = []
        if resultat.post_hoc is not None and not resultat.post_hoc.empty:
            ph = resultat.post_hoc
            col_p = next((c for c in ph.columns if "p aj" in c or c == "p"), None)
            for _, ligne in ph.iterrows():
                try:
                    i1 = noms.index(type(noms[0])(ligne["Groupe 1"]))
                    i2 = noms.index(type(noms[0])(ligne["Groupe 2"]))
                except (ValueError, KeyError, TypeError):
                    continue
                p_txt = str(ligne[col_p])
                try:
                    p_val = float(p_txt)
                except ValueError:
                    continue
                if p_val < 0.05:
                    paires.append((i1, i2, p_val))
        elif len(noms) == 2 and resultat.p is not None:
            paires.append((0, 1, resultat.p))

        paires.sort(key=lambda t: abs(t[1] - t[0]))
        for i1, i2, p in paires:
            annoter_significativite(ax, i1, i2, niveau, p)
            niveau += pas

        marge = niveau + pas
        ax.set_ylim(top=max(ax.get_ylim()[1], marge))

    # Effectifs sous l'axe
    for i, d in enumerate(donnees):
        ax.annotate(
            f"n={len(d)}",
            (i, 0),
            xytext=(0, -26),
            textcoords="offset points",
            ha="center",
            fontsize=7,
            color="#555555",
            xycoords=("data", "axes fraction"),
        )
    fig.tight_layout()
    return fig


def barres_moyenne_esm(
    df: pd.DataFrame, reponse: str, facteur: str, resultat: T.Resultat | None = None
) -> plt.Figure:
    """Histogramme moyenne ± erreur standard, avec les points individuels."""
    desc = T.descriptif_par_groupe(df[reponse], df[facteur])
    fig, ax = plt.subplots(figsize=(max(3.2, 1.2 * len(desc) + 1), 3.4))
    x = np.arange(len(desc))
    ax.bar(
        x,
        desc["Moyenne"],
        yerr=desc["ESM"],
        width=0.6,
        color=[PALETTE[i % len(PALETTE)] for i in range(len(desc))],
        alpha=0.45,
        edgecolor="black",
        linewidth=0.7,
        capsize=3,
        error_kw=dict(lw=0.8),
    )
    for i, nom in enumerate(desc["Groupe"]):
        vals = pd.to_numeric(
            df.loc[df[facteur] == nom, reponse], errors="coerce"
        ).dropna()
        ax.scatter(i + _nuage_decale(len(vals)), vals, s=10, color="black",
                   alpha=0.55, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(desc["Groupe"].astype(str),
                       rotation=0 if len(desc) <= 4 else 30,
                       ha="center" if len(desc) <= 4 else "right")
    ax.set_ylabel(f"{reponse} (moyenne ± ESM)")
    ax.set_xlabel(facteur)
    ax.set_title(f"{reponse} selon {facteur}")
    fig.tight_layout()
    return fig


def verification_hypotheses(
    df: pd.DataFrame, reponse: str, facteur: str
) -> plt.Figure:
    """Panneau de contrôle : Q-Q plot, résidus, histogramme, variances."""
    sous = df[[reponse, facteur]].dropna()
    noms = list(pd.unique(sous[facteur]))
    groupes = [
        pd.to_numeric(sous.loc[sous[facteur] == n, reponse], errors="coerce")
        .dropna()
        .to_numpy()
        for n in noms
    ]
    residus = np.concatenate([g - g.mean() for g in groupes if len(g)])
    ajustes = np.concatenate(
        [np.full(len(g), g.mean()) for g in groupes if len(g)]
    )

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.4))

    # Q-Q plot
    stats.probplot(residus, dist="norm", plot=axes[0, 0])
    axes[0, 0].set_title("Droite de Henry des résidus")
    axes[0, 0].set_xlabel("Quantiles théoriques")
    axes[0, 0].set_ylabel("Quantiles observés")
    axes[0, 0].get_lines()[0].set(marker="o", markersize=3, color=PALETTE[0],
                                  alpha=0.7, linestyle="none")
    axes[0, 0].get_lines()[1].set(color="black", lw=1.0)

    # Histogramme des résidus
    axes[0, 1].hist(residus, bins=min(25, max(8, len(residus) // 6)),
                    color=PALETTE[0], alpha=0.6, edgecolor="white", density=True)
    xs = np.linspace(residus.min(), residus.max(), 200)
    axes[0, 1].plot(xs, stats.norm.pdf(xs, residus.mean(), residus.std(ddof=1)),
                    color="black", lw=1.0)
    axes[0, 1].set_title("Distribution des résidus")
    axes[0, 1].set_xlabel("Résidu")
    axes[0, 1].set_ylabel("Densité")

    # Résidus vs valeurs ajustées
    axes[1, 0].scatter(ajustes + _nuage_decale(len(ajustes), 0.012 *
                                               (ajustes.max() - ajustes.min() + 1e-9)),
                       residus, s=12, color=PALETTE[2], alpha=0.7)
    axes[1, 0].axhline(0, color="black", lw=0.8)
    axes[1, 0].set_title("Résidus et valeurs ajustées")
    axes[1, 0].set_xlabel("Moyenne du groupe")
    axes[1, 0].set_ylabel("Résidu")

    # Variances par groupe
    variances = [float(np.var(g, ddof=1)) for g in groupes]
    axes[1, 1].bar(range(len(noms)), variances,
                   color=[PALETTE[i % len(PALETTE)] for i in range(len(noms))],
                   alpha=0.6, edgecolor="black", linewidth=0.7)
    axes[1, 1].set_xticks(range(len(noms)))
    axes[1, 1].set_xticklabels([str(n) for n in noms], rotation=30, ha="right",
                               fontsize=7)
    axes[1, 1].set_title("Variance par groupe (Levene)")
    axes[1, 1].set_ylabel("Variance")

    homo = T.tester_homoscedasticite(groupes)
    norm = T.tester_normalite(groupes)
    fig.suptitle(
        f"Vérification des hypothèses — normalité : "
        f"{'compatible' if norm['normalite_respectee'] else 'rejetée'} ; "
        f"homoscédasticité : "
        f"{'compatible' if homo.get('homoscedasticite_respectee') else 'rejetée'} "
        f"(Levene p = {homo.get('p')})",
        fontsize=9,
    )
    fig.tight_layout()
    return fig


def nuage_correlation(
    df: pd.DataFrame, x: str, y: str, resultat: T.Resultat | None = None
) -> plt.Figure:
    sous = df[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.scatter(sous[x], sous[y], s=16, color=PALETTE[0], alpha=0.75,
               edgecolor="white", linewidth=0.3)
    # Droite de régression et bande de confiance
    if len(sous) > 2:
        pente, ordonnee, r, p, se = stats.linregress(sous[x], sous[y])
        xs = np.linspace(sous[x].min(), sous[x].max(), 120)
        ax.plot(xs, pente * xs + ordonnee, color="black", lw=1.1)
        n = len(sous)
        moy_x = sous[x].mean()
        sce_x = ((sous[x] - moy_x) ** 2).sum()
        residus = sous[y] - (pente * sous[x] + ordonnee)
        s = math.sqrt((residus**2).sum() / (n - 2))
        t = stats.t.ppf(0.975, n - 2)
        demi = t * s * np.sqrt(1 / n + (xs - moy_x) ** 2 / sce_x)
        ax.fill_between(xs, pente * xs + ordonnee - demi, pente * xs + ordonnee + demi,
                        color=PALETTE[0], alpha=0.14, linewidth=0)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    if resultat is not None and resultat.p is not None:
        ax.set_title(
            f"{resultat.nom_statistique} = {resultat.statistique:.3f} ; "
            f"p = {T._format_p(resultat.p)} {etoiles(resultat.p)}"
        )
    else:
        ax.set_title(f"{y} en fonction de {x}")
    fig.tight_layout()
    return fig


def courbe_dose_reponse(
    dose: np.ndarray, reponse: np.ndarray, resultat: T.Resultat
) -> plt.Figure:
    dose = np.asarray(dose, float)
    reponse = np.asarray(reponse, float)
    masque = np.isfinite(dose) & np.isfinite(reponse) & (dose > 0)
    dose, reponse = dose[masque], reponse[masque]
    params = resultat.details["parametres"]
    bas, haut, ce50, pente = list(params.values())

    fig, ax = plt.subplots(figsize=(4.0, 3.4))
    xs = np.logspace(np.log10(dose.min() * 0.5), np.log10(dose.max() * 2), 300)
    ys = bas + (haut - bas) / (1 + (xs / ce50) ** (-pente))
    ax.plot(xs, ys, color=PALETTE[0], lw=1.4)
    ax.scatter(dose, reponse, s=20, color="black", alpha=0.75, zorder=3,
               edgecolor="white", linewidth=0.3)
    ax.axvline(ce50, color=PALETTE[1], ls="--", lw=1.0)
    ax.annotate(
        f"CE50 = {ce50:.3g}",
        (ce50, bas + (haut - bas) / 2),
        xytext=(8, -4),
        textcoords="offset points",
        fontsize=8,
        color=PALETTE[1],
    )
    ax.set_xscale("log")
    ax.set_xlabel("Dose / concentration (échelle log)")
    ax.set_ylabel("Réponse")
    ax.set_title(f"Dose-réponse 4PL — R² = {resultat.taille_effet:.3f}")
    fig.tight_layout()
    return fig


def carte_post_hoc(resultat: T.Resultat) -> plt.Figure | None:
    """Matrice des p ajustés entre groupes."""
    ph = resultat.post_hoc
    if ph is None or ph.empty:
        return None
    col_p = next((c for c in ph.columns if "p aj" in c), None)
    if col_p is None:
        return None
    groupes = sorted(set(ph["Groupe 1"]) | set(ph["Groupe 2"]), key=str)
    mat = pd.DataFrame(np.nan, index=groupes, columns=groupes, dtype=float)
    for _, l in ph.iterrows():
        try:
            p = float(l[col_p])
        except ValueError:
            continue
        mat.loc[l["Groupe 1"], l["Groupe 2"]] = p
        mat.loc[l["Groupe 2"], l["Groupe 1"]] = p
    fig, ax = plt.subplots(figsize=(0.7 * len(groupes) + 2.0,
                                   0.6 * len(groupes) + 1.8))
    im = ax.imshow(mat.to_numpy(), cmap="RdYlGn_r", vmin=0, vmax=0.2)
    ax.set_xticks(range(len(groupes)))
    ax.set_xticklabels(groupes, rotation=35, ha="right", fontsize=7)
    ax.set_yticks(range(len(groupes)))
    ax.set_yticklabels(groupes, fontsize=7)
    for i in range(len(groupes)):
        for j in range(len(groupes)):
            v = mat.iat[i, j]
            if np.isfinite(v):
                ax.text(j, i, etoiles(v), ha="center", va="center", fontsize=8,
                        color="black")
    ax.set_title("Comparaisons par paires (p ajusté)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.75, label="p ajusté")
    fig.tight_layout()
    return fig


def figures_pour(
    analyse, dossier: Path | None = None, prefixe: str = "stat"
) -> dict[str, dict[str, Path]]:
    """Produit toutes les figures pertinentes pour une analyse, à 600 dpi."""
    df = analyse.donnees
    plan = analyse.decision.plan
    res = analyse.resultat
    sorties: dict[str, dict[str, Path]] = {}
    rep = plan.variable_reponse
    fac = plan.facteurs[0] if plan.facteurs else None

    if res.famille == "regression" and "CE50" in res.nom_statistique:
        dose_col = next(
            (c for c in df.columns if str(c).lower().startswith(
                ("dose", "concentration", "conc"))), None
        )
        if dose_col:
            fig = courbe_dose_reponse(df[dose_col], df[rep], res)
            sorties["dose_reponse"] = enregistrer(fig, f"{prefixe}_dose_reponse",
                                                  dossier)
        return sorties

    if res.nom.startswith(("Corrélation", "Tau")):
        autre = res.details.get("variables", [rep, None])[1]
        if autre:
            fig = nuage_correlation(df, autre, rep, res)
            sorties["correlation"] = enregistrer(fig, f"{prefixe}_correlation",
                                                 dossier)
        return sorties

    if rep and fac:
        fig = boite_et_points(df, rep, fac, res)
        sorties["boite"] = enregistrer(fig, f"{prefixe}_boite_points", dossier)

        fig = barres_moyenne_esm(df, rep, fac, res)
        sorties["barres"] = enregistrer(fig, f"{prefixe}_barres_esm", dossier)

        if res.famille in ("parametrique", "non_parametrique"):
            fig = verification_hypotheses(df, rep, fac)
            sorties["hypotheses"] = enregistrer(fig, f"{prefixe}_hypotheses", dossier)

        fig = carte_post_hoc(res)
        if fig is not None:
            sorties["post_hoc"] = enregistrer(fig, f"{prefixe}_post_hoc", dossier)

    return sorties
