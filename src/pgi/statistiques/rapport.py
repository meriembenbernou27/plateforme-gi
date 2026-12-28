"""Export des résultats : classeur Excel multi-feuilles et script reproductible."""

from __future__ import annotations

import datetime as dt
import json
import textwrap
from pathlib import Path
from typing import Any

import pandas as pd

from pgi.config import DPI_PUBLICATION, RAPPORTS, TABLEAUX
from pgi.statistiques import tests as T


# --------------------------------------------------------------------------
# Classeur Excel
# --------------------------------------------------------------------------


def _ecrire_feuille(
    writer: pd.ExcelWriter, df: pd.DataFrame, nom: str, titre: str | None = None
) -> None:
    """Écrit une feuille mise en forme, largeurs de colonnes ajustées."""
    nom = nom[:31]
    depart = 2 if titre else 0
    df.to_excel(writer, sheet_name=nom, index=False, startrow=depart)
    classeur = writer.book
    feuille = writer.sheets[nom]

    f_titre = classeur.add_format(
        {"bold": True, "font_size": 12, "font_color": "#1f3864"}
    )
    f_entete = classeur.add_format(
        {
            "bold": True,
            "bg_color": "#1f6fb4",
            "font_color": "white",
            "border": 1,
            "text_wrap": True,
            "valign": "vcenter",
            "align": "center",
        }
    )
    if titre:
        feuille.write(0, 0, titre, f_titre)

    for i, col in enumerate(df.columns):
        feuille.write(depart, i, str(col), f_entete)
        largeur = max(
            len(str(col)) + 3,
            int(df[col].astype(str).str.len().max() or 0) + 2 if len(df) else 10,
        )
        feuille.set_column(i, i, min(42, max(10, largeur)))
    feuille.freeze_panes(depart + 1, 0)
    if len(df):
        feuille.autofilter(depart, 0, depart + len(df), max(0, len(df.columns) - 1))


def _feuille_synthese(analyse) -> pd.DataFrame:
    d = analyse.decision
    r = analyse.resultat
    lignes = [
        ("Date de l'analyse", dt.datetime.now().strftime("%d/%m/%Y %H:%M")),
        ("Test appliqué", r.nom),
        ("Famille", r.famille),
        ("Raison du choix", d.raison),
        ("Variable réponse", d.plan.variable_reponse or "—"),
        ("Facteur(s)", ", ".join(d.plan.facteurs) or "—"),
        ("Identifiant de sujet", d.plan.identifiant_sujet or "—"),
        ("Plan apparié", "oui" if d.plan.apparie else "non"),
        ("Effectif total", r.n),
        (f"Statistique {r.nom_statistique}", T._arrondi(r.statistique)),
        ("Degrés de liberté", r.ddl),
        ("Valeur p", T._format_p(r.p)),
        ("Seuil", "α = 0,05"),
        ("Décision", "H0 rejetée" if r.significatif else "H0 non rejetée"),
        (f"Taille d'effet ({r.nom_taille_effet})", T._arrondi(r.taille_effet)),
        ("Ampleur de l'effet", r.interpretation_effet),
        (
            "IC 95 %",
            f"[{r.ic95[0]:.4f} ; {r.ic95[1]:.4f}]" if r.ic95 else "—",
        ),
        ("Phrase de résultats", analyse.phrase_resultats()),
    ]
    for alt in d.alternatives_ecartees:
        lignes.append(("Alternative écartée", alt))
    for a in r.avertissements:
        lignes.append(("Avertissement", a))
    if r.details.get("puissance"):
        for k, v in r.details["puissance"].items():
            lignes.append((f"Puissance — {k}", v))
    return pd.DataFrame(lignes, columns=["Élément", "Valeur"])


def _feuille_hypotheses(analyse) -> pd.DataFrame:
    h = analyse.resultat.hypotheses or analyse.decision.hypotheses
    if not h:
        return pd.DataFrame({"Information": ["Aucun test d'hypothèse requis."]})
    lignes = []
    norm = h.get("normalite", {})
    for d in norm.get("detail", []):
        lignes.append(
            {
                "Hypothèse": "Normalité",
                "Test": d.get("test", "Shapiro-Wilk"),
                "Groupe": d.get("groupe"),
                "n": d.get("n"),
                "Statistique": d.get("W"),
                "p": d.get("p"),
                "Asymétrie": d.get("asymetrie"),
                "Aplatissement": d.get("aplatissement"),
                "Verdict": d.get("verdict"),
            }
        )
    homo = h.get("homoscedasticite", {})
    if homo:
        lignes.append(
            {
                "Hypothèse": "Homoscédasticité",
                "Test": homo.get("test", "Levene"),
                "Groupe": "tous",
                "n": None,
                "Statistique": homo.get("statistique"),
                "p": homo.get("p"),
                "Asymétrie": None,
                "Aplatissement": f"rapport variances = "
                                 f"{homo.get('rapport_variances_max_min')}",
                "Verdict": "compatible"
                if homo.get("homoscedasticite_respectee")
                else "rejetée",
            }
        )
    return pd.DataFrame(lignes)


def exporter_excel(
    analyse,
    chemin: Path | None = None,
    figures: dict[str, dict[str, Path]] | None = None,
) -> Path:
    """Écrit le classeur complet : synthèse, descriptif, hypothèses, post-hoc, données."""
    horodatage = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    chemin = Path(chemin) if chemin else TABLEAUX / f"analyse_{horodatage}.xlsx"
    chemin.parent.mkdir(parents=True, exist_ok=True)
    r = analyse.resultat

    with pd.ExcelWriter(chemin, engine="xlsxwriter") as writer:
        _ecrire_feuille(writer, _feuille_synthese(analyse), "Synthèse",
                        "Synthèse de l'analyse statistique")

        if r.descriptif is not None and not r.descriptif.empty:
            _ecrire_feuille(writer, r.descriptif, "Descriptif",
                            "Statistiques descriptives par groupe")

        hyp = _feuille_hypotheses(analyse)
        if not hyp.empty:
            _ecrire_feuille(writer, hyp, "Hypothèses",
                            "Vérification des conditions d'application")

        resume = pd.DataFrame([r.ligne_resume()])
        _ecrire_feuille(writer, resume, "Test principal",
                        "Résultat du test principal")

        if r.post_hoc is not None and not r.post_hoc.empty:
            _ecrire_feuille(writer, r.post_hoc, "Post-hoc",
                            "Comparaisons par paires après correction")

        if r.tableau is not None and not r.tableau.empty:
            _ecrire_feuille(writer, r.tableau, "Tableau du modèle",
                            "Table du modèle ajusté")

        if figures:
            lignes = [
                {"Figure": nom, "Format": fmt, "Fichier": str(p), "Résolution":
                 f"{DPI_PUBLICATION} dpi"}
                for nom, formats in figures.items()
                for fmt, p in formats.items()
            ]
            _ecrire_feuille(writer, pd.DataFrame(lignes), "Figures",
                            "Figures exportées")

        donnees = analyse.donnees.copy()
        if len(donnees) <= 100_000:
            _ecrire_feuille(writer, donnees.reset_index(drop=True), "Données",
                            "Données analysées")

    return chemin


def exporter_tests_multiples(
    analyses: list, chemin: Path | None = None
) -> Path:
    """Classeur récapitulatif quand plusieurs variables sont testées d'un coup."""
    horodatage = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    chemin = Path(chemin) if chemin else TABLEAUX / f"batterie_{horodatage}.xlsx"
    lignes = []
    for a in analyses:
        ligne = a.resultat.ligne_resume()
        ligne["Variable"] = a.decision.plan.variable_reponse
        ligne["Facteur"] = ", ".join(a.decision.plan.facteurs)
        ligne["Raison du choix"] = a.decision.raison
        lignes.append(ligne)
    resume = pd.DataFrame(lignes)
    colonnes = ["Variable", "Facteur", *[c for c in resume.columns
                                         if c not in ("Variable", "Facteur")]]
    resume = resume[colonnes]

    # Correction de multiplicité sur l'ensemble de la batterie
    p_valeurs = [a.resultat.p for a in analyses if a.resultat.p is not None]
    correction = T.corriger_p(p_valeurs, "fdr_bh") if p_valeurs else None

    with pd.ExcelWriter(chemin, engine="xlsxwriter") as writer:
        _ecrire_feuille(writer, resume, "Récapitulatif",
                        "Tous les tests de la batterie")
        if correction is not None:
            correction.insert(
                0, "Variable",
                [a.decision.plan.variable_reponse for a in analyses
                 if a.resultat.p is not None],
            )
            _ecrire_feuille(writer, correction, "Multiplicité",
                            "Correction de Benjamini-Hochberg (FDR) sur la batterie")
        for i, a in enumerate(analyses, 1):
            if a.resultat.descriptif is not None and not a.resultat.descriptif.empty:
                _ecrire_feuille(
                    writer, a.resultat.descriptif,
                    f"Desc {i} {str(a.decision.plan.variable_reponse)[:18]}",
                    f"Descriptif — {a.decision.plan.variable_reponse}",
                )
    return chemin


# --------------------------------------------------------------------------
# Script reproductible
# --------------------------------------------------------------------------


MODELE_SCRIPT = '''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Script reproductible généré par la plateforme GI le {date}.

Il refait l'analyse à l'identique et réexporte les figures à {dpi} dpi.
Lancer :  python {nom_script} chemin/vers/donnees.csv
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cycler import cycler
from scipy import stats

# ----------------------------------------------------------------------
# Style de figure — {dpi} dpi, identique à celui de la plateforme
# ----------------------------------------------------------------------
PALETTE = {palette}
DPI = {dpi}

plt.rcParams.update({{
    "savefig.dpi": DPI,
    "savefig.bbox": "tight",
    "figure.facecolor": "white",
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "axes.prop_cycle": cycler(color=PALETTE),
}})

# ----------------------------------------------------------------------
# Paramètres de l'analyse
# ----------------------------------------------------------------------
VARIABLE_REPONSE = {reponse!r}
FACTEURS = {facteurs!r}
IDENTIFIANT_SUJET = {sujet!r}
TEST_APPLIQUE = {test!r}
RAISON_DU_CHOIX = {raison!r}

SORTIE = Path("figures_reproduites")
SORTIE.mkdir(exist_ok=True)


def charger(chemin):
    chemin = Path(chemin)
    if chemin.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(chemin)
    for sep in (",", ";", "\\t"):
        try:
            df = pd.read_csv(chemin, sep=sep)
            if df.shape[1] > 1:
                return df
        except Exception:
            continue
    return pd.read_csv(chemin)


def descriptif(valeurs, groupes):
    lignes = []
    for nom, sous in valeurs.groupby(groupes, observed=True):
        s = pd.to_numeric(sous, errors="coerce").dropna()
        n = len(s)
        if n == 0:
            continue
        et = float(s.std(ddof=1)) if n > 1 else float("nan")
        lignes.append({{
            "Groupe": nom, "n": n,
            "Moyenne": round(float(s.mean()), 4),
            "Ecart-type": round(et, 4),
            "ESM": round(et / np.sqrt(n), 4) if n > 1 else None,
            "Mediane": round(float(s.median()), 4),
        }})
    return pd.DataFrame(lignes)


def etoiles(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def figure_boite(df, reponse, facteur, p_global=None):
    sous = df[[reponse, facteur]].dropna()
    noms = list(pd.unique(sous[facteur]))
    donnees = [pd.to_numeric(sous.loc[sous[facteur] == n, reponse],
                             errors="coerce").dropna().to_numpy() for n in noms]
    fig, ax = plt.subplots(figsize=(max(3.2, 1.25 * len(noms) + 1.2), 3.4))
    bp = ax.boxplot(donnees, positions=range(len(noms)), widths=0.55,
                    showfliers=False, patch_artist=True,
                    medianprops=dict(color="black", lw=1.2))
    for i, b in enumerate(bp["boxes"]):
        b.set_facecolor(PALETTE[i % len(PALETTE)])
        b.set_alpha(0.28)
    rng = np.random.default_rng(7)
    for i, d in enumerate(donnees):
        ax.scatter(i + rng.uniform(-0.09, 0.09, len(d)), d, s=12,
                   color=PALETTE[i % len(PALETTE)], edgecolor="white",
                   linewidth=0.3, zorder=3)
    ax.set_xticks(range(len(noms)))
    ax.set_xticklabels([str(n) for n in noms])
    ax.set_ylabel(reponse)
    ax.set_xlabel(facteur)
    titre = f"{{reponse}} selon {{facteur}}"
    if p_global is not None:
        titre += f"  (p = {{p_global:.4g}} {{etoiles(p_global)}})"
    ax.set_title(titre)
    fig.tight_layout()
    return fig


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    df = charger(sys.argv[1])
    print("Test appliqué :", TEST_APPLIQUE)
    print("Raison du choix :", RAISON_DU_CHOIX)
    print()

{corps}

if __name__ == "__main__":
    main()
'''


CORPS_PAR_TEST = {
    "comparaison_2": '''    facteur = FACTEURS[0]
    noms = list(pd.unique(df[facteur].dropna()))
    a = pd.to_numeric(df.loc[df[facteur] == noms[0], VARIABLE_REPONSE],
                      errors="coerce").dropna().to_numpy()
    b = pd.to_numeric(df.loc[df[facteur] == noms[1], VARIABLE_REPONSE],
                      errors="coerce").dropna().to_numpy()

    print("Normalité (Shapiro-Wilk) :",
          [round(float(stats.shapiro(x).pvalue), 5) for x in (a, b) if len(x) >= 3])
    print("Homoscédasticité (Levene) :",
          round(float(stats.levene(a, b, center="median").pvalue), 5))

{appel}
    print(f"{nom_test} : {{nom_stat}} = {{st:.4f}} ; p = {{p:.6g}}")

    desc = descriptif(df[VARIABLE_REPONSE], df[facteur])
    print(desc.to_string(index=False))
    desc.to_csv(SORTIE / "descriptif.csv", index=False)

    fig = figure_boite(df, VARIABLE_REPONSE, facteur, p)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(SORTIE / f"figure_principale.{{ext}}", dpi=DPI)
    print("Figures écrites dans", SORTIE.resolve(), f"({{DPI}} dpi)")
''',
    "comparaison_k": '''    facteur = FACTEURS[0]
    noms = list(pd.unique(df[facteur].dropna()))
    groupes = [pd.to_numeric(df.loc[df[facteur] == n, VARIABLE_REPONSE],
                             errors="coerce").dropna().to_numpy() for n in noms]

    print("Normalité par groupe (Shapiro-Wilk) :",
          [round(float(stats.shapiro(g).pvalue), 5) for g in groupes if len(g) >= 3])
    print("Homoscédasticité (Levene) :",
          round(float(stats.levene(*groupes, center="median").pvalue), 5))

{appel}
    print(f"{nom_test} : {{nom_stat}} = {{st:.4f}} ; p = {{p:.6g}}")

{post_hoc}

    desc = descriptif(df[VARIABLE_REPONSE], df[facteur])
    print(desc.to_string(index=False))
    desc.to_csv(SORTIE / "descriptif.csv", index=False)

    fig = figure_boite(df, VARIABLE_REPONSE, facteur, p)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(SORTIE / f"figure_principale.{{ext}}", dpi=DPI)
    print("Figures écrites dans", SORTIE.resolve(), f"({{DPI}} dpi)")
''',
    "correlation": '''    autre = {autre!r}
    sous = df[[autre, VARIABLE_REPONSE]].apply(pd.to_numeric,
                                               errors="coerce").dropna()
{appel}
    print(f"{nom_test} : {{nom_stat}} = {{st:.4f}} ; p = {{p:.6g}}")

    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.scatter(sous[autre], sous[VARIABLE_REPONSE], s=16, color=PALETTE[0],
               alpha=0.75, edgecolor="white", linewidth=0.3)
    pente, ordonnee, r, pp, se = stats.linregress(sous[autre],
                                                  sous[VARIABLE_REPONSE])
    xs = np.linspace(sous[autre].min(), sous[autre].max(), 120)
    ax.plot(xs, pente * xs + ordonnee, color="black", lw=1.1)
    ax.set_xlabel(autre)
    ax.set_ylabel(VARIABLE_REPONSE)
    ax.set_title(f"{{nom_stat}} = {{st:.3f}} ; p = {{p:.4g}} {{etoiles(p)}}")
    fig.tight_layout()
    for ext in ("png", "svg", "pdf"):
        fig.savefig(SORTIE / f"figure_principale.{{ext}}", dpi=DPI)
    print("Figures écrites dans", SORTIE.resolve(), f"({{DPI}} dpi)")
''',
}


APPELS = {
    "t_student": ('    st, p = stats.ttest_ind(a, b, equal_var=True)',
                  "Test t de Student", "t"),
    "t_welch": ('    st, p = stats.ttest_ind(a, b, equal_var=False)',
                "Test t de Welch", "t"),
    "mann_whitney": ('    st, p = stats.mannwhitneyu(a, b, alternative="two-sided")',
                     "Mann-Whitney", "U"),
    "t_apparie": ('    st, p = stats.ttest_rel(a, b)', "Test t apparié", "t"),
    "wilcoxon": ('    st, p = stats.wilcoxon(a, b)', "Wilcoxon apparié", "W"),
    "anova": ('    st, p = stats.f_oneway(*groupes)', "ANOVA à un facteur", "F"),
    "welch_anova": ('    st, p = stats.f_oneway(*groupes)  # cf. Welch dans la plateforme',
                    "ANOVA", "F"),
    "kruskal": ('    st, p = stats.kruskal(*groupes)', "Kruskal-Wallis", "H"),
    "friedman": ('    st, p = stats.friedmanchisquare(*groupes)', "Friedman", "chi2"),
    "pearson": ('    st, p = stats.pearsonr(sous[autre], sous[VARIABLE_REPONSE])',
                "Corrélation de Pearson", "r"),
    "spearman": ('    st, p = stats.spearmanr(sous[autre], sous[VARIABLE_REPONSE])',
                 "Corrélation de Spearman", "rho"),
}

POST_HOC = {
    "anova": '''    from statsmodels.stats.multicomp import pairwise_tukeyhsd
    ph = pairwise_tukeyhsd(
        pd.to_numeric(df[VARIABLE_REPONSE], errors="coerce").dropna(),
        df.loc[pd.to_numeric(df[VARIABLE_REPONSE], errors="coerce").notna(),
               facteur].astype(str))
    print(ph.summary())
    pd.DataFrame(ph.summary().data[1:], columns=ph.summary().data[0]).to_csv(
        SORTIE / "post_hoc_tukey.csv", index=False)''',
    "kruskal": '''    import scikit_posthocs as sp
    propre = df[[VARIABLE_REPONSE, facteur]].dropna()
    mat = sp.posthoc_dunn(propre, val_col=VARIABLE_REPONSE, group_col=facteur,
                          p_adjust="holm")
    print(mat.round(5))
    mat.to_csv(SORTIE / "post_hoc_dunn.csv")''',
}


def generer_script(analyse, chemin: Path | None = None) -> Path:
    """Écrit un script Python autonome qui refait l'analyse et les figures."""
    from pgi.config import PALETTE

    d = analyse.decision
    plan = d.plan
    test = d.test
    horodatage = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    chemin = Path(chemin) if chemin else RAPPORTS / f"script_{test}_{horodatage}.py"
    chemin.parent.mkdir(parents=True, exist_ok=True)

    if test in ("correlation", "pearson", "spearman", "kendall"):
        cle = "correlation"
        methode = "pearson" if "Pearson" in analyse.resultat.nom else "spearman"
        appel, nom_test, nom_stat = APPELS[methode]
        autre = analyse.resultat.details.get("variables", [None, None])[1]
        corps = CORPS_PAR_TEST[cle].format(
            autre=autre, appel=appel, nom_test=nom_test, nom_stat=nom_stat
        )
    elif test in ("t_student", "t_welch", "mann_whitney", "t_apparie", "wilcoxon"):
        appel, nom_test, nom_stat = APPELS[test]
        corps = CORPS_PAR_TEST["comparaison_2"].format(
            appel=appel, nom_test=nom_test, nom_stat=nom_stat
        )
    elif test in ("anova", "welch_anova", "kruskal", "friedman"):
        appel, nom_test, nom_stat = APPELS[test]
        corps = CORPS_PAR_TEST["comparaison_k"].format(
            appel=appel,
            nom_test=nom_test,
            nom_stat=nom_stat,
            post_hoc=POST_HOC.get(test, "    # Pas de post-hoc pour ce test"),
        )
    else:
        corps = (
            f"    # Le test « {test} » s'exécute dans la plateforme :\n"
            "    #   from pgi.statistiques.agent import analyser\n"
            "    #   analyse = analyser(df, consigne=...)\n"
            "    print(df.describe(include='all').to_string())\n"
        )

    texte = MODELE_SCRIPT.format(
        date=dt.datetime.now().strftime("%d/%m/%Y à %H:%M"),
        dpi=DPI_PUBLICATION,
        nom_script=chemin.name,
        palette=repr(PALETTE),
        reponse=plan.variable_reponse,
        facteurs=plan.facteurs,
        sujet=plan.identifiant_sujet,
        test=analyse.resultat.nom,
        raison=d.raison,
        corps=corps,
    )
    chemin.write_text(texte, encoding="utf-8")
    chemin.chmod(0o755)
    return chemin


def exporter_tout(
    analyse, prefixe: str = "analyse", dossier: Path | None = None
) -> dict[str, Any]:
    """Produit figures 600 dpi, classeur Excel et script, et renvoie les chemins."""
    from pgi.statistiques import graphiques as G

    figures = G.figures_pour(analyse, dossier, prefixe)
    excel = exporter_excel(analyse, figures=figures)
    script = generer_script(analyse)
    return {
        "figures": figures,
        "excel": excel,
        "script": script,
        "phrase": analyse.phrase_resultats(),
    }
