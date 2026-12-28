"""Implémentation des tests statistiques, avec tailles d'effet et intervalles.

Chaque fonction renvoie un objet :class:`Resultat` homogène, ce qui permet à
l'agent d'enchaîner les tests sans connaître leur détail.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import stats


# --------------------------------------------------------------------------
# Structure de résultat
# --------------------------------------------------------------------------


@dataclass
class Resultat:
    """Résultat normalisé d'un test statistique."""

    nom: str
    famille: str  # parametrique | non_parametrique | categoriel | regression | survie
    statistique: float | None = None
    nom_statistique: str = ""
    p: float | None = None
    ddl: Any = None
    taille_effet: float | None = None
    nom_taille_effet: str = ""
    interpretation_effet: str = ""
    ic95: tuple[float, float] | None = None
    n: Any = None
    hypotheses: dict[str, Any] = field(default_factory=dict)
    post_hoc: pd.DataFrame | None = None
    descriptif: pd.DataFrame | None = None
    tableau: pd.DataFrame | None = None
    conclusion: str = ""
    avertissements: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def significatif(self) -> bool:
        return self.p is not None and self.p < 0.05

    def ligne_resume(self) -> dict[str, Any]:
        return {
            "Test": self.nom,
            "Famille": self.famille,
            "Statistique": self.nom_statistique,
            "Valeur": _arrondi(self.statistique),
            "ddl": self.ddl,
            "p": _format_p(self.p),
            "Taille d'effet": self.nom_taille_effet,
            "Valeur effet": _arrondi(self.taille_effet),
            "Ampleur": self.interpretation_effet,
            "n": self.n,
            "Significatif (α=0,05)": "oui" if self.significatif else "non",
        }


def _arrondi(x, n: int = 4):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return None
    try:
        return round(float(x), n)
    except (TypeError, ValueError):
        return x


def _format_p(p: float | None) -> str:
    if p is None:
        return "—"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


# --------------------------------------------------------------------------
# Tailles d'effet
# --------------------------------------------------------------------------


def hedges_g(a: np.ndarray, b: np.ndarray) -> float:
    """g de Hedges : d de Cohen corrigé du biais de petit échantillon."""
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    s_pool = math.sqrt(
        ((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2)
    )
    if s_pool == 0:
        return float("nan")
    d = (np.mean(a) - np.mean(b)) / s_pool
    j = 1 - 3 / (4 * (na + nb) - 9)
    return float(d * j)


def cliff_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Delta de Cliff : dominance stochastique, équivalent non paramétrique de d."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diff = np.sign(a[:, None] - b[None, :])
    return float(diff.sum() / (len(a) * len(b)))


def cramer_v(tableau: np.ndarray) -> float:
    chi2 = stats.chi2_contingency(tableau, correction=False)[0]
    n = tableau.sum()
    k = min(tableau.shape) - 1
    if n == 0 or k == 0:
        return float("nan")
    return float(math.sqrt(chi2 / (n * k)))


def eta_carre(groupes: Sequence[np.ndarray]) -> float:
    toutes = np.concatenate(groupes)
    moy_g = toutes.mean()
    sce_inter = sum(len(g) * (g.mean() - moy_g) ** 2 for g in groupes)
    sce_tot = ((toutes - moy_g) ** 2).sum()
    return float(sce_inter / sce_tot) if sce_tot else float("nan")


def omega_carre(groupes: Sequence[np.ndarray]) -> float:
    """ω² : moins biaisé que η² pour estimer l'effet dans la population."""
    k = len(groupes)
    n = sum(len(g) for g in groupes)
    toutes = np.concatenate(groupes)
    moy_g = toutes.mean()
    sce_inter = sum(len(g) * (g.mean() - moy_g) ** 2 for g in groupes)
    sce_intra = sum(((g - g.mean()) ** 2).sum() for g in groupes)
    cm_intra = sce_intra / (n - k) if n > k else float("nan")
    sce_tot = sce_inter + sce_intra
    denom = sce_tot + cm_intra
    if not np.isfinite(denom) or denom == 0:
        return float("nan")
    return float((sce_inter - (k - 1) * cm_intra) / denom)


def epsilon_carre_kw(h: float, n: int, k: int) -> float:
    """ε² pour Kruskal-Wallis."""
    if n - k <= 0:
        return float("nan")
    return float((h - k + 1) / (n - k))


def r_biserial_rang(u: float, n1: int, n2: int) -> float:
    """Corrélation bisériale de rang pour Mann-Whitney."""
    return float(1 - (2 * u) / (n1 * n2))


def ampleur(valeur: float, bareme: str) -> str:
    """Traduit une taille d'effet en mots, selon les seuils d'usage."""
    if valeur is None or not np.isfinite(valeur):
        return "indéterminée"
    v = abs(valeur)
    seuils = {
        "d": [(0.2, "négligeable"), (0.5, "petite"), (0.8, "moyenne")],
        "r": [(0.1, "négligeable"), (0.3, "petite"), (0.5, "moyenne")],
        "eta2": [(0.01, "négligeable"), (0.06, "petite"), (0.14, "moyenne")],
        "delta": [(0.147, "négligeable"), (0.33, "petite"), (0.474, "moyenne")],
        "v": [(0.1, "négligeable"), (0.3, "petite"), (0.5, "moyenne")],
    }.get(bareme, [(0.2, "négligeable"), (0.5, "petite"), (0.8, "moyenne")])
    for seuil, mot in seuils:
        if v < seuil:
            return mot
    return "grande"


# --------------------------------------------------------------------------
# Vérification des hypothèses
# --------------------------------------------------------------------------


def tester_normalite(echantillons: Sequence[np.ndarray]) -> dict[str, Any]:
    """Shapiro-Wilk par groupe, plus asymétrie et aplatissement."""
    details = []
    normal = True
    for i, e in enumerate(echantillons):
        e = np.asarray(e, dtype=float)
        e = e[np.isfinite(e)]
        if len(e) < 3:
            details.append(
                {"groupe": i, "n": len(e), "W": None, "p": None,
                 "verdict": "effectif insuffisant"}
            )
            normal = False
            continue
        if len(e) > 5000:
            st, p = stats.normaltest(e)
            nom = "D'Agostino-Pearson"
        else:
            st, p = stats.shapiro(e)
            nom = "Shapiro-Wilk"
        details.append(
            {
                "groupe": i,
                "test": nom,
                "n": len(e),
                "W": round(float(st), 4),
                "p": round(float(p), 5),
                "asymetrie": round(float(stats.skew(e)), 3),
                "aplatissement": round(float(stats.kurtosis(e)), 3),
                "verdict": "compatible" if p >= 0.05 else "écart significatif",
            }
        )
        if p < 0.05:
            normal = False
    return {"normalite_respectee": normal, "detail": details}


def tester_homoscedasticite(echantillons: Sequence[np.ndarray]) -> dict[str, Any]:
    """Levene centré sur la médiane (robuste à la non-normalité)."""
    propres = [np.asarray(e, dtype=float) for e in echantillons]
    propres = [e[np.isfinite(e)] for e in propres]
    if len(propres) < 2 or any(len(e) < 2 for e in propres):
        return {"homoscedasticite_respectee": False, "raison": "effectifs insuffisants"}
    st, p = stats.levene(*propres, center="median")
    rapport = max(np.var(e, ddof=1) for e in propres) / max(
        1e-12, min(np.var(e, ddof=1) for e in propres)
    )
    return {
        "homoscedasticite_respectee": bool(p >= 0.05),
        "test": "Levene (médiane)",
        "statistique": round(float(st), 4),
        "p": round(float(p), 5),
        "rapport_variances_max_min": round(float(rapport), 2),
    }


def descriptif_par_groupe(
    valeurs: pd.Series, groupes: pd.Series
) -> pd.DataFrame:
    """Tableau descriptif complet, avec IC 95 % de la moyenne."""
    lignes = []
    for nom, sous in valeurs.groupby(groupes, observed=True):
        s = pd.to_numeric(sous, errors="coerce").dropna()
        n = len(s)
        if n == 0:
            continue
        et = float(s.std(ddof=1)) if n > 1 else float("nan")
        esm = et / math.sqrt(n) if n > 1 else float("nan")
        if n > 1 and np.isfinite(esm):
            t = stats.t.ppf(0.975, n - 1)
            ic = (float(s.mean() - t * esm), float(s.mean() + t * esm))
        else:
            ic = (float("nan"), float("nan"))
        lignes.append(
            {
                "Groupe": nom,
                "n": n,
                "Moyenne": round(float(s.mean()), 4),
                "Écart-type": round(et, 4) if np.isfinite(et) else None,
                "ESM": round(esm, 4) if np.isfinite(esm) else None,
                "IC95 bas": round(ic[0], 4) if np.isfinite(ic[0]) else None,
                "IC95 haut": round(ic[1], 4) if np.isfinite(ic[1]) else None,
                "Médiane": round(float(s.median()), 4),
                "Q1": round(float(s.quantile(0.25)), 4),
                "Q3": round(float(s.quantile(0.75)), 4),
                "Min": round(float(s.min()), 4),
                "Max": round(float(s.max()), 4),
                "CV %": round(float(100 * et / s.mean()), 2)
                if s.mean() and np.isfinite(et)
                else None,
            }
        )
    return pd.DataFrame(lignes)


# --------------------------------------------------------------------------
# Deux groupes indépendants
# --------------------------------------------------------------------------


def t_student_welch(a: np.ndarray, b: np.ndarray, egalite_var: bool = False) -> Resultat:
    a = np.asarray(a, float)[np.isfinite(a)]
    b = np.asarray(b, float)[np.isfinite(b)]
    st, p = stats.ttest_ind(a, b, equal_var=egalite_var)
    g = hedges_g(a, b)
    na, nb = len(a), len(b)
    if egalite_var:
        ddl = na + nb - 2
        nom = "Test t de Student (variances égales)"
        s_pool = math.sqrt(
            ((na - 1) * np.var(a, ddof=1) + (nb - 1) * np.var(b, ddof=1)) / ddl
        )
        es = s_pool * math.sqrt(1 / na + 1 / nb)
    else:
        va, vb = np.var(a, ddof=1) / na, np.var(b, ddof=1) / nb
        ddl = (va + vb) ** 2 / (va**2 / (na - 1) + vb**2 / (nb - 1))
        nom = "Test t de Welch (variances inégales)"
        es = math.sqrt(va + vb)
    diff = float(np.mean(a) - np.mean(b))
    tcrit = stats.t.ppf(0.975, ddl)
    ic = (diff - tcrit * es, diff + tcrit * es)
    return Resultat(
        nom=nom,
        famille="parametrique",
        statistique=float(st),
        nom_statistique="t",
        p=float(p),
        ddl=round(float(ddl), 2),
        taille_effet=g,
        nom_taille_effet="g de Hedges",
        interpretation_effet=ampleur(g, "d"),
        ic95=ic,
        n=f"{na} / {nb}",
        details={"difference_moyennes": round(diff, 4)},
    )


def mann_whitney(a: np.ndarray, b: np.ndarray) -> Resultat:
    a = np.asarray(a, float)[np.isfinite(a)]
    b = np.asarray(b, float)[np.isfinite(b)]
    st, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    d = cliff_delta(a, b)
    r = r_biserial_rang(float(st), len(a), len(b))
    return Resultat(
        nom="Test U de Mann-Whitney",
        famille="non_parametrique",
        statistique=float(st),
        nom_statistique="U",
        p=float(p),
        taille_effet=d,
        nom_taille_effet="δ de Cliff",
        interpretation_effet=ampleur(d, "delta"),
        n=f"{len(a)} / {len(b)}",
        details={
            "r_biserial_rang": round(r, 4),
            "mediane_1": round(float(np.median(a)), 4),
            "mediane_2": round(float(np.median(b)), 4),
        },
    )


# --------------------------------------------------------------------------
# Deux mesures appariées
# --------------------------------------------------------------------------


def t_apparie(avant: np.ndarray, apres: np.ndarray) -> Resultat:
    avant = np.asarray(avant, float)
    apres = np.asarray(apres, float)
    masque = np.isfinite(avant) & np.isfinite(apres)
    avant, apres = avant[masque], apres[masque]
    st, p = stats.ttest_rel(avant, apres)
    diff = apres - avant
    n = len(diff)
    dz = float(diff.mean() / diff.std(ddof=1)) if diff.std(ddof=1) else float("nan")
    esm = diff.std(ddof=1) / math.sqrt(n)
    tcrit = stats.t.ppf(0.975, n - 1)
    return Resultat(
        nom="Test t apparié",
        famille="parametrique",
        statistique=float(st),
        nom_statistique="t",
        p=float(p),
        ddl=n - 1,
        taille_effet=dz,
        nom_taille_effet="d_z de Cohen",
        interpretation_effet=ampleur(dz, "d"),
        ic95=(float(diff.mean() - tcrit * esm), float(diff.mean() + tcrit * esm)),
        n=n,
        details={"difference_moyenne": round(float(diff.mean()), 4)},
    )


def wilcoxon_apparie(avant: np.ndarray, apres: np.ndarray) -> Resultat:
    avant = np.asarray(avant, float)
    apres = np.asarray(apres, float)
    masque = np.isfinite(avant) & np.isfinite(apres)
    avant, apres = avant[masque], apres[masque]
    st, p = stats.wilcoxon(avant, apres)
    n = len(avant)
    r = float(abs(stats.norm.ppf(p / 2)) / math.sqrt(n)) if 0 < p < 1 else float("nan")
    return Resultat(
        nom="Test des rangs signés de Wilcoxon",
        famille="non_parametrique",
        statistique=float(st),
        nom_statistique="W",
        p=float(p),
        taille_effet=r,
        nom_taille_effet="r (rangs)",
        interpretation_effet=ampleur(r, "r"),
        n=n,
    )


# --------------------------------------------------------------------------
# Plus de deux groupes indépendants
# --------------------------------------------------------------------------


def anova_un_facteur(groupes: Sequence[np.ndarray], noms: Sequence[str]) -> Resultat:
    gs = [np.asarray(g, float)[np.isfinite(g)] for g in groupes]
    st, p = stats.f_oneway(*gs)
    e2 = eta_carre(gs)
    w2 = omega_carre(gs)
    k = len(gs)
    n = sum(len(g) for g in gs)
    return Resultat(
        nom="ANOVA à un facteur",
        famille="parametrique",
        statistique=float(st),
        nom_statistique="F",
        p=float(p),
        ddl=f"{k - 1} ; {n - k}",
        taille_effet=e2,
        nom_taille_effet="η²",
        interpretation_effet=ampleur(e2, "eta2"),
        n=n,
        details={"omega_carre": round(w2, 4) if np.isfinite(w2) else None,
                 "groupes": list(noms)},
    )


def welch_anova(groupes: Sequence[np.ndarray], noms: Sequence[str]) -> Resultat:
    """ANOVA de Welch : robuste à l'hétéroscédasticité."""
    gs = [np.asarray(g, float)[np.isfinite(g)] for g in groupes]
    k = len(gs)
    n_i = np.array([len(g) for g in gs], float)
    m_i = np.array([g.mean() for g in gs])
    v_i = np.array([g.var(ddof=1) for g in gs])
    w_i = n_i / v_i
    w = w_i.sum()
    m_pond = (w_i * m_i).sum() / w
    num = ((w_i * (m_i - m_pond) ** 2).sum()) / (k - 1)
    lam = (((1 - w_i / w) ** 2) / (n_i - 1)).sum()
    denom = 1 + (2 * (k - 2) / (k**2 - 1)) * lam
    f = num / denom
    ddl2 = (k**2 - 1) / (3 * lam)
    p = float(stats.f.sf(f, k - 1, ddl2))
    e2 = eta_carre(gs)
    return Resultat(
        nom="ANOVA de Welch (variances inégales)",
        famille="parametrique",
        statistique=float(f),
        nom_statistique="F*",
        p=p,
        ddl=f"{k - 1} ; {ddl2:.1f}",
        taille_effet=e2,
        nom_taille_effet="η²",
        interpretation_effet=ampleur(e2, "eta2"),
        n=int(n_i.sum()),
        details={"groupes": list(noms)},
    )


def kruskal_wallis(groupes: Sequence[np.ndarray], noms: Sequence[str]) -> Resultat:
    gs = [np.asarray(g, float)[np.isfinite(g)] for g in groupes]
    st, p = stats.kruskal(*gs)
    n = sum(len(g) for g in gs)
    k = len(gs)
    e2 = epsilon_carre_kw(float(st), n, k)
    return Resultat(
        nom="Test de Kruskal-Wallis",
        famille="non_parametrique",
        statistique=float(st),
        nom_statistique="H",
        p=float(p),
        ddl=k - 1,
        taille_effet=e2,
        nom_taille_effet="ε²",
        interpretation_effet=ampleur(e2, "eta2"),
        n=n,
        details={"groupes": list(noms)},
    )


# --------------------------------------------------------------------------
# Mesures répétées
# --------------------------------------------------------------------------


def friedman(mesures: Sequence[np.ndarray], noms: Sequence[str]) -> Resultat:
    ms = [np.asarray(m, float) for m in mesures]
    st, p = stats.friedmanchisquare(*ms)
    n = len(ms[0])
    k = len(ms)
    w = float(st / (n * (k - 1))) if n and k > 1 else float("nan")
    return Resultat(
        nom="Test de Friedman",
        famille="non_parametrique",
        statistique=float(st),
        nom_statistique="χ²",
        p=float(p),
        ddl=k - 1,
        taille_effet=w,
        nom_taille_effet="W de Kendall",
        interpretation_effet=ampleur(w, "eta2"),
        n=n,
        details={"conditions": list(noms)},
    )


def anova_mesures_repetees(
    donnees: pd.DataFrame, sujet: str, condition: str, valeur: str
) -> Resultat:
    """ANOVA à mesures répétées avec correction de Greenhouse-Geisser."""
    from statsmodels.stats.anova import AnovaRM

    propre = donnees[[sujet, condition, valeur]].dropna()
    res = AnovaRM(propre, depvar=valeur, subject=sujet, within=[condition]).fit()
    tbl = res.anova_table
    f = float(tbl["F Value"].iloc[0])
    p = float(tbl["Pr > F"].iloc[0])
    ddl1 = float(tbl["Num DF"].iloc[0])
    ddl2 = float(tbl["Den DF"].iloc[0])
    eta_p = (f * ddl1) / (f * ddl1 + ddl2)
    return Resultat(
        nom="ANOVA à mesures répétées",
        famille="parametrique",
        statistique=f,
        nom_statistique="F",
        p=p,
        ddl=f"{ddl1:.0f} ; {ddl2:.0f}",
        taille_effet=float(eta_p),
        nom_taille_effet="η²partiel",
        interpretation_effet=ampleur(eta_p, "eta2"),
        n=propre[sujet].nunique(),
        tableau=tbl.reset_index(),
        avertissements=[
            "Sphéricité non vérifiée automatiquement : si k > 2 conditions, "
            "contrôler Mauchly et appliquer Greenhouse-Geisser."
        ],
    )


# --------------------------------------------------------------------------
# Deux facteurs
# --------------------------------------------------------------------------


def anova_deux_facteurs(
    donnees: pd.DataFrame, valeur: str, facteur_a: str, facteur_b: str
) -> Resultat:
    """ANOVA à deux facteurs avec interaction, somme des carrés de type II."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    propre = donnees[[valeur, facteur_a, facteur_b]].dropna().copy()
    propre.columns = ["y", "A", "B"]
    propre["A"] = propre["A"].astype(str)
    propre["B"] = propre["B"].astype(str)
    modele = smf.ols("y ~ C(A) * C(B)", data=propre).fit()
    tbl = sm.stats.anova_lm(modele, typ=2)
    sce_total = tbl["sum_sq"].sum()
    tbl["eta_carre_partiel"] = tbl["sum_sq"] / (
        tbl["sum_sq"] + tbl.loc["Residual", "sum_sq"]
    )
    tbl["eta_carre"] = tbl["sum_sq"] / sce_total
    interaction = tbl.loc["C(A):C(B)"]
    tbl_sortie = tbl.reset_index().rename(
        columns={
            "index": "Source",
            "sum_sq": "Somme des carrés",
            "df": "ddl",
            "F": "F",
            "PR(>F)": "p",
        }
    )
    tbl_sortie["Source"] = tbl_sortie["Source"].replace(
        {"C(A)": facteur_a, "C(B)": facteur_b,
         "C(A):C(B)": f"{facteur_a} × {facteur_b}", "Residual": "Résidu"}
    )
    p_inter = float(interaction["p" if "p" in interaction else "PR(>F)"])
    return Resultat(
        nom="ANOVA à deux facteurs",
        famille="parametrique",
        statistique=float(interaction["F"]),
        nom_statistique="F (interaction)",
        p=p_inter,
        taille_effet=float(interaction["eta_carre_partiel"]),
        nom_taille_effet="η²partiel (interaction)",
        interpretation_effet=ampleur(interaction["eta_carre_partiel"], "eta2"),
        n=len(propre),
        tableau=tbl_sortie,
        details={"r2_modele": round(float(modele.rsquared), 4)},
        conclusion=(
            "L'interaction est significative : interpréter les effets simples, "
            "pas les effets principaux."
            if p_inter < 0.05
            else "Pas d'interaction détectée : les effets principaux sont interprétables."
        ),
    )


# --------------------------------------------------------------------------
# Variables catégorielles
# --------------------------------------------------------------------------


def chi2_ou_fisher(tableau_contingence: pd.DataFrame) -> Resultat:
    obs = tableau_contingence.to_numpy()
    attendu = stats.chi2_contingency(obs, correction=False)[3]
    petit = (attendu < 5).mean()
    avertissements = []
    if obs.shape == (2, 2) and (attendu < 5).any():
        oddsratio, p = stats.fisher_exact(obs)
        v = cramer_v(obs)
        return Resultat(
            nom="Test exact de Fisher",
            famille="categoriel",
            statistique=float(oddsratio),
            nom_statistique="rapport de cotes",
            p=float(p),
            taille_effet=v,
            nom_taille_effet="V de Cramér",
            interpretation_effet=ampleur(v, "v"),
            n=int(obs.sum()),
            tableau=tableau_contingence.reset_index(),
            avertissements=["Effectifs attendus < 5 : test exact appliqué."],
        )
    correction = obs.shape == (2, 2)
    chi2, p, ddl, _ = stats.chi2_contingency(obs, correction=correction)
    v = cramer_v(obs)
    if petit > 0.2:
        avertissements.append(
            f"{petit:.0%} des cases ont un effectif attendu < 5 : "
            "regrouper des modalités ou utiliser un test exact."
        )
    return Resultat(
        nom="Test du χ² d'indépendance"
        + (" (correction de Yates)" if correction else ""),
        famille="categoriel",
        statistique=float(chi2),
        nom_statistique="χ²",
        p=float(p),
        ddl=int(ddl),
        taille_effet=v,
        nom_taille_effet="V de Cramér",
        interpretation_effet=ampleur(v, "v"),
        n=int(obs.sum()),
        tableau=tableau_contingence.reset_index(),
        avertissements=avertissements,
    )


def mcnemar(tableau: pd.DataFrame) -> Resultat:
    """McNemar : données binaires appariées (avant/après chez le même sujet)."""
    from statsmodels.stats.contingency_tables import mcnemar as _mcnemar

    obs = tableau.to_numpy()
    res = _mcnemar(obs, exact=(obs[0, 1] + obs[1, 0]) < 25)
    return Resultat(
        nom="Test de McNemar",
        famille="categoriel",
        statistique=float(res.statistic),
        nom_statistique="χ²",
        p=float(res.pvalue),
        ddl=1,
        n=int(obs.sum()),
        tableau=tableau.reset_index(),
    )


# --------------------------------------------------------------------------
# Corrélation et régression
# --------------------------------------------------------------------------


def correlation(
    x: np.ndarray, y: np.ndarray, methode: str = "auto"
) -> Resultat:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    masque = np.isfinite(x) & np.isfinite(y)
    x, y = x[masque], y[masque]
    n = len(x)
    if methode == "auto":
        norm = tester_normalite([x, y])["normalite_respectee"]
        methode = "pearson" if norm else "spearman"
    if methode == "pearson":
        r, p = stats.pearsonr(x, y)
        nom = "Corrélation de Pearson"
        sym = "r"
    elif methode == "kendall":
        r, p = stats.kendalltau(x, y)
        nom = "Tau de Kendall"
        sym = "τ"
    else:
        r, p = stats.spearmanr(x, y)
        nom = "Corrélation de Spearman"
        sym = "ρ"
    # IC 95 % par transformation z de Fisher
    if n > 3 and abs(r) < 1:
        z = math.atanh(r)
        es = 1 / math.sqrt(n - 3)
        ic = (math.tanh(z - 1.96 * es), math.tanh(z + 1.96 * es))
    else:
        ic = None
    return Resultat(
        nom=nom,
        famille="parametrique" if methode == "pearson" else "non_parametrique",
        statistique=float(r),
        nom_statistique=sym,
        p=float(p),
        ddl=n - 2,
        taille_effet=float(r),
        nom_taille_effet=f"{sym} (= taille d'effet)",
        interpretation_effet=ampleur(r, "r"),
        ic95=ic,
        n=n,
        details={"r_carre": round(float(r**2), 4)},
    )


def regression_lineaire(
    donnees: pd.DataFrame, cible: str, predicteurs: Sequence[str]
) -> Resultat:
    import statsmodels.api as sm

    propre = donnees[[cible, *predicteurs]].dropna()
    X = sm.add_constant(propre[list(predicteurs)].astype(float))
    modele = sm.OLS(propre[cible].astype(float), X).fit()
    coefs = pd.DataFrame(
        {
            "Terme": modele.params.index,
            "Coefficient": modele.params.to_numpy().round(5),
            "Erreur-type": modele.bse.to_numpy().round(5),
            "t": modele.tvalues.to_numpy().round(4),
            "p": [_format_p(v) for v in modele.pvalues],
            "IC95 bas": modele.conf_int()[0].to_numpy().round(5),
            "IC95 haut": modele.conf_int()[1].to_numpy().round(5),
        }
    )
    # Durbin-Watson et facteur d'inflation de la variance
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    from statsmodels.stats.stattools import durbin_watson

    vif = {}
    if len(predicteurs) > 1:
        for i, nom in enumerate(X.columns):
            if nom == "const":
                continue
            vif[nom] = round(float(variance_inflation_factor(X.to_numpy(), i)), 2)
    avert = []
    if any(v > 5 for v in vif.values()):
        avert.append("VIF > 5 : colinéarité entre prédicteurs.")
    return Resultat(
        nom="Régression linéaire multiple (MCO)",
        famille="regression",
        statistique=float(modele.fvalue),
        nom_statistique="F",
        p=float(modele.f_pvalue),
        ddl=f"{int(modele.df_model)} ; {int(modele.df_resid)}",
        taille_effet=float(modele.rsquared),
        nom_taille_effet="R²",
        interpretation_effet=ampleur(math.sqrt(max(0.0, modele.rsquared)), "r"),
        n=int(modele.nobs),
        tableau=coefs,
        avertissements=avert,
        details={
            "r2_ajuste": round(float(modele.rsquared_adj), 4),
            "aic": round(float(modele.aic), 2),
            "durbin_watson": round(float(durbin_watson(modele.resid)), 3),
            "vif": vif,
        },
    )


def regression_logistique(
    donnees: pd.DataFrame, cible: str, predicteurs: Sequence[str]
) -> Resultat:
    import statsmodels.api as sm

    propre = donnees[[cible, *predicteurs]].dropna()
    y = propre[cible]
    if y.dtype == object or str(y.dtype).startswith("str"):
        modalites = sorted(y.unique())
        y = (y == modalites[-1]).astype(int)
    X = sm.add_constant(propre[list(predicteurs)].astype(float))
    modele = sm.Logit(y.astype(int), X).fit(disp=0)
    ic = modele.conf_int()
    coefs = pd.DataFrame(
        {
            "Terme": modele.params.index,
            "Coefficient (log-cotes)": modele.params.to_numpy().round(5),
            "Rapport de cotes": np.exp(modele.params.to_numpy()).round(4),
            "RC IC95 bas": np.exp(ic[0].to_numpy()).round(4),
            "RC IC95 haut": np.exp(ic[1].to_numpy()).round(4),
            "z": modele.tvalues.to_numpy().round(4),
            "p": [_format_p(v) for v in modele.pvalues],
        }
    )
    return Resultat(
        nom="Régression logistique binaire",
        famille="regression",
        statistique=float(modele.llr),
        nom_statistique="χ² du rapport de vraisemblance",
        p=float(modele.llr_pvalue),
        ddl=int(modele.df_model),
        taille_effet=float(modele.prsquared),
        nom_taille_effet="pseudo-R² de McFadden",
        interpretation_effet=ampleur(modele.prsquared, "eta2"),
        n=int(modele.nobs),
        tableau=coefs,
    )


# --------------------------------------------------------------------------
# Dose-réponse
# --------------------------------------------------------------------------


def dose_reponse_4pl(dose: np.ndarray, reponse: np.ndarray) -> Resultat:
    """Ajustement logistique à 4 paramètres : estime la CI50 / CE50 et la pente.

    L'ajustement se fait sur le logarithme de la dose. Sur l'échelle linéaire,
    la CE50 est très mal conditionnée lorsque les doses couvrent plusieurs
    décades, et l'optimiseur converge vers des valeurs aberrantes.
    """
    from scipy.optimize import curve_fit

    dose = np.asarray(dose, float)
    reponse = np.asarray(reponse, float)
    masque = np.isfinite(dose) & np.isfinite(reponse) & (dose > 0)
    dose, reponse = dose[masque], reponse[masque]
    if len(dose) < 4:
        raise ValueError("Au moins quatre points de dose sont nécessaires.")

    log_dose = np.log10(dose)

    def modele_log(x, bas, haut, log_ce50, pente):
        return bas + (haut - bas) / (1 + 10 ** ((log_ce50 - x) * pente))

    # La réponse croît-elle ou décroît-elle avec la dose ?
    croissante = np.corrcoef(log_dose, reponse)[0, 1] >= 0
    bas0 = float(reponse[log_dose <= np.percentile(log_dose, 25)].mean())
    haut0 = float(reponse[log_dose >= np.percentile(log_dose, 75)].mean())
    if not croissante:
        bas0, haut0 = haut0, bas0
    mi_hauteur = (bas0 + haut0) / 2
    # Dose dont la réponse est la plus proche de la mi-hauteur
    log_ce50_0 = float(log_dose[np.argmin(np.abs(reponse - mi_hauteur))])

    etendue = float(reponse.max() - reponse.min()) or 1.0
    # La pente de Hill est positive pour une courbe croissante, négative pour
    # une courbe décroissante : son signe est fixé avant tout recadrage.
    borne_pente = (0.05, 10.0) if croissante else (-10.0, -0.05)
    bornes = (
        [reponse.min() - etendue, reponse.min() - etendue, log_dose.min() - 2,
         borne_pente[0]],
        [reponse.max() + etendue, reponse.max() + etendue, log_dose.max() + 2,
         borne_pente[1]],
    )
    p0 = [bas0, haut0, log_ce50_0, 1.0 if croissante else -1.0]
    p0 = [float(np.clip(v, b, h)) for v, b, h in zip(p0, *bornes)]

    popt, pcov = curve_fit(
        modele_log, log_dose, reponse, p0=p0, bounds=bornes, maxfev=40000
    )
    erreurs = np.sqrt(np.diag(pcov))
    predit = modele_log(log_dose, *popt)
    sce_res = ((reponse - predit) ** 2).sum()
    sce_tot = ((reponse - reponse.mean()) ** 2).sum()
    r2 = 1 - sce_res / sce_tot if sce_tot else float("nan")

    # Retour à l'échelle des doses
    ce50 = float(10 ** popt[2])
    ce50_bas = float(10 ** (popt[2] - 1.96 * erreurs[2]))
    ce50_haut = float(10 ** (popt[2] + 1.96 * erreurs[2]))
    popt = np.array([popt[0], popt[1], ce50, popt[3]])
    erreurs = np.array([erreurs[0], erreurs[1], (ce50_haut - ce50_bas) / 3.92,
                        erreurs[3]])

    noms = ["Asymptote basse", "Asymptote haute", "CE50 / CI50", "Pente de Hill"]
    tbl = pd.DataFrame(
        {
            "Paramètre": noms,
            "Estimation": popt.round(5),
            "Erreur-type": erreurs.round(5),
            "IC95 bas": np.array(
                [popt[0] - 1.96 * erreurs[0], popt[1] - 1.96 * erreurs[1],
                 ce50_bas, popt[3] - 1.96 * erreurs[3]]
            ).round(5),
            "IC95 haut": np.array(
                [popt[0] + 1.96 * erreurs[0], popt[1] + 1.96 * erreurs[1],
                 ce50_haut, popt[3] + 1.96 * erreurs[3]]
            ).round(5),
        }
    )
    return Resultat(
        nom="Ajustement dose-réponse logistique à 4 paramètres",
        famille="regression",
        statistique=float(popt[2]),
        nom_statistique="CE50 / CI50",
        p=None,
        taille_effet=float(r2),
        nom_taille_effet="R²",
        interpretation_effet=ampleur(math.sqrt(max(0.0, r2)), "r"),
        ic95=(ce50_bas, ce50_haut),
        n=len(dose),
        tableau=tbl,
        details={
            "pente_hill": round(float(popt[3]), 4),
            "parametres": dict(zip(noms, popt.round(5).tolist())),
            "sens": "croissante" if croissante else "décroissante",
        },
        conclusion=(
            f"CE50 / CI50 estimée à {ce50:.4g} "
            f"(IC95 : {ce50_bas:.4g} – {ce50_haut:.4g} ; R² = {r2:.3f} ; "
            f"pente de Hill = {popt[3]:.2f})."
        ),
    )


# --------------------------------------------------------------------------
# Survie
# --------------------------------------------------------------------------


def log_rank(
    donnees: pd.DataFrame, duree: str, evenement: str, groupe: str
) -> Resultat:
    from lifelines.statistics import multivariate_logrank_test

    propre = donnees[[duree, evenement, groupe]].dropna()
    res = multivariate_logrank_test(
        propre[duree], propre[groupe], propre[evenement]
    )
    medianes = []
    from lifelines import KaplanMeierFitter

    for nom, sous in propre.groupby(groupe, observed=True):
        km = KaplanMeierFitter().fit(sous[duree], sous[evenement])
        medianes.append(
            {
                "Groupe": nom,
                "n": len(sous),
                "Événements": int(sous[evenement].sum()),
                "Survie médiane": float(km.median_survival_time_),
            }
        )
    return Resultat(
        nom="Test du log-rank (Mantel-Cox)",
        famille="survie",
        statistique=float(res.test_statistic),
        nom_statistique="χ²",
        p=float(res.p_value),
        ddl=int(propre[groupe].nunique() - 1),
        n=len(propre),
        tableau=pd.DataFrame(medianes),
    )


# --------------------------------------------------------------------------
# Comparaisons multiples
# --------------------------------------------------------------------------


def post_hoc_tukey(
    valeurs: pd.Series, groupes: pd.Series
) -> pd.DataFrame:
    from statsmodels.stats.multicomp import pairwise_tukeyhsd

    propre = pd.DataFrame({"y": valeurs, "g": groupes}).dropna()
    res = pairwise_tukeyhsd(propre["y"].astype(float), propre["g"].astype(str))
    tbl = pd.DataFrame(res.summary().data[1:], columns=res.summary().data[0])
    tbl = tbl.rename(
        columns={
            "group1": "Groupe 1",
            "group2": "Groupe 2",
            "meandiff": "Différence",
            "p-adj": "p ajusté",
            "lower": "IC95 bas",
            "upper": "IC95 haut",
            "reject": "Significatif",
        }
    )
    return tbl


def post_hoc_games_howell(
    valeurs: pd.Series, groupes: pd.Series
) -> pd.DataFrame:
    """Games-Howell : comparaisons par paires sans hypothèse d'égalité des variances."""
    propre = pd.DataFrame({"y": pd.to_numeric(valeurs, errors="coerce"),
                           "g": groupes.astype(str)}).dropna()
    lignes = []
    noms = sorted(propre["g"].unique())
    for g1, g2 in itertools.combinations(noms, 2):
        a = propre.loc[propre["g"] == g1, "y"].to_numpy()
        b = propre.loc[propre["g"] == g2, "y"].to_numpy()
        na, nb = len(a), len(b)
        va, vb = a.var(ddof=1), b.var(ddof=1)
        diff = a.mean() - b.mean()
        es = math.sqrt(va / na + vb / nb)
        t = diff / es if es else float("nan")
        ddl = (va / na + vb / nb) ** 2 / (
            (va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)
        )
        p = float(stats.studentized_range.sf(abs(t) * math.sqrt(2), len(noms), ddl))
        q = stats.studentized_range.ppf(0.95, len(noms), ddl) / math.sqrt(2)
        lignes.append(
            {
                "Groupe 1": g1,
                "Groupe 2": g2,
                "Différence": round(float(diff), 4),
                "Erreur-type": round(float(es), 4),
                "t": round(float(t), 4),
                "ddl": round(float(ddl), 1),
                "p ajusté": _format_p(min(1.0, p)),
                "IC95 bas": round(float(diff - q * es), 4),
                "IC95 haut": round(float(diff + q * es), 4),
                "g de Hedges": round(hedges_g(a, b), 4),
                "Significatif": bool(p < 0.05),
            }
        )
    return pd.DataFrame(lignes)


def post_hoc_dunn(
    valeurs: pd.Series, groupes: pd.Series, correction: str = "holm"
) -> pd.DataFrame:
    import scikit_posthocs as sp

    propre = pd.DataFrame({"y": pd.to_numeric(valeurs, errors="coerce"),
                           "g": groupes.astype(str)}).dropna()
    mat = sp.posthoc_dunn(propre, val_col="y", group_col="g", p_adjust=correction)
    lignes = []
    noms = list(mat.columns)
    for g1, g2 in itertools.combinations(noms, 2):
        a = propre.loc[propre["g"] == g1, "y"].to_numpy()
        b = propre.loc[propre["g"] == g2, "y"].to_numpy()
        p = float(mat.loc[g1, g2])
        d = cliff_delta(a, b)
        lignes.append(
            {
                "Groupe 1": g1,
                "Groupe 2": g2,
                "Médiane 1": round(float(np.median(a)), 4),
                "Médiane 2": round(float(np.median(b)), 4),
                "p ajusté": _format_p(p),
                "Correction": correction,
                "δ de Cliff": round(d, 4),
                "Ampleur": ampleur(d, "delta"),
                "Significatif": bool(p < 0.05),
            }
        )
    return pd.DataFrame(lignes)


def corriger_p(valeurs_p: Sequence[float], methode: str = "holm") -> pd.DataFrame:
    """Correction de multiplicité : Holm, Bonferroni ou Benjamini-Hochberg."""
    from statsmodels.stats.multitest import multipletests

    rejet, p_corr, _, _ = multipletests(list(valeurs_p), alpha=0.05, method=methode)
    return pd.DataFrame(
        {
            "p brut": list(valeurs_p),
            "p corrigé": p_corr.round(6),
            "Méthode": methode,
            "Significatif": rejet,
        }
    )


# --------------------------------------------------------------------------
# Puissance
# --------------------------------------------------------------------------


def puissance_deux_groupes(d: float, n1: int, n2: int, alpha: float = 0.05) -> dict:
    """Puissance a posteriori et effectif requis pour une puissance de 0,80."""
    from statsmodels.stats.power import TTestIndPower

    analyse = TTestIndPower()
    if not np.isfinite(d) or d == 0:
        return {"puissance": None, "n_requis_par_groupe": None}
    puissance = float(
        analyse.power(effect_size=abs(d), nobs1=n1, ratio=n2 / n1, alpha=alpha)
    )
    try:
        n_requis = float(
            analyse.solve_power(effect_size=abs(d), power=0.80, alpha=alpha, ratio=1.0)
        )
    except Exception:
        n_requis = float("nan")
    return {
        "puissance_observee": round(puissance, 4),
        "n_requis_par_groupe_pour_0_80": int(math.ceil(n_requis))
        if np.isfinite(n_requis)
        else None,
        "alpha": alpha,
        "taille_effet_utilisee": round(float(d), 4),
    }
