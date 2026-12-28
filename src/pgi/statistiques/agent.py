"""Agent statistique : lit les données, décide du test, le justifie, l'exécute.

Deux modes d'emploi :

* l'utilisateur sait quel test il veut  -> il le nomme dans la consigne,
  l'agent vérifie que les conditions sont réunies et prévient si elles ne le
  sont pas ;
* l'utilisateur ne sait pas            -> l'agent déduit le plan expérimental
  des données, teste les hypothèses, puis choisit.

L'agent écrit toujours la raison de son choix, afin que la décision soit
contestable par l'utilisateur.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd

from pgi.statistiques import tests as T

TypeVariable = Literal["numerique", "categorielle", "binaire", "identifiant", "date"]


# --------------------------------------------------------------------------
# Lecture de la consigne
# --------------------------------------------------------------------------


def _sans_accents(texte: str) -> str:
    return "".join(
        c
        for c in unicodedata.normalize("NFD", texte.lower())
        if unicodedata.category(c) != "Mn"
    )


#: Tests que l'utilisateur peut réclamer explicitement, par mots-clés.
TESTS_NOMMES: dict[str, tuple[str, ...]] = {
    "t_student": ("test t", "student", "t test", "t de student"),
    "t_welch": ("welch",),
    "t_apparie": ("t apparie", "t paire", "apparie", "paired t"),
    "mann_whitney": ("mann", "whitney", "wilcoxon rang somme", "u de mann"),
    "wilcoxon": ("wilcoxon signe", "rangs signes", "wilcoxon apparie"),
    "anova": ("anova", "analyse de variance", "anova un facteur"),
    "anova_deux": ("anova deux", "two way", "deux facteurs", "bifactorielle"),
    "anova_rm": ("mesures repetees", "repeated measures", "anova rm"),
    "kruskal": ("kruskal", "wallis"),
    "friedman": ("friedman",),
    "chi2": ("chi2", "chi carre", "khi deux", "khi-deux", "chi-deux", "independance"),
    "fisher": ("fisher",),
    "mcnemar": ("mcnemar",),
    "pearson": ("pearson",),
    "spearman": ("spearman",),
    "kendall": ("kendall",),
    "correlation": ("correlation", "correler", "lien entre"),
    "regression_lineaire": ("regression lineaire", "moindres carres", "ols", "mco"),
    "regression_logistique": ("regression logistique", "logit", "odds ratio",
                              "rapport de cotes"),
    "dose_reponse": ("dose reponse", "ci50", "ce50", "ic50", "ec50", "hill",
                     "courbe dose"),
    "survie": ("survie", "log rank", "logrank", "kaplan", "mantel"),
}

MOTS_APPARIEMENT = (
    "apparie", "appariees", "avant apres", "avant/apres", "meme sujet",
    "memes sujets", "mesures repetees", "intra sujet", "intra-sujet",
    "pre post", "pre/post", "meme animal", "memes animaux", "crossover",
)

MOTS_NON_PARAM = ("non parametrique", "non-parametrique", "rangs", "distribution libre")
MOTS_PARAM = ("parametrique", "normalite supposee")


def lire_consigne(consigne: str | None) -> dict[str, Any]:
    """Extrait du texte libre ce qui contraint le choix du test."""
    if not consigne:
        return {"test_demande": None, "apparie": None, "famille_imposee": None,
                "texte": ""}
    t = _sans_accents(consigne)
    demande = None
    for cle, motifs in TESTS_NOMMES.items():
        if any(m in t for m in motifs):
            demande = cle
            break
    apparie = True if any(m in t for m in MOTS_APPARIEMENT) else None
    famille = None
    if any(m in t for m in MOTS_NON_PARAM):
        famille = "non_parametrique"
    elif any(m in t for m in MOTS_PARAM):
        famille = "parametrique"
    return {
        "test_demande": demande,
        "apparie": apparie,
        "famille_imposee": famille,
        "texte": consigne.strip(),
    }


# --------------------------------------------------------------------------
# Lecture des données
# --------------------------------------------------------------------------


#: Préfixes de noms de colonnes qui désignent une variable explicative
#: (dose, concentration, temps) et non une mesure de réponse.
PREFIXES_EXPLICATIFS = (
    "dose", "concentration", "conc_", "conc ", "posologie", "temps", "time",
    "jour", "semaine", "heure", "duree", "age", "poids_initial",
)


def est_explicative(nom_colonne: str) -> bool:
    """Vrai si le nom désigne une dose, une concentration ou un temps."""
    n = _sans_accents(str(nom_colonne)).strip()
    return n.startswith(PREFIXES_EXPLICATIFS) or n in ("t", "j", "h")


def colonne_dose(df: pd.DataFrame) -> str | None:
    """Repère la colonne de dose ou de concentration d'un tableau."""
    for c in df.columns:
        n = _sans_accents(str(c))
        if n.startswith(("dose", "concentration", "conc")):
            return c
    return None


def typer_colonnes(df: pd.DataFrame) -> dict[str, TypeVariable]:
    """Devine le rôle de chaque colonne."""
    types: dict[str, TypeVariable] = {}
    n = len(df)
    for col in df.columns:
        s = df[col].dropna()
        nom = _sans_accents(str(col))
        if s.empty:
            types[col] = "categorielle"
            continue
        if pd.api.types.is_datetime64_any_dtype(s):
            types[col] = "date"
            continue
        numerique = pd.api.types.is_numeric_dtype(s)
        nunique = s.nunique()
        if any(k in nom for k in ("id", "sujet", "animal", "rat", "souris",
                                  "patient", "echantillon", "cage")) and (
            nunique > 0.3 * n or not numerique
        ):
            types[col] = "identifiant"
            continue
        if nunique == 2:
            types[col] = "binaire"
            continue
        if numerique:
            # Peu de modalités entières = facteur codé numériquement
            if nunique <= 6 and float(s.dropna().mod(1).abs().max() or 0) == 0:
                types[col] = "categorielle"
            else:
                types[col] = "numerique"
            continue
        types[col] = "categorielle"
    return types


@dataclass
class PlanExperimental:
    """Ce que l'agent croit comprendre des données."""

    variable_reponse: str | None = None
    facteurs: list[str] = field(default_factory=list)
    identifiant_sujet: str | None = None
    covariables: list[str] = field(default_factory=list)
    nb_niveaux: int = 0
    apparie: bool = False
    type_reponse: TypeVariable = "numerique"
    justification: list[str] = field(default_factory=list)


def deduire_plan(
    df: pd.DataFrame,
    reponse: str | None = None,
    facteurs: Sequence[str] | None = None,
    sujet: str | None = None,
    consigne: dict[str, Any] | None = None,
) -> PlanExperimental:
    """Déduit le plan expérimental, en respectant ce que l'utilisateur a fixé."""
    types = typer_colonnes(df)
    plan = PlanExperimental()
    consigne = consigne or {}

    # Variable réponse
    if reponse and reponse in df.columns:
        plan.variable_reponse = reponse
        plan.justification.append(f"Variable réponse imposée : « {reponse} ».")
    else:
        candidates = [c for c, t in types.items() if t == "numerique"]
        # Une dose, une concentration ou un temps est une variable explicative,
        # jamais la réponse : les écarter tant qu'il reste autre chose.
        non_explicatives = [c for c in candidates if not est_explicative(c)]
        if non_explicatives:
            candidates = non_explicatives
        if candidates:
            # À défaut d'autre critère, la plus dispersée est le plus souvent
            # la mesure d'intérêt.
            variances = {
                c: float(pd.to_numeric(df[c], errors="coerce").std(ddof=1) or 0)
                for c in candidates
            }
            plan.variable_reponse = max(variances, key=variances.get)
            plan.justification.append(
                f"Variable réponse déduite : « {plan.variable_reponse} »"
                + (
                    ", les colonnes de dose ou de temps étant traitées comme "
                    "explicatives."
                    if non_explicatives and len(non_explicatives) < len(
                        [c for c, t in types.items() if t == "numerique"])
                    else ", seule ou principale colonne quantitative continue."
                )
            )
        else:
            binaires = [c for c, t in types.items() if t == "binaire"]
            if binaires:
                plan.variable_reponse = binaires[-1]
                plan.type_reponse = "binaire"
                plan.justification.append(
                    f"Aucune variable continue : réponse binaire « {binaires[-1]} »."
                )
    if plan.variable_reponse:
        plan.type_reponse = types.get(plan.variable_reponse, "numerique")

    # Identifiant de sujet
    if sujet and sujet in df.columns:
        plan.identifiant_sujet = sujet
    else:
        ids = [c for c, t in types.items() if t == "identifiant"]
        if ids:
            plan.identifiant_sujet = ids[0]
            plan.justification.append(
                f"Colonne « {ids[0]} » lue comme identifiant de sujet."
            )

    # Facteurs
    if facteurs:
        plan.facteurs = [f for f in facteurs if f in df.columns]
        plan.justification.append(
            "Facteurs imposés : " + ", ".join(f"« {f} »" for f in plan.facteurs) + "."
        )
    else:
        exclus = {plan.variable_reponse, plan.identifiant_sujet}
        cands = [
            c
            for c, t in types.items()
            if c not in exclus and t in ("categorielle", "binaire")
        ]
        # On garde les facteurs à effectifs exploitables
        cands = [c for c in cands if 2 <= df[c].nunique() <= 12]
        plan.facteurs = cands[:2]
        if plan.facteurs:
            plan.justification.append(
                "Facteurs déduits : "
                + ", ".join(f"« {f} » ({df[f].nunique()} niveaux)" for f in plan.facteurs)
                + "."
            )

    if plan.facteurs:
        plan.nb_niveaux = int(df[plan.facteurs[0]].nunique())

    # Appariement
    if consigne.get("apparie") is not None:
        plan.apparie = bool(consigne["apparie"])
        plan.justification.append("Appariement indiqué dans la consigne.")
    elif plan.identifiant_sujet and plan.facteurs:
        occurrences = df.groupby(plan.identifiant_sujet, observed=True)[
            plan.facteurs[0]
        ].nunique()
        if len(occurrences) and float(occurrences.mean()) > 1.5:
            plan.apparie = True
            plan.justification.append(
                f"Chaque « {plan.identifiant_sujet} » apparaît dans plusieurs "
                f"niveaux de « {plan.facteurs[0]} » : plan à mesures répétées."
            )

    plan.covariables = [
        c
        for c, t in types.items()
        if t == "numerique"
        and c != plan.variable_reponse
        and c not in plan.facteurs
    ]
    return plan


# --------------------------------------------------------------------------
# Décision
# --------------------------------------------------------------------------


@dataclass
class Decision:
    test: str
    raison: str
    plan: PlanExperimental
    hypotheses: dict[str, Any] = field(default_factory=dict)
    alternatives_ecartees: list[str] = field(default_factory=list)
    avertissements: list[str] = field(default_factory=list)


def _groupes(df: pd.DataFrame, reponse: str, facteur: str):
    sous = df[[reponse, facteur]].dropna()
    noms = list(pd.unique(sous[facteur]))
    gs = [
        pd.to_numeric(sous.loc[sous[facteur] == n, reponse], errors="coerce")
        .dropna()
        .to_numpy()
        for n in noms
    ]
    return noms, gs


def decider(
    df: pd.DataFrame,
    consigne: str | None = None,
    reponse: str | None = None,
    facteurs: Sequence[str] | None = None,
    sujet: str | None = None,
) -> Decision:
    """Choisit le test. Le cœur de l'agent."""
    lu = lire_consigne(consigne)
    plan = deduire_plan(df, reponse, facteurs, sujet, lu)
    avert: list[str] = []
    ecartees: list[str] = []

    if not plan.variable_reponse:
        return Decision(
            test="aucun",
            raison="Aucune variable réponse exploitable n'a été trouvée.",
            plan=plan,
            avertissements=["Le tableau ne contient ni colonne quantitative "
                            "ni colonne binaire utilisable."],
        )

    rep = plan.variable_reponse
    fac = plan.facteurs[0] if plan.facteurs else None

    # --- Cas 1 : test explicitement demandé -----------------------------
    if lu["test_demande"]:
        demande = lu["test_demande"]
        raison = f"Test demandé explicitement dans la consigne : {demande}."
        # On vérifie quand même les conditions
        if demande in ("t_student", "t_welch", "anova") and fac:
            _, gs = _groupes(df, rep, fac)
            norm = T.tester_normalite(gs)
            homo = T.tester_homoscedasticite(gs)
            if not norm["normalite_respectee"]:
                avert.append(
                    "Normalité rejetée (Shapiro-Wilk p < 0,05) : le test "
                    "paramétrique demandé reste exécuté, mais un test de rangs "
                    "serait plus sûr."
                )
            if demande == "t_student" and not homo.get("homoscedasticite_respectee"):
                avert.append(
                    "Variances inégales (Levene p < 0,05) : la correction de "
                    "Welch est préférable au t de Student."
                )
            return Decision(demande, raison, plan,
                            {"normalite": norm, "homoscedasticite": homo},
                            avertissements=avert)
        return Decision(demande, raison, plan, avertissements=avert)

    # --- Cas 2 : réponse binaire ----------------------------------------
    if plan.type_reponse == "binaire":
        if plan.covariables:
            return Decision(
                "regression_logistique",
                f"Réponse binaire « {rep} » et {len(plan.covariables)} "
                "variable(s) quantitative(s) explicative(s) : régression "
                "logistique, qui donne les rapports de cotes.",
                plan,
                alternatives_ecartees=["χ² (écarté : perd l'information continue "
                                       "des prédicteurs)"],
            )
        if fac:
            test = "mcnemar" if plan.apparie else "chi2"
            return Decision(
                test,
                f"Deux variables catégorielles ({rep}, {fac})"
                + (" sur les mêmes sujets : McNemar."
                   if plan.apparie else " indépendantes : χ² d'indépendance."),
                plan,
            )

    # --- Cas 3 : pas de facteur, que du quantitatif ---------------------
    if not fac:
        if len(plan.covariables) == 1:
            return Decision(
                "correlation",
                f"Deux variables quantitatives (« {rep} » et "
                f"« {plan.covariables[0]} ») sans facteur de groupe : "
                "corrélation, avec choix Pearson/Spearman selon la normalité.",
                plan,
            )
        if len(plan.covariables) > 1:
            return Decision(
                "regression_lineaire",
                f"Une réponse quantitative et {len(plan.covariables)} "
                "prédicteurs quantitatifs : régression linéaire multiple.",
                plan,
            )
        return Decision(
            "aucun",
            "Une seule variable quantitative et aucun facteur : rien à comparer. "
            "Seules des statistiques descriptives sont produites.",
            plan,
        )

    # --- Cas 4 : comparaison de groupes ---------------------------------
    noms, gs = _groupes(df, rep, fac)
    k = len(gs)
    effectifs = [len(g) for g in gs]
    norm = T.tester_normalite(gs)
    homo = T.tester_homoscedasticite(gs)
    hypotheses = {"normalite": norm, "homoscedasticite": homo,
                  "effectifs": dict(zip(map(str, noms), effectifs))}

    petit_echantillon = min(effectifs) < 8 if effectifs else True
    if petit_echantillon:
        avert.append(
            f"Effectif minimal de {min(effectifs)} : la normalité ne peut pas être "
            "établie de façon fiable, un test de rangs est privilégié par prudence."
        )

    famille_imposee = lu["famille_imposee"]
    utiliser_param = norm["normalite_respectee"] and not petit_echantillon
    motif_famille = ""
    if famille_imposee == "parametrique":
        utiliser_param = True
        motif_famille = "famille paramétrique imposée par la consigne"
        if not norm["normalite_respectee"]:
            avert.append(
                "Famille paramétrique imposée alors que la normalité est rejetée : "
                "le résultat doit être interprété avec prudence."
            )
    elif famille_imposee == "non_parametrique":
        utiliser_param = False
        motif_famille = "famille non paramétrique imposée par la consigne"

    # Deux facteurs croisés
    if len(plan.facteurs) == 2 and not plan.apparie:
        niveaux2 = df[plan.facteurs[1]].nunique()
        if 2 <= niveaux2 <= 6:
            return Decision(
                "anova_deux",
                f"Deux facteurs croisés (« {plan.facteurs[0]} » × "
                f"« {plan.facteurs[1]} ») : ANOVA à deux facteurs, qui teste "
                "l'interaction en plus des effets principaux.",
                plan,
                hypotheses,
                alternatives_ecartees=[
                    "ANOVA à un facteur (écarté : ignorerait l'interaction)"
                ],
                avertissements=avert,
            )

    if k == 2:
        if plan.apparie:
            test = "t_apparie" if utiliser_param else "wilcoxon"
            raison = (
                f"Deux conditions mesurées sur les mêmes « "
                f"{plan.identifiant_sujet or 'sujets'} » : comparaison appariée. "
                + (
                    "Normalité des différences acceptable : test t apparié."
                    if utiliser_param
                    else "Normalité non acquise : test des rangs signés de Wilcoxon."
                )
            )
            ecartees = ["Test t indépendant (écarté : ignorerait l'appariement, "
                        "ce qui gonfle la variance résiduelle)"]
        elif utiliser_param:
            test = "t_student" if homo.get("homoscedasticite_respectee") else "t_welch"
            raison = (
                f"Deux groupes indépendants ({effectifs[0]} vs {effectifs[1]}), "
                "normalité compatible (Shapiro-Wilk p ≥ 0,05). "
                + (
                    "Variances homogènes (Levene p ≥ 0,05) : test t de Student."
                    if homo.get("homoscedasticite_respectee")
                    else f"Variances inégales (rapport "
                         f"{homo.get('rapport_variances_max_min')}) : correction de Welch."
                )
            )
            ecartees = ["Mann-Whitney (écarté : moins puissant quand la "
                        "normalité tient)"]
        else:
            test = "mann_whitney"
            if motif_famille:
                raison = (
                    f"Deux groupes indépendants, {motif_famille} : "
                    "test U de Mann-Whitney."
                )
            else:
                raison = (
                    f"Deux groupes indépendants mais normalité rejetée ou effectif "
                    f"faible (n minimal = {min(effectifs)}) : test U de Mann-Whitney."
                )
            ecartees = ["Test t (écarté : hypothèse de normalité non vérifiée)"]
        return Decision(test, raison, plan, hypotheses, ecartees, avert)

    # k > 2
    if plan.apparie:
        test = "anova_rm" if utiliser_param else "friedman"
        raison = (
            f"{k} conditions sur les mêmes sujets. "
            + (
                "Normalité acceptable : ANOVA à mesures répétées."
                if utiliser_param
                else "Normalité non acquise : test de Friedman."
            )
        )
        ecartees = ["ANOVA à un facteur (écarté : les mesures ne sont pas "
                    "indépendantes)"]
        return Decision(test, raison, plan, hypotheses, ecartees, avert)

    if utiliser_param:
        if homo.get("homoscedasticite_respectee"):
            test, suite = "anova", "ANOVA à un facteur, suivie de Tukey HSD."
        else:
            test, suite = (
                "welch_anova",
                f"variances inégales (rapport {homo.get('rapport_variances_max_min')}) : "
                "ANOVA de Welch, suivie de Games-Howell.",
            )
        raison = f"{k} groupes indépendants, normalité compatible : {suite}"
        ecartees = ["Kruskal-Wallis (écarté : moins puissant ici)",
                    "Tests t multiples (écartés : inflation du risque α)"]
    else:
        test = "kruskal"
        if motif_famille:
            raison = (
                f"{k} groupes indépendants, {motif_famille} : Kruskal-Wallis, "
                "suivi de Dunn avec correction de Holm."
            )
        else:
            raison = (
                f"{k} groupes indépendants, normalité rejetée ou effectifs faibles "
                f"(n minimal = {min(effectifs)}) : Kruskal-Wallis, suivi de Dunn "
                "avec correction de Holm."
            )
        ecartees = ["ANOVA (écartée : normalité non vérifiée)"]
    return Decision(test, raison, plan, hypotheses, ecartees, avert)


# --------------------------------------------------------------------------
# Exécution
# --------------------------------------------------------------------------


def executer(df: pd.DataFrame, decision: Decision) -> T.Resultat:
    """Lance le test choisi et y attache descriptif, post-hoc et puissance."""
    plan = decision.plan
    rep = plan.variable_reponse
    fac = plan.facteurs[0] if plan.facteurs else None
    t = decision.test

    if t == "aucun":
        res = T.Resultat(nom="Aucun test applicable", famille="descriptif")
        if rep and fac:
            res.descriptif = T.descriptif_par_groupe(df[rep], df[fac])
        res.conclusion = decision.raison
        return res

    if t in ("correlation", "pearson", "spearman", "kendall"):
        autre = plan.covariables[0] if plan.covariables else None
        if autre is None:
            raise ValueError("Corrélation demandée sans seconde variable quantitative.")
        methode = {"pearson": "pearson", "spearman": "spearman",
                   "kendall": "kendall"}.get(t, "auto")
        res = T.correlation(df[rep], df[autre], methode)
        res.details["variables"] = [rep, autre]
        return res

    if t == "regression_lineaire":
        return T.regression_lineaire(df, rep, plan.covariables)

    if t == "regression_logistique":
        return T.regression_logistique(df, rep, plan.covariables)

    if t == "dose_reponse":
        dose = colonne_dose(df) or (plan.covariables[0] if plan.covariables else None)
        if dose is None:
            raise ValueError(
                "Aucune colonne de dose ou de concentration n'a été trouvée."
            )
        if dose == rep:
            # Garde-fou : ajuster la dose contre elle-même donnerait un R² de 1
            # sans aucun sens biologique.
            autres = [
                c
                for c in df.columns
                if c != dose and pd.api.types.is_numeric_dtype(df[c])
            ]
            if not autres:
                raise ValueError(
                    "La colonne de dose est la seule variable quantitative : "
                    "il manque la colonne de réponse."
                )
            rep = autres[0]
            plan.variable_reponse = rep
        res = T.dose_reponse_4pl(df[dose], df[rep])
        res.details["variables"] = [dose, rep]
        return res

    if t == "survie":
        duree = next((c for c in df.columns
                      if _sans_accents(str(c)).startswith(("duree", "temps", "jour",
                                                           "time"))), None)
        evt = next((c for c in df.columns
                    if _sans_accents(str(c)).startswith(("evenement", "event",
                                                         "deces", "statut"))), None)
        return T.log_rank(df, duree, evt, fac)

    if t in ("chi2", "fisher"):
        autre = plan.facteurs[0] if plan.facteurs else plan.covariables[0]
        tc = pd.crosstab(df[rep], df[autre])
        return T.chi2_ou_fisher(tc)

    if t == "mcnemar":
        autre = plan.facteurs[0]
        tc = pd.crosstab(df[rep], df[autre])
        return T.mcnemar(tc)

    if t == "anova_deux":
        res = T.anova_deux_facteurs(df, rep, plan.facteurs[0], plan.facteurs[1])
        res.descriptif = T.descriptif_par_groupe(
            df[rep], df[plan.facteurs[0]].astype(str) + " / "
            + df[plan.facteurs[1]].astype(str)
        )
        return res

    if t == "anova_rm":
        res = T.anova_mesures_repetees(df, plan.identifiant_sujet, fac, rep)
        res.descriptif = T.descriptif_par_groupe(df[rep], df[fac])
        return res

    noms, gs = _groupes(df, rep, fac)

    if t == "t_student":
        res = T.t_student_welch(gs[0], gs[1], egalite_var=True)
    elif t == "t_welch":
        res = T.t_student_welch(gs[0], gs[1], egalite_var=False)
    elif t == "mann_whitney":
        res = T.mann_whitney(gs[0], gs[1])
    elif t == "t_apparie":
        pivot = df.pivot_table(index=plan.identifiant_sujet, columns=fac,
                               values=rep, observed=True).dropna()
        res = T.t_apparie(pivot.iloc[:, 0], pivot.iloc[:, 1])
    elif t == "wilcoxon":
        pivot = df.pivot_table(index=plan.identifiant_sujet, columns=fac,
                               values=rep, observed=True).dropna()
        res = T.wilcoxon_apparie(pivot.iloc[:, 0], pivot.iloc[:, 1])
    elif t == "anova":
        res = T.anova_un_facteur(gs, noms)
        res.post_hoc = T.post_hoc_tukey(df[rep], df[fac])
    elif t == "welch_anova":
        res = T.welch_anova(gs, noms)
        res.post_hoc = T.post_hoc_games_howell(df[rep], df[fac])
    elif t == "kruskal":
        res = T.kruskal_wallis(gs, noms)
        res.post_hoc = T.post_hoc_dunn(df[rep], df[fac])
    elif t == "friedman":
        pivot = df.pivot_table(index=plan.identifiant_sujet, columns=fac,
                              values=rep, observed=True).dropna()
        res = T.friedman([pivot[c].to_numpy() for c in pivot.columns],
                         list(pivot.columns))
        res.post_hoc = T.post_hoc_dunn(df[rep], df[fac], correction="holm")
    else:
        raise ValueError(f"Test inconnu : {t}")

    res.descriptif = T.descriptif_par_groupe(df[rep], df[fac])
    res.hypotheses = decision.hypotheses
    res.avertissements.extend(decision.avertissements)

    # Puissance pour les comparaisons à deux groupes
    if len(gs) == 2 and res.taille_effet is not None:
        d = res.taille_effet
        if res.nom_taille_effet.startswith("δ"):
            d = 2 * d / np.sqrt(1 - d**2) if abs(d) < 1 else np.nan
        res.details["puissance"] = T.puissance_deux_groupes(d, len(gs[0]), len(gs[1]))

    return res


# --------------------------------------------------------------------------
# Enchaînement complet
# --------------------------------------------------------------------------


@dataclass
class Analyse:
    decision: Decision
    resultat: T.Resultat
    donnees: pd.DataFrame

    def phrase_resultats(self) -> str:
        """Rédige la phrase de résultats au format attendu dans un article."""
        r = self.resultat
        if r.p is None:
            return r.conclusion or r.nom
        # Le mot dépend de ce qui est testé : on ne compare pas des moyennes
        # dans une corrélation, ni une « différence » dans une régression.
        if r.nom.startswith(("Corrélation", "Tau")):
            objet = "association" if r.significatif else "association non significative"
            libelle = (
                f"association significative" if r.significatif
                else "pas d'association significative"
            )
        elif r.famille == "regression":
            libelle = (
                "modèle globalement significatif" if r.significatif
                else "modèle non significatif"
            )
        elif r.famille == "categoriel":
            libelle = (
                "association significative entre les deux variables"
                if r.significatif
                else "pas d'association significative"
            )
        elif r.famille == "survie":
            libelle = (
                "différence significative entre les courbes de survie"
                if r.significatif
                else "pas de différence entre les courbes de survie"
            )
        else:
            libelle = (
                "différence significative" if r.significatif
                else "pas de différence significative"
            )
        stat = f"{r.nom_statistique} = {r.statistique:.3f}" if r.statistique else ""
        ddl = f"({r.ddl})" if r.ddl not in (None, "") else ""
        effet = (
            f", {r.nom_taille_effet} = {r.taille_effet:.3f} ({r.interpretation_effet})"
            if r.taille_effet is not None and np.isfinite(r.taille_effet)
            else ""
        )
        return (
            f"{r.nom} : {libelle} "
            f"({stat}{ddl}, p = {T._format_p(r.p)}{effet} ; n = {r.n})."
        )


def analyser(
    df: pd.DataFrame,
    consigne: str | None = None,
    reponse: str | None = None,
    facteurs: Sequence[str] | None = None,
    sujet: str | None = None,
) -> Analyse:
    """Point d'entrée unique : des données et une phrase, un résultat complet."""
    decision = decider(df, consigne, reponse, facteurs, sujet)
    resultat = executer(df, decision)
    if not resultat.conclusion:
        resultat.conclusion = decision.raison
    return Analyse(decision=decision, resultat=resultat, donnees=df)
