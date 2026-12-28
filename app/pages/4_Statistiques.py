"""Module statistique : l'agent choisit le test, le justifie, l'exécute."""

from __future__ import annotations

import io
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RACINE / "src"))

import numpy as np
import pandas as pd
import streamlit as st

from pgi.statistiques import graphiques as G
from pgi.statistiques import rapport as R
from pgi.statistiques.agent import analyser, decider, typer_colonnes
from pgi.utils.theme import appliquer_theme, heros

st.set_page_config(page_title="Statistiques — Plateforme GI", page_icon="📊",
                   layout="wide")

appliquer_theme("statistiques")

heros(
    surtitre='Agent de décision',
    titre_html='Le bon test<span class="pt">,</span> et pourquoi<span class="pt2">.</span>',
    chapeau='Si vous savez quel test appliquer, nommez-le : l’agent vérifiera que ses conditions sont réunies. Sinon, il déduit le plan expérimental, choisit, et justifie son choix.',
    chiffres=[
        ('19', 'tests'),
        ('3', 'post-hoc'),
        ('600', 'dpi'),
        ('3', 'formats'),
    ],
)


# --------------------------------------------------------------------------
# Jeux de démonstration
# --------------------------------------------------------------------------


def jeu_demonstration(nom: str) -> pd.DataFrame:
    rng = np.random.default_rng(20261227)
    if nom == "Colite : deux groupes":
        n = 14
        return pd.DataFrame(
            {
                "groupe": ["Témoin"] * n + ["Colite DSS"] * n,
                "TNF_alpha_pg_mL": np.r_[
                    rng.normal(12, 3, n), rng.normal(64, 14, n)
                ].round(2),
                "calprotectine_ug_g": np.r_[
                    rng.normal(21, 6, n), rng.normal(295, 70, n)
                ].round(1),
                "albumine_g_L": np.r_[
                    rng.normal(35, 2, n), rng.normal(27, 3, n)
                ].round(1),
            }
        )
    if nom == "Dose-réponse : quatre groupes":
        lignes = []
        for groupe, moyenne in [
            ("Témoin", 100), ("Mésalazine 25", 118),
            ("Mésalazine 50", 142), ("Mésalazine 100", 157),
        ]:
            for _ in range(13):
                lignes.append({"traitement": groupe,
                               "activite_SOD_U_mg": rng.normal(moyenne, 11)})
        return pd.DataFrame(lignes).round(2)
    if nom == "Mesures répétées : pH gastrique":
        sujets = [f"rat{i:02d}" for i in range(12)]
        base = rng.normal(3.9, 0.4, 12)
        return pd.DataFrame(
            {
                "rat": sujets * 3,
                "temps": ["Avant"] * 12 + ["H+2"] * 12 + ["H+6"] * 12,
                "ph_gastrique": np.r_[
                    base, base + 1.9 + rng.normal(0, 0.3, 12),
                    base + 2.6 + rng.normal(0, 0.35, 12),
                ].round(2),
            }
        )
    if nom == "Courbe dose-réponse (CI50)":
        dose = np.repeat([0.01, 0.1, 1, 10, 100, 1000], 5)
        return pd.DataFrame(
            {
                "dose_uM": dose,
                "inhibition_COX2_pct": (
                    5 + 90 / (1 + (dose / 12) ** -1.3) + rng.normal(0, 4, 30)
                ).round(2),
            }
        )
    if nom == "Deux facteurs : traitement × segment":
        lignes = []
        for traitement in ("Témoin", "Infliximab"):
            for segment in ("Iléon", "Côlon", "Rectum"):
                base = 60 if traitement == "Témoin" else 28
                effet = {"Iléon": 0, "Côlon": 14, "Rectum": 5}[segment]
                if traitement == "Infliximab" and segment == "Côlon":
                    effet -= 11  # interaction
                for _ in range(10):
                    lignes.append(
                        {
                            "traitement": traitement,
                            "segment": segment,
                            "score_histologique": rng.normal(base + effet, 7),
                        }
                    )
        return pd.DataFrame(lignes).round(2)
    # Catégoriel
    return pd.DataFrame(
        {
            "statut_Hpylori": ["positif"] * 48 + ["négatif"] * 52,
            "metaplasie_intestinale": ["oui"] * 29 + ["non"] * 19
            + ["oui"] * 11 + ["non"] * 41,
        }
    )


DEMONSTRATIONS = [
    "Colite : deux groupes",
    "Dose-réponse : quatre groupes",
    "Mesures répétées : pH gastrique",
    "Courbe dose-réponse (CI50)",
    "Deux facteurs : traitement × segment",
    "Catégoriel : H. pylori et métaplasie",
]


# --------------------------------------------------------------------------
# Entrée des données
# --------------------------------------------------------------------------

st.subheader("1 · Données")
onglet_fichier, onglet_demo, onglet_colle = st.tabs(
    ["Fichier", "Jeu de démonstration", "Coller un tableau"]
)

donnees = None

with onglet_fichier:
    fichier = st.file_uploader(
        "Fichier CSV, TSV ou Excel", type=["csv", "tsv", "txt", "xlsx", "xls"]
    )
    if fichier is not None:
        try:
            if fichier.name.lower().endswith((".xlsx", ".xls")):
                donnees = pd.read_excel(fichier)
            else:
                contenu = fichier.getvalue().decode("utf-8", errors="replace")
                for separateur in (",", ";", "\t"):
                    essai = pd.read_csv(io.StringIO(contenu), sep=separateur)
                    if essai.shape[1] > 1:
                        donnees = essai
                        break
                if donnees is None:
                    donnees = pd.read_csv(io.StringIO(contenu))
        except Exception as e:
            st.error(f"Lecture impossible : {type(e).__name__} — {e}")

with onglet_demo:
    choix = st.selectbox("Jeu", DEMONSTRATIONS)
    if st.button("Charger ce jeu", type="secondary"):
        st.session_state["donnees_demo"] = jeu_demonstration(choix)
    if "donnees_demo" in st.session_state and donnees is None:
        donnees = st.session_state["donnees_demo"]

with onglet_colle:
    texte = st.text_area(
        "Collez un tableau (séparateur virgule, point-virgule ou tabulation)",
        height=150, placeholder="groupe,TNF_alpha_pg_mL\nTémoin,12.4\nColite,58.1",
    )
    if texte.strip():
        for separateur in (",", ";", "\t"):
            try:
                essai = pd.read_csv(io.StringIO(texte), sep=separateur)
                if essai.shape[1] > 1:
                    donnees = essai
                    break
            except Exception:
                continue

if donnees is None:
    st.info("Chargez des données pour commencer.")
    st.stop()

st.dataframe(donnees.head(14), use_container_width=True, hide_index=True)
colonne_a, colonne_b, colonne_c = st.columns(3)
colonne_a.metric("Lignes", len(donnees))
colonne_b.metric("Colonnes", donnees.shape[1])
colonne_c.metric("Valeurs manquantes", int(donnees.isna().sum().sum()))

with st.expander("Comment l'agent lit vos colonnes"):
    types = typer_colonnes(donnees)
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Colonne": c,
                    "Rôle déduit": t,
                    "Modalités distinctes": int(donnees[c].nunique()),
                    "Exemple": str(donnees[c].dropna().iloc[0])[:40]
                    if donnees[c].notna().any() else "—",
                }
                for c, t in types.items()
            ]
        ),
        hide_index=True, use_container_width=True,
    )

# --------------------------------------------------------------------------
# Consigne
# --------------------------------------------------------------------------

st.subheader("2 · Ce que vous cherchez")
consigne = st.text_input(
    "Consigne (facultative)",
    placeholder="Ex. « compare le TNF entre les groupes », « test non "
                "paramétrique », « ANOVA », « courbe dose-réponse CI50 »…",
)

with st.expander("Préciser les colonnes (facultatif)"):
    c1, c2, c3 = st.columns(3)
    reponse = c1.selectbox("Variable réponse", ["(déduire)"] + list(donnees.columns))
    facteurs = c2.multiselect("Facteur(s)", list(donnees.columns))
    sujet = c3.selectbox("Identifiant de sujet", ["(déduire)"]
                         + list(donnees.columns))

reponse = None if reponse == "(déduire)" else reponse
sujet = None if sujet == "(déduire)" else sujet
facteurs = facteurs or None

# --------------------------------------------------------------------------
# Analyse
# --------------------------------------------------------------------------

if st.button("Analyser", type="primary", use_container_width=True):
    with st.spinner("Lecture du plan, vérification des hypothèses, test…"):
        try:
            analyse = analyser(donnees, consigne or None, reponse, facteurs, sujet)
        except Exception as e:
            st.error(f"L'analyse a échoué : {type(e).__name__} — {e}")
            st.stop()
    st.session_state["analyse"] = analyse

if "analyse" not in st.session_state:
    st.stop()

analyse = st.session_state["analyse"]
resultat = analyse.resultat
decision = analyse.decision

st.subheader("3 · Décision de l'agent")
st.success(f"**{resultat.nom}**")
st.markdown(f"**Pourquoi ce test.** {decision.raison}")

if decision.plan.justification:
    with st.expander("Comment le plan expérimental a été déduit"):
        for ligne in decision.plan.justification:
            st.markdown(f"- {ligne}")

if decision.alternatives_ecartees:
    with st.expander("Tests écartés"):
        for alternative in decision.alternatives_ecartees:
            st.markdown(f"- {alternative}")

for alerte in resultat.avertissements:
    st.warning(alerte, icon="⚠️")

# Hypothèses
hypotheses = resultat.hypotheses or decision.hypotheses
if hypotheses:
    st.subheader("4 · Conditions d'application")
    g, d = st.columns(2)
    normalite = hypotheses.get("normalite", {})
    if normalite.get("detail"):
        with g:
            st.markdown("**Normalité**")
            st.dataframe(pd.DataFrame(normalite["detail"]), hide_index=True,
                         use_container_width=True)
    homo = hypotheses.get("homoscedasticite", {})
    if homo:
        with d:
            st.markdown("**Homoscédasticité**")
            st.dataframe(
                pd.DataFrame([{k: v for k, v in homo.items()}]).T.rename(
                    columns={0: "Valeur"}
                ),
                use_container_width=True,
            )

# Résultat
st.subheader("5 · Résultat")
m1, m2, m3, m4 = st.columns(4)
m1.metric(resultat.nom_statistique or "Statistique",
          f"{resultat.statistique:.4g}" if resultat.statistique is not None else "—")
m2.metric("Valeur p", R.T._format_p(resultat.p))
m3.metric(resultat.nom_taille_effet or "Taille d'effet",
          f"{resultat.taille_effet:.4g}"
          if resultat.taille_effet is not None
          and np.isfinite(resultat.taille_effet) else "—")
m4.metric("Effectif", str(resultat.n))

st.info(analyse.phrase_resultats(), icon="📝")

if resultat.ic95:
    st.caption(
        f"Intervalle de confiance à 95 % : "
        f"[{resultat.ic95[0]:.4f} ; {resultat.ic95[1]:.4f}]"
    )

if resultat.details.get("puissance"):
    with st.expander("Puissance statistique"):
        st.json(resultat.details["puissance"])

if resultat.descriptif is not None and not resultat.descriptif.empty:
    st.markdown("**Statistiques descriptives**")
    st.dataframe(resultat.descriptif, hide_index=True, use_container_width=True)

if resultat.post_hoc is not None and not resultat.post_hoc.empty:
    st.markdown("**Comparaisons par paires**")
    st.dataframe(resultat.post_hoc, hide_index=True, use_container_width=True)

if resultat.tableau is not None and not resultat.tableau.empty:
    st.markdown("**Table du modèle**")
    st.dataframe(resultat.tableau, hide_index=True, use_container_width=True)

# Figures et exports
st.subheader("6 · Figures et exports")
if st.button("Produire les figures 600 dpi, le classeur Excel et le script",
             type="primary"):
    with st.spinner("Production des sorties…"):
        try:
            sorties = R.exporter_tout(analyse, prefixe="analyse")
            st.session_state["sorties"] = sorties
        except Exception as e:
            st.error(f"Export impossible : {type(e).__name__} — {e}")

if "sorties" in st.session_state:
    sorties = st.session_state["sorties"]
    for nom, formats in sorties["figures"].items():
        if "png" in formats and Path(formats["png"]).exists():
            st.image(str(formats["png"]), caption=f"{nom} — 600 dpi")
            c1, c2, c3 = st.columns(3)
            for colonne, extension in zip((c1, c2, c3), ("png", "svg", "pdf")):
                if extension in formats:
                    chemin = Path(formats[extension])
                    colonne.download_button(
                        f"Télécharger {extension.upper()}",
                        chemin.read_bytes(), chemin.name,
                        key=f"{nom}_{extension}",
                        use_container_width=True,
                    )
    g, d = st.columns(2)
    excel = Path(sorties["excel"])
    g.download_button(
        "Classeur Excel complet", excel.read_bytes(), excel.name,
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary", use_container_width=True,
    )
    script = Path(sorties["script"])
    d.download_button(
        "Script Python reproductible", script.read_bytes(), script.name,
        mime="text/x-python", use_container_width=True,
    )
    with st.expander("Aperçu du script"):
        st.code(script.read_text(encoding="utf-8")[:4000], language="python")
