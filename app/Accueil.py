"""Page d'accueil de la plateforme GI."""

from __future__ import annotations

import json
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))

import pandas as pd
import streamlit as st

from pgi.config import (
    AVERTISSEMENT,
    FICHIER_COMPARAISON,
    DOSSIER_MODELES,
    TUBE_DIGESTIF,
    peripherique_torch,
)
from pgi.utils.theme import appliquer_theme, bande, barre_action, carte, heros

st.set_page_config(
    page_title="Plateforme GI — recherche sur le tube digestif",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

appliquer_theme("accueil")

# --------------------------------------------------------------------------
# Héros
# --------------------------------------------------------------------------

heros(
    surtitre="Physiologie · Immunologie · Biochimie",
    titre_html=(
        'Analysez<span class="pt">.</span> Simulez<span class="pt2">.</span><br>'
        'Décidez<span class="pt">.</span>'
    ),
    chapeau=(
        "Une plateforme de recherche préclinique entièrement consacrée au tube "
        "digestif : imagerie endoscopique, pharmacologie, interactions "
        "moléculaires et statistiques — sur de vraies données et de vrais "
        "modèles, jamais sur des chiffres inventés."
    ),
    chiffres=[
        ("10 662", "images réelles"),
        ("27", "cibles moléculaires"),
        ("19", "tests statistiques"),
        ("6", "segments digestifs"),
    ],
    raccourcis=[
        ("🔬", "Classer une lésion"),
        ("💊", "Simuler une réponse"),
        ("🧬", "Amarrer une molécule"),
        ("📊", "Analyser des données"),
    ],
    fleche=True,
)

barre_action(
    "Par où commencer ?",
    "Choisissez un module dans la barre de gauche. Chacun fonctionne seul : "
    "aucun ne dépend des résultats d'un autre.",
)

st.warning(AVERTISSEMENT, icon="⚠️")

# --------------------------------------------------------------------------
# Modules
# --------------------------------------------------------------------------

st.markdown("## Les quatre modules")

COULEURS = {
    "imagerie": ("#2dd4bf", "#22d3ee"),
    "pharmacologie": ("#22d3ee", "#a78bfa"),
    "moleculaire": ("#a78bfa", "#ec4899"),
    "statistiques": ("#fb923c", "#ec4899"),
}

g, d = st.columns(2, gap="medium")
with g:
    carte(
        "🔬",
        "Imagerie endoscopique",
        "Classification de la lésion observée sur image d'endoscopie, "
        "comparaison de plusieurs architectures entraînées sur HyperKvasir, "
        "et carte d'attention Grad-CAM pour vérifier où le modèle regarde "
        "vraiment.",
        "10 662 images · 23 classes",
        COULEURS["imagerie"],
    )
with d:
    carte(
        "💊",
        "Pharmacologie",
        "Simulation de la réponse d'un sujet décrit par ses marqueurs "
        "immunologiques et biochimiques, avec transposition entre souris, rat "
        "et humain par allométrie. API REST incluse.",
        "8 médicaments · 8 atteintes",
        COULEURS["pharmacologie"],
    )

g, d = st.columns(2, gap="medium")
with g:
    carte(
        "🧬",
        "Interactions moléculaires",
        "Épitopes linéaires et conformationnels, détection de poche et docking "
        "sur les cibles exprimées dans la muqueuse digestive, à partir des "
        "bases publiques interrogées en direct.",
        "UniProt · PDB · ChEMBL",
        COULEURS["moleculaire"],
    )
with d:
    carte(
        "📊",
        "Statistiques",
        "L'agent déduit le plan expérimental, vérifie les hypothèses, choisit "
        "le test et justifie son choix. Figures à 600 dpi, classeur Excel et "
        "script reproductible.",
        "19 tests · post-hoc · corrections",
        COULEURS["statistiques"],
    )

# --------------------------------------------------------------------------
# État du système
# --------------------------------------------------------------------------

st.markdown("## État du système")

modeles = (
    sorted(DOSSIER_MODELES.glob("*_meilleur.pt"))
    if DOSSIER_MODELES.exists()
    else []
)
comparaison = FICHIER_COMPARAISON
choisi = "—"
if comparaison.exists():
    try:
        choisi = json.loads(comparaison.read_text(encoding="utf-8")).get(
            "meilleur", "—"
        )
    except Exception:
        pass

c1, c2, c3, c4 = st.columns(4)
c1.metric("Calcul", peripherique_torch().upper())
c2.metric("Modèles entraînés", len(modeles))
c3.metric("Modèle retenu", choisi)
c4.metric("Cibles moléculaires", 27)

if not modeles:
    st.info(
        "Aucun modèle d'imagerie n'est encore entraîné. Rendez-vous sur la "
        "page **Imagerie**, onglet « Lancer un entraînement », ou lancez "
        "`python entrainer_tout.py` dans un terminal.",
        icon="ℹ️",
    )

# --------------------------------------------------------------------------
# Portée
# --------------------------------------------------------------------------

st.markdown("## Portée scientifique")
st.caption(
    "La plateforme ne traite que le tube digestif, et seulement sous l'angle "
    "de la physiologie, de l'immunologie et de la biochimie. Cette restriction "
    "est tenue par le code, pas seulement affichée."
)

st.dataframe(
    pd.DataFrame(
        [
            {
                "Segment": info["nom"],
                "Épithélium": info["epithelium"],
                "pH luminal": info["ph_lumiere"],
                "Atteintes couvertes": ", ".join(info["pathologies"]),
            }
            for info in TUBE_DIGESTIF.values()
        ]
    ),
    hide_index=True,
    use_container_width=True,
)

# --------------------------------------------------------------------------
# Sources
# --------------------------------------------------------------------------

st.markdown("## D'où viennent les données")

st.dataframe(
    pd.DataFrame(
        [
            {"Source": "HyperKvasir",
             "Contenu": "10 662 images endoscopiques étiquetées",
             "Licence": "CC BY 4.0"},
            {"Source": "UniProt",
             "Contenu": "Séquences, topologie, annotations",
             "Licence": "CC BY 4.0"},
            {"Source": "RCSB PDB", "Contenu": "Structures expérimentales",
             "Licence": "domaine public"},
            {"Source": "AlphaFold DB", "Contenu": "Structures prédites",
             "Licence": "CC BY 4.0"},
            {"Source": "ChEMBL", "Contenu": "Bioactivités mesurées",
             "Licence": "CC BY-SA 3.0"},
            {"Source": "PubChem", "Contenu": "Propriétés physico-chimiques",
             "Licence": "domaine public"},
        ]
    ),
    hide_index=True,
    use_container_width=True,
)

bande(
    "Deux choses dites franchement",
    "<p><strong>Le stade TNM ne se lit pas sur une image d'endoscopie.</strong> "
    "Il exige l'examen anatomopathologique de la pièce et une imagerie en coupe "
    "pour l'extension ganglionnaire et métastatique. Le module d'imagerie "
    "classe donc la <strong>lésion observée</strong> et indique le risque "
    "néoplasique associé à cette classe d'après la littérature — information "
    "différente d'un stade, et honnête.</p>"
    "<p style='margin-top:.85rem'><strong>Le modèle pharmacologique est "
    "mécanistique</strong>, non appris sur des données de patients. Ses "
    "paramètres sont des valeurs de population transposées par allométrie : il "
    "sert à concevoir une expérience et à hiérarchiser des hypothèses, pas à "
    "prédire la réponse d'un individu.</p>"
    "<p style='margin-top:.85rem;opacity:.8'>Citez les sources ci-dessus dans "
    "toute publication qui découle de la plateforme.</p>",
)
