"""Imagerie endoscopique : classification des lésions du tube digestif."""

from __future__ import annotations

import json
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RACINE / "src"))

import pandas as pd
import streamlit as st

from pgi.config import AVERTISSEMENT, DOSSIER_MODELES, FIGURES
from pgi.utils.theme import appliquer_theme, heros

st.set_page_config(page_title="Imagerie — Plateforme GI", page_icon="🔬",
                   layout="wide")

appliquer_theme("imagerie")

heros(
    surtitre='Vision par ordinateur',
    titre_html='Voyez ce que le modèle voit<span class="pt">.</span>',
    chapeau='Classification de la lésion observée en endoscopie, et carte d’attention Grad-CAM pour vérifier sur quoi le modèle s’appuie réellement.',
    chiffres=[
        ('10 662', 'images'),
        ('23', 'classes'),
        ('18', 'retenues'),
        ('4', 'architectures'),
    ],
)
st.warning(AVERTISSEMENT, icon="⚠️")

onglets = st.tabs(
    ["Prédire sur une image", "Modèles entraînés", "Jeu de données",
     "Lancer un entraînement"]
)

# --------------------------------------------------------------------------
# Prédiction
# --------------------------------------------------------------------------

with onglets[0]:
    modeles = sorted(DOSSIER_MODELES.glob("*_meilleur.pt"))
    if not modeles:
        st.error(
            "Aucun modèle entraîné. Utilisez l'onglet « Lancer un "
            "entraînement », ou exécutez `python entrainer_tout.py`."
        )
    else:
        choix = st.selectbox(
            "Modèle", [m.stem.replace("_meilleur", "") for m in modeles]
        )
        fichier = st.file_uploader(
            "Image endoscopique", type=["jpg", "jpeg", "png", "bmp", "tif"]
        )
        avec_attention = st.checkbox(
            "Calculer la carte d'attention (Grad-CAM)", value=True,
            help="Montre les régions qui ont déterminé la prédiction. "
                 "Indispensable pour repérer une prédiction juste pour une "
                 "mauvaise raison.",
        )

        if fichier is not None:
            from PIL import Image

            image = Image.open(fichier).convert("RGB")
            gauche, droite = st.columns([1, 1])
            gauche.image(image, caption=fichier.name, use_container_width=True)

            with st.spinner("Analyse…"):
                try:
                    from pgi.imagerie import prediction as P

                    modele, classes, config = P.charger_modele(choix)
                    resultat = P.predire(image, modele, classes)
                except Exception as e:
                    st.error(f"Échec : {type(e).__name__} — {e}")
                    st.stop()

            with droite:
                if resultat.fiable:
                    st.success(f"**{resultat.libelle}**")
                else:
                    st.error(f"**{resultat.libelle}** — prédiction peu sûre")
                st.progress(
                    min(1.0, resultat.probabilite),
                    text=f"Probabilité : {resultat.probabilite:.1%}",
                )
                st.dataframe(
                    pd.DataFrame(
                        list(resultat.vers_dict().items()),
                        columns=["Élément", "Valeur"],
                    ),
                    hide_index=True, use_container_width=True,
                )

            st.markdown("**Hypothèses suivantes**")
            from pgi.imagerie.donnees import libelle

            st.dataframe(
                pd.DataFrame(
                    [
                        {"Classe": libelle(c), "Probabilité": f"{p:.1%}"}
                        for c, p in resultat.alternatives
                    ]
                ),
                hide_index=True, use_container_width=True,
            )
            st.info(resultat.message, icon="ℹ️")

            if avec_attention:
                with st.spinner("Carte d'attention…"):
                    try:
                        from pgi.utils.figures import enregistrer

                        figure = P.figure_grad_cam(image, modele, classes)
                        sorties = enregistrer(
                            figure, f"gradcam_{Path(fichier.name).stem}",
                            FIGURES / "imagerie",
                        )
                        st.image(str(sorties["png"]), use_container_width=True)
                        st.download_button(
                            "Télécharger la figure (600 dpi)",
                            Path(sorties["png"]).read_bytes(),
                            Path(sorties["png"]).name,
                        )
                    except Exception as e:
                        st.warning(
                            f"Carte d'attention indisponible : "
                            f"{type(e).__name__} — {e}"
                        )

# --------------------------------------------------------------------------
# Modèles
# --------------------------------------------------------------------------

with onglets[1]:
    comparaison = DOSSIER_MODELES / "comparaison_modeles.json"
    if not comparaison.exists():
        st.info("Aucune comparaison enregistrée.")
    else:
        charge = json.loads(comparaison.read_text(encoding="utf-8"))
        st.success(f"Modèle retenu : **{charge['meilleur']}**")
        st.markdown(f"**Pourquoi.** {charge['justification']}")
        st.dataframe(pd.DataFrame(charge["tableau"]), hide_index=True,
                     use_container_width=True)

        st.markdown("**Figures d'évaluation**")
        dossier = FIGURES / "imagerie"
        noms = {
            "matrice_confusion": "Matrice de confusion",
            "courbes_roc": "Courbes ROC par classe",
            "courbes_apprentissage": "Courbes d'apprentissage",
            "comparaison_architectures": "Performance et coût",
            "calibration": "Calibration de la confiance",
            "repartition_classes": "Répartition des classes",
        }
        for cle, titre in noms.items():
            chemin = dossier / f"{cle}.png"
            if chemin.exists():
                with st.expander(titre):
                    st.image(str(chemin), use_container_width=True)
                    st.download_button(
                        "Télécharger (600 dpi)", chemin.read_bytes(),
                        chemin.name, key=f"dl_{cle}",
                    )

        historiques = sorted(DOSSIER_MODELES.glob("historique_*.csv"))
        if historiques:
            with st.expander("Historiques d'entraînement"):
                for h in historiques:
                    st.markdown(f"**{h.stem.replace('historique_', '')}**")
                    st.dataframe(pd.read_csv(h), hide_index=True,
                                 use_container_width=True)

# --------------------------------------------------------------------------
# Jeu de données
# --------------------------------------------------------------------------

with onglets[2]:
    from pgi.imagerie.donnees import CLASSES_GI, groupe_clinique

    st.markdown(
        """
**HyperKvasir** (Borgli et al., *Scientific Data*, 2020) — 10 662 images
endoscopiques étiquetées, publiées par Simula sous licence CC BY 4.0. Les
classes ci-dessous sont exactement celles du jeu publié : la plateforme n'en
invente aucune.
"""
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Classe": cle,
                    "Libellé": info["fr"],
                    "Segment": info["segment"],
                    "Nature": info["nature"],
                    "Risque néoplasique": info["risque"],
                    "Groupe clinique": groupe_clinique(cle),
                }
                for cle, info in CLASSES_GI.items()
            ]
        ),
        hide_index=True, use_container_width=True, height=440,
    )

    st.markdown(
        """
**Sur le stade du cancer.** Le stade TNM ne se lit pas sur une image
d'endoscopie : il exige l'examen anatomopathologique de la pièce et une
imagerie en coupe pour l'extension ganglionnaire et métastatique. Ce module
classe donc la **lésion observée**, et indique le risque néoplasique associé à
cette classe de lésion d'après la littérature — ce qui est une information
différente, et honnête.
"""
    )

    try:
        from pgi.imagerie import donnees as D

        inventaire = D.inventorier()
        st.markdown("**Images présentes sur cette machine**")
        st.dataframe(inventaire.resume(), hide_index=True,
                     use_container_width=True)
    except FileNotFoundError:
        st.info(
            "Jeu non téléchargé. Utilisez l'onglet « Lancer un entraînement »."
        )

# --------------------------------------------------------------------------
# Entraînement
# --------------------------------------------------------------------------

with onglets[3]:
    from pgi.imagerie import modeles as M

    st.markdown(
        """
L'entraînement complet dure environ vingt minutes par architecture sur un Mac
à puce Apple. Il s'exécute hors de l'interface, pour ne pas bloquer le
navigateur :

```bash
python entrainer_tout.py
```

Pour choisir les architectures, modifiez la liste `ARCHITECTURES` en tête du
fichier.
"""
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Clé": a.cle,
                    "Architecture": a.nom,
                    "Famille": a.famille,
                    "Paramètres (M)": a.parametres_millions,
                    "Remarque": a.note,
                }
                for a in M.CATALOGUE.values()
            ]
        ),
        hide_index=True, use_container_width=True,
    )
    st.markdown(
        """
**Choix du critère.** Le classement se fait sur le **F1 macro**, non sur
l'exactitude. Le jeu est très déséquilibré — de 1148 images pour la meilleure
classe à 6 pour la plus rare — et un modèle qui ignorerait entièrement les
lésions rares afficherait déjà une exactitude élevée. Le F1 macro pèse chaque
classe de la même façon et révèle cet échec.

**Classes écartées.** Les classes de moins de 40 images sont retirées : en
dessous, aucune estimation de performance n'est crédible. Les classes écartées
sont consignées dans `donnees/traite/decoupage_meta.json`.
"""
    )
