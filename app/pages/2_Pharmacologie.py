"""Pharmacologie : réponse d'un sujet décrit par ses marqueurs."""

from __future__ import annotations

import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RACINE / "src"))

import numpy as np
import pandas as pd
import streamlit as st

from pgi.config import FIGURES, PALETTE
from pgi.pharmaco.modele import (
    MALADIES,
    MEDICAMENTS,
    Posologie,
    Sujet,
    simuler,
)
from pgi.pharmaco.physiologie import ESPECES, dose_equivalente_humaine
from pgi.utils.figures import enregistrer
from pgi.utils.theme import appliquer_theme, heros

st.set_page_config(page_title="Pharmacologie — Plateforme GI", page_icon="💊",
                   layout="wide")

appliquer_theme("pharmacologie")

heros(
    surtitre='Modèle PK/PD mécanistique',
    titre_html='Un sujet<span class="pt">,</span> ses marqueurs<span class="pt2">,</span> sa réponse<span class="pt">.</span>',
    chapeau='Décrivez un sujet par ses marqueurs immunologiques et biochimiques : la plateforme simule sa cinétique et son effet, et transpose entre souris, rat et humain.',
    chiffres=[
        ('8', 'médicaments'),
        ('8', 'atteintes'),
        ('3', 'espèces'),
        ('10', 'marqueurs'),
    ],
)
st.warning(
    "Modèle **mécanistique** de recherche préclinique, non appris sur des "
    "données de patients. Les paramètres sont des valeurs de population "
    "transposées par allométrie : ils ne décrivent aucun individu réel et "
    "n'ont aucune valeur clinique.",
    icon="⚠️",
)

onglets = st.tabs(
    ["Simulation", "Comparaison entre espèces", "Exploration de dose",
     "Médicaments et atteintes"]
)

# --------------------------------------------------------------------------
# Sujet, dans la barre latérale
# --------------------------------------------------------------------------

with st.sidebar:
    st.header("Le sujet")
    espece = st.selectbox(
        "Espèce", list(ESPECES),
        format_func=lambda c: ESPECES[c].nom.split(" (")[0],
    )
    masse = st.number_input(
        "Masse (kg)", min_value=0.005, max_value=200.0,
        value=float(ESPECES[espece].masse_kg), step=0.01, format="%.3f",
    )
    maladie = st.selectbox(
        "Atteinte du tube digestif", list(MALADIES),
        format_func=lambda c: MALADIES[c]["nom"],
    )

    st.subheader("Marqueurs mesurés")
    st.caption(
        "Laissez à zéro ce que vous n'avez pas mesuré : la valeur sera déduite "
        "de l'atteinte déclarée."
    )
    reference = ESPECES[espece].reference_marqueurs
    empreinte = MALADIES[maladie]["empreinte"]

    marqueurs: dict[str, float] = {}
    LIBELLES = {
        "TNF_alpha_pg_mL": "TNF-α (pg/mL)",
        "IL6_pg_mL": "IL-6 (pg/mL)",
        "IL10_pg_mL": "IL-10 (pg/mL)",
        "CRP_mg_L": "Protéine C réactive (mg/L)",
        "calprotectine_ug_g": "Calprotectine fécale (µg/g)",
        "albumine_g_L": "Albumine (g/L)",
        "MPO_U_g": "Myéloperoxydase (U/g)",
        "MDA_nmol_mg": "Malondialdéhyde (nmol/mg)",
        "glutathion_nmol_mg": "Glutathion réduit (nmol/mg)",
        "SOD_U_mg": "Superoxyde dismutase (U/mg)",
    }
    with st.expander("Marqueurs immunologiques", expanded=True):
        for cle in ("TNF_alpha_pg_mL", "IL6_pg_mL", "IL10_pg_mL",
                    "CRP_mg_L", "calprotectine_ug_g"):
            attendu = reference.get(cle, 0) * empreinte.get(cle, 1.0)
            valeur = st.number_input(
                LIBELLES[cle], min_value=0.0, value=0.0, step=0.1,
                key=f"m_{cle}",
                help=f"Valeur attendue pour cette atteinte : {attendu:.1f}",
            )
            if valeur > 0:
                marqueurs[cle] = valeur
    with st.expander("Marqueurs biochimiques"):
        for cle in ("albumine_g_L", "MPO_U_g", "MDA_nmol_mg",
                    "glutathion_nmol_mg", "SOD_U_mg"):
            attendu = reference.get(cle, 0) * empreinte.get(cle, 1.0)
            valeur = st.number_input(
                LIBELLES[cle], min_value=0.0, value=0.0, step=0.1,
                key=f"b_{cle}",
                help=f"Valeur attendue pour cette atteinte : {attendu:.1f}",
            )
            if valeur > 0:
                marqueurs[cle] = valeur

    st.subheader("Facteurs modifiants")
    anticorps = st.checkbox(
        "Anticorps anti-médicament",
        help="Immunisation : multiplie la clairance des anticorps par 2 à 3.",
    )
    inducteur = st.checkbox("Inducteur enzymatique associé")
    inhibiteur = st.checkbox("Inhibiteur enzymatique associé")

sujet = Sujet(
    espece=espece, masse_kg=masse, maladie=maladie, marqueurs=marqueurs,
    anticorps_anti_medicament=anticorps, inducteur_cyp=inducteur,
    inhibiteur_cyp=inhibiteur,
)
etat = sujet.etat_inflammatoire()

# --------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------

with onglets[0]:
    st.subheader("État du sujet")
    c1, c2, c3, c4 = st.columns(4)
    charge = etat["charge_inflammatoire_mesuree"]
    c1.metric("Charge inflammatoire", f"{charge:.2f}",
              delta=f"{charge - etat['charge_attendue_pour_la_maladie']:+.2f} "
                    "vs attendue")
    c2.metric("Albumine", f"{etat['albumine_g_L']} g/L",
              delta="hypoalbuminémie" if etat["hypoalbuminemie"] else "normale",
              delta_color="inverse" if etat["hypoalbuminemie"] else "normal")
    c3.metric("Marqueurs fournis", len(marqueurs))
    c4.metric("Masse", f"{masse:.3f} kg")

    if etat["desaccord_etiquette_mesure"]:
        st.error(etat["commentaire"], icon="⚠️")
    else:
        st.success(etat["commentaire"], icon="✅")

    if etat["rapports_aux_valeurs_de_reference"]:
        st.caption("Rapport de chaque marqueur à la valeur de référence :")
        st.dataframe(
            pd.DataFrame(
                [
                    {"Marqueur": LIBELLES.get(k, k), "Rapport": f"× {v}"}
                    for k, v in etat["rapports_aux_valeurs_de_reference"].items()
                ]
            ),
            hide_index=True, use_container_width=True,
        )

    st.divider()
    st.subheader("Posologie")
    g, d, e = st.columns(3)
    medicament = g.selectbox(
        "Médicament", list(MEDICAMENTS),
        format_func=lambda c: f"{MEDICAMENTS[c].nom} — {MEDICAMENTS[c].classe}",
    )
    m = MEDICAMENTS[medicament]
    voie_defaut = "intraveineuse" if m.modalite == "anticorps" else "orale"
    voies = ["orale", "intraveineuse", "sous_cutanee", "intraperitoneale"]
    voie = d.selectbox("Voie", voies, index=voies.index(voie_defaut))
    dose = e.number_input("Dose (mg/kg)", min_value=0.001, max_value=500.0,
                          value=5.0, step=0.5)
    g2, d2 = st.columns(2)
    nombre = g2.number_input("Nombre d'administrations", 1, 60, 1)
    intervalle = d2.number_input("Intervalle (h)", 1.0, 1000.0, 24.0, step=1.0)

    st.caption(f"**{m.nom}** — cible {m.cible}, marqueur suivi "
               f"{LIBELLES.get(m.marqueur_cible, m.marqueur_cible)}.")
    if m.note:
        st.info(m.note, icon="🔬")

    if st.button("Simuler", type="primary", use_container_width=True):
        with st.spinner("Intégration du modèle…"):
            try:
                resultat = simuler(
                    medicament, sujet,
                    Posologie(dose_mg_kg=dose, voie=voie,
                              intervalle_h=intervalle, nombre_doses=int(nombre)),
                )
                st.session_state["simulation"] = resultat
            except Exception as ex:
                st.error(f"Échec : {type(ex).__name__} — {ex}")

    if "simulation" in st.session_state:
        r = st.session_state["simulation"]
        st.divider()
        st.subheader("Résultat")
        st.info(r["interpretation"], icon="📝")

        indicateurs = r["indicateurs"]
        colonnes = st.columns(4)
        for colonne, cle in zip(
            colonnes,
            ["Cmax (mg/L)", "ASC 0-fin (mg·h/L)", "Demi-vie terminale (h)",
             "Variation maximale du marqueur (%)"],
        ):
            colonne.metric(cle, indicateurs[cle])

        parametres = r["parametres"]
        if parametres["facteurs_de_modulation"]:
            st.markdown("**Modulation de la clairance par l'état du sujet**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Facteur": k.replace("_", " "), "Multiplicateur": v}
                        for k, v in parametres["facteurs_de_modulation"].items()
                    ]
                    + [{"Facteur": "**Total**",
                        "Multiplicateur": parametres["facteur_total"]}]
                ),
                hide_index=True, use_container_width=True,
            )

        # Figure
        import matplotlib.pyplot as plt

        profil = r["profil"]
        figure, axes = plt.subplots(2, 1, figsize=(8.2, 5.0), sharex=True)
        axes[0].plot(profil["temps_h"], profil["concentration_mg_L"],
                     color=PALETTE[0], lw=1.4)
        axes[0].set_ylabel("Concentration plasmatique (mg/L)")
        axes[0].set_title(
            f"{r['medicament'].nom} — {dose} mg/kg par voie {voie}, "
            f"{ESPECES[espece].nom.split(' (')[0].lower()} de {masse:.3f} kg"
        )
        axes[0].axhline(r["medicament"].ce50, color="#b23a55", ls="--", lw=0.9)
        axes[0].annotate(
            f"CE50 = {r['medicament'].ce50} mg/L",
            (profil["temps_h"].iloc[-1], r["medicament"].ce50),
            xytext=(-6, 5), textcoords="offset points", ha="right",
            fontsize=7, color="#b23a55",
        )
        axes[1].plot(profil["temps_h"], profil["marqueur"], color=PALETTE[1],
                     lw=1.4)
        axes[1].axhline(r["valeur_initiale"], color="#888888", ls="--", lw=0.9)
        axes[1].set_ylabel(LIBELLES.get(r["marqueur_cible"],
                                        r["marqueur_cible"]))
        axes[1].set_xlabel("Temps (heures)")
        figure.tight_layout()
        sorties = enregistrer(figure, f"pk_pd_{medicament}_{espece}",
                              FIGURES / "pharmaco")
        st.image(str(sorties["png"]), use_container_width=True)
        st.download_button(
            "Télécharger la figure (600 dpi)",
            Path(sorties["png"]).read_bytes(), Path(sorties["png"]).name,
        )

        with st.expander("Tous les indicateurs"):
            st.dataframe(
                pd.DataFrame(list(indicateurs.items()),
                             columns=["Indicateur", "Valeur"]),
                hide_index=True, use_container_width=True,
            )
        with st.expander("Profil complet"):
            st.dataframe(profil, hide_index=True, use_container_width=True,
                         height=320)
            st.download_button(
                "Télécharger le profil (CSV)",
                profil.to_csv(index=False).encode("utf-8"),
                f"profil_{medicament}_{espece}.csv", mime="text/csv",
            )
        st.warning(r["avertissement"], icon="⚠️")

# --------------------------------------------------------------------------
# Comparaison entre espèces
# --------------------------------------------------------------------------

with onglets[1]:
    st.markdown(
        """
Transpose une même dose d'une espèce à l'autre par allométrie : la clairance
varie comme la masse à la puissance 0,75, les volumes comme la masse à la
puissance 1.

**Limite.** L'allométrie décrit correctement l'élimination hépatique et rénale
des petites molécules. Elle décrit mal les anticorps monoclonaux, dont
l'élimination dépend du recyclage par le récepteur FcRn, ainsi que toute
molécule à élimination saturable.
"""
    )
    g, d = st.columns(2)
    med_comp = g.selectbox("Médicament", list(MEDICAMENTS),
                           format_func=lambda c: MEDICAMENTS[c].nom,
                           key="comp_med")
    dose_comp = d.number_input("Dose (mg/kg)", 0.001, 500.0, 5.0, step=0.5,
                               key="comp_dose")
    voie_comp = st.selectbox("Voie", ["intraveineuse", "orale", "sous_cutanee"],
                             key="comp_voie")

    if st.button("Comparer", type="primary", key="btn_comp"):
        lignes = []
        for cle in ("souris", "rat", "humain"):
            s = Sujet(espece=cle, maladie=maladie, marqueurs=marqueurs)
            rr = simuler(med_comp, s,
                         Posologie(dose_mg_kg=dose_comp, voie=voie_comp))
            lignes.append(
                {
                    "Espèce": ESPECES[cle].nom.split(" (")[0],
                    "Masse (kg)": s.masse_kg,
                    "Dose totale (mg)": round(dose_comp * s.masse_kg, 4),
                    "Cmax (mg/L)": rr["indicateurs"]["Cmax (mg/L)"],
                    "ASC (mg·h/L)": rr["indicateurs"]["ASC 0-fin (mg·h/L)"],
                    "Demi-vie (h)": rr["indicateurs"]["Demi-vie terminale (h)"],
                    "Effet maximal (%)": rr["indicateurs"][
                        "Effet maximal atteint (%)"],
                    "Variation du marqueur (%)": rr["indicateurs"][
                        "Variation maximale du marqueur (%)"],
                }
            )
        st.dataframe(pd.DataFrame(lignes), hide_index=True,
                     use_container_width=True)

        st.markdown("**Dose équivalente humaine**")
        equivalence = dose_equivalente_humaine(dose_comp, "rat")
        st.dataframe(
            pd.DataFrame(list(equivalence.items()), columns=["Élément", "Valeur"]),
            hide_index=True, use_container_width=True,
        )

# --------------------------------------------------------------------------
# Exploration de dose
# --------------------------------------------------------------------------

with onglets[2]:
    st.markdown(
        "Balaye une gamme de doses sur le sujet décrit dans la barre latérale, "
        "et trace l'exposition et l'effet obtenus."
    )
    g, d, e = st.columns(3)
    med_dose = g.selectbox("Médicament", list(MEDICAMENTS),
                           format_func=lambda c: MEDICAMENTS[c].nom,
                           key="exp_med")
    voie_dose = d.selectbox("Voie", ["orale", "intraveineuse", "sous_cutanee"],
                            key="exp_voie")
    points = e.slider("Nombre de doses à tester", 4, 14, 8)
    g2, d2 = st.columns(2)
    dose_min = g2.number_input("Dose minimale (mg/kg)", 0.001, 100.0, 0.5,
                              step=0.1)
    dose_max = d2.number_input("Dose maximale (mg/kg)", 0.01, 500.0, 40.0,
                              step=1.0)

    if st.button("Explorer", type="primary", key="btn_exp"):
        doses = np.logspace(np.log10(dose_min), np.log10(dose_max), int(points))
        lignes = []
        barre = st.progress(0.0)
        for i, dose_i in enumerate(doses):
            rr = simuler(med_dose, sujet,
                         Posologie(dose_mg_kg=float(dose_i), voie=voie_dose))
            lignes.append(
                {
                    "Dose (mg/kg)": round(float(dose_i), 4),
                    "Cmax (mg/L)": rr["indicateurs"]["Cmax (mg/L)"],
                    "ASC (mg·h/L)": rr["indicateurs"]["ASC 0-fin (mg·h/L)"],
                    "Effet maximal (%)": rr["indicateurs"][
                        "Effet maximal atteint (%)"],
                    "Variation du marqueur (%)": rr["indicateurs"][
                        "Variation maximale du marqueur (%)"],
                }
            )
            barre.progress((i + 1) / len(doses))
        barre.empty()
        tableau = pd.DataFrame(lignes)
        st.dataframe(tableau, hide_index=True, use_container_width=True)

        import matplotlib.pyplot as plt

        figure, axes = plt.subplots(1, 2, figsize=(8.6, 3.3))
        axes[0].plot(tableau["Dose (mg/kg)"], tableau["ASC (mg·h/L)"],
                     marker="o", color=PALETTE[0])
        axes[0].set_xscale("log")
        axes[0].set_xlabel("Dose (mg/kg, échelle log)")
        axes[0].set_ylabel("ASC (mg·h/L)")
        axes[0].set_title("Exposition")
        axes[1].plot(tableau["Dose (mg/kg)"], tableau["Variation du marqueur (%)"],
                     marker="o", color=PALETTE[1])
        axes[1].set_xscale("log")
        axes[1].set_xlabel("Dose (mg/kg, échelle log)")
        axes[1].set_ylabel("Variation du marqueur (%)")
        axes[1].set_title("Effet")
        figure.tight_layout()
        sorties = enregistrer(figure, f"exploration_dose_{med_dose}",
                              FIGURES / "pharmaco")
        st.image(str(sorties["png"]), use_container_width=True)
        st.download_button(
            "Télécharger (600 dpi)", Path(sorties["png"]).read_bytes(),
            Path(sorties["png"]).name, key="dl_exp",
        )
        st.download_button(
            "Télécharger le tableau (CSV)",
            tableau.to_csv(index=False).encode("utf-8"),
            f"exploration_{med_dose}.csv", mime="text/csv",
        )

# --------------------------------------------------------------------------
# Catalogue
# --------------------------------------------------------------------------

with onglets[3]:
    st.subheader("Médicaments")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Médicament": m.nom,
                    "Classe": m.classe,
                    "Cible": m.cible,
                    "Modalité": m.modalite,
                    "Marqueur suivi": LIBELLES.get(m.marqueur_cible,
                                                   m.marqueur_cible),
                    "Demi-vie humaine (h)": round(
                        0.693 * (m.volume_central_L + m.volume_peripherique_L)
                        / m.clairance_L_h, 1
                    ),
                    "Biodisponibilité orale": f"{m.biodisponibilite_orale:.0%}",
                    "Immunogène": "oui" if m.immunogene else "non",
                }
                for m in MEDICAMENTS.values()
            ]
        ),
        hide_index=True, use_container_width=True,
    )

    st.subheader("Atteintes du tube digestif")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Atteinte": info["nom"],
                    "Segment": info["segment"] or "—",
                    "Charge inflammatoire attendue": info["charge_inflammatoire"],
                    "Marqueurs modifiés": ", ".join(
                        LIBELLES.get(k, k) for k in info["empreinte"]
                    ) or "—",
                }
                for info in MALADIES.values()
            ]
        ),
        hide_index=True, use_container_width=True,
    )

    st.subheader("Valeurs de référence par espèce")
    st.dataframe(
        pd.DataFrame(
            [
                {"Marqueur": LIBELLES.get(k, k),
                 **{ESPECES[c].nom.split(" (")[0]:
                    ESPECES[c].reference_marqueurs.get(k)
                    for c in ESPECES}}
                for k in ESPECES["rat"].reference_marqueurs
            ]
        ),
        hide_index=True, use_container_width=True,
    )
