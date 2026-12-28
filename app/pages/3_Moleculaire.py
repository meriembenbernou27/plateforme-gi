"""Interactions moléculaires : épitopes et docking sur les tissus digestifs."""

from __future__ import annotations

import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RACINE / "src"))

import pandas as pd
import streamlit as st

from pgi.config import FIGURES, TUBE_DIGESTIF
from pgi.moleculaire import cibles_gi as C
from pgi.utils.figures import enregistrer
from pgi.utils.theme import appliquer_theme, heros

st.set_page_config(page_title="Moléculaire — Plateforme GI", page_icon="🧬",
                   layout="wide")

appliquer_theme("moleculaire")

heros(
    surtitre='Bases publiques interrogées en direct',
    titre_html='Épitopes<span class="pt">,</span> poches<span class="pt2">,</span> amarrage<span class="pt">.</span>',
    chapeau='Épitopes linéaires et conformationnels, détection de poche et docking sur les cibles exprimées dans la muqueuse du tube digestif.',
    chiffres=[
        ('27', 'cibles'),
        ('5', 'échelles'),
        ('6', 'bases publiques'),
        ('3', 'recherches par calcul'),
    ],
)

onglets = st.tabs(
    ["Docking par consigne", "Cibles", "Épitopes linéaires",
     "Épitopes conformationnels", "Docking détaillé",
     "Bioactivités mesurées", "Sources"]
)

# --------------------------------------------------------------------------
# Docking par consigne
# --------------------------------------------------------------------------

with onglets[0]:
    st.markdown(
        """
Écrivez ce que vous voulez amarrer, en une phrase. L'agent en tire la
**molécule** et la **cible**, vous montre ce qu'il a compris, puis lance
l'amarrage et vous rend la **vue 3D de l'interaction**.

Vous pouvez nommer une molécule du catalogue ou coller un SMILES, désigner la
cible par son gène (`PTGS2`), par un nom courant (`COX-2`, `pompe à protons`),
ou par un segment digestif — l'agent proposera alors les cibles qui y sont
exprimées, car **on n'amarre pas sur un tissu, mais sur une protéine**.
"""
    )

    from pgi.moleculaire import agent_docking as AD

    exemples = AD.suggestions()
    choix_exemple = st.selectbox(
        "Un exemple pour commencer", ["(écrire moi-même)"] + exemples
    )
    valeur = "" if choix_exemple.startswith("(") else choix_exemple

    consigne = st.text_area(
        "Votre consigne",
        value=valeur,
        height=90,
        placeholder="ex. amarre le célécoxib sur COX-2",
        key="consigne_docking",
    )

    plan = AD.lire_consigne(consigne) if consigne.strip() else None

    if plan:
        st.markdown("**Ce que l'agent a compris**")
        st.code(plan.raison, language=None)

        # Cible ambiguë : on fait choisir plutôt que de décider en silence
        if plan.candidats_cibles and plan.cible is None:
            st.warning(plan.avertissements[0] if plan.avertissements else "", icon="⚠️")
            libelles = [
                f"{c.gene} — {c.nom[:56]} ({c.compartiment})"
                for c in plan.candidats_cibles
            ]
            retenue = st.selectbox("Choisissez la cible", libelles,
                                   key="cible_ambigue")
            plan.cible = plan.candidats_cibles[libelles.index(retenue)]
            plan.source_cible = "choisie par l'utilisateur"

        for a in plan.avertissements[1:] if plan.candidats_cibles else plan.avertissements:
            st.info(a, icon="📝")

        if plan.molecule is None:
            st.error(
                "Molécule non reconnue. Nommez-en une du catalogue "
                f"({', '.join(m['nom'] for m in list(AD.MOLECULES.values())[:6])}…) "
                "ou collez son SMILES.",
                icon="❌",
            )

        if plan.cible is not None:
            c = plan.cible
            g, d = st.columns([2, 1])
            g.caption(
                f"**{c.gene}** — {c.nom}  \n"
                f"{c.compartiment} · {', '.join(c.segments)} · {c.domaine}"
            )
            if c.medicaments:
                d.caption("Médicaments connus : " + ", ".join(c.medicaments))

        g, d, e, f = st.columns(4)
        conf = g.slider("Conformères", 2, 16, 5, key="c_conf")
        departs = d.slider("Départs", 4, 24, 10, key="c_dep")
        repetitions = e.slider(
            "Répétitions", 1, 6, 3, key="c_rep",
            help="Recherches indépendantes. C'est leur accord qui dit si le "
                 "résultat vaut quelque chose : une seule recherche peut être "
                 "nette et fausse.",
        )
        poche_n = f.number_input("Poche", 1, 5, 1, key="c_poche")

        pret = plan.complet
        if st.button("Lancer l'amarrage", type="primary", disabled=not pret,
                     use_container_width=True, key="btn_consigne"):
            with st.spinner(
                "Structure, détection de poche, conformères puis amarrage — "
                "une à deux minutes…"
            ):
                try:
                    st.session_state["resultat_consigne"] = AD.executer(
                        plan, nb_conformeres=int(conf), nb_departs=int(departs),
                        numero_poche=int(poche_n),
                        nb_recherches=int(repetitions),
                    )
                except Exception as exc:
                    st.error(f"Échec : {type(exc).__name__} — {exc}")

    # ----------------------------------------------------------------- vue
    if "resultat_consigne" in st.session_state:
        r = st.session_state["resultat_consigne"]
        pose = r["meilleure_pose"]

        st.divider()
        st.markdown(f"## {r['ligand']['nom']} sur {r['cible']['gene']}")
        st.caption(f"Structure : {r['structure']['source']}")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Énergie", f"{pose.energie:.2f} kcal/mol")
        c2.metric("Liaisons hydrogène", pose.liaisons_h)
        c3.metric("Contacts hydrophobes", pose.contacts_hydrophobes)
        c4.metric("Résidus en contact", len(r["contacts"]))

        # --- Fiabilité, dite avant le reste ------------------------------
        fiabilite = r.get("fiabilite", {})
        if fiabilite:
            if fiabilite.get("fiable"):
                st.success(fiabilite["verdict"], icon="✅")
            else:
                st.warning(fiabilite["verdict"], icon="⚠️")

        sites = r.get("sites", [])
        if len(sites) > 1:
            st.markdown("### Les sites en concurrence")
            st.caption(
                "Chaque site est une hypothèse. La colonne « accord » dit "
                "combien de recherches indépendantes l'ont retenu — c'est le "
                "critère qui compte, davantage que l'énergie."
            )
            total = max(1, int(round(fiabilite.get("accord", 1) and
                                     len(set(
                                         p.recherche for s in sites
                                         for p in s["poses"]
                                     )) or 1)))
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Site": s["numero"],
                            "Énergie (kcal/mol)": round(s["energie"], 3),
                            "Accord": f"{s['nb_recherches']}/{total}",
                            "Poses": len(s["poses"]),
                            "Écart au meilleur (kcal/mol)": round(
                                s["energie"] - sites[0]["energie"], 3
                            ),
                        }
                        for s in sites[:6]
                    ]
                ),
                hide_index=True, use_container_width=True,
            )

            libelles = [
                f"Site {s['numero']} — {s['energie']:.2f} kcal/mol "
                f"(accord {s['nb_recherches']}/{total})"
                for s in sites[:6]
            ]
            choisi_site = st.selectbox(
                "Site à visualiser", libelles, key="site_3d",
                help="Visualisez aussi le concurrent : c'est souvent là qu'on "
                     "voit pourquoi le calcul hésite.",
            )
            site = sites[libelles.index(choisi_site)]
            pose = site["poses"][0]
            # La vue et les figures porteront sur la pose choisie
            r = dict(r)
            r["meilleure_pose"] = pose
            if site.get("contacts") is not None:
                r["contacts"] = site["contacts"]

        st.markdown("### L'interaction, en 3D")
        st.caption(
            "Glissez pour tourner, molette pour zoomer. Les résidus en contact "
            "sont colorés selon la nature du contact, les liaisons hydrogène "
            "tracées en pointillés avec leur distance."
        )
        montrer_surface = st.checkbox("Afficher la surface de la poche",
                                      value=True, key="surf3d")
        try:
            from pgi.moleculaire import vue3d
            import streamlit.components.v1 as composants

            composants.html(
                vue3d.afficher(r, hauteur=540, surface_poche=montrer_surface),
                height=560,
            )
        except Exception as exc:
            st.error(f"Vue 3D indisponible : {type(exc).__name__} — {exc}")

        st.markdown("### Les mêmes interactions, à plat")
        try:
            from pgi.moleculaire import diagramme

            sorties = diagramme.exporter(
                r, FIGURES / "docking",
                f"{r['ligand']['nom'].lower().replace(' ', '_')}_"
                f"{r['cible']['gene']}",
            )
            g, d = st.columns([1, 1])
            g.image(str(sorties["interactions"]["png"]),
                    use_container_width=True)
            d.image(str(sorties["energie"]["png"]), use_container_width=True)

            cg, cd = st.columns(2)
            cg.download_button(
                "Diagramme d'interactions (600 dpi)",
                Path(sorties["interactions"]["png"]).read_bytes(),
                Path(sorties["interactions"]["png"]).name, key="dl_diag",
                use_container_width=True,
            )
            cd.download_button(
                "Décomposition de l'énergie (600 dpi)",
                Path(sorties["energie"]["png"]).read_bytes(),
                Path(sorties["energie"]["png"]).name, key="dl_nrj",
                use_container_width=True,
            )
        except Exception as exc:
            st.error(f"Figures indisponibles : {type(exc).__name__} — {exc}")

        g, d = st.columns(2)
        with g:
            st.markdown("**Résidus en contact**")
            st.dataframe(r["contacts"], hide_index=True,
                         use_container_width=True, height=300)
        with d:
            st.markdown("**Poses classées**")
            st.dataframe(r["tableau_poses"], hide_index=True,
                         use_container_width=True, height=300)

        st.download_button(
            "Télécharger la molécule amarrée (PDB)",
            vue3d.bloc_pdb_ligand(
                pose.coordonnees,
                r["conformeres_elements"][pose.conformere],
            ).encode("utf-8"),
            f"{r['ligand']['nom'].lower().replace(' ', '_')}_amarre.pdb",
            key="dl_pose",
        )
        st.warning(r["avertissement"], icon="⚠️")

# --------------------------------------------------------------------------
# Cibles
# --------------------------------------------------------------------------

with onglets[1]:
    gauche, droite = st.columns([1, 3])
    with gauche:
        segment = st.selectbox(
            "Segment",
            ["(tous)"] + [info["nom"] for info in TUBE_DIGESTIF.values()],
        )
        domaine = st.selectbox(
            "Domaine", ["(tous)", "physiologie", "immunologie", "biochimie"]
        )
        seulement_accessibles = st.checkbox(
            "Seulement les cibles accessibles aux anticorps",
            help="Une cible cytosolique ne peut pas être atteinte par un "
                 "anticorps circulant : prédire ses épitopes B n'a pas de sens.",
        )
    tableau = C.tableau()
    if segment != "(tous)":
        tableau = tableau[tableau["Segments"].str.contains(segment, na=False)]
    if domaine != "(tous)":
        tableau = tableau[tableau["Domaine"] == domaine]
    if seulement_accessibles:
        tableau = tableau[tableau["Accessible aux anticorps"] == "oui"]
    with droite:
        st.dataframe(tableau, hide_index=True, use_container_width=True,
                     height=520)
        st.caption(f"{len(tableau)} cible(s). Chaque accession UniProt est réelle "
                   "et vérifiable.")

# --------------------------------------------------------------------------
# Épitopes linéaires
# --------------------------------------------------------------------------

with onglets[2]:
    st.markdown(
        """
Un **épitope linéaire** est une suite contiguë de résidus, reconnue même après
dénaturation. Il se prédit depuis la séquence seule, au moyen des échelles de
propension publiées : Parker (hydrophilie), Emini (exposition au solvant),
Karplus & Schulz (flexibilité), Kolaskar & Tongaonkar (antigénicité) et
Chou & Fasman (coude bêta).
"""
    )
    choix = st.selectbox(
        "Cible",
        [f"{c.gene} — {c.nom[:58]}" for c in C.CIBLES.values()],
        key="epl",
    )
    cible = list(C.CIBLES.values())[
        [f"{c.gene} — {c.nom[:58]}" for c in C.CIBLES.values()].index(choix)
    ]
    if not cible.accessible_anticorps:
        st.warning(
            f"{cible.gene} est {cible.compartiment} : un anticorps circulant ne "
            "l'atteint pas. Les régions proposées n'ont d'intérêt que pour une "
            "approche lymphocytaire T ou un usage de détection après "
            "perméabilisation.",
            icon="⚠️",
        )
    if cible.note_epitope:
        st.info(cible.note_epitope, icon="🔬")

    nombre = st.slider("Nombre de régions à proposer", 3, 20, 8)
    if st.button("Analyser la séquence", type="primary", key="btn_epl"):
        with st.spinner("Interrogation d'UniProt et calcul des profils…"):
            try:
                from pgi.moleculaire import epitopes as EP

                analyse = EP.analyser_lineaire(cible.accession, maximum=nombre)
                st.session_state["resultat_epl"] = analyse
            except Exception as e:
                st.error(f"Échec : {type(e).__name__} — {e}")

    if "resultat_epl" in st.session_state:
        a = st.session_state["resultat_epl"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Longueur", f"{a['longueur']} aa")
        c2.metric("Régions proposées", len(a["epitopes"]))
        c3.metric(
            "Accessibles",
            sum(1 for e in a["epitopes"] if e.accessible_anticorps),
        )
        st.caption(a["portee"])
        st.dataframe(a["tableau"], hide_index=True, use_container_width=True)
        st.warning(a["avertissement"], icon="⚠️")

        with st.spinner("Figure…"):
            from pgi.moleculaire import epitopes as EP

            figure = EP.figure_profils(a)
            sorties = enregistrer(figure, f"epitopes_{a['accession']}",
                                  FIGURES / "moleculaire")
            st.image(str(sorties["png"]), use_container_width=True)
            st.download_button(
                "Télécharger la figure (600 dpi)",
                Path(sorties["png"]).read_bytes(), Path(sorties["png"]).name,
                key="dl_epl",
            )

# --------------------------------------------------------------------------
# Épitopes conformationnels
# --------------------------------------------------------------------------

with onglets[3]:
    st.markdown(
        """
Un **épitope conformationnel** réunit des résidus éloignés dans la séquence
mais voisins dans l'espace une fois la protéine repliée. Environ 90 % des
épitopes B naturels sont de ce type, et aucun ne se devine depuis la séquence :
il faut une structure 3D. Le calcul repose ici sur l'accessibilité au solvant
(algorithme de Shrake-Rupley) et sur la protrusion, dans l'esprit d'ElliPro
(Ponomarenko et al., 2008).
"""
    )
    choix = st.selectbox(
        "Cible",
        [f"{c.gene} — {c.nom[:58]}" for c in C.CIBLES.values()],
        key="epc",
    )
    cible = list(C.CIBLES.values())[
        [f"{c.gene} — {c.nom[:58]}" for c in C.CIBLES.values()].index(choix)
    ]
    g, d = st.columns(2)
    pdb = g.text_input("Identifiant PDB (facultatif)",
                       placeholder="laissez vide pour un choix automatique")
    chaine = d.text_input("Chaîne (facultatif)", placeholder="A")

    if st.button("Analyser la structure", type="primary", key="btn_epc"):
        with st.spinner(
            "Recherche d'une structure, téléchargement et calcul de surface…"
        ):
            try:
                from pgi.moleculaire import epitopes as EP

                analyse = EP.analyser_conformationnel(
                    cible.accession, pdb.strip() or None, chaine.strip() or None
                )
                st.session_state["resultat_epc"] = analyse
            except Exception as e:
                st.error(f"Échec : {type(e).__name__} — {e}")

    if "resultat_epc" in st.session_state:
        a = st.session_state["resultat_epc"]
        if a.get("erreur"):
            st.error(a["erreur"])
        else:
            st.success(f"Structure : {a['source']}")
            st.dataframe(a["tableau"], hide_index=True,
                         use_container_width=True)
            st.warning(a["avertissement"], icon="⚠️")
            with st.spinner("Figure…"):
                from pgi.moleculaire import epitopes as EP

                figure = EP.figure_conformationnel(a)
                sorties = enregistrer(
                    figure, f"conformationnel_{a['accession']}",
                    FIGURES / "moleculaire",
                )
                st.image(str(sorties["png"]), use_container_width=True)
            with st.expander("Accessibilité résidu par résidu"):
                st.dataframe(a["accessibilite"], hide_index=True,
                             use_container_width=True, height=360)

# --------------------------------------------------------------------------
# Docking
# --------------------------------------------------------------------------

with onglets[4]:
    st.markdown(
        """
Détection de poche par sondage géométrique, conformères engendrés par ETKDG et
optimisés par MMFF94, score empirique d'AutoDock Vina (Trott & Olson, 2010),
recherche par recuit simulé.

**Ce que cela vaut.** Docking *semi-rigide* : les conformères sont pré-calculés,
le récepteur est tenu pour rigide et les torsions ne sont pas optimisées pendant
l'amarrage. Les énergies servent à **classer des ligands entre eux** sur une
même cible, non comme affinité absolue. L'onglet « Bioactivités mesurées »
permet de confronter ce classement aux affinités réellement publiées.
"""
    )
    LIGANDS = {
        "Célécoxib": "CC1=CC=C(C=C1)C1=CC(=NN1C1=CC=C(C=C1)S(N)(=O)=O)C(F)(F)F",
        "Oméprazole": "CC1=CN=C(C(=C1OC)C)CS(=O)C1=NC2=C(N1)C=C(C=C2)OC",
        "Tofacitinib": "CC1CCN(CC1N(C)C1=NC=NC2=C1C=CN2)C(=O)CC#N",
        "Mésalazine": "NC1=CC(=C(C=C1)C(O)=O)O",
        "Ibuprofène": "CC(C)CC1=CC=C(C=C1)C(C)C(O)=O",
        "Aspirine": "CC(=O)OC1=CC=CC=C1C(O)=O",
        "Indométacine": "COC1=CC2=C(C=C1)N(C(=O)C2CC(O)=O)C(=O)C1=CC=C(Cl)C=C1",
        "Naproxène": "COC1=CC2=C(C=C1)C=C(C=C2)C(C)C(O)=O",
    }
    g, d = st.columns(2)
    with g:
        cible_docking = st.selectbox(
            "Cible",
            [f"{c.gene} — {c.nom[:48]}" for c in C.CIBLES.values()],
            key="dock_cible",
        )
        cible = list(C.CIBLES.values())[
            [f"{c.gene} — {c.nom[:48]}" for c in C.CIBLES.values()].index(
                cible_docking
            )
        ]
        pdb_docking = st.text_input("Identifiant PDB", placeholder="ex. 3LN1",
                                    key="dock_pdb")
        chaine_docking = st.text_input("Chaîne", value="A", key="dock_chaine")
    with d:
        source = st.radio("Ligand", ["Dans la liste", "SMILES libre"],
                          horizontal=True)
        if source == "Dans la liste":
            nom_ligand = st.selectbox("Molécule", list(LIGANDS))
            smiles = LIGANDS[nom_ligand]
            st.code(smiles, language=None)
        else:
            nom_ligand = st.text_input("Nom", value="ligand")
            smiles = st.text_input("SMILES", value="")
        numero_poche = st.number_input("Poche à utiliser", 1, 5, 1)
        conformeres = st.slider("Conformères", 2, 16, 6)
        departs = st.slider("Départs aléatoires", 4, 24, 10)

    if st.button("Amarrer", type="primary", key="btn_dock"):
        if not smiles.strip():
            st.error("Indiquez un SMILES.")
        else:
            with st.spinner(
                "Structure, poche, conformères puis amarrage — compter une à "
                "deux minutes…"
            ):
                try:
                    from pgi.moleculaire import docking as DK

                    resultat = DK.docker(
                        cible.accession, smiles.strip(), nom_ligand,
                        pdb_docking.strip() or None,
                        chaine_docking.strip() or None,
                        int(numero_poche), int(conformeres), int(departs),
                    )
                    st.session_state["resultat_dock"] = resultat
                except Exception as e:
                    st.error(f"Échec : {type(e).__name__} — {e}")

    if "resultat_dock" in st.session_state:
        r = st.session_state["resultat_dock"]
        st.success(f"Structure : {r['structure']['source']}")
        if r["structure"]["ligands_co_cristallises"]:
            st.caption(
                "Ligands présents dans le fichier : "
                + ", ".join(r["structure"]["ligands_co_cristallises"])
            )

        meilleure = r["meilleure_pose"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Énergie", f"{meilleure.energie:.2f} kcal/mol")
        c2.metric("Liaisons hydrogène", meilleure.liaisons_h)
        c3.metric("Contacts hydrophobes", meilleure.contacts_hydrophobes)
        c4.metric("Masse du ligand", f"{r['ligand']['masse']} Da")

        st.markdown("**Poches détectées**")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Poche": p.numero,
                        "Volume (Å³)": round(p.volume_estime),
                        "Enfouissement": round(p.enfouissement, 2),
                        "Origine": p.source,
                        "Résidus de bordure": p.libelle_residus(10),
                    }
                    for p in r["poches"]
                ]
            ),
            hide_index=True, use_container_width=True,
        )

        g2, d2 = st.columns(2)
        with g2:
            st.markdown("**Poses classées**")
            st.dataframe(r["tableau_poses"], hide_index=True,
                         use_container_width=True)
        with d2:
            st.markdown("**Contacts de la meilleure pose**")
            st.dataframe(r["contacts"].head(16), hide_index=True,
                         use_container_width=True)

        with st.expander("Propriétés du ligand"):
            st.dataframe(
                pd.DataFrame(list(r["ligand"].items()),
                             columns=["Propriété", "Valeur"]),
                hide_index=True, use_container_width=True,
            )
        st.warning(r["avertissement"], icon="⚠️")

# --------------------------------------------------------------------------
# Bioactivités
# --------------------------------------------------------------------------

with onglets[5]:
    st.markdown(
        """
Affinités réellement mesurées et publiées, extraites de **ChEMBL**. C'est la
seule façon de savoir si un score de docking a du sens sur une cible donnée :
l'étalonnage corrèle les énergies calculées aux affinités mesurées. Une
corrélation faible signifie que le score ne discrimine pas, et qu'il ne faut
pas s'y fier pour trier des candidats.
"""
    )
    choix = st.selectbox(
        "Cible",
        [f"{c.gene} — {c.nom[:58]}" for c in C.CIBLES.values()],
        key="chembl",
    )
    cible = list(C.CIBLES.values())[
        [f"{c.gene} — {c.nom[:58]}" for c in C.CIBLES.values()].index(choix)
    ]
    if st.button("Consulter ChEMBL", key="btn_chembl"):
        with st.spinner("Interrogation de ChEMBL…"):
            try:
                from pgi.moleculaire import api_sources as A

                cibles_chembl = A.chembl_cible_depuis_uniprot(cible.accession)
                if not cibles_chembl:
                    st.warning("Aucune cible ChEMBL pour cette protéine.")
                else:
                    st.caption(
                        f"Cible ChEMBL : {cibles_chembl[0]['chembl_id']} — "
                        f"{cibles_chembl[0]['nom']}"
                    )
                    activites = A.chembl_bioactivites(
                        cibles_chembl[0]["chembl_id"], limite=120
                    )
                    if activites.empty:
                        st.warning("Aucune bioactivité enregistrée.")
                    else:
                        st.dataframe(activites.head(60), hide_index=True,
                                     use_container_width=True, height=420)
                        st.caption(f"{len(activites)} mesures récupérées.")
            except Exception as e:
                st.error(f"Échec : {type(e).__name__} — {e}")

    st.divider()
    st.markdown("**Étalonnage du docking sur les affinités mesurées**")
    st.caption(
        "Amarre une douzaine de molécules d'affinité connue et corrèle les "
        "énergies calculées aux valeurs publiées. Compter plusieurs minutes."
    )
    pdb_etal = st.text_input("Identifiant PDB pour l'étalonnage",
                             placeholder="ex. 3LN1", key="etal_pdb")
    if st.button("Lancer l'étalonnage", key="btn_etal"):
        with st.spinner("Amarrage de plusieurs molécules — patientez…"):
            try:
                from pgi.moleculaire import docking as DK

                r = DK.etalonner_sur_chembl(
                    cible.accession, pdb_etal.strip() or None,
                    nb_molecules=10, nb_conformeres=4, nb_departs=6,
                )
                if r.get("erreur"):
                    st.error(r["erreur"])
                else:
                    c1, c2, c3 = st.columns(3)
                    c1.metric("ρ de Spearman", r["spearman_rho"])
                    c2.metric("p", f"{r['spearman_p']:.4g}")
                    c3.metric("Molécules", r["n"])
                    st.info(r["verdict"], icon="📝")
                    st.dataframe(r["tableau"], hide_index=True,
                                 use_container_width=True)
            except Exception as e:
                st.error(f"Échec : {type(e).__name__} — {e}")

# --------------------------------------------------------------------------
# Sources
# --------------------------------------------------------------------------

with onglets[6]:
    st.markdown(
        """
Toutes les sources sont publiques, gratuites et sans clé d'authentification.
Les réponses sont mises en cache sur disque, pour ne pas solliciter deux fois
les serveurs lors d'une analyse relancée.
"""
    )
    if st.button("Vérifier la disponibilité des sources", type="primary"):
        with st.spinner("Test des cinq API…"):
            from pgi.moleculaire import api_sources as A

            st.dataframe(A.verifier_sources(), hide_index=True,
                         use_container_width=True)

    st.markdown(
        """
### Références méthodologiques

**Épitopes linéaires**
- Parker JMR, Guo D, Hodges RS. *Biochemistry* 1986;25:5425-32.
- Emini EA, Hughes JV, Perlow DS, Boger J. *J Virol* 1985;55:836-9.
- Karplus PA, Schulz GE. *Naturwissenschaften* 1985;72:212-3.
- Kolaskar AS, Tongaonkar PC. *FEBS Lett* 1990;276:172-4.
- Chou PY, Fasman GD. *Adv Enzymol* 1978;47:45-148.

**Épitopes conformationnels**
- Ponomarenko J, et al. *BMC Bioinformatics* 2008;9:514 (ElliPro).
- Shrake A, Rupley JA. *J Mol Biol* 1973;79:351-71.
- Tien MZ, et al. *PLoS ONE* 2013;8:e80635 (surfaces accessibles maximales).

**Docking**
- Trott O, Olson AJ. *J Comput Chem* 2010;31:455-61 (AutoDock Vina).
- Hendlich M, Rippmann F, Barnickel G. *J Mol Graph Model* 1997;15:359-63.
- Riniker S, Landrum GA. *J Chem Inf Model* 2015;55:2562-74 (ETKDG).
- Halgren TA. *J Comput Chem* 1996;17:490-519 (MMFF94).
"""
    )
