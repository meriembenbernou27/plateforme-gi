"""API REST de la plateforme.

Permet d'interroger les modules depuis un autre programme : simulation
pharmacologique sur un sujet décrit par ses marqueurs, prédiction sur image,
analyse statistique, épitopes et docking.

Lancement :

    uvicorn pgi.pharmaco.api:app --reload --port 8000

La documentation interactive est alors servie sur http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from pgi.config import AVERTISSEMENT, DOMAINES_AUTORISES, TUBE_DIGESTIF
from pgi.pharmaco.modele import (
    MALADIES,
    MEDICAMENTS,
    Posologie,
    Sujet,
    parametres_ajustes,
    simuler,
)
from pgi.pharmaco.physiologie import ESPECES, dose_equivalente_humaine

app = FastAPI(
    title="Plateforme GI — API de recherche",
    description=(
        "API de recherche préclinique sur le tube digestif. "
        "Domaines couverts : physiologie, immunologie, biochimie. "
        + AVERTISSEMENT
    ),
    version="1.0.0",
)


# --------------------------------------------------------------------------
# Schémas
# --------------------------------------------------------------------------


class SujetEntree(BaseModel):
    """Description d'un sujet expérimental."""

    espece: Literal["rat", "souris", "humain"] = Field(
        "rat", description="Espèce du sujet"
    )
    masse_kg: float | None = Field(
        None, gt=0, description="Masse en kg ; valeur de référence si absente"
    )
    maladie: str = Field("saine", description="Atteinte du tube digestif")
    marqueurs: dict[str, float] = Field(
        default_factory=dict,
        description=(
            "Marqueurs mesurés, par exemple "
            "{'TNF_alpha_pg_mL': 68, 'albumine_g_L': 26, "
            "'calprotectine_ug_g': 310}. Les marqueurs absents sont déduits "
            "de la maladie déclarée."
        ),
    )
    anticorps_anti_medicament: bool = Field(
        False, description="Immunisation contre le médicament"
    )
    inducteur_cyp: bool = False
    inhibiteur_cyp: bool = False

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "espece": "rat",
                    "masse_kg": 0.28,
                    "maladie": "colite_aigue",
                    "marqueurs": {
                        "TNF_alpha_pg_mL": 68.0,
                        "IL6_pg_mL": 190.0,
                        "albumine_g_L": 26.0,
                        "calprotectine_ug_g": 310.0,
                        "MPO_U_g": 54.0,
                    },
                    "anticorps_anti_medicament": False,
                }
            ]
        }
    }


class DemandeSimulation(BaseModel):
    sujet: SujetEntree
    medicament: str = Field(..., description="Clé du médicament")
    dose_mg_kg: float = Field(..., gt=0)
    voie: Literal["orale", "intraveineuse", "sous_cutanee",
                  "intraperitoneale"] = "orale"
    intervalle_h: float = Field(24.0, gt=0)
    nombre_doses: int = Field(1, ge=1, le=120)
    duree_h: float | None = Field(None, gt=0)
    resolution_profil: int = Field(
        120, ge=10, le=2000,
        description="Nombre de points du profil renvoyé"
    )


class DemandeComparaisonEspeces(BaseModel):
    medicament: str
    dose_mg_kg: float = Field(..., gt=0)
    maladie: str = "saine"
    voie: Literal["orale", "intraveineuse", "sous_cutanee"] = "intraveineuse"
    marqueurs: dict[str, float] = Field(default_factory=dict)


# --------------------------------------------------------------------------
# Points d'entrée : catalogue
# --------------------------------------------------------------------------


@app.get("/", summary="Portée et contenu de la plateforme")
def racine() -> dict[str, Any]:
    return {
        "plateforme": "Plateforme GI",
        "domaines_autorises": list(DOMAINES_AUTORISES),
        "organes_couverts": {
            cle: info["nom"] for cle, info in TUBE_DIGESTIF.items()
        },
        "modules": {
            "imagerie": "/imagerie/classes",
            "pharmacologie": "/pharmaco/simuler",
            "moleculaire": "/moleculaire/cibles",
            "statistiques": "/statistiques/tests",
        },
        "avertissement": AVERTISSEMENT,
    }


@app.get("/pharmaco/medicaments", summary="Médicaments disponibles")
def liste_medicaments() -> list[dict[str, Any]]:
    return [
        {
            "cle": m.cle,
            "nom": m.nom,
            "classe": m.classe,
            "cible": m.cible,
            "modalite": m.modalite,
            "marqueur_suivi": m.marqueur_cible,
            "demi_vie_humaine_h": round(
                0.693 * (m.volume_central_L + m.volume_peripherique_L)
                / m.clairance_L_h, 1
            ),
            "note": m.note,
        }
        for m in MEDICAMENTS.values()
    ]


@app.get("/pharmaco/maladies", summary="Atteintes du tube digestif reconnues")
def liste_maladies() -> list[dict[str, Any]]:
    return [
        {
            "cle": cle,
            "nom": info["nom"],
            "segment": info["segment"],
            "charge_inflammatoire_attendue": info["charge_inflammatoire"],
            "marqueurs_modifies": list(info["empreinte"]),
        }
        for cle, info in MALADIES.items()
    ]


@app.get("/pharmaco/especes", summary="Espèces et valeurs de référence")
def liste_especes() -> list[dict[str, Any]]:
    return [
        {
            "cle": e.cle,
            "nom": e.nom,
            "masse_kg": e.masse_kg,
            "ph_gastrique": e.ph_gastrique,
            "albumine_g_L": e.albumine_g_L,
            "marqueurs_de_reference": e.reference_marqueurs,
        }
        for e in ESPECES.values()
    ]


# --------------------------------------------------------------------------
# Points d'entrée : simulation
# --------------------------------------------------------------------------


def _construire_sujet(entree: SujetEntree) -> Sujet:
    try:
        return Sujet(
            espece=entree.espece,
            masse_kg=entree.masse_kg,
            maladie=entree.maladie,
            marqueurs=entree.marqueurs,
            anticorps_anti_medicament=entree.anticorps_anti_medicament,
            inducteur_cyp=entree.inducteur_cyp,
            inhibiteur_cyp=entree.inhibiteur_cyp,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.post("/pharmaco/etat", summary="État inflammatoire déduit des marqueurs")
def etat_du_sujet(entree: SujetEntree) -> dict[str, Any]:
    """Lit les marqueurs et dit ce qu'ils indiquent, avant toute simulation."""
    sujet = _construire_sujet(entree)
    return {
        "espece": sujet.espece,
        "masse_kg": sujet.masse_kg,
        "maladie": MALADIES[sujet.maladie]["nom"],
        "marqueurs_complets": {
            k: round(v, 3) for k, v in sujet.marqueurs_complets().items()
        },
        "marqueurs_fournis": list(entree.marqueurs),
        "marqueurs_deduits": [
            k for k in sujet.marqueurs_complets() if k not in entree.marqueurs
        ],
        "etat_inflammatoire": sujet.etat_inflammatoire(),
    }


@app.post("/pharmaco/simuler", summary="Simulation pharmacocinétique et dynamique")
def simulation(demande: DemandeSimulation) -> dict[str, Any]:
    """Prédit la réponse d'un sujet, décrit par ses marqueurs, à une posologie."""
    if demande.medicament not in MEDICAMENTS:
        raise HTTPException(
            status_code=422,
            detail=f"Médicament inconnu. Choix : {list(MEDICAMENTS)}",
        )
    sujet = _construire_sujet(demande.sujet)
    posologie = Posologie(
        dose_mg_kg=demande.dose_mg_kg,
        voie=demande.voie,
        intervalle_h=demande.intervalle_h,
        nombre_doses=demande.nombre_doses,
    )
    resultat = simuler(demande.medicament, sujet, posologie, demande.duree_h)

    # Profil échantillonné, pour ne pas renvoyer des dizaines de milliers de points
    profil = resultat["profil"]
    pas = max(1, len(profil) // demande.resolution_profil)
    echantillon = profil.iloc[::pas]

    return {
        "medicament": {
            "cle": resultat["medicament"].cle,
            "nom": resultat["medicament"].nom,
            "classe": resultat["medicament"].classe,
            "cible": resultat["medicament"].cible,
        },
        "sujet": {
            "espece": sujet.espece,
            "masse_kg": sujet.masse_kg,
            "maladie": MALADIES[sujet.maladie]["nom"],
        },
        "posologie": {
            "dose_mg_kg": posologie.dose_mg_kg,
            "dose_totale_mg": round(posologie.dose_mg_kg * sujet.masse_kg, 4),
            "voie": posologie.voie,
            "nombre_doses": posologie.nombre_doses,
            "intervalle_h": posologie.intervalle_h,
        },
        "parametres_ajustes": {
            "clairance_L_h": round(resultat["parametres"]["clairance_L_h"], 6),
            "clairance_de_base_L_h": round(
                resultat["parametres"]["clairance_de_base_L_h"], 6
            ),
            "facteurs_de_modulation":
                resultat["parametres"]["facteurs_de_modulation"],
            "facteur_total": resultat["parametres"]["facteur_total"],
            "volume_central_L": round(resultat["parametres"]["volume_central_L"], 5),
            "biodisponibilite": round(resultat["parametres"]["biodisponibilite"], 3),
            "demi_vie_terminale_h": resultat["parametres"]["demi_vie_terminale_h"],
        },
        "etat_inflammatoire": resultat["parametres"]["etat"],
        "indicateurs": resultat["indicateurs"],
        "marqueur_suivi": resultat["marqueur_cible"],
        "profil": {
            "temps_h": [round(v, 3) for v in echantillon["temps_h"]],
            "concentration_mg_L": [
                round(v, 6) for v in echantillon["concentration_mg_L"]
            ],
            "marqueur": [round(v, 4) for v in echantillon["marqueur"]],
            "effet_pourcent": [round(v, 2) for v in echantillon["effet_%"]],
        },
        "interpretation": resultat["interpretation"],
        "avertissement": resultat["avertissement"],
    }


@app.post("/pharmaco/comparer-especes",
          summary="Même dose chez le rat, la souris et l'humain")
def comparer_especes(demande: DemandeComparaisonEspeces) -> dict[str, Any]:
    """Transpose une même dose d'une espèce à l'autre, par allométrie."""
    if demande.medicament not in MEDICAMENTS:
        raise HTTPException(status_code=422, detail="Médicament inconnu.")
    lignes = []
    for cle in ("souris", "rat", "humain"):
        sujet = Sujet(espece=cle, maladie=demande.maladie,
                      marqueurs=demande.marqueurs)
        r = simuler(
            demande.medicament, sujet,
            Posologie(dose_mg_kg=demande.dose_mg_kg, voie=demande.voie),
        )
        lignes.append(
            {
                "espece": ESPECES[cle].nom,
                "masse_kg": sujet.masse_kg,
                "dose_totale_mg": round(demande.dose_mg_kg * sujet.masse_kg, 4),
                "Cmax_mg_L": r["indicateurs"]["Cmax (mg/L)"],
                "ASC_mg_h_L": r["indicateurs"]["ASC 0-fin (mg·h/L)"],
                "demi_vie_h": r["indicateurs"]["Demi-vie terminale (h)"],
                "effet_maximal_pourcent": r["indicateurs"][
                    "Effet maximal atteint (%)"
                ],
                "variation_marqueur_pourcent": r["indicateurs"][
                    "Variation maximale du marqueur (%)"
                ],
            }
        )
    return {
        "medicament": MEDICAMENTS[demande.medicament].nom,
        "dose_mg_kg": demande.dose_mg_kg,
        "comparaison": lignes,
        "dose_equivalente_humaine": dose_equivalente_humaine(
            demande.dose_mg_kg, "rat"
        ),
        "avertissement": (
            "L'allométrie décrit mal les anticorps monoclonaux, dont "
            "l'élimination dépend du recyclage par le FcRn. Ces chiffres "
            "servent au dimensionnement d'une étude, non à une extrapolation "
            "clinique."
        ),
    }


# --------------------------------------------------------------------------
# Points d'entrée : autres modules
# --------------------------------------------------------------------------


@app.get("/moleculaire/cibles", summary="Cibles du tube digestif")
def cibles(segment: str | None = None, domaine: str | None = None
           ) -> list[dict[str, Any]]:
    from pgi.moleculaire.cibles_gi import CIBLES

    resultat = []
    for c in CIBLES.values():
        if segment and segment not in c.segments:
            continue
        if domaine and c.domaine != domaine:
            continue
        resultat.append(
            {
                "gene": c.gene,
                "uniprot": c.accession,
                "nom": c.nom,
                "segments": list(c.segments),
                "compartiment": c.compartiment,
                "domaine": c.domaine,
                "accessible_anticorps": c.accessible_anticorps,
                "medicaments": list(c.medicaments),
                "role": c.role,
            }
        )
    return resultat


@app.get("/moleculaire/epitopes/{accession}",
         summary="Épitopes B linéaires d'une cible")
def epitopes_cible(accession: str, maximum: int = 8) -> dict[str, Any]:
    from pgi.moleculaire import epitopes as EP

    try:
        a = EP.analyser_lineaire(accession, maximum=maximum)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"{type(e).__name__} : {e}")
    return {
        "accession": a["accession"],
        "nom": a["nom"],
        "gene": a["gene"],
        "longueur": a["longueur"],
        "portee": a["portee"],
        "epitopes": a["tableau"].to_dict(orient="records"),
        "avertissement": a["avertissement"],
    }


@app.get("/imagerie/classes", summary="Classes de lésions reconnues")
def classes_imagerie() -> list[dict[str, Any]]:
    from pgi.imagerie.donnees import CLASSES_GI, groupe_clinique

    return [
        {
            "classe": cle,
            "libelle": info["fr"],
            "segment": info["segment"],
            "nature": info["nature"],
            "risque_neoplasique": info["risque"],
            "groupe_clinique": groupe_clinique(cle),
        }
        for cle, info in CLASSES_GI.items()
    ]


@app.get("/statistiques/tests", summary="Tests statistiques disponibles")
def tests_disponibles() -> dict[str, Any]:
    from pgi.statistiques.agent import TESTS_NOMMES

    return {
        "tests": {
            cle: {"mots_cles_reconnus": list(motifs)}
            for cle, motifs in TESTS_NOMMES.items()
        },
        "fonctionnement": (
            "L'agent déduit le plan expérimental des données, vérifie la "
            "normalité et l'homoscédasticité, puis choisit. Nommer un test "
            "dans la consigne force ce test, mais l'agent signale si ses "
            "conditions d'application ne sont pas réunies."
        ),
    }


@app.get("/sante", summary="État de la plateforme")
def sante() -> dict[str, Any]:
    from pgi.config import DOSSIER_MODELES, peripherique_torch

    modeles = sorted(p.name for p in DOSSIER_MODELES.glob("*_meilleur.pt"))
    return {
        "etat": "disponible",
        "peripherique_calcul": peripherique_torch(),
        "modeles_entraines": modeles,
        "modele_imagerie_disponible": bool(modeles),
    }
