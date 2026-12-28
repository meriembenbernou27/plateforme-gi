"""Configuration centrale de la plateforme GI.

Toutes les chemins sont relatifs à la racine du projet, afin que l'archive
puisse être déplacée sans rien casser.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------
# Chemins
# --------------------------------------------------------------------------

RACINE = Path(__file__).resolve().parents[2]

DOSSIER_DONNEES = RACINE / "donnees"
DONNEES_BRUT = DOSSIER_DONNEES / "brut"
DONNEES_TRAITE = DOSSIER_DONNEES / "traite"
DOSSIER_MODELES = DOSSIER_DONNEES / "modeles"

#: Le classement des architectures, écrit par l'entraînement et lu par
#: l'interface. Le nom est défini ici, et nulle part ailleurs : quand il
#: vivait aux deux bouts, l'interface a cherché « comparaison.json » tandis
#: que l'entraînement écrivait « comparaison_modeles.json », et la page
#: affichait un tiret sans rien signaler.
FICHIER_COMPARAISON = DOSSIER_MODELES / "comparaison_modeles.json"

DOSSIER_RESULTATS = RACINE / "resultats"
FIGURES = DOSSIER_RESULTATS / "figures"
TABLEAUX = DOSSIER_RESULTATS / "tableaux"
RAPPORTS = DOSSIER_RESULTATS / "rapports"

DOSSIER_CACHE = DOSSIER_DONNEES / "cache_api"

for _d in (
    DONNEES_BRUT,
    DONNEES_TRAITE,
    DOSSIER_MODELES,
    FIGURES,
    TABLEAUX,
    RAPPORTS,
    DOSSIER_CACHE,
):
    _d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

DPI_PUBLICATION = 600
FORMATS_FIGURE = ("png", "svg", "pdf")

# Palette neutre, lisible en niveaux de gris et compatible daltonisme
PALETTE = [
    "#1f6fb4",
    "#d1663c",
    "#3f9e6e",
    "#8d5fa8",
    "#c9a227",
    "#5c7a8a",
    "#b23a55",
    "#6a8f3c",
]


# --------------------------------------------------------------------------
# Portée scientifique : la plateforme refuse tout ce qui sort de ce cadre
# --------------------------------------------------------------------------

DOMAINES_AUTORISES = ("physiologie", "immunologie", "biochimie")

#: Organes et structures du tube digestif acceptés par la plateforme.
TUBE_DIGESTIF = {
    "oesophage": {
        "nom": "Œsophage",
        "epithelium": "malpighien pluristratifié non kératinisé",
        "ph_lumiere": 6.8,
        "pathologies": [
            "œsophagite par reflux",
            "endobrachyœsophage (Barrett)",
            "dysplasie de bas grade",
            "dysplasie de haut grade",
            "adénocarcinome œsophagien",
            "carcinome épidermoïde œsophagien",
        ],
    },
    "estomac": {
        "nom": "Estomac",
        "epithelium": "cylindrique simple glandulaire",
        "ph_lumiere": 1.8,
        "pathologies": [
            "gastrite chronique",
            "infection à Helicobacter pylori",
            "métaplasie intestinale",
            "ulcère gastrique",
            "adénocarcinome gastrique (intestinal)",
            "adénocarcinome gastrique (diffus)",
            "lymphome du MALT",
        ],
    },
    "duodenum": {
        "nom": "Duodénum",
        "epithelium": "cylindrique simple à bordure en brosse",
        "ph_lumiere": 6.0,
        "pathologies": [
            "ulcère duodénal",
            "maladie cœliaque",
            "atrophie villositaire",
            "adénocarcinome duodénal",
        ],
    },
    "jejunum_ileon": {
        "nom": "Jéjunum et iléon",
        "epithelium": "cylindrique simple à bordure en brosse",
        "ph_lumiere": 7.2,
        "pathologies": [
            "maladie de Crohn iléale",
            "tumeur neuroendocrine iléale",
            "lymphome T associé à l'entéropathie",
        ],
    },
    "colon": {
        "nom": "Côlon",
        "epithelium": "cylindrique simple avec cryptes de Lieberkühn",
        "ph_lumiere": 6.7,
        "pathologies": [
            "polype hyperplasique",
            "adénome tubuleux",
            "adénome tubulovilleux",
            "lésion festonnée sessile",
            "rectocolite hémorragique",
            "adénocarcinome colique",
        ],
    },
    "rectum": {
        "nom": "Rectum",
        "epithelium": "cylindrique simple puis transition malpighienne",
        "ph_lumiere": 7.0,
        "pathologies": [
            "proctite",
            "adénome rectal",
            "adénocarcinome rectal",
        ],
    },
}


@dataclass(frozen=True)
class Portee:
    """Garde-fou de portée : physiologie, immunologie, biochimie, tube digestif."""

    domaines: tuple[str, ...] = DOMAINES_AUTORISES
    organes: tuple[str, ...] = field(default_factory=lambda: tuple(TUBE_DIGESTIF))

    def organe_valide(self, organe: str) -> bool:
        return organe.strip().lower() in self.organes

    def domaine_valide(self, domaine: str) -> bool:
        return domaine.strip().lower() in self.domaines


PORTEE = Portee()


# --------------------------------------------------------------------------
# Calcul
# --------------------------------------------------------------------------

GRAINE = 1234


def peripherique_torch() -> str:
    """Renvoie le meilleur périphérique disponible pour PyTorch."""
    try:
        import torch
    except ModuleNotFoundError:
        return "cpu"
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


NB_TRAVAILLEURS = max(0, min(8, (os.cpu_count() or 2) - 2))


# --------------------------------------------------------------------------
# Avertissement affiché partout
# --------------------------------------------------------------------------

AVERTISSEMENT = (
    "Plateforme de **recherche préclinique**. Aucun résultat produit ici n'est "
    "un diagnostic, un pronostic ni une recommandation thérapeutique. "
    "Les prédictions sur image portent sur la **classe de lésion** observée en "
    "endoscopie ou en histologie, et non sur un stade TNM, qui ne peut être "
    "établi sans anatomopathologie et imagerie en coupe."
)
