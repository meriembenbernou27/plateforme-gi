"""Jeux de données d'imagerie du tube digestif.

Source principale : HyperKvasir (Borgli et al., *Scientific Data*, 2020),
10 662 images endoscopiques étiquetées, publiées sous licence CC BY 4.0 par
Simula (Oslo). Le jeu couvre l'œsophage, l'estomac, le côlon et le rectum.

La plateforme n'invente aucune étiquette : les classes sont exactement les
dossiers du jeu publié, et la correspondance clinique ci-dessous décrit ce que
l'étiquette signifie réellement.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from pgi.config import DONNEES_BRUT, DONNEES_TRAITE, GRAINE

URL_HYPERKVASIR = (
    "https://datasets.simula.no/downloads/hyper-kvasir/hyper-kvasir-labeled-images.zip"
)
NOM_ARCHIVE = "hyper-kvasir-labeled-images.zip"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


# --------------------------------------------------------------------------
# Signification clinique des classes
# --------------------------------------------------------------------------

#: classe du jeu -> (libellé français, segment, nature, niveau de risque)
#:
#: « nature » distingue ce qui est un repère anatomique normal, une lésion, une
#: intervention ou une cote de préparation colique. Le niveau de risque est une
#: lecture de la littérature, pas un stade : il dit à quel point la lésion est
#: associée à une progression néoplasique.
CLASSES_GI: dict[str, dict[str, str]] = {
    # --- repères anatomiques normaux ---
    "cecum": {"fr": "Cæcum (normal)", "segment": "colon",
              "nature": "repere_anatomique", "risque": "aucun"},
    "ileum": {"fr": "Iléon (normal)", "segment": "jejunum_ileon",
              "nature": "repere_anatomique", "risque": "aucun"},
    "retroflex-rectum": {"fr": "Rectum en rétroversion (normal)",
                         "segment": "rectum", "nature": "repere_anatomique",
                         "risque": "aucun"},
    "pylorus": {"fr": "Pylore (normal)", "segment": "estomac",
                "nature": "repere_anatomique", "risque": "aucun"},
    "retroflex-stomach": {"fr": "Estomac en rétroversion (normal)",
                          "segment": "estomac", "nature": "repere_anatomique",
                          "risque": "aucun"},
    "z-line": {"fr": "Ligne Z (jonction œso-gastrique normale)",
               "segment": "oesophage", "nature": "repere_anatomique",
               "risque": "aucun"},
    # --- lésions de l'œsophage ---
    "barretts": {"fr": "Endobrachyœsophage (Barrett, segment long)",
                 "segment": "oesophage", "nature": "lesion_precancereuse",
                 "risque": "eleve"},
    "barretts-short-segment": {"fr": "Endobrachyœsophage (Barrett, segment court)",
                               "segment": "oesophage",
                               "nature": "lesion_precancereuse",
                               "risque": "modere"},
    "esophagitis-a": {"fr": "Œsophagite de grade A (Los Angeles)",
                      "segment": "oesophage", "nature": "inflammation",
                      "risque": "faible"},
    "esophagitis-b-d": {"fr": "Œsophagite de grade B à D (Los Angeles)",
                        "segment": "oesophage", "nature": "inflammation",
                        "risque": "modere"},
    # --- lésions du côlon et du rectum ---
    "polyps": {"fr": "Polype colorectal", "segment": "colon",
               "nature": "lesion_precancereuse", "risque": "eleve"},
    "hemorrhoids": {"fr": "Hémorroïdes", "segment": "rectum",
                    "nature": "lesion_vasculaire", "risque": "aucun"},
    "ulcerative-colitis-grade-0-1": {
        "fr": "Rectocolite hémorragique, grade 0-1 (Mayo)", "segment": "colon",
        "nature": "inflammation", "risque": "faible"},
    "ulcerative-colitis-grade-1": {
        "fr": "Rectocolite hémorragique, grade 1 (Mayo)", "segment": "colon",
        "nature": "inflammation", "risque": "faible"},
    "ulcerative-colitis-grade-1-2": {
        "fr": "Rectocolite hémorragique, grade 1-2 (Mayo)", "segment": "colon",
        "nature": "inflammation", "risque": "modere"},
    "ulcerative-colitis-grade-2": {
        "fr": "Rectocolite hémorragique, grade 2 (Mayo)", "segment": "colon",
        "nature": "inflammation", "risque": "modere"},
    "ulcerative-colitis-grade-2-3": {
        "fr": "Rectocolite hémorragique, grade 2-3 (Mayo)", "segment": "colon",
        "nature": "inflammation", "risque": "eleve"},
    "ulcerative-colitis-grade-3": {
        "fr": "Rectocolite hémorragique, grade 3 (Mayo)", "segment": "colon",
        "nature": "inflammation", "risque": "eleve"},
    # --- gestes thérapeutiques ---
    "dyed-lifted-polyps": {"fr": "Polype soulevé et coloré (avant résection)",
                           "segment": "colon", "nature": "intervention",
                           "risque": "eleve"},
    "dyed-resection-margins": {"fr": "Marges de résection colorées",
                               "segment": "colon", "nature": "intervention",
                               "risque": "modere"},
    # --- qualité de préparation ---
    "bbps-0-1": {"fr": "Préparation colique insuffisante (BBPS 0-1)",
                 "segment": "colon", "nature": "qualite_examen",
                 "risque": "non_applicable"},
    "bbps-2-3": {"fr": "Préparation colique satisfaisante (BBPS 2-3)",
                 "segment": "colon", "nature": "qualite_examen",
                 "risque": "non_applicable"},
    "impacted-stool": {"fr": "Résidus stercoraux", "segment": "colon",
                       "nature": "qualite_examen", "risque": "non_applicable"},
    "short-segment-barretts": {"fr": "Endobrachyœsophage (segment court)",
                               "segment": "oesophage",
                               "nature": "lesion_precancereuse",
                               "risque": "modere"},
}

#: Regroupement clinique : ce que la plateforme considère comme « lésion à
#: surveiller » par opposition à « muqueuse normale ».
GROUPES_CLINIQUES = {
    "normal": ["cecum", "ileum", "retroflex-rectum", "pylorus",
               "retroflex-stomach", "z-line"],
    "inflammation": ["esophagitis-a", "esophagitis-b-d",
                     "ulcerative-colitis-grade-0-1", "ulcerative-colitis-grade-1",
                     "ulcerative-colitis-grade-1-2", "ulcerative-colitis-grade-2",
                     "ulcerative-colitis-grade-2-3", "ulcerative-colitis-grade-3"],
    "precancereux": ["barretts", "barretts-short-segment",
                     "short-segment-barretts", "polyps", "dyed-lifted-polyps",
                     "dyed-resection-margins"],
    "autre": ["hemorrhoids", "bbps-0-1", "bbps-2-3", "impacted-stool"],
}


def libelle(classe: str) -> str:
    return CLASSES_GI.get(classe, {}).get("fr", classe)


def groupe_clinique(classe: str) -> str:
    for groupe, membres in GROUPES_CLINIQUES.items():
        if classe in membres:
            return groupe
    return "autre"


# --------------------------------------------------------------------------
# Téléchargement et extraction
# --------------------------------------------------------------------------


def telecharger(destination: Path | None = None, forcer: bool = False) -> Path:
    """Télécharge l'archive HyperKvasir (3,9 Go) si elle n'est pas déjà là."""
    import urllib.request

    destination = Path(destination) if destination else DONNEES_BRUT / NOM_ARCHIVE
    if destination.exists() and not forcer:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL_HYPERKVASIR) as reponse, open(
        destination, "wb"
    ) as sortie:
        shutil.copyfileobj(reponse, sortie, length=1 << 20)
    return destination


def extraire(
    archive: Path | None = None, destination: Path | None = None
) -> Path:
    """Décompresse l'archive, en ignorant les entrées de chemin douteuses."""
    archive = Path(archive) if archive else DONNEES_BRUT / NOM_ARCHIVE
    destination = Path(destination) if destination else DONNEES_BRUT / "hyperkvasir"
    if destination.exists() and any(destination.rglob("*.jpg")):
        return destination
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for membre in z.infolist():
            nom = Path(membre.filename)
            # Refus des chemins absolus ou remontants : une archive est une
            # donnée extérieure, pas une source de confiance.
            if nom.is_absolute() or ".." in nom.parts:
                continue
            z.extract(membre, destination)
    return destination


# --------------------------------------------------------------------------
# Inventaire
# --------------------------------------------------------------------------


@dataclass
class Inventaire:
    """Catalogue des images disponibles et de leur étiquette."""

    table: pd.DataFrame
    racine: Path

    @property
    def classes(self) -> list[str]:
        return sorted(self.table["classe"].unique())

    def resume(self) -> pd.DataFrame:
        r = (
            self.table.groupby("classe", observed=True)
            .agg(images=("chemin", "size"))
            .reset_index()
        )
        r["libelle"] = r["classe"].map(libelle)
        r["segment"] = r["classe"].map(
            lambda c: CLASSES_GI.get(c, {}).get("segment", "—")
        )
        r["nature"] = r["classe"].map(
            lambda c: CLASSES_GI.get(c, {}).get("nature", "—")
        )
        r["groupe_clinique"] = r["classe"].map(groupe_clinique)
        r["part_%"] = (100 * r["images"] / r["images"].sum()).round(2)
        return r.sort_values("images", ascending=False).reset_index(drop=True)


def inventorier(racine: Path | None = None) -> Inventaire:
    """Parcourt l'arborescence extraite et construit le catalogue des images.

    La classe est le nom du dossier qui contient directement les images, tel
    qu'il figure dans le jeu publié.
    """
    racine = Path(racine) if racine else DONNEES_BRUT / "hyperkvasir"
    lignes = []
    for chemin in racine.rglob("*"):
        if chemin.suffix.lower() not in EXTENSIONS or not chemin.is_file():
            continue
        classe = chemin.parent.name
        parties = [p.lower() for p in chemin.parts]
        if "upper-gi-tract" in parties:
            voie = "haute"
        elif "lower-gi-tract" in parties:
            voie = "basse"
        else:
            voie = "indeterminee"
        lignes.append(
            {
                "chemin": str(chemin),
                "classe": classe,
                "libelle": libelle(classe),
                "voie": voie,
                "segment": CLASSES_GI.get(classe, {}).get("segment", "inconnu"),
                "nature": CLASSES_GI.get(classe, {}).get("nature", "inconnue"),
                "groupe_clinique": groupe_clinique(classe),
            }
        )
    table = pd.DataFrame(lignes)
    if table.empty:
        raise FileNotFoundError(
            f"Aucune image trouvée sous {racine}. "
            "Lancer d'abord le téléchargement et l'extraction."
        )
    return Inventaire(table=table, racine=racine)


# --------------------------------------------------------------------------
# Découpage
# --------------------------------------------------------------------------


def decouper(
    inventaire: Inventaire,
    part_validation: float = 0.15,
    part_test: float = 0.15,
    classes_minimum: int = 40,
    graine: int = GRAINE,
) -> pd.DataFrame:
    """Découpe stratifiée en apprentissage / validation / test.

    Les classes trop peu représentées sont écartées : avec moins de quelques
    dizaines d'images, aucune estimation de performance n'est crédible.
    """
    table = inventaire.table.copy()
    effectifs = table["classe"].value_counts()
    gardees = effectifs[effectifs >= classes_minimum].index
    ecartees = sorted(set(effectifs.index) - set(gardees))
    table = table[table["classe"].isin(gardees)].copy()

    rng = np.random.default_rng(graine)
    table["partition"] = "apprentissage"
    for classe, groupe in table.groupby("classe", observed=True):
        index = np.array(groupe.index.to_numpy(), copy=True)
        rng.shuffle(index)
        n = len(index)
        n_test = max(1, int(round(part_test * n)))
        n_val = max(1, int(round(part_validation * n)))
        table.loc[index[:n_test], "partition"] = "test"
        table.loc[index[n_test : n_test + n_val], "partition"] = "validation"
    table.attrs["classes_ecartees"] = ecartees
    table.attrs["seuil_minimum"] = classes_minimum
    return table.reset_index(drop=True)


def enregistrer_decoupage(table: pd.DataFrame, nom: str = "decoupage.csv") -> Path:
    chemin = DONNEES_TRAITE / nom
    table.to_csv(chemin, index=False)
    meta = {
        "classes_ecartees": table.attrs.get("classes_ecartees", []),
        "seuil_minimum": table.attrs.get("seuil_minimum"),
        "effectifs": table.groupby(["partition", "classe"], observed=True)
        .size()
        .unstack(fill_value=0)
        .to_dict(),
    }
    (DONNEES_TRAITE / "decoupage_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return chemin


def charger_decoupage(nom: str = "decoupage.csv") -> pd.DataFrame:
    return pd.read_csv(DONNEES_TRAITE / nom)


# --------------------------------------------------------------------------
# Jeu PyTorch
# --------------------------------------------------------------------------


class JeuEndoscopie:
    """Jeu d'images endoscopiques étiquetées.

    Défini au niveau du module, et non dans une fonction : les chargeurs
    PyTorch sérialisent le jeu pour le distribuer aux processus parallèles,
    ce qu'une classe locale ne permet pas.
    """

    def __init__(self, chemins: list[str], etiquettes: list[int], transformation):
        self.chemins = chemins
        self.etiquettes = etiquettes
        self.transformation = transformation

    def __len__(self) -> int:
        return len(self.chemins)

    def __getitem__(self, i):
        from PIL import Image

        with Image.open(self.chemins[i]) as img:
            return self.transformation(img.convert("RGB")), self.etiquettes[i]


def construire_dataset(
    table: pd.DataFrame,
    partition: str,
    classes: Sequence[str],
    taille: int = 224,
    augmenter: bool | None = None,
):
    """Construit un ``Dataset`` PyTorch pour une partition donnée."""
    import torch
    from torch.utils.data import Dataset
    from torchvision import transforms

    if augmenter is None:
        augmenter = partition == "apprentissage"

    # Statistiques ImageNet : les poids pré-entraînés en dépendent.
    normalisation = transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    )

    if augmenter:
        # Augmentations compatibles avec l'endoscopie : l'orientation de
        # l'endoscope est arbitraire, donc les retournements sont licites.
        # En revanche on ne touche pas à la teinte de façon agressive : la
        # couleur de la muqueuse porte l'information inflammatoire.
        tf = transforms.Compose(
            [
                transforms.RandomResizedCrop(taille, scale=(0.65, 1.0),
                                             ratio=(0.85, 1.18)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomApply(
                    [transforms.RandomRotation(25, fill=0)], p=0.5
                ),
                transforms.ColorJitter(brightness=0.18, contrast=0.18,
                                       saturation=0.12, hue=0.02),
                transforms.ToTensor(),
                normalisation,
                transforms.RandomErasing(p=0.2, scale=(0.02, 0.10)),
            ]
        )
    else:
        tf = transforms.Compose(
            [
                transforms.Resize(int(taille * 1.14)),
                transforms.CenterCrop(taille),
                transforms.ToTensor(),
                normalisation,
            ]
        )

    index_classe = {c: i for i, c in enumerate(classes)}
    sous = table[table["partition"] == partition].reset_index(drop=True)
    return JeuEndoscopie(
        chemins=sous["chemin"].tolist(),
        etiquettes=[index_classe[c] for c in sous["classe"]],
        transformation=tf,
    )


def poids_classes(table: pd.DataFrame, classes: Sequence[str]) -> "Sequence[float]":
    """Poids inversement proportionnels à l'effectif, pour la perte pondérée.

    Le jeu est très déséquilibré : sans pondération, un modèle qui ignore les
    classes rares obtient déjà une exactitude élevée.
    """
    import torch

    appr = table[table["partition"] == "apprentissage"]
    effectifs = appr["classe"].value_counts()
    total = effectifs.sum()
    poids = [total / (len(classes) * max(1, effectifs.get(c, 1))) for c in classes]
    return torch.tensor(poids, dtype=torch.float32)
