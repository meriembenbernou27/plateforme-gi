"""Prédiction sur une image nouvelle, avec carte d'attention Grad-CAM.

La carte d'attention n'est pas décorative : elle permet de voir si le modèle
regarde la lésion ou un artefact d'éclairage. Sans elle, une prédiction juste
pour une mauvaise raison reste indétectable.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch

from pgi.config import AVERTISSEMENT, DOSSIER_MODELES, peripherique_torch
from pgi.imagerie import modeles as M
from pgi.imagerie.donnees import CLASSES_GI, groupe_clinique, libelle


@dataclass
class Prediction:
    classe: str
    libelle: str
    probabilite: float
    groupe_clinique: str
    segment: str
    nature: str
    risque: str
    alternatives: list[tuple[str, float]]
    entropie: float
    fiable: bool
    message: str

    def vers_dict(self) -> dict[str, Any]:
        return {
            "Classe prédite": self.classe,
            "Libellé": self.libelle,
            "Probabilité": round(self.probabilite, 4),
            "Groupe clinique": self.groupe_clinique,
            "Segment": self.segment,
            "Nature": self.nature,
            "Risque néoplasique associé": self.risque,
            "Entropie (incertitude)": round(self.entropie, 4),
            "Prédiction exploitable": "oui" if self.fiable else "non",
        }


def charger_modele(
    architecture: str | None = None, chemin: Path | None = None
) -> tuple[torch.nn.Module, list[str], dict[str, Any]]:
    """Recharge un modèle entraîné et la liste de ses classes."""
    if chemin is None:
        if architecture:
            chemin = DOSSIER_MODELES / f"{architecture}_meilleur.pt"
        else:
            candidats = sorted(DOSSIER_MODELES.glob("*_meilleur.pt"))
            if not candidats:
                raise FileNotFoundError(
                    "Aucun modèle entraîné dans donnees/modeles. "
                    "Lancer d'abord l'entraînement."
                )
            chemin = max(candidats, key=lambda p: p.stat().st_mtime)
    peripherique = peripherique_torch()
    point = torch.load(chemin, map_location=peripherique, weights_only=False)
    classes = point["classes"]
    cle = point["config"]["architecture"]
    modele = M.construire(cle, len(classes), pre_entraine=False)
    modele.load_state_dict(point["etat"])
    modele.to(peripherique).eval()
    return modele, classes, point["config"]


def _preparer_image(chemin: Path | Any, taille: int = 224) -> tuple[torch.Tensor, Any]:
    from PIL import Image
    from torchvision import transforms

    img = Image.open(chemin).convert("RGB") if not hasattr(chemin, "convert") \
        else chemin.convert("RGB")
    tf = transforms.Compose(
        [
            transforms.Resize(int(taille * 1.14)),
            transforms.CenterCrop(taille),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ]
    )
    apercu = transforms.Compose(
        [transforms.Resize(int(taille * 1.14)), transforms.CenterCrop(taille)]
    )(img)
    return tf(img).unsqueeze(0), apercu


@torch.no_grad()
def predire(
    chemin_image: Path | Any,
    modele: torch.nn.Module | None = None,
    classes: Sequence[str] | None = None,
    seuil_confiance: float = 0.45,
) -> Prediction:
    """Prédit la classe de lésion d'une image endoscopique."""
    if modele is None or classes is None:
        modele, classes, _ = charger_modele()
    peripherique = peripherique_torch()
    tenseur, _ = _preparer_image(chemin_image)
    probas = torch.softmax(modele(tenseur.to(peripherique)), dim=-1)[0].cpu().numpy()

    ordre = np.argsort(probas)[::-1]
    i = int(ordre[0])
    classe = classes[i]
    p = float(probas[i])
    # Entropie normalisée : 0 = certitude, 1 = ignorance complète
    entropie = float(
        -(probas * np.log(probas + 1e-12)).sum() / np.log(len(classes))
    )
    fiable = p >= seuil_confiance and entropie < 0.55

    info = CLASSES_GI.get(classe, {})
    if not fiable:
        message = (
            f"Prédiction peu sûre (probabilité {p:.2f}, entropie {entropie:.2f}). "
            "L'image sort probablement du domaine d'entraînement, ou la lésion "
            "est ambiguë. À ne pas exploiter telle quelle."
        )
    else:
        message = (
            f"{libelle(classe)} — probabilité {p:.2f}. {AVERTISSEMENT}"
        )

    return Prediction(
        classe=classe,
        libelle=libelle(classe),
        probabilite=p,
        groupe_clinique=groupe_clinique(classe),
        segment=info.get("segment", "inconnu"),
        nature=info.get("nature", "inconnue"),
        risque=info.get("risque", "inconnu"),
        alternatives=[(classes[int(j)], float(probas[int(j)])) for j in ordre[1:4]],
        entropie=entropie,
        fiable=fiable,
        message=message,
    )


# --------------------------------------------------------------------------
# Grad-CAM
# --------------------------------------------------------------------------


def _couche_cible(modele: torch.nn.Module) -> torch.nn.Module:
    """Trouve la dernière couche convolutive, où l'information spatiale subsiste."""
    derniere = None
    for module in modele.modules():
        if isinstance(module, torch.nn.Conv2d):
            derniere = module
    if derniere is None:
        raise ValueError(
            "Grad-CAM n'est applicable qu'aux architectures convolutives. "
            "Pour un transformeur, utiliser le rollout d'attention."
        )
    return derniere


def grad_cam(
    chemin_image: Path | Any,
    modele: torch.nn.Module | None = None,
    classes: Sequence[str] | None = None,
    classe_cible: int | None = None,
) -> tuple[np.ndarray, Any, Prediction]:
    """Calcule la carte d'activation Grad-CAM pour une image."""
    if modele is None or classes is None:
        modele, classes, _ = charger_modele()
    peripherique = peripherique_torch()
    tenseur, apercu = _preparer_image(chemin_image)
    tenseur = tenseur.to(peripherique)

    couche = _couche_cible(modele)
    activations: dict[str, torch.Tensor] = {}

    def avant(_m, _e, sortie):
        activations["a"] = sortie.detach()

    def arriere(_m, _ge, gradient_sortie):
        activations["g"] = gradient_sortie[0].detach()

    h1 = couche.register_forward_hook(avant)
    h2 = couche.register_full_backward_hook(arriere)
    try:
        modele.zero_grad(set_to_none=True)
        logits = modele(tenseur)
        if classe_cible is None:
            classe_cible = int(logits.argmax(dim=-1))
        logits[0, classe_cible].backward()

        a = activations["a"][0]
        g = activations["g"][0]
        poids = g.mean(dim=(1, 2), keepdim=True)
        carte = torch.relu((poids * a).sum(dim=0))
        carte = carte / (carte.max() + 1e-12)
        carte = torch.nn.functional.interpolate(
            carte[None, None], size=(224, 224), mode="bilinear",
            align_corners=False
        )[0, 0].cpu().numpy()
    finally:
        h1.remove()
        h2.remove()

    with torch.no_grad():
        probas = torch.softmax(modele(tenseur), dim=-1)[0].cpu().numpy()
    prediction = predire(chemin_image, modele, classes)
    return carte, apercu, prediction


def figure_grad_cam(
    chemin_image: Path | Any,
    modele: torch.nn.Module | None = None,
    classes: Sequence[str] | None = None,
) -> plt.Figure:
    """Image d'origine, carte d'attention et superposition, côte à côte."""
    carte, apercu, prediction = grad_cam(chemin_image, modele, classes)
    image = np.asarray(apercu, dtype=float) / 255.0

    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.1))
    axes[0].imshow(image)
    axes[0].set_title("Image endoscopique", fontsize=9)
    axes[1].imshow(carte, cmap="inferno")
    axes[1].set_title("Carte d'attention (Grad-CAM)", fontsize=9)
    axes[2].imshow(image)
    axes[2].imshow(carte, cmap="inferno", alpha=0.45)
    axes[2].set_title("Superposition", fontsize=9)
    for ax in axes:
        ax.axis("off")
        ax.grid(False)

    couleur = "#1f6fb4" if prediction.fiable else "#b23a55"
    fig.suptitle(
        f"{prediction.libelle} — probabilité {prediction.probabilite:.2f} "
        f"(entropie {prediction.entropie:.2f})",
        fontsize=10, color=couleur,
    )
    fig.tight_layout()
    return fig


def predire_lot(
    chemins: Sequence[Path],
    modele: torch.nn.Module | None = None,
    classes: Sequence[str] | None = None,
) -> "Any":
    """Prédit sur une série d'images et renvoie un tableau récapitulatif."""
    import pandas as pd

    if modele is None or classes is None:
        modele, classes, _ = charger_modele()
    lignes = []
    for chemin in chemins:
        try:
            p = predire(chemin, modele, classes)
            ligne = {"Fichier": Path(str(chemin)).name, **p.vers_dict()}
            ligne["Deuxième hypothèse"] = (
                f"{libelle(p.alternatives[0][0])} ({p.alternatives[0][1]:.2f})"
                if p.alternatives else "—"
            )
            lignes.append(ligne)
        except Exception as e:
            lignes.append({"Fichier": Path(str(chemin)).name,
                           "Classe prédite": f"ÉCHEC : {type(e).__name__}"})
    return pd.DataFrame(lignes)
