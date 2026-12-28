"""Architectures comparées pour la classification des lésions du tube digestif.

Toutes partent de poids pré-entraînés sur ImageNet : avec quelques milliers
d'images par classe au mieux, l'apprentissage depuis zéro donne des résultats
nettement inférieurs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn


@dataclass(frozen=True)
class Architecture:
    cle: str
    nom: str
    famille: str
    taille_image: int
    parametres_millions: float
    note: str


CATALOGUE: dict[str, Architecture] = {
    "resnet50": Architecture(
        "resnet50", "ResNet-50", "convolutif", 224, 25.6,
        "Référence historique en imagerie médicale. Solide, rapide, bien documentée.",
    ),
    "efficientnet_b0": Architecture(
        "efficientnet_b0", "EfficientNet-B0", "convolutif", 224, 5.3,
        "Meilleur compromis précision / coût. Peu de paramètres, donc moins de "
        "surapprentissage sur un jeu déséquilibré.",
    ),
    "densenet121": Architecture(
        "densenet121", "DenseNet-121", "convolutif", 224, 8.0,
        "Connexions denses : bonne propagation du gradient, souvent efficace sur "
        "les textures de muqueuse.",
    ),
    "convnext_tiny": Architecture(
        "convnext_tiny", "ConvNeXt-Tiny", "convolutif moderne", 224, 28.6,
        "Convolutif repensé d'après les transformeurs. Très performant mais plus "
        "gourmand.",
    ),
    "vit_small": Architecture(
        "vit_small", "ViT-Small (patch 16)", "transformeur", 224, 22.0,
        "Transformeur de vision. Demande plus de données ; ici il sert de point "
        "de comparaison avec les convolutifs.",
    ),
    "swin_tiny": Architecture(
        "swin_tiny", "Swin-Tiny", "transformeur hiérarchique", 224, 28.3,
        "Attention par fenêtres glissantes : capte le contexte local, utile pour "
        "les polypes de petite taille.",
    ),
    "mobilenet_v3": Architecture(
        "mobilenet_v3", "MobileNetV3-Large", "convolutif léger", 224, 5.5,
        "Le plus léger. Utile pour un déploiement sur matériel modeste.",
    ),
}


def construire(
    cle: str, nb_classes: int, pre_entraine: bool = True, gel_tronc: bool = False
) -> nn.Module:
    """Instancie l'architecture et remplace sa tête de classification."""
    import timm

    correspondance_timm = {
        "resnet50": "resnet50",
        "efficientnet_b0": "efficientnet_b0",
        "densenet121": "densenet121",
        "convnext_tiny": "convnext_tiny",
        "vit_small": "vit_small_patch16_224",
        "swin_tiny": "swin_tiny_patch4_window7_224",
        "mobilenet_v3": "mobilenetv3_large_100",
    }
    if cle not in correspondance_timm:
        raise ValueError(
            f"Architecture inconnue : {cle}. Disponibles : {list(CATALOGUE)}"
        )
    modele = timm.create_model(
        correspondance_timm[cle],
        pretrained=pre_entraine,
        num_classes=nb_classes,
        drop_rate=0.2,
    )
    if gel_tronc:
        for nom, param in modele.named_parameters():
            if not any(k in nom for k in ("head", "fc", "classifier")):
                param.requires_grad = False
    return modele


def compter_parametres(modele: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in modele.parameters())
    entrainables = sum(p.numel() for p in modele.parameters() if p.requires_grad)
    return {"total": total, "entrainables": entrainables}


# --------------------------------------------------------------------------
# Fonctions de perte adaptées au déséquilibre
# --------------------------------------------------------------------------


class PerteFocale(nn.Module):
    """Perte focale : concentre l'apprentissage sur les exemples mal classés.

    Utile ici parce que les classes « normales » écrasent numériquement les
    lésions rares, et qu'une entropie croisée ordinaire s'en contente.
    """

    def __init__(self, poids: torch.Tensor | None = None, gamma: float = 2.0,
                 lissage: float = 0.05):
        super().__init__()
        self.gamma = gamma
        self.poids = poids
        self.lissage = lissage

    def forward(self, logits: torch.Tensor, cibles: torch.Tensor) -> torch.Tensor:
        log_p = torch.log_softmax(logits, dim=-1)
        nll = nn.functional.nll_loss(
            log_p, cibles, weight=self.poids, reduction="none",
            label_smoothing=self.lissage,
        ) if self.lissage else nn.functional.nll_loss(
            log_p, cibles, weight=self.poids, reduction="none"
        )
        p_t = log_p.gather(1, cibles.unsqueeze(1)).squeeze(1).exp()
        return ((1 - p_t) ** self.gamma * nll).mean()


def construire_perte(
    poids: torch.Tensor | None = None,
    type_perte: str = "entropie_ponderee",
    lissage: float = 0.05,
) -> nn.Module:
    if type_perte == "focale":
        return PerteFocale(poids=poids, lissage=lissage)
    return nn.CrossEntropyLoss(weight=poids, label_smoothing=lissage)
