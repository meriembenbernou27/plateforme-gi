"""Entraînement et évaluation des modèles d'imagerie du tube digestif."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from pgi.config import (
    DOSSIER_MODELES,
    GRAINE,
    NB_TRAVAILLEURS,
    peripherique_torch,
)
from pgi.imagerie import donnees as D
from pgi.imagerie import modeles as M


def fixer_graine(graine: int = GRAINE) -> None:
    import random

    random.seed(graine)
    np.random.seed(graine)
    torch.manual_seed(graine)
    torch.mps.manual_seed(graine) if torch.backends.mps.is_available() else None


@dataclass
class Configuration:
    architecture: str = "efficientnet_b0"
    epoques: int = 12
    lot: int = 32
    taux_apprentissage: float = 3e-4
    decroissance_poids: float = 1e-4
    taille_image: int = 224
    type_perte: str = "entropie_ponderee"
    patience: int = 4
    gel_tronc: bool = False
    rodage_epoques: int = 1
    graine: int = GRAINE


@dataclass
class Historique:
    epoque: list[int] = field(default_factory=list)
    perte_appr: list[float] = field(default_factory=list)
    perte_val: list[float] = field(default_factory=list)
    exactitude_val: list[float] = field(default_factory=list)
    f1_macro_val: list[float] = field(default_factory=list)
    taux: list[float] = field(default_factory=list)
    duree_s: list[float] = field(default_factory=list)

    def vers_df(self) -> pd.DataFrame:
        return pd.DataFrame(asdict(self))


def _charger_lots(
    table: pd.DataFrame, classes: Sequence[str], config: Configuration
) -> dict[str, DataLoader]:
    chargeurs = {}
    for partition in ("apprentissage", "validation", "test"):
        jeu = D.construire_dataset(
            table, partition, classes, taille=config.taille_image
        )
        if len(jeu) == 0:
            continue
        chargeurs[partition] = DataLoader(
            jeu,
            batch_size=config.lot,
            shuffle=(partition == "apprentissage"),
            num_workers=NB_TRAVAILLEURS,
            pin_memory=False,
            persistent_workers=NB_TRAVAILLEURS > 0,
            drop_last=(partition == "apprentissage" and len(jeu) > config.lot),
        )
    return chargeurs


@torch.no_grad()
def evaluer(
    modele: nn.Module,
    chargeur: DataLoader,
    perte_fn: nn.Module,
    peripherique: str,
) -> dict[str, Any]:
    """Évalue le modèle et renvoie prédictions, probabilités et métriques."""
    from sklearn.metrics import accuracy_score, f1_score

    modele.eval()
    pertes, vraies, predites, probas = [], [], [], []
    for images, etiquettes in chargeur:
        images = images.to(peripherique, non_blocking=True)
        etiquettes = etiquettes.to(peripherique, non_blocking=True)
        logits = modele(images)
        pertes.append(float(perte_fn(logits, etiquettes)))
        p = torch.softmax(logits, dim=-1)
        probas.append(p.cpu().numpy())
        predites.append(p.argmax(dim=-1).cpu().numpy())
        vraies.append(etiquettes.cpu().numpy())
    vraies = np.concatenate(vraies)
    predites = np.concatenate(predites)
    probas = np.concatenate(probas)
    return {
        "perte": float(np.mean(pertes)),
        "exactitude": float(accuracy_score(vraies, predites)),
        "f1_macro": float(f1_score(vraies, predites, average="macro",
                                   zero_division=0)),
        "f1_pondere": float(f1_score(vraies, predites, average="weighted",
                                     zero_division=0)),
        "vraies": vraies,
        "predites": predites,
        "probabilites": probas,
    }


def entrainer(
    table: pd.DataFrame,
    classes: Sequence[str],
    config: Configuration | None = None,
    journal: Any = None,
) -> dict[str, Any]:
    """Entraîne une architecture et renvoie son historique et ses métriques."""
    config = config or Configuration()
    fixer_graine(config.graine)
    peripherique = peripherique_torch()
    arch = M.CATALOGUE[config.architecture]

    chargeurs = _charger_lots(table, classes, config)
    modele = M.construire(
        config.architecture, len(classes), pre_entraine=True,
        gel_tronc=config.gel_tronc
    ).to(peripherique)

    poids = D.poids_classes(table, classes).to(peripherique)
    perte_fn = M.construire_perte(poids, config.type_perte)

    optimiseur = torch.optim.AdamW(
        [p for p in modele.parameters() if p.requires_grad],
        lr=config.taux_apprentissage,
        weight_decay=config.decroissance_poids,
    )
    pas_par_epoque = max(1, len(chargeurs["apprentissage"]))
    planificateur = torch.optim.lr_scheduler.OneCycleLR(
        optimiseur,
        max_lr=config.taux_apprentissage,
        epochs=config.epoques,
        steps_per_epoch=pas_par_epoque,
        pct_start=0.25,
    )

    historique = Historique()
    meilleur_f1 = -1.0
    meilleure_epoque = 0
    chemin_poids = DOSSIER_MODELES / f"{config.architecture}_meilleur.pt"
    sans_progres = 0

    for epoque in range(1, config.epoques + 1):
        debut = time.time()
        modele.train()
        pertes = []
        for images, etiquettes in chargeurs["apprentissage"]:
            images = images.to(peripherique, non_blocking=True)
            etiquettes = etiquettes.to(peripherique, non_blocking=True)
            optimiseur.zero_grad(set_to_none=True)
            logits = modele(images)
            perte = perte_fn(logits, etiquettes)
            perte.backward()
            torch.nn.utils.clip_grad_norm_(modele.parameters(), 5.0)
            optimiseur.step()
            planificateur.step()
            pertes.append(float(perte.detach()))

        val = evaluer(modele, chargeurs["validation"], perte_fn, peripherique)
        duree = time.time() - debut

        historique.epoque.append(epoque)
        historique.perte_appr.append(float(np.mean(pertes)))
        historique.perte_val.append(val["perte"])
        historique.exactitude_val.append(val["exactitude"])
        historique.f1_macro_val.append(val["f1_macro"])
        historique.taux.append(float(optimiseur.param_groups[0]["lr"]))
        historique.duree_s.append(round(duree, 1))

        message = (
            f"[{arch.nom}] époque {epoque}/{config.epoques} — "
            f"perte appr. {np.mean(pertes):.4f} | perte val. {val['perte']:.4f} | "
            f"exactitude {val['exactitude']:.4f} | F1 macro {val['f1_macro']:.4f} | "
            f"{duree:.0f} s"
        )
        print(message, flush=True)
        if journal is not None:
            journal(message)

        if val["f1_macro"] > meilleur_f1:
            meilleur_f1 = val["f1_macro"]
            meilleure_epoque = epoque
            torch.save(
                {
                    "etat": modele.state_dict(),
                    "classes": list(classes),
                    "config": asdict(config),
                    "f1_macro_validation": meilleur_f1,
                },
                chemin_poids,
            )
            sans_progres = 0
        else:
            sans_progres += 1
            if sans_progres >= config.patience:
                print(
                    f"[{arch.nom}] arrêt anticipé à l'époque {epoque} "
                    f"(pas de progrès depuis {config.patience} époques)",
                    flush=True,
                )
                break

    # Rechargement du meilleur état avant l'évaluation finale
    point = torch.load(chemin_poids, map_location=peripherique, weights_only=False)
    modele.load_state_dict(point["etat"])
    test = evaluer(modele, chargeurs["test"], perte_fn, peripherique)

    return {
        "architecture": config.architecture,
        "nom": arch.nom,
        "famille": arch.famille,
        "config": asdict(config),
        "historique": historique.vers_df(),
        "meilleure_epoque": meilleure_epoque,
        "f1_macro_validation": meilleur_f1,
        "test": test,
        "parametres": M.compter_parametres(modele),
        "chemin_poids": str(chemin_poids),
        "peripherique": peripherique,
        "classes": list(classes),
    }


def comparer(
    table: pd.DataFrame,
    classes: Sequence[str],
    architectures: Sequence[str],
    config_base: Configuration | None = None,
    journal: Any = None,
) -> dict[str, Any]:
    """Entraîne plusieurs architectures dans les mêmes conditions et les classe.

    Le classement se fait sur le F1 macro du jeu de test : avec des classes
    aussi déséquilibrées, l'exactitude seule récompenserait un modèle qui
    ignore les lésions rares.
    """
    config_base = config_base or Configuration()
    resultats = []
    for cle in architectures:
        config = Configuration(**{**asdict(config_base), "architecture": cle})
        print(f"\n=== Entraînement de {M.CATALOGUE[cle].nom} ===", flush=True)
        try:
            res = entrainer(table, classes, config, journal)
            resultats.append(res)
        except Exception as e:  # une architecture peut échouer sans tout arrêter
            print(f"ÉCHEC pour {cle} : {type(e).__name__} : {e}", flush=True)
            if journal is not None:
                journal(f"Échec de {cle} : {e}")

    if not resultats:
        raise RuntimeError("Aucune architecture n'a pu être entraînée.")

    tableau = pd.DataFrame(
        [
            {
                "Architecture": r["nom"],
                "Famille": r["famille"],
                "Paramètres (M)": round(r["parametres"]["total"] / 1e6, 1),
                "Époques effectuées": len(r["historique"]),
                "Meilleure époque": r["meilleure_epoque"],
                "Exactitude (test)": round(r["test"]["exactitude"], 4),
                "F1 macro (test)": round(r["test"]["f1_macro"], 4),
                "F1 pondéré (test)": round(r["test"]["f1_pondere"], 4),
                "F1 macro (validation)": round(r["f1_macro_validation"], 4),
                "Durée totale (min)": round(
                    r["historique"]["duree_s"].sum() / 60, 1
                ),
                "clé": r["architecture"],
            }
            for r in resultats
        ]
    ).sort_values("F1 macro (test)", ascending=False).reset_index(drop=True)

    meilleur = resultats[
        [r["architecture"] for r in resultats].index(tableau.loc[0, "clé"])
    ]

    # Pourquoi ce modèle, en toutes lettres
    ecart = (
        tableau.loc[0, "F1 macro (test)"] - tableau.loc[1, "F1 macro (test)"]
        if len(tableau) > 1
        else None
    )
    justification = (
        f"{tableau.loc[0, 'Architecture']} est retenue : F1 macro de "
        f"{tableau.loc[0, 'F1 macro (test)']:.4f} sur le jeu de test"
    )
    if ecart is not None:
        justification += (
            f", soit {ecart:+.4f} devant {tableau.loc[1, 'Architecture']}"
        )
        if ecart < 0.01:
            justification += (
                ". L'écart est faible : à performance comparable, "
                f"{tableau.sort_values('Paramètres (M)').iloc[0]['Architecture']} "
                "serait préférable pour un déploiement léger"
            )
    justification += (
        ". Le classement se fait sur le F1 macro et non sur l'exactitude, car "
        "les classes sont très déséquilibrées."
    )

    return {
        "tableau": tableau.drop(columns=["clé"]),
        "resultats": resultats,
        "meilleur": meilleur,
        "justification": justification,
    }


def enregistrer_comparaison(comparaison: dict[str, Any]) -> Path:
    chemin = DOSSIER_MODELES / "comparaison_modeles.json"
    charge = {
        "tableau": comparaison["tableau"].to_dict(orient="records"),
        "justification": comparaison["justification"],
        "meilleur": comparaison["meilleur"]["architecture"],
        "classes": comparaison["meilleur"]["classes"],
    }
    chemin.write_text(json.dumps(charge, ensure_ascii=False, indent=2),
                      encoding="utf-8")
    for r in comparaison["resultats"]:
        r["historique"].to_csv(
            DOSSIER_MODELES / f"historique_{r['architecture']}.csv", index=False
        )
    return chemin
