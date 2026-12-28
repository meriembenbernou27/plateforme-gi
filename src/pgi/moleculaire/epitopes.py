"""Prédiction d'épitopes B sur les cibles du tube digestif.

Deux natures d'épitopes, qui ne se prédisent pas de la même façon :

**Épitope linéaire (continu)** — une suite contiguë de 6 à 20 résidus, reconnue
même après dénaturation. Il se prédit à partir de la seule séquence, au moyen
des échelles de propension publiées :

* Parker et al. (1986)           — hydrophilie, mesurée par HPLC
* Emini et al. (1985)            — probabilité d'exposition au solvant
* Karplus & Schulz (1985)        — flexibilité de la chaîne principale
* Kolaskar & Tongaonkar (1990)   — antigénicité semi-empirique
* Chou & Fasman (1978)           — propension au coude bêta

**Épitope conformationnel (discontinu)** — des résidus éloignés dans la
séquence mais voisins dans l'espace, une fois la protéine repliée. Environ
90 % des épitopes B naturels sont de ce type. Il exige une structure 3D, et se
calcule ici à partir de l'accessibilité au solvant et de la protrusion, dans
l'esprit de la méthode ElliPro (Ponomarenko et al., 2008).

Limite à garder en tête : les échelles classiques ont une capacité
discriminante modeste, de l'ordre d'une AUC de 0,6 à 0,65 sur les jeux de
référence. Elles servent à **hiérarchiser des régions candidates**, pas à
affirmer qu'un peptide est un épitope. Une validation expérimentale reste
indispensable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Échelles publiées
# --------------------------------------------------------------------------

#: Parker et al., Biochemistry 1986 — hydrophilie (rétention HPLC).
PARKER = {
    "A": 2.1, "R": 4.2, "N": 7.0, "D": 10.0, "C": 1.4, "Q": 6.0, "E": 7.8,
    "G": 5.7, "H": 2.1, "I": -8.0, "L": -9.2, "K": 5.7, "M": -4.2, "F": -9.2,
    "P": 2.1, "S": 6.5, "T": 5.2, "W": -10.0, "Y": -1.9, "V": -3.7,
}

#: Emini et al., J Virol 1985 — probabilité d'exposition en surface.
EMINI = {
    "A": 0.49, "R": 0.95, "N": 0.81, "D": 0.78, "C": 0.26, "Q": 0.84,
    "E": 0.84, "G": 0.48, "H": 0.66, "I": 0.34, "L": 0.40, "K": 0.97,
    "M": 0.48, "F": 0.42, "P": 0.75, "S": 0.65, "T": 0.70, "W": 0.51,
    "Y": 0.76, "V": 0.36,
}

#: Karplus & Schulz, Naturwissenschaften 1985 — flexibilité.
KARPLUS = {
    "A": 1.041, "R": 1.038, "N": 1.117, "D": 1.033, "C": 0.960, "Q": 1.165,
    "E": 1.094, "G": 1.142, "H": 0.982, "I": 1.002, "L": 0.967, "K": 1.093,
    "M": 0.947, "F": 0.930, "P": 1.055, "S": 1.169, "T": 1.073, "W": 0.925,
    "Y": 0.961, "V": 0.982,
}

#: Kolaskar & Tongaonkar, FEBS Lett 1990 — antigénicité.
KOLASKAR = {
    "A": 1.064, "R": 0.873, "N": 0.776, "D": 0.866, "C": 1.412, "Q": 1.015,
    "E": 0.851, "G": 0.874, "H": 1.105, "I": 1.152, "L": 1.250, "K": 0.930,
    "M": 0.826, "F": 1.091, "P": 1.064, "S": 1.012, "T": 0.909, "W": 0.893,
    "Y": 1.161, "V": 1.383,
}

#: Chou & Fasman, Adv Enzymol 1978 — propension au coude bêta.
CHOU_FASMAN_COUDE = {
    "A": 0.66, "R": 0.95, "N": 1.56, "D": 1.46, "C": 1.19, "Q": 0.98,
    "E": 0.74, "G": 1.56, "H": 0.95, "I": 0.47, "L": 0.59, "K": 1.01,
    "M": 0.60, "F": 0.60, "P": 1.52, "S": 1.43, "T": 0.96, "W": 0.96,
    "Y": 1.14, "V": 0.50,
}

ECHELLES = {
    "hydrophilie_parker": (PARKER, "Parker et al. 1986", 7),
    "accessibilite_emini": (EMINI, "Emini et al. 1985", 6),
    "flexibilite_karplus": (KARPLUS, "Karplus & Schulz 1985", 7),
    "antigenicite_kolaskar": (KOLASKAR, "Kolaskar & Tongaonkar 1990", 7),
    "coude_beta_chou": (CHOU_FASMAN_COUDE, "Chou & Fasman 1978", 7),
}

ACIDES_AMINES = set(PARKER)


# --------------------------------------------------------------------------
# Épitopes linéaires
# --------------------------------------------------------------------------


def _moyenne_glissante(valeurs: np.ndarray, fenetre: int) -> np.ndarray:
    """Moyenne sur une fenêtre centrée, bords traités par réflexion."""
    demi = fenetre // 2
    etendu = np.pad(valeurs, demi, mode="reflect")
    noyau = np.ones(fenetre) / fenetre
    return np.convolve(etendu, noyau, mode="valid")[: len(valeurs)]


def profil_echelle(
    sequence: str, echelle: str, fenetre: int | None = None
) -> np.ndarray:
    """Profil lissé d'une échelle le long de la séquence."""
    if echelle not in ECHELLES:
        raise ValueError(f"Échelle inconnue : {echelle}. Choix : {list(ECHELLES)}")
    table, _, fenetre_defaut = ECHELLES[echelle]
    fenetre = fenetre or fenetre_defaut
    neutre = float(np.mean(list(table.values())))
    valeurs = np.array([table.get(aa, neutre) for aa in sequence.upper()])

    if echelle == "accessibilite_emini":
        # Emini : produit des probabilités sur la fenêtre, normalisé par la
        # probabilité moyenne (0,37 pour une fenêtre de 6), et non une moyenne.
        demi = fenetre // 2
        etendu = np.pad(valeurs, demi, mode="reflect")
        sortie = np.empty(len(valeurs))
        for i in range(len(valeurs)):
            sortie[i] = np.prod(etendu[i : i + fenetre]) / (0.37**fenetre)
        return sortie
    return _moyenne_glissante(valeurs, fenetre)


def profils(sequence: str) -> pd.DataFrame:
    """Tous les profils, résidu par résidu, plus un score composite."""
    sequence = sequence.upper()
    df = pd.DataFrame({"position": np.arange(1, len(sequence) + 1),
                       "residu": list(sequence)})
    for cle in ECHELLES:
        df[cle] = profil_echelle(sequence, cle)

    # Score composite : moyenne des rangs centrés-réduits. L'hydrophilie, la
    # flexibilité, l'accessibilité et le coude bêta vont dans le même sens
    # (surface exposée et mobile). L'antigénicité de Kolaskar mesure autre
    # chose — elle favorise les résidus enfouis — d'où son poids plus faible.
    poids = {
        "hydrophilie_parker": 0.28,
        "accessibilite_emini": 0.26,
        "flexibilite_karplus": 0.22,
        "coude_beta_chou": 0.16,
        "antigenicite_kolaskar": 0.08,
    }
    composite = np.zeros(len(sequence))
    for cle, p in poids.items():
        v = df[cle].to_numpy()
        ecart = v.std()
        centre = (v - v.mean()) / ecart if ecart > 1e-12 else np.zeros_like(v)
        composite += p * centre
    df["score_composite"] = composite
    return df


@dataclass
class EpitopeLineaire:
    debut: int
    fin: int
    peptide: str
    score: float
    rang: int
    hydrophilie: float
    accessibilite: float
    flexibilite: float
    antigenicite: float
    accessible_anticorps: bool = True
    commentaire: str = ""

    @property
    def longueur(self) -> int:
        return self.fin - self.debut + 1


def epitopes_lineaires(
    sequence: str,
    longueur_min: int = 8,
    longueur_max: int = 20,
    maximum: int = 12,
    regions_accessibles: Sequence[tuple[int, int]] | None = None,
) -> list[EpitopeLineaire]:
    """Extrait les régions candidates, triées par score composite décroissant.

    ``regions_accessibles`` restreint la recherche aux domaines réellement
    atteignables par un anticorps (domaines extracellulaires). Sans cette
    restriction, la méthode propose volontiers des régions cytosoliques, qu'un
    anticorps circulant ne rencontrera jamais.
    """
    sequence = sequence.upper()
    df = profils(sequence)
    composite = df["score_composite"].to_numpy()

    # Régions au-dessus du seuil : moyenne plus un demi écart-type
    seuil = composite.mean() + 0.5 * composite.std()
    au_dessus = composite >= seuil

    regions: list[tuple[int, int]] = []
    debut = None
    for i, actif in enumerate(au_dessus):
        if actif and debut is None:
            debut = i
        elif not actif and debut is not None:
            regions.append((debut, i - 1))
            debut = None
    if debut is not None:
        regions.append((debut, len(au_dessus) - 1))

    # Découpage des régions trop longues, rejet des trop courtes
    candidats: list[tuple[int, int]] = []
    for d, f in regions:
        longueur = f - d + 1
        if longueur < longueur_min:
            continue
        if longueur <= longueur_max:
            candidats.append((d, f))
        else:
            pas = longueur_max
            for depart in range(d, f + 1, pas):
                fin = min(depart + longueur_max - 1, f)
                if fin - depart + 1 >= longueur_min:
                    candidats.append((depart, fin))

    def dans_region_accessible(d: int, f: int) -> bool:
        if not regions_accessibles:
            return True
        # Position en base 1 dans UniProt
        return any(
            d + 1 >= rd and f + 1 <= rf for rd, rf in regions_accessibles
        )

    resultats = []
    for d, f in candidats:
        accessible = dans_region_accessible(d, f)
        resultats.append(
            EpitopeLineaire(
                debut=d + 1,
                fin=f + 1,
                peptide=sequence[d : f + 1],
                score=float(composite[d : f + 1].mean()),
                rang=0,
                hydrophilie=float(df["hydrophilie_parker"][d : f + 1].mean()),
                accessibilite=float(df["accessibilite_emini"][d : f + 1].mean()),
                flexibilite=float(df["flexibilite_karplus"][d : f + 1].mean()),
                antigenicite=float(df["antigenicite_kolaskar"][d : f + 1].mean()),
                accessible_anticorps=accessible,
                commentaire=""
                if accessible
                else "Hors domaine extracellulaire : inaccessible à un anticorps "
                     "circulant.",
            )
        )

    # Les régions accessibles passent devant, à score comparable
    resultats.sort(key=lambda e: (e.accessible_anticorps, e.score), reverse=True)
    for i, e in enumerate(resultats[:maximum], 1):
        e.rang = i
    return resultats[:maximum]


def regions_extracellulaires(annotations: dict[str, Any]) -> list[tuple[int, int]]:
    """Déduit les intervalles extracellulaires d'une fiche UniProt.

    Pour une protéine soluble, la séquence entière est accessible, hormis le
    peptide signal. Pour une protéine membranaire, seuls comptent les domaines
    topologiques annotés « Extracellular ».
    """
    carac = annotations.get("caracteristiques", {})
    topologie = carac.get("topologie", [])
    transmembranaires = carac.get("helices_transmembranaires", [])

    extracellulaires = [
        (t["debut"], t["fin"])
        for t in topologie
        if t.get("debut") and t.get("fin")
        and "extracellular" in (t.get("description") or "").lower()
    ]
    if extracellulaires:
        return extracellulaires

    if transmembranaires:
        # Protéine membranaire sans topologie annotée : on ne devine pas.
        return []

    # Protéine soluble : tout est accessible, sauf le peptide signal
    longueur = annotations.get("longueur") or 0
    signal = carac.get("peptide_signal", [])
    debut = (signal[0]["fin"] + 1) if signal and signal[0].get("fin") else 1
    return [(debut, longueur)] if longueur else []


def analyser_lineaire(accession: str, maximum: int = 12) -> dict[str, Any]:
    """Analyse complète des épitopes linéaires d'une cible UniProt."""
    from pgi.moleculaire import api_sources as A

    annotations = A.annotations_uniprot(accession)
    sequence = annotations["sequence"]
    accessibles = regions_extracellulaires(annotations)
    epitopes = epitopes_lineaires(
        sequence, maximum=maximum, regions_accessibles=accessibles or None
    )

    if accessibles:
        portee = (
            f"{len(accessibles)} domaine(s) extracellulaire(s) annoté(s), "
            f"soit {sum(f - d + 1 for d, f in accessibles)} résidus accessibles "
            f"sur {len(sequence)}."
        )
    elif annotations["caracteristiques"]["helices_transmembranaires"]:
        portee = (
            "Protéine membranaire sans topologie annotée dans UniProt : "
            "l'accessibilité des régions proposées n'a pas pu être vérifiée."
        )
    else:
        portee = "Protéine soluble : la séquence mature est entièrement accessible."

    return {
        "accession": accession,
        "nom": annotations["nom"],
        "gene": annotations["gene"],
        "longueur": len(sequence),
        "sequence": sequence,
        "regions_accessibles": accessibles,
        "portee": portee,
        "profils": profils(sequence),
        "epitopes": epitopes,
        "tableau": pd.DataFrame(
            [
                {
                    "Rang": e.rang,
                    "Début": e.debut,
                    "Fin": e.fin,
                    "Longueur": e.longueur,
                    "Peptide": e.peptide,
                    "Score composite": round(e.score, 3),
                    "Hydrophilie (Parker)": round(e.hydrophilie, 2),
                    "Accessibilité (Emini)": round(e.accessibilite, 2),
                    "Flexibilité (Karplus)": round(e.flexibilite, 3),
                    "Antigénicité (Kolaskar)": round(e.antigenicite, 3),
                    "Accessible aux anticorps": "oui" if e.accessible_anticorps
                                                else "non",
                    "Remarque": e.commentaire,
                }
                for e in epitopes
            ]
        ),
        "avertissement": (
            "Les échelles de propension ont une capacité discriminante modeste "
            "(AUC de 0,6 à 0,65 sur les jeux de référence). Ces régions sont des "
            "candidates à tester, pas des épitopes établis."
        ),
    }


# --------------------------------------------------------------------------
# Épitopes conformationnels
# --------------------------------------------------------------------------

#: Surface accessible maximale par résidu (Tien et al., PLoS ONE 2013,
#: valeurs théoriques), pour normaliser l'accessibilité relative.
SURFACE_MAX = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0, "Q": 225.0,
    "E": 223.0, "G": 104.0, "H": 224.0, "I": 197.0, "L": 201.0, "K": 236.0,
    "M": 224.0, "F": 240.0, "P": 159.0, "S": 155.0, "T": 172.0, "W": 285.0,
    "Y": 263.0, "V": 174.0,
}

TROIS_VERS_UNE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}


@dataclass
class EpitopeConformationnel:
    numero: int
    residus: list[tuple[int, str]]
    score: float
    accessibilite_moyenne: float
    protrusion_moyenne: float
    centre: tuple[float, float, float]
    rayon: float

    @property
    def taille(self) -> int:
        return len(self.residus)

    def libelle_residus(self, maximum: int = 14) -> str:
        parts = [f"{aa}{num}" for num, aa in self.residus[:maximum]]
        reste = "…" if len(self.residus) > maximum else ""
        return ", ".join(parts) + reste


def accessibilite_structure(chemin_pdb: Path, chaine: str | None = None) -> pd.DataFrame:
    """Accessibilité relative au solvant et protrusion, résidu par résidu.

    L'accessibilité est calculée par l'algorithme de Shrake-Rupley. La
    protrusion mesure l'écart du résidu au centre de masse, rapporté au rayon
    moyen : un résidu protubérant est plus facilement reconnu par un anticorps.
    """
    from Bio.PDB import PDBParser, ShrakeRupley

    analyseur = PDBParser(QUIET=True)
    structure = analyseur.get_structure("cible", str(chemin_pdb))
    modele = next(structure.get_models())

    sr = ShrakeRupley()
    sr.compute(modele, level="R")

    centres = []
    lignes = []
    for ch in modele:
        if chaine and ch.id != chaine:
            continue
        for residu in ch:
            nom = residu.get_resname().upper()
            if nom not in TROIS_VERS_UNE:
                continue
            aa = TROIS_VERS_UNE[nom]
            atomes = np.array([a.get_coord() for a in residu])
            centre = atomes.mean(axis=0)
            centres.append(centre)
            asa = float(getattr(residu, "sasa", 0.0))
            lignes.append(
                {
                    "chaine": ch.id,
                    "numero": residu.id[1],
                    "residu": aa,
                    "asa": round(asa, 2),
                    "asa_relative": round(asa / SURFACE_MAX[aa], 4),
                    "x": centre[0], "y": centre[1], "z": centre[2],
                    "facteur_b": float(
                        np.mean([a.get_bfactor() for a in residu])
                    ),
                }
            )
    if not lignes:
        raise ValueError(f"Aucun résidu standard lu dans {chemin_pdb}.")

    df = pd.DataFrame(lignes)
    coords = df[["x", "y", "z"]].to_numpy()
    centre_masse = coords.mean(axis=0)
    distances = np.linalg.norm(coords - centre_masse, axis=1)
    df["protrusion"] = (distances / distances.mean()).round(4)
    df["exposé"] = df["asa_relative"] >= 0.20
    return df


def epitopes_conformationnels(
    accessibilite: pd.DataFrame,
    seuil_asa: float = 0.20,
    seuil_protrusion: float = 1.0,
    rayon_contact: float = 10.0,
    taille_min: int = 4,
    maximum: int = 8,
) -> list[EpitopeConformationnel]:
    """Regroupe les résidus exposés et protubérants en amas spatiaux.

    Un épitope conformationnel typique couvre 15 à 25 résidus sur 600 à 900 Å²
    de surface. On retient donc les amas de résidus voisins dans l'espace, dont
    l'accessibilité et la protrusion dépassent les seuils.
    """
    from scipy.spatial import cKDTree

    candidats = accessibilite[
        (accessibilite["asa_relative"] >= seuil_asa)
        & (accessibilite["protrusion"] >= seuil_protrusion)
    ].reset_index(drop=True)
    if candidats.empty:
        return []

    coords = candidats[["x", "y", "z"]].to_numpy()
    arbre = cKDTree(coords)
    paires = arbre.query_pairs(rayon_contact)

    # Union-find pour agréger les résidus en contact
    parent = list(range(len(candidats)))

    def trouver(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in paires:
        ri, rj = trouver(i), trouver(j)
        if ri != rj:
            parent[ri] = rj

    amas: dict[int, list[int]] = {}
    for i in range(len(candidats)):
        amas.setdefault(trouver(i), []).append(i)

    resultats = []
    for indices in amas.values():
        if len(indices) < taille_min:
            continue
        sous = candidats.iloc[indices]
        centre = sous[["x", "y", "z"]].to_numpy().mean(axis=0)
        rayon = float(
            np.linalg.norm(sous[["x", "y", "z"]].to_numpy() - centre, axis=1).max()
        )
        # Score : taille de l'amas, accessibilité et protrusion combinées
        score = float(
            np.log1p(len(indices))
            * sous["asa_relative"].mean()
            * sous["protrusion"].mean()
        )
        resultats.append(
            EpitopeConformationnel(
                numero=0,
                residus=[
                    (int(r.numero), str(r.residu))
                    for r in sous.sort_values("numero").itertuples()
                ],
                score=score,
                accessibilite_moyenne=float(sous["asa_relative"].mean()),
                protrusion_moyenne=float(sous["protrusion"].mean()),
                centre=tuple(float(c) for c in centre),
                rayon=rayon,
            )
        )

    resultats.sort(key=lambda e: e.score, reverse=True)
    for i, e in enumerate(resultats[:maximum], 1):
        e.numero = i
    return resultats[:maximum]


def analyser_conformationnel(
    accession: str, identifiant_pdb: str | None = None, chaine: str | None = None
) -> dict[str, Any]:
    """Analyse conformationnelle à partir d'une structure réelle ou prédite."""
    from pgi.moleculaire import api_sources as A

    annotations = A.annotations_uniprot(accession)
    source = None
    chemin = None

    if identifiant_pdb:
        chemin = A.telecharger_pdb(identifiant_pdb)
        source = f"PDB {identifiant_pdb.upper()} (structure expérimentale)"
    else:
        disponibles = A.structures_pdb_pour(accession)
        if disponibles:
            # On prend la structure de meilleure résolution
            meilleurs = []
            for ident in disponibles[:8]:
                try:
                    d = A.detail_pdb(ident)
                    if d.get("resolution"):
                        meilleurs.append((d["resolution"], ident, d))
                except A.ErreurAPI:
                    continue
            if meilleurs:
                meilleurs.sort()
                resolution, ident, detail = meilleurs[0]
                chemin = A.telecharger_pdb(ident)
                source = (
                    f"PDB {ident} — {detail['methode']}, résolution "
                    f"{resolution} Å"
                )
        if chemin is None:
            chemin = A.telecharger_alphafold(accession)
            if chemin:
                meta = A.alphafold(accession)
                source = (
                    f"AlphaFold DB v{meta['version']} (structure prédite ; le "
                    "facteur B du fichier porte le pLDDT, indice de confiance)"
                )

    if chemin is None:
        return {
            "accession": accession,
            "nom": annotations["nom"],
            "source": None,
            "epitopes": [],
            "tableau": pd.DataFrame(),
            "erreur": (
                "Aucune structure disponible, ni expérimentale ni prédite. "
                "La prédiction conformationnelle est impossible sans structure."
            ),
        }

    acc = accessibilite_structure(chemin, chaine)
    epitopes = epitopes_conformationnels(acc)

    prediction = "AlphaFold" in (source or "")
    avertissement = (
        "Structure prédite : les boucles de faible pLDDT (facteur B inférieur à "
        "70) sont peu fiables, or ce sont justement les régions exposées. "
        "Vérifier la confiance locale avant d'exploiter un épitope."
        if prediction
        else "Structure expérimentale : attention aux régions non résolues, "
             "absentes du fichier, et aux artefacts de cristallisation."
    )

    return {
        "accession": accession,
        "nom": annotations["nom"],
        "gene": annotations["gene"],
        "source": source,
        "chemin_structure": str(chemin),
        "accessibilite": acc,
        "epitopes": epitopes,
        "tableau": pd.DataFrame(
            [
                {
                    "Épitope": e.numero,
                    "Nombre de résidus": e.taille,
                    "Résidus": e.libelle_residus(),
                    "Score": round(e.score, 3),
                    "ASA relative moyenne": round(e.accessibilite_moyenne, 3),
                    "Protrusion moyenne": round(e.protrusion_moyenne, 3),
                    "Rayon de l'amas (Å)": round(e.rayon, 1),
                }
                for e in epitopes
            ]
        ),
        "avertissement": avertissement,
    }


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------


def figure_profils(analyse: dict[str, Any], maximum_residus: int = 1200):
    """Trace les profils de propension et situe les épitopes retenus."""
    import matplotlib.pyplot as plt

    from pgi.config import PALETTE

    df = analyse["profils"]
    if len(df) > maximum_residus:
        df = df.iloc[:maximum_residus]

    fig, axes = plt.subplots(3, 1, figsize=(9.0, 6.2), sharex=True)

    axes[0].plot(df["position"], df["hydrophilie_parker"], color=PALETTE[0],
                 lw=1.0, label="Hydrophilie (Parker)")
    axes[0].axhline(df["hydrophilie_parker"].mean(), color="#888888", ls="--",
                    lw=0.8)
    axes[0].set_ylabel("Hydrophilie")
    axes[0].legend(fontsize=7, loc="upper right")

    axes[1].plot(df["position"], df["flexibilite_karplus"], color=PALETTE[2],
                 lw=1.0, label="Flexibilité (Karplus & Schulz)")
    axes[1].plot(df["position"], df["antigenicite_kolaskar"], color=PALETTE[1],
                 lw=1.0, label="Antigénicité (Kolaskar)")
    axes[1].set_ylabel("Propension")
    axes[1].legend(fontsize=7, loc="upper right")

    axes[2].plot(df["position"], df["score_composite"], color=PALETTE[6], lw=1.1,
                 label="Score composite")
    seuil = analyse["profils"]["score_composite"].mean() + 0.5 * analyse[
        "profils"]["score_composite"].std()
    axes[2].axhline(seuil, color="#b23a55", ls="--", lw=0.9, label="Seuil retenu")
    axes[2].set_ylabel("Score composite")
    axes[2].set_xlabel("Position dans la séquence")
    axes[2].legend(fontsize=7, loc="upper right")

    for e in analyse["epitopes"][:8]:
        if e.debut > len(df):
            continue
        couleur = PALETTE[2] if e.accessible_anticorps else "#b23a55"
        for ax in axes:
            ax.axvspan(e.debut, e.fin, color=couleur, alpha=0.14, linewidth=0)
        axes[2].annotate(
            str(e.rang), ((e.debut + e.fin) / 2, axes[2].get_ylim()[1]),
            fontsize=6.5, ha="center", va="top", color=couleur,
        )

    # Domaines extracellulaires en bas
    for d, f in (analyse.get("regions_accessibles") or [])[:40]:
        axes[0].axvspan(d, f, ymin=0, ymax=0.045, color=PALETTE[0], alpha=0.5,
                        linewidth=0)

    fig.suptitle(
        f"Profils de propension — {analyse['nom'][:62]} ({analyse['accession']})",
        fontsize=10,
    )
    fig.tight_layout()
    return fig


def figure_conformationnel(analyse: dict[str, Any]):
    """Accessibilité et protrusion le long de la chaîne, épitopes surlignés."""
    import matplotlib.pyplot as plt

    from pgi.config import PALETTE

    acc = analyse["accessibilite"]
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 4.6), sharex=True)

    axes[0].fill_between(acc["numero"], acc["asa_relative"], color=PALETTE[0],
                         alpha=0.5, linewidth=0)
    axes[0].axhline(0.20, color="#b23a55", ls="--", lw=0.9,
                    label="Seuil d'exposition (20 %)")
    axes[0].set_ylabel("ASA relative")
    axes[0].legend(fontsize=7)

    axes[1].plot(acc["numero"], acc["protrusion"], color=PALETTE[2], lw=0.9)
    axes[1].axhline(1.0, color="#888888", ls="--", lw=0.8)
    axes[1].set_ylabel("Protrusion")
    axes[1].set_xlabel("Numéro de résidu")

    for e in analyse["epitopes"][:6]:
        numeros = [n for n, _ in e.residus]
        for ax in axes:
            ax.axvspan(min(numeros), max(numeros), color=PALETTE[6], alpha=0.12,
                       linewidth=0)

    fig.suptitle(
        f"Surface et protrusion — {analyse['nom'][:58]}\n{analyse['source']}",
        fontsize=9,
    )
    fig.tight_layout()
    return fig
