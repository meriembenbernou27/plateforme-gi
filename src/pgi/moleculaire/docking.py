"""Docking moléculaire sur les cibles du tube digestif.

Ce que fait ce module, précisément :

1. **Détection de poche** — grille de sondes sur la structure, repérage des
   cavités enfouies par comptage de directions bloquées, dans l'esprit de
   LIGSITE (Hendlich et al., 1997). Les sites de liaison annotés dans UniProt
   et les ligands déjà présents dans le fichier PDB servent de repères.

2. **Préparation du ligand** — conformères 3D engendrés par ETKDG puis
   optimisés par le champ de forces MMFF94 (RDKit). Plusieurs conformères sont
   produits, car la conformation liée est rarement celle de plus basse énergie.

3. **Score d'interaction** — réimplémentation de la fonction de score empirique
   d'AutoDock Vina (Trott & Olson, *J Comput Chem* 2010), avec ses cinq termes
   et leurs poids publiés : deux termes gaussiens d'attraction stérique, un
   terme de répulsion, un terme hydrophobe et un terme de liaison hydrogène.

4. **Recherche** — recuit simulé sur les six degrés de liberté du corps rigide,
   répété sur plusieurs conformères et plusieurs départs aléatoires.

**Honnêteté sur la méthode.** Il s'agit d'un docking *semi-rigide* : le ligand
explore plusieurs conformères pré-calculés, mais ses angles de torsion ne sont
pas optimisés pendant l'amarrage, et le récepteur est tenu pour rigide. Ce
n'est donc pas AutoDock Vina, seulement sa fonction de score dans un moteur de
recherche plus simple. Les énergies obtenues servent à **classer** des ligands
entre eux sur une même cible ; elles ne valent pas comme affinité absolue. Pour
une étude publiable, confronter le classement aux affinités mesurées de ChEMBL,
ce que fait :func:`etalonner_sur_chembl`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from pgi.config import GRAINE

# --------------------------------------------------------------------------
# Types d'atomes et rayons (Vina, tableau X-S)
# --------------------------------------------------------------------------

RAYONS = {
    "C": 1.9, "N": 1.8, "O": 1.7, "S": 2.0, "P": 2.1, "F": 1.5,
    "Cl": 1.8, "Br": 2.0, "I": 2.2, "H": 0.0,
    "Fe": 1.2, "Zn": 1.2, "Mg": 1.2, "Mn": 1.2, "Ca": 1.2, "Cu": 1.2,
}

#: Carbone et halogènes sont hydrophobes au sens de Vina.
HYDROPHOBES = {"C", "F", "Cl", "Br", "I"}

#: Azote et oxygène peuvent donner ou accepter une liaison hydrogène.
POLAIRES = {"N", "O"}

# Poids publiés de la fonction de score Vina
POIDS = {
    "gauss1": -0.035579,
    "gauss2": -0.005156,
    "repulsion": 0.840245,
    "hydrophobe": -0.035069,
    "liaison_h": -0.587439,
    "torsion": 0.05846,
}

DISTANCE_MAX = 8.0  # Å, portée du calcul


# --------------------------------------------------------------------------
# Structures de données
# --------------------------------------------------------------------------


@dataclass
class Atomes:
    """Nuage d'atomes avec leurs propriétés d'interaction."""

    coordonnees: np.ndarray  # (n, 3)
    elements: list[str]
    rayons: np.ndarray
    hydrophobe: np.ndarray
    polaire: np.ndarray

    def __len__(self) -> int:
        return len(self.elements)


def _construire_atomes(coords: np.ndarray, elements: Sequence[str]) -> Atomes:
    elements = [e.capitalize() if len(e) > 1 else e.upper() for e in elements]
    garde = [i for i, e in enumerate(elements) if e != "H"]
    coords = np.asarray(coords, float)[garde]
    elements = [elements[i] for i in garde]
    return Atomes(
        coordonnees=coords,
        elements=elements,
        rayons=np.array([RAYONS.get(e, 1.9) for e in elements]),
        hydrophobe=np.array([e in HYDROPHOBES for e in elements]),
        polaire=np.array([e in POLAIRES for e in elements]),
    )


@dataclass
class Poche:
    numero: int
    centre: np.ndarray
    volume_estime: float
    enfouissement: float
    residus: list[tuple[int, str]]
    source: str = "détection géométrique"
    #: Nœuds de grille de la cavité. Une poche est souvent un canal allongé :
    #: la distance à son centre ne dit pas si un point lui appartient.
    noeuds: np.ndarray | None = None

    def libelle_residus(self, maximum: int = 12) -> str:
        parts = [f"{aa}{num}" for num, aa in self.residus[:maximum]]
        return ", ".join(parts) + ("…" if len(self.residus) > maximum else "")

    def distance_a(self, point: np.ndarray) -> float:
        """Distance au point le plus proche de la cavité, non à son centre."""
        if self.noeuds is None or len(self.noeuds) == 0:
            return float(np.linalg.norm(self.centre - point))
        return float(np.linalg.norm(self.noeuds - point, axis=1).min())

    def centre_le_plus_proche(self, point: np.ndarray) -> np.ndarray:
        """Point de la cavité le plus proche d'une position donnée."""
        if self.noeuds is None or len(self.noeuds) == 0:
            return self.centre
        return self.noeuds[int(np.argmin(np.linalg.norm(self.noeuds - point,
                                                        axis=1)))]


@dataclass
class Pose:
    energie: float
    energie_par_terme: dict[str, float]
    coordonnees: np.ndarray
    conformere: int
    contacts: list[tuple[int, str, float]] = field(default_factory=list)
    liaisons_h: int = 0
    contacts_hydrophobes: int = 0
    #: Numéro de la recherche indépendante qui a produit cette pose.
    recherche: int = 0

    @property
    def constante_estimee(self) -> float:
        """Constante de dissociation estimée, à 298 K.

        Conversion indicative seulement : la fonction de score Vina est
        calibrée en kcal/mol sur un jeu d'entraînement, et sa conversion en Kd
        n'a de valeur que comparative.
        """
        R, T = 0.0019872, 298.15
        return float(np.exp(self.energie / (R * T)))


# --------------------------------------------------------------------------
# Lecture du récepteur
# --------------------------------------------------------------------------


def lire_recepteur(
    chemin_pdb: Path, chaine: str | None = None
) -> tuple[Atomes, pd.DataFrame, list[dict[str, Any]]]:
    """Lit la protéine, ses résidus et les ligands présents dans le fichier."""
    from Bio.PDB import PDBParser

    from pgi.moleculaire.epitopes import TROIS_VERS_UNE

    analyseur = PDBParser(QUIET=True)
    structure = analyseur.get_structure("recepteur", str(chemin_pdb))
    modele = next(structure.get_models())

    coords, elements, appartenance = [], [], []
    residus = []
    heteroatomes: dict[str, list] = {}

    for ch in modele:
        if chaine and ch.id != chaine:
            continue
        for residu in ch:
            nom = residu.get_resname().strip().upper()
            est_eau = nom in ("HOH", "WAT", "DOD")
            est_standard = nom in TROIS_VERS_UNE
            if est_eau:
                continue
            if not est_standard:
                # Ligand co-cristallisé : repère précieux pour situer le site
                cle = f"{nom}_{ch.id}_{residu.id[1]}"
                heteroatomes.setdefault(cle, []).extend(
                    [(a.element, a.get_coord()) for a in residu]
                )
                continue
            for atome in residu:
                if atome.element == "H":
                    continue
                coords.append(atome.get_coord())
                elements.append(atome.element)
                appartenance.append((ch.id, residu.id[1],
                                     TROIS_VERS_UNE[nom]))
            residus.append(
                {
                    "chaine": ch.id,
                    "numero": residu.id[1],
                    "residu": TROIS_VERS_UNE[nom],
                    "x": float(np.mean([a.get_coord()[0] for a in residu])),
                    "y": float(np.mean([a.get_coord()[1] for a in residu])),
                    "z": float(np.mean([a.get_coord()[2] for a in residu])),
                }
            )

    if not coords:
        raise ValueError(f"Aucun atome protéique lu dans {chemin_pdb}.")

    atomes = _construire_atomes(np.array(coords), elements)
    atomes.appartenance = [appartenance[i] for i in range(len(appartenance))
                           if elements[i] != "H"][: len(atomes)]

    ligands = []
    for cle, liste in heteroatomes.items():
        nom, ch_id, numero = cle.rsplit("_", 2)
        positions = np.array([c for _, c in liste])
        if len(positions) < 6:  # ions et petits tampons écartés
            continue
        ligands.append(
            {
                "nom": nom,
                "chaine": ch_id,
                "numero": int(numero),
                "nb_atomes": len(positions),
                "centre": positions.mean(axis=0),
            }
        )
    return atomes, pd.DataFrame(residus), ligands


# --------------------------------------------------------------------------
# Détection de poche
# --------------------------------------------------------------------------


def detecter_poches(
    atomes: Atomes,
    residus: pd.DataFrame,
    ligands: Sequence[dict[str, Any]] = (),
    sites_annotes: Sequence[tuple[int, int]] = (),
    pas: float = 1.0,
    maximum: int = 5,
) -> list[Poche]:
    """Repère les cavités de la surface protéique.

    Une sonde est placée en chaque nœud d'une grille. Un nœud libre d'atome
    mais entouré de protéine dans de nombreuses directions appartient à une
    cavité enfouie, donc à une poche potentielle.
    """
    from scipy.spatial import cKDTree

    coords = atomes.coordonnees
    arbre = cKDTree(coords)

    marge = 3.0
    bas = coords.min(axis=0) - marge
    haut = coords.max(axis=0) + marge
    axes = [np.arange(b, h, pas) for b, h in zip(bas, haut)]
    # Limite de sécurité : une grande protéine engendre trop de nœuds
    if np.prod([len(a) for a in axes]) > 4_000_000:
        pas = 1.4
        axes = [np.arange(b, h, pas) for b, h in zip(bas, haut)]

    grille = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)

    # On écarte les nœuds occupés par un atome et ceux trop loin de la protéine
    distances, _ = arbre.query(grille, k=1)
    libres = grille[(distances > 2.6) & (distances < 7.0)]
    if len(libres) == 0:
        return []

    # Enfouissement : fraction de directions où la protéine est rencontrée
    directions = np.array(
        [
            [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
            [1, 1, 1], [-1, -1, -1], [1, -1, 1], [-1, 1, -1],
            [1, 1, -1], [-1, -1, 1], [1, -1, -1], [-1, 1, 1],
        ],
        dtype=float,
    )
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)

    portees = np.arange(2.0, 11.0, 1.5)
    bloque = np.zeros(len(libres))
    for d in directions:
        touche = np.zeros(len(libres), dtype=bool)
        for r in portees:
            sondes = libres + d * r
            dist, _ = arbre.query(sondes, k=1)
            touche |= dist < 2.4
        bloque += touche
    enfouissement = bloque / len(directions)

    poches_noeuds = libres[enfouissement >= 0.62]
    valeurs = enfouissement[enfouissement >= 0.62]
    if len(poches_noeuds) < 5:
        poches_noeuds = libres[enfouissement >= 0.5]
        valeurs = enfouissement[enfouissement >= 0.5]
    if len(poches_noeuds) < 5:
        return []

    # Agrégation des nœuds voisins en poches
    from scipy.cluster.hierarchy import fcluster, linkage

    if len(poches_noeuds) > 6000:
        choix = np.random.default_rng(GRAINE).choice(
            len(poches_noeuds), 6000, replace=False
        )
        poches_noeuds, valeurs = poches_noeuds[choix], valeurs[choix]

    liens = linkage(poches_noeuds, method="single")
    etiquettes = fcluster(liens, t=1.8 * pas, criterion="distance")

    coords_residus = residus[["x", "y", "z"]].to_numpy()
    arbre_residus = cKDTree(coords_residus)

    poches = []
    for etiquette in np.unique(etiquettes):
        masque = etiquettes == etiquette
        if masque.sum() < 8:
            continue
        noeuds = poches_noeuds[masque]
        centre = noeuds.mean(axis=0)
        volume = float(masque.sum() * pas**3)
        voisins = arbre_residus.query_ball_point(centre, r=10.0)
        liste_residus = [
            (int(residus.iloc[i]["numero"]), str(residus.iloc[i]["residu"]))
            for i in voisins
        ]
        poches.append(
            Poche(
                numero=0,
                centre=centre,
                volume_estime=volume,
                enfouissement=float(valeurs[masque].mean()),
                residus=sorted(liste_residus),
                noeuds=noeuds,
            )
        )

    # Un ligand co-cristallisé désigne le vrai site. On mesure la distance au
    # point le plus proche de la cavité : une poche allongée, comme le canal
    # cyclo-oxygénase, a son centre loin du ligand tout en le contenant.
    #
    # Les cofacteurs structuraux (hème, sucres, détergents de cristallisation)
    # ne désignent pas un site de liaison de médicament : ils sont signalés,
    # sans faire remonter la poche dans le classement.
    COFACTEURS = {"HEM", "NAG", "BOG", "GOL", "EDO", "PEG", "SO4", "PO4",
                  "MES", "TRS", "ACT", "DMS", "FAD", "NAD", "NAP", "FMN"}
    for lig in ligands:
        for p in poches:
            if p.distance_a(lig["centre"]) < 4.0:
                if lig["nom"] in COFACTEURS:
                    p.source = (
                        f"cavité occupée par le cofacteur {lig['nom']} "
                        "(site structural, non médicamenteux)"
                    )
                else:
                    p.source = (
                        f"confirmée par le ligand {lig['nom']} du fichier PDB"
                    )
                    p.volume_estime *= 1.6  # priorité au classement

    poches.sort(key=lambda p: (p.volume_estime * p.enfouissement), reverse=True)
    for i, p in enumerate(poches[:maximum], 1):
        p.numero = i
    return poches[:maximum]


# --------------------------------------------------------------------------
# Préparation du ligand
# --------------------------------------------------------------------------


def preparer_ligand(
    smiles: str, nb_conformeres: int = 12, graine: int = GRAINE
) -> tuple[list[Atomes], dict[str, Any]]:
    """Engendre des conformères 3D à partir d'un SMILES."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")

    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"SMILES illisible : {smiles}")
    molecule = Chem.AddHs(molecule)

    parametres = AllChem.ETKDGv3()
    parametres.randomSeed = graine
    parametres.pruneRmsThresh = 0.5
    identifiants = AllChem.EmbedMultipleConfs(
        molecule, numConfs=nb_conformeres, params=parametres
    )
    if not identifiants:
        parametres.useRandomCoords = True
        identifiants = AllChem.EmbedMultipleConfs(
            molecule, numConfs=nb_conformeres, params=parametres
        )
    if not identifiants:
        raise ValueError(
            f"Aucun conformère 3D n'a pu être engendré pour {smiles}."
        )

    # Optimisation MMFF94, avec repli sur UFF si le champ ne couvre pas la molécule
    try:
        AllChem.MMFFOptimizeMoleculeConfs(molecule, maxIters=600)
        champ = "MMFF94"
    except Exception:
        AllChem.UFFOptimizeMoleculeConfs(molecule, maxIters=600)
        champ = "UFF"

    sans_h = Chem.RemoveHs(molecule)
    conformeres = []
    for cid in range(sans_h.GetNumConformers()):
        conf = sans_h.GetConformer(cid)
        coords = np.array(
            [list(conf.GetAtomPosition(i)) for i in range(sans_h.GetNumAtoms())]
        )
        elements = [a.GetSymbol() for a in sans_h.GetAtoms()]
        conformeres.append(_construire_atomes(coords, elements))

    proprietes = {
        "smiles": smiles,
        "formule": rdMolDescriptors.CalcMolFormula(sans_h),
        "masse": round(Descriptors.MolWt(sans_h), 2),
        "logp": round(Descriptors.MolLogP(sans_h), 2),
        "donneurs_H": Descriptors.NumHDonors(sans_h),
        "accepteurs_H": Descriptors.NumHAcceptors(sans_h),
        "tpsa": round(Descriptors.TPSA(sans_h), 1),
        "liaisons_rotatives": Descriptors.NumRotatableBonds(sans_h),
        "cycles_aromatiques": rdMolDescriptors.CalcNumAromaticRings(sans_h),
        "nb_conformeres": len(conformeres),
        "champ_de_forces": champ,
    }
    proprietes["violations_lipinski"] = sum(
        [
            proprietes["masse"] > 500,
            proprietes["logp"] > 5,
            proprietes["donneurs_H"] > 5,
            proprietes["accepteurs_H"] > 10,
        ]
    )
    # Règle de Veber : biodisponibilité orale
    proprietes["veber_respectee"] = (
        proprietes["liaisons_rotatives"] <= 10 and proprietes["tpsa"] <= 140
    )
    return conformeres, proprietes


# --------------------------------------------------------------------------
# Fonction de score
# --------------------------------------------------------------------------


def scorer(
    recepteur: Atomes,
    ligand_coords: np.ndarray,
    ligand: Atomes,
    nb_torsions: int = 0,
    detail: bool = False,
) -> float | tuple[float, dict[str, float]]:
    """Fonction de score empirique d'AutoDock Vina (Trott & Olson, 2010).

    Les cinq termes portent sur la distance de surface
    ``d = r − R_i − R_j`` entre paires d'atomes lourds.
    """
    from scipy.spatial import cKDTree

    arbre = cKDTree(recepteur.coordonnees)
    paires = arbre.query_ball_point(ligand_coords, r=DISTANCE_MAX)

    termes = {"gauss1": 0.0, "gauss2": 0.0, "repulsion": 0.0,
              "hydrophobe": 0.0, "liaison_h": 0.0}

    for i, voisins in enumerate(paires):
        if not voisins:
            continue
        v = np.array(voisins, dtype=int)
        delta = recepteur.coordonnees[v] - ligand_coords[i]
        r = np.linalg.norm(delta, axis=1)
        d = r - recepteur.rayons[v] - ligand.rayons[i]

        termes["gauss1"] += float(np.exp(-((d / 0.5) ** 2)).sum())
        termes["gauss2"] += float(np.exp(-(((d - 3.0) / 2.0) ** 2)).sum())
        repulsion = np.where(d < 0, d**2, 0.0)
        termes["repulsion"] += float(repulsion.sum())

        if ligand.hydrophobe[i]:
            hydro = recepteur.hydrophobe[v]
            if hydro.any():
                dh = d[hydro]
                valeur = np.clip((1.5 - dh) / 1.0, 0.0, 1.0)
                termes["hydrophobe"] += float(valeur.sum())

        # Liaison hydrogène : une paire polaire donneur/accepteur
        if ligand.polaire[i]:
            pol = recepteur.polaire[v]
            if pol.any():
                dp = d[pol]
                valeur = np.clip(-dp / 0.7, 0.0, 1.0)
                termes["liaison_h"] += float(valeur.sum())

    brut = sum(POIDS[k] * termes[k] for k in termes)
    # Pénalité conformationnelle : plus le ligand a de liaisons rotatives,
    # plus il perd d'entropie en se liant.
    energie = brut / (1 + POIDS["torsion"] * nb_torsions)

    if detail:
        contributions = {k: round(POIDS[k] * termes[k], 4) for k in termes}
        contributions["total_brut"] = round(brut, 4)
        contributions["penalite_torsion"] = round(energie - brut, 4)
        return energie, contributions
    return energie


# --------------------------------------------------------------------------
# Recherche
# --------------------------------------------------------------------------


def _rotation(angles: np.ndarray) -> np.ndarray:
    """Matrice de rotation à partir des trois angles d'Euler."""
    a, b, c = angles
    ca, sa, cb, sb, cc, sc = (
        np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c)
    )
    return np.array(
        [
            [cb * cc, -cb * sc, sb],
            [sa * sb * cc + ca * sc, -sa * sb * sc + ca * cc, -sa * cb],
            [-ca * sb * cc + sa * sc, ca * sb * sc + sa * cc, ca * cb],
        ]
    )


def amarrer(
    recepteur: Atomes,
    conformeres: Sequence[Atomes],
    centre: np.ndarray,
    rayon_boite: float = 11.0,
    nb_departs: int = 14,
    iterations: int = 420,
    nb_torsions: int = 0,
    graine: int = GRAINE,
) -> list[Pose]:
    """Recherche en deux temps de la pose de plus basse énergie.

    **Pourquoi deux temps.** Le recuit simulé est chaotique : deux recherches
    lancées avec des boîtes de 22,988 et 22,990 Å — un écart de 0,008 % —
    donnaient −10,8 et −13,9 kcal/mol, c'est-à-dire deux sites différents.
    Avec peu de départs, trouver le bon site tient alors autant de la chance
    que de la méthode, et rien dans le résultat ne signale que la recherche a
    échoué.

    On procède donc comme AutoDock Vina avec son paramètre d'exhaustivité :

    1. un **balayage** large et bon marché — beaucoup de départs, peu
       d'itérations — qui repère les régions prometteuses de la boîte ;
    2. un **affinement** complet, parti des meilleures poses du balayage.

    Le coût total reste comparable, mais le résultat ne dépend plus d'un
    tirage heureux.

    """
    rng = np.random.default_rng(graine)

    def recuire(conformere, base, translation, angles, nb_pas):
        """Un recuit, depuis une position donnée."""
        coords = base @ _rotation(angles).T + translation
        energie = scorer(recepteur, coords, conformere, nb_torsions)
        meilleure = (energie, coords.copy(), translation.copy(), angles.copy())
        for pas in range(nb_pas):
            temperature = 1.2 * (1 - pas / nb_pas) + 0.05
            amplitude = 1.4 * temperature
            nouvelle_translation = translation + rng.normal(0, amplitude, 3)
            if np.linalg.norm(nouvelle_translation - centre) > rayon_boite:
                nouvelle_translation = translation
            nouveaux_angles = angles + rng.normal(0, 0.45 * temperature, 3)
            nouvelles_coords = (
                base @ _rotation(nouveaux_angles).T + nouvelle_translation
            )
            nouvelle_energie = scorer(
                recepteur, nouvelles_coords, conformere, nb_torsions
            )
            delta = nouvelle_energie - energie
            if delta < 0 or rng.random() < np.exp(
                -delta / max(temperature, 1e-6)
            ):
                translation, angles = nouvelle_translation, nouveaux_angles
                coords, energie = nouvelles_coords, nouvelle_energie
                if energie < meilleure[0]:
                    meilleure = (energie, coords.copy(),
                                 translation.copy(), angles.copy())
        return meilleure

    # --- 1. Balayage : beaucoup de départs, recuit court ------------------
    nb_balayage = max(nb_departs * 4, 32)
    pas_balayage = max(iterations // 4, 60)
    bases = [
        c.coordonnees - c.coordonnees.mean(axis=0) for c in conformeres
    ]
    reperes: list[tuple] = []
    for i_conf, conformere in enumerate(conformeres):
        for _ in range(nb_balayage):
            translation = centre + rng.uniform(
                -rayon_boite / 2, rayon_boite / 2, 3
            )
            angles = rng.uniform(0, 2 * np.pi, 3)
            energie, _, t, a = recuire(
                conformere, bases[i_conf], translation, angles, pas_balayage
            )
            reperes.append((energie, i_conf, t, a))

    # --- 2. Affinement de régions DIVERSES -------------------------------
    #
    # Garder simplement les meilleures poses du balayage ne suffit pas :
    # elles se massent toutes au même endroit, et un site concurrent un peu
    # mieux noté au balayage rafle alors tout l'affinement. Mesuré sur
    # COX-2 / célécoxib, cette sélection naïve manquait le vrai site dans
    # 4 essais sur 9, et les énergies ne permettaient pas de s'en rendre
    # compte : un échec à −11,8 kcal/mol devançait une réussite à −10,6.
    #
    # On retient donc la meilleure pose de chaque région distincte, comme
    # Vina regroupe ses modes : chaque site candidat reçoit un recuit
    # complet, et c'est l'énergie après affinement qui tranche.
    reperes.sort(key=lambda r: r[0])
    separation = 4.5
    nb_a_retenir = max(nb_departs, 10)

    # On travaille sur les indices : un repère contient des tableaux NumPy,
    # qu'on ne peut pas comparer avec `in`.
    choisis: list[int] = []
    for i, repere in enumerate(reperes):
        if len(choisis) >= nb_a_retenir:
            break
        if all(
            np.linalg.norm(repere[2] - reperes[j][2]) >= separation
            for j in choisis
        ):
            choisis.append(i)

    # Si la boîte est petite, les régions distinctes peuvent manquer :
    # on complète avec les meilleures poses restantes.
    if len(choisis) < nb_a_retenir:
        deja = set(choisis)
        for i in range(len(reperes)):
            if len(choisis) >= nb_a_retenir:
                break
            if i not in deja:
                choisis.append(i)

    retenus = [reperes[i] for i in choisis]

    poses: list[Pose] = []
    for _, i_conf, translation, angles in retenus:
        conformere = conformeres[i_conf]
        _, coords, _, _ = recuire(
            conformere, bases[i_conf], translation, angles, iterations
        )
        energie_finale, termes = scorer(
            recepteur, coords, conformere, nb_torsions, detail=True
        )
        poses.append(
            Pose(
                energie=energie_finale,
                energie_par_terme=termes,
                coordonnees=coords,
                conformere=i_conf,
            )
        )

    poses.sort(key=lambda p: p.energie)
    return poses


def regrouper_en_sites(
    poses: Sequence[Pose], separation: float = 6.0
) -> list[dict[str, Any]]:
    """Regroupe les poses par site de liaison, et classe les sites.

    Une pose isolée ne dit pas grand-chose : ce qui compte est de savoir si
    toutes les bonnes poses désignent le même endroit, ou si plusieurs sites
    se disputent le ligand avec des scores voisins. Dans ce second cas, le
    résultat doit être présenté comme incertain, pas comme une réponse.
    """
    sites: list[dict[str, Any]] = []
    for pose in sorted(poses, key=lambda p: p.energie):
        centre = pose.coordonnees.mean(axis=0)
        for site in sites:
            if float(np.linalg.norm(centre - site["centre"])) < separation:
                site["poses"].append(pose)
                site["recherches"].add(getattr(pose, "recherche", 0))
                break
        else:
            sites.append(
                {"centre": centre, "poses": [pose],
                 "energie": pose.energie, "numero": len(sites) + 1,
                 "recherches": {getattr(pose, "recherche", 0)}}
            )
    for site in sites:
        site["nb_recherches"] = len(site["recherches"])
    return sites


def juger_fiabilite(
    sites: Sequence[dict[str, Any]], nb_recherches: int = 1, marge: float = 2.0
) -> dict[str, Any]:
    """Dit si le résultat est digne de confiance — et le plus souvent, non.

    Deux faits mesurés sur ce moteur, avec COX-2 et le célécoxib (PDB 3LN1),
    dont la réponse est connue :

    - **La recherche est chaotique.** Deux boîtes de 22,988 et 22,990 Å — un
      écart de 0,008 % — conduisaient à deux sites différents, distants de
      24 Å.
    - **Le score ne les départage pas.** Sur neuf recherches, la bonne pose
      sortait cinq fois ; et une pose fausse à −11,8 kcal/mol devançait une
      pose juste à −10,6.

    Un seul calcul peut donc être net *et* faux. La seule mesure de confiance
    qui tienne est **l'accord entre recherches indépendantes** : si plusieurs
    recherches, parties de graines différentes, désignent le même site, le
    résultat vaut quelque chose ; sinon, il ne vaut rien, quelle que soit
    l'énergie affichée.
    """
    if not sites:
        return {"fiable": False, "accord": 0.0, "ecart": 0.0,
                "verdict": "Aucune pose exploitable."}

    premier = sites[0]
    accord = premier.get("nb_recherches", 1) / max(nb_recherches, 1)
    ecart = (
        abs(sites[1]["energie"] - premier["energie"])
        if len(sites) > 1 else float("inf")
    )

    if nb_recherches < 2:
        return {
            "fiable": False, "accord": accord, "ecart": ecart,
            "verdict": (
                "Une seule recherche : impossible de savoir si ce site est le "
                "bon ou un simple hasard du recuit. Relancez avec plusieurs "
                "répétitions pour obtenir un jugement."
            ),
        }

    if accord >= 0.75 and ecart >= marge:
        return {
            "fiable": True, "accord": accord, "ecart": ecart,
            "verdict": (
                f"{premier['nb_recherches']} recherches sur {nb_recherches} "
                f"désignent ce site, qui devance le suivant de {ecart:.2f} "
                "kcal/mol. Résultat cohérent."
            ),
        }

    if accord >= 0.75:
        return {
            "fiable": False, "accord": accord, "ecart": ecart,
            "verdict": (
                f"Les recherches s'accordent sur le site "
                f"({premier['nb_recherches']}/{nb_recherches}), mais il ne "
                f"devance le suivant que de {ecart:.2f} kcal/mol, moins que "
                "l'erreur type de la fonction de score (environ 2 kcal/mol). "
                "La position est reproductible ; le classement, non."
            ),
        }

    return {
        "fiable": False, "accord": accord, "ecart": ecart,
        "verdict": (
            f"Les recherches ne s'accordent pas : seulement "
            f"{premier['nb_recherches']} sur {nb_recherches} retiennent ce "
            "site. Le résultat n'est pas reproductible — ne le présentez pas "
            "comme une prédiction. Augmentez le nombre de répétitions, ou "
            "tenez les sites listés pour autant d'hypothèses à départager "
            "autrement."
        ),
    }


def analyser_contacts(
    pose: Pose,
    recepteur: Atomes,
    residus: pd.DataFrame,
    ligand: Atomes,
    seuil: float = 4.2,
) -> pd.DataFrame:
    """Liste les résidus en contact avec la pose et la nature du contact."""
    from scipy.spatial import cKDTree

    arbre = cKDTree(recepteur.coordonnees)
    coords_residus = residus[["x", "y", "z"]].to_numpy()
    arbre_residus = cKDTree(coords_residus)

    contacts: dict[tuple, dict] = {}
    for i, position in enumerate(pose.coordonnees):
        voisins = arbre.query_ball_point(position, r=seuil)
        for j in voisins:
            r = float(np.linalg.norm(recepteur.coordonnees[j] - position))
            d = r - recepteur.rayons[j] - ligand.rayons[i]
            # Résidu le plus proche de cet atome du récepteur
            _, idx = arbre_residus.query(recepteur.coordonnees[j], k=1)
            ligne = residus.iloc[int(idx)]
            cle = (int(ligne["numero"]), str(ligne["residu"]))
            nature = "stérique"
            if ligand.polaire[i] and recepteur.polaire[j] and d < 0.4:
                nature = "liaison hydrogène"
            elif ligand.hydrophobe[i] and recepteur.hydrophobe[j] and d < 1.2:
                nature = "contact hydrophobe"
            actuel = contacts.get(cle)
            if actuel is None or r < actuel["distance"]:
                contacts[cle] = {"distance": r, "nature": nature}
            elif nature == "liaison hydrogène":
                actuel["nature"] = nature

    lignes = [
        {
            "Résidu": f"{aa}{num}",
            "Numéro": num,
            "Distance minimale (Å)": round(info["distance"], 2),
            "Nature du contact": info["nature"],
        }
        for (num, aa), info in contacts.items()
    ]
    df = pd.DataFrame(lignes).sort_values("Distance minimale (Å)")
    pose.liaisons_h = int((df["Nature du contact"] == "liaison hydrogène").sum()) \
        if not df.empty else 0
    pose.contacts_hydrophobes = int(
        (df["Nature du contact"] == "contact hydrophobe").sum()
    ) if not df.empty else 0
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------
# Enchaînement complet
# --------------------------------------------------------------------------


def docker(
    accession: str,
    smiles: str,
    nom_ligand: str = "ligand",
    identifiant_pdb: str | None = None,
    chaine: str | None = None,
    numero_poche: int = 1,
    nb_conformeres: int = 8,
    nb_departs: int = 12,
    nb_recherches: int = 3,
) -> dict[str, Any]:
    """Amarre un ligand sur une cible du tube digestif, de bout en bout."""
    from pgi.moleculaire import api_sources as A
    from pgi.moleculaire.cibles_gi import CIBLES

    cible = next(
        (c for c in CIBLES.values() if c.accession == accession), None
    )

    # Structure
    if identifiant_pdb:
        chemin = A.telecharger_pdb(identifiant_pdb)
        source = f"PDB {identifiant_pdb.upper()}"
    else:
        disponibles = A.structures_pdb_pour(accession)
        chemin, source = None, None
        for ident in disponibles[:6]:
            try:
                chemin = A.telecharger_pdb(ident)
                detail = A.detail_pdb(ident)
                source = (
                    f"PDB {ident} — {detail['methode']}, "
                    f"résolution {detail.get('resolution')} Å"
                )
                break
            except A.ErreurAPI:
                continue
        if chemin is None:
            chemin = A.telecharger_alphafold(accession)
            source = "AlphaFold DB (structure prédite)"
    if chemin is None:
        raise RuntimeError(
            f"Aucune structure disponible pour {accession} : docking impossible."
        )

    recepteur, residus, ligands_pdb = lire_recepteur(chemin, chaine)
    poches = detecter_poches(recepteur, residus, ligands_pdb)
    if not poches:
        raise RuntimeError("Aucune poche détectée sur cette structure.")
    poche = poches[min(numero_poche - 1, len(poches) - 1)]

    conformeres, proprietes = preparer_ligand(smiles, nb_conformeres)

    # La boîte de recherche doit couvrir la poche, pas une sphère arbitraire.
    # Le centroïde d'un canal allongé peut tomber à plus de 10 Å de la zone
    # qui lie réellement le ligand : avec la boîte par défaut de ±5,5 Å, le
    # vrai site reste alors hors d'atteinte et le docking rapporte en silence
    # une pose plausible au mauvais endroit.
    #
    # Mesuré sur COX-2 / célécoxib (PDB 3LN1), poche de 4427 Å³ dont le
    # centroïde est à 10,6 Å du ligand cristallisé :
    #     boîte 11 → −10,80 kcal/mol, écart 0,34 Å
    #     boîte 22 → −14,03 kcal/mol, écart 0,48 Å
    #     boîte 30 → −13,77 kcal/mol, écart 0,64 Å
    # Répartir plusieurs points de départ dans la cavité a été essayé et
    # dégrade nettement le résultat (écart 21 Å) : la recherche se disperse
    # dans les sillons de surface, qui appartiennent à la même composante
    # connexe que la poche.
    rayon_boite = float(np.clip(1.4 * poche.volume_estime ** (1 / 3), 11.0, 24.0))

    # Plusieurs recherches indépendantes : c'est leur accord, et non
    # l'énergie d'une seule, qui dit si le résultat vaut quelque chose.
    poses: list[Pose] = []
    for i_recherche in range(max(1, nb_recherches)):
        lot = amarrer(
            recepteur,
            conformeres,
            poche.centre,
            rayon_boite=rayon_boite,
            nb_departs=nb_departs,
            nb_torsions=proprietes["liaisons_rotatives"],
            graine=GRAINE + 1009 * i_recherche,
        )
        for pose in lot:
            pose.recherche = i_recherche
        poses.extend(lot)
    poses.sort(key=lambda p: p.energie)

    meilleure = poses[0]
    contacts = analyser_contacts(meilleure, recepteur, residus,
                                conformeres[meilleure.conformere])
    sites = regrouper_en_sites(poses)
    fiabilite = juger_fiabilite(sites, nb_recherches=max(1, nb_recherches))

    # Chaque site porte ses propres contacts : afficher la pose d'un site
    # avec les contacts d'un autre serait faux.
    for site in sites[:6]:
        tete = site["poses"][0]
        site["contacts"] = analyser_contacts(
            tete, recepteur, residus, conformeres[tete.conformere]
        )

    return {
        "cible": {
            "accession": accession,
            "gene": cible.gene if cible else "—",
            "nom": cible.nom if cible else accession,
            "compartiment": cible.compartiment if cible else "—",
        },
        "ligand": {"nom": nom_ligand, **proprietes},
        "structure": {"source": source, "chemin": str(chemin),
                      "chaine": chaine,
                      "nb_atomes_recepteur": len(recepteur),
                      "ligands_co_cristallises": [l["nom"] for l in ligands_pdb]},
        # Nécessaires à la vue 3D et au diagramme : la pose ne porte que des
        # coordonnées, il faut savoir de quels atomes il s'agit.
        "sites": sites,
        "fiabilite": fiabilite,
        "residus": residus,
        "conformeres_elements": [list(c.elements) for c in conformeres],
        "poches": poches,
        "poche_retenue": poche,
        "poses": poses[:10],
        "meilleure_pose": meilleure,
        "contacts": contacts,
        "tableau_poses": pd.DataFrame(
            [
                {
                    "Rang": i + 1,
                    "Énergie (kcal/mol)": round(p.energie, 3),
                    "Conformère": p.conformere + 1,
                    "Gauss 1": p.energie_par_terme["gauss1"],
                    "Gauss 2": p.energie_par_terme["gauss2"],
                    "Répulsion": p.energie_par_terme["repulsion"],
                    "Hydrophobe": p.energie_par_terme["hydrophobe"],
                    "Liaison H": p.energie_par_terme["liaison_h"],
                }
                for i, p in enumerate(poses[:10])
            ]
        ),
        "avertissement": (
            "Docking semi-rigide : conformères pré-calculés, récepteur rigide, "
            "torsions non optimisées pendant l'amarrage. Les énergies classent "
            "les ligands entre eux, elles ne valent pas comme affinité absolue. "
            + fiabilite["verdict"]
        ),
    }


def comparer_ligands(
    accession: str,
    ligands: dict[str, str],
    identifiant_pdb: str | None = None,
    **kwargs,
) -> pd.DataFrame:
    """Amarre plusieurs ligands sur la même cible et les classe."""
    lignes = []
    for nom, smiles in ligands.items():
        try:
            r = docker(accession, smiles, nom, identifiant_pdb, **kwargs)
            p = r["meilleure_pose"]
            lignes.append(
                {
                    "Ligand": nom,
                    "Énergie (kcal/mol)": round(p.energie, 3),
                    "Kd estimée (µM)": round(p.constante_estimee * 1e6, 3),
                    "Liaisons hydrogène": p.liaisons_h,
                    "Contacts hydrophobes": p.contacts_hydrophobes,
                    "Masse": r["ligand"]["masse"],
                    "logP": r["ligand"]["logp"],
                    "Liaisons rotatives": r["ligand"]["liaisons_rotatives"],
                    "Violations de Lipinski": r["ligand"]["violations_lipinski"],
                    "Veber respectée": "oui" if r["ligand"]["veber_respectee"]
                                       else "non",
                    "Résidus de contact": ", ".join(
                        r["contacts"]["Résidu"].head(6)
                    ),
                }
            )
        except Exception as e:
            lignes.append({"Ligand": nom,
                           "Énergie (kcal/mol)": None,
                           "Résidus de contact": f"ÉCHEC : {type(e).__name__}"})
    df = pd.DataFrame(lignes)
    if "Énergie (kcal/mol)" in df:
        df = df.sort_values("Énergie (kcal/mol)", na_position="last")
    return df.reset_index(drop=True)


def etalonner_sur_chembl(
    accession: str,
    identifiant_pdb: str | None = None,
    nb_molecules: int = 12,
    **kwargs,
) -> dict[str, Any]:
    """Confronte le classement du docking aux affinités mesurées de ChEMBL.

    C'est la seule façon honnête de savoir si le score a un sens sur cette
    cible : on corrèle l'énergie calculée au pChEMBL mesuré. Une corrélation de
    Spearman faible signifie que le score ne discrimine pas, et qu'il ne faut
    pas s'y fier pour cette cible.
    """
    from scipy import stats

    from pgi.moleculaire import api_sources as A

    cibles = A.chembl_cible_depuis_uniprot(accession)
    if not cibles:
        return {"erreur": f"Aucune cible ChEMBL pour {accession}."}

    activites = A.chembl_bioactivites(cibles[0]["chembl_id"], limite=250)
    activites = activites.dropna(subset=["pChEMBL"])
    if activites.empty:
        return {"erreur": "Aucune bioactivité avec pChEMBL pour cette cible."}

    # On prend un éventail d'affinités, pas seulement les meilleures
    activites = activites.drop_duplicates("Molécule")
    echantillon = pd.concat(
        [activites.head(nb_molecules // 2), activites.tail(nb_molecules // 2)]
    ).drop_duplicates("Molécule")

    lignes = []
    for _, ligne in echantillon.iterrows():
        try:
            molecule = A.chembl_molecule(ligne["Molécule"])
            if not molecule.get("smiles"):
                continue
            r = docker(accession, molecule["smiles"], molecule["nom"],
                       identifiant_pdb, **kwargs)
            lignes.append(
                {
                    "Molécule": molecule["nom"],
                    "ChEMBL": ligne["Molécule"],
                    "pChEMBL mesuré": float(ligne["pChEMBL"]),
                    "Type de mesure": ligne["Type"],
                    "Énergie calculée (kcal/mol)": round(
                        r["meilleure_pose"].energie, 3
                    ),
                }
            )
        except Exception:
            continue

    df = pd.DataFrame(lignes)
    if len(df) < 4:
        return {"erreur": "Trop peu de molécules amarrées pour un étalonnage.",
                "tableau": df}

    rho, p = stats.spearmanr(df["pChEMBL mesuré"],
                             -df["Énergie calculée (kcal/mol)"])
    r_pearson, p_pearson = stats.pearsonr(
        df["pChEMBL mesuré"], -df["Énergie calculée (kcal/mol)"]
    )

    if p < 0.05 and rho > 0.5:
        verdict = (
            "Le score suit les affinités mesurées : le classement est "
            "exploitable sur cette cible."
        )
    elif rho > 0.3:
        verdict = (
            "Corrélation faible : le score distingue les extrêmes mais ne "
            "hiérarchise pas finement. À utiliser avec prudence."
        )
    else:
        verdict = (
            "Aucune corrélation : sur cette cible, le score ne prédit pas "
            "l'affinité. Ne pas s'en servir pour trier des candidats."
        )

    return {
        "tableau": df,
        "spearman_rho": round(float(rho), 4),
        "spearman_p": float(p),
        "pearson_r": round(float(r_pearson), 4),
        "n": len(df),
        "verdict": verdict,
        "cible_chembl": cibles[0],
    }
