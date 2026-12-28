"""Agent qui lit une consigne en français et prépare un docking.

L'utilisateur écrit ce qu'il veut en une phrase :

    « amarre le célécoxib sur COX-2 »
    « docking de l'oméprazole sur la pompe à protons de l'estomac »
    « CC(=O)OC1=CC=CC=C1C(O)=O sur PTGS1 dans le côlon »
    « je veux tester l'ibuprofène sur les tissus du rectum »

L'agent en tire la molécule et la cible, puis lance l'amarrage.

Un principe tenu partout : **l'agent ne devine jamais en silence**. S'il
hésite entre plusieurs cibles, il le dit et propose ; s'il ne trouve pas la
molécule, il le dit. Une plateforme qui choisit à votre place sans le signaler
produit des résultats qu'on ne peut pas défendre.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from pgi.config import TUBE_DIGESTIF
from pgi.moleculaire.cibles_gi import CIBLES, Cible

# --------------------------------------------------------------------------
# Molécules connues de la plateforme
# --------------------------------------------------------------------------

#: SMILES de molécules courantes en recherche digestive. Chaque structure a
#: été reprise de PubChem ; les synonymes couvrent les graphies françaises.
MOLECULES: dict[str, dict[str, Any]] = {
    "celecoxib": {
        "nom": "Célécoxib",
        "smiles": "CC1=CC=C(C=C1)C1=CC(=NN1C1=CC=C(C=C1)S(N)(=O)=O)C(F)(F)F",
        "synonymes": ("celecoxib", "celebrex"),
        "cibles": ("PTGS2",),
        "note": "Inhibiteur sélectif de COX-2.",
    },
    "omeprazole": {
        "nom": "Oméprazole",
        "smiles": "CC1=CN=C(C(=C1OC)C)CS(=O)C1=NC2=C(N1)C=C(C=C2)OC",
        "synonymes": ("omeprazole", "mopral", "ipp", "prazole"),
        "cibles": ("ATP4A",),
        "note": "Inhibiteur de la pompe à protons gastrique.",
    },
    "ibuprofene": {
        "nom": "Ibuprofène",
        "smiles": "CC(C)CC1=CC=C(C=C1)C(C)C(O)=O",
        "synonymes": ("ibuprofene", "ibuprofen", "advil", "nurofen"),
        "cibles": ("PTGS1", "PTGS2"),
        "note": "Anti-inflammatoire non stéroïdien non sélectif.",
    },
    "aspirine": {
        "nom": "Aspirine",
        "smiles": "CC(=O)OC1=CC=CC=C1C(O)=O",
        "synonymes": ("aspirine", "aspirin", "acide acetylsalicylique"),
        "cibles": ("PTGS1", "PTGS2"),
        "note": "Acétyle irréversiblement la sérine du site actif de COX.",
    },
    "indometacine": {
        "nom": "Indométacine",
        "smiles": "COC1=CC2=C(C=C1)N(C(=O)C2CC(O)=O)C(=O)C1=CC=C(Cl)C=C1",
        "synonymes": ("indometacine", "indomethacin", "indocid"),
        "cibles": ("PTGS1", "PTGS2"),
        "note": "AINS puissant, ulcérogène : modèle classique de lésion gastrique.",
    },
    "naproxene": {
        "nom": "Naproxène",
        "smiles": "COC1=CC2=C(C=C1)C=C(C=C2)C(C)C(O)=O",
        "synonymes": ("naproxene", "naproxen", "apranax"),
        "cibles": ("PTGS1", "PTGS2"),
        "note": "AINS non sélectif.",
    },
    "tofacitinib": {
        "nom": "Tofacitinib",
        "smiles": "CC1CCN(CC1N(C)C1=NC=NC2=C1C=CN2)C(=O)CC#N",
        "synonymes": ("tofacitinib", "xeljanz"),
        "cibles": ("JAK1",),
        "note": "Inhibiteur de JAK, utilisé dans la rectocolite hémorragique.",
    },
    "mesalazine": {
        "nom": "Mésalazine",
        "smiles": "NC1=CC(=C(C=C1)C(O)=O)O",
        "synonymes": ("mesalazine", "mesalamine", "5-asa", "pentasa"),
        "cibles": ("PTGS2", "PTGS1"),
        "note": "Acide 5-aminosalicylique, traitement local des MICI.",
    },
    "loperamide": {
        "nom": "Lopéramide",
        "smiles": "CN(C)C(=O)C(CCN1CCC(O)(CC1)C1=CC=C(Cl)C=C1)(C1=CC=CC=C1)C1=CC=CC=C1",
        "synonymes": ("loperamide", "imodium"),
        "cibles": (),
        "note": "Agoniste opioïde µ périphérique, ralentit le transit.",
    },
    "ondansetron": {
        "nom": "Ondansétron",
        "smiles": "CC1=NC=CN1CC1CCC2=C(C1=O)C1=CC=CC=C1N2C",
        "synonymes": ("ondansetron", "zophren", "zofran"),
        "cibles": ("HTR3A",),
        "note": "Antagoniste du récepteur 5-HT3, antiémétique.",
    },
    "linaclotide": {
        "nom": "Linaclotide",
        "smiles": "",
        "synonymes": ("linaclotide", "constella"),
        "cibles": ("GUCY2C",),
        "note": "Peptide : trop gros pour ce moteur de docking.",
    },
    "sulfasalazine": {
        "nom": "Sulfasalazine",
        "smiles": "OC(=O)C1=CC(=CC=C1O)N=NC1=CC=C(C=C1)S(=O)(=O)NC1=CC=CC=N1",
        "synonymes": ("sulfasalazine", "salazopyrine"),
        "cibles": ("PTGS2",),
        "note": "Promédicament scindé par le microbiote colique.",
    },
}


def _sans_accents(texte: str) -> str:
    sans = unicodedata.normalize("NFD", texte.lower())
    return "".join(c for c in sans if unicodedata.category(c) != "Mn")


MOTIF_SMILES = re.compile(r"^[A-Za-z0-9@+\-\[\]()=#$%/\\.*]{4,}$")

#: Jetons qui ressemblent à un SMILES mais n'en sont pas : noms de gènes,
#: alias de cibles, identifiants PDB. `COX-2`, `JAK1` et `3N8Y` passent tous
#: un simple filtre de caractères — seule l'analyse chimique les écarte.
_NON_SMILES = {
    "COX-1", "COX-2", "COX1", "COX2", "5-HT3", "5HT3", "PH", "ADN", "ARN",
    "IC50", "CI50", "CE50", "EC50", "KD", "KI",
} | {g.upper() for g in CIBLES}


def ressemble_a_un_smiles(mot: str) -> bool:
    """Un mot est un SMILES si RDKit en fait une molécule, pas autrement.

    Les heuristiques de forme se trompent : `COX-2` et `JAK1` contiennent un
    chiffre et des majuscules, comme un SMILES. Le seul juge fiable est
    l'analyseur chimique lui-même. On exige en plus une taille minimale, car
    `ON` ou `CC` sont des SMILES valides mais ne sont jamais ce que
    l'utilisateur a voulu écrire.
    """
    if " " in mot or len(mot) < 4:
        return False
    if mot.upper() in _NON_SMILES:
        return False
    if re.fullmatch(r"[1-9][A-Za-z0-9]{3}", mot):  # identifiant PDB
        return False
    if not MOTIF_SMILES.match(mot):
        return False
    try:
        from rdkit import Chem
        from rdkit import RDLogger

        RDLogger.DisableLog("rdApp.*")
        molecule = Chem.MolFromSmiles(mot)
    except ImportError:
        # Sans RDKit, on reste prudent : on n'accepte que les mots portant un
        # signe qu'aucun nom de protéine n'utilise.
        return bool(set("()[]=#") & set(mot))
    return molecule is not None and molecule.GetNumHeavyAtoms() >= 6


# --------------------------------------------------------------------------
# Lecture de la consigne
# --------------------------------------------------------------------------

@dataclass
class Plan:
    """Ce que l'agent a compris, et ce qu'il n'a pas pu trancher."""

    molecule: str | None = None
    nom_molecule: str = ""
    source_molecule: str = ""
    cible: Cible | None = None
    source_cible: str = ""
    segment: str | None = None
    candidats_cibles: list[Cible] = field(default_factory=list)
    identifiant_pdb: str | None = None
    avertissements: list[str] = field(default_factory=list)
    raison: str = ""

    @property
    def complet(self) -> bool:
        return bool(self.molecule) and self.cible is not None


def _chercher_molecule(consigne: str, brut: str) -> tuple[
    str | None, str, str, list[str]
]:
    """Rend (smiles, nom, origine, avertissements)."""
    avertissements: list[str] = []

    # 1. Un SMILES écrit directement dans la consigne
    for mot in brut.split():
        mot = mot.strip(",;:«»\"'")
        if ressemble_a_un_smiles(mot):
            return mot, "molécule fournie", "SMILES lu dans la consigne", []

    # 2. Une molécule du catalogue, par nom ou synonyme
    for cle, info in MOLECULES.items():
        noms = (cle, _sans_accents(info["nom"])) + info["synonymes"]
        for nom in noms:
            if re.search(rf"\b{re.escape(_sans_accents(nom))}\b", consigne):
                if not info["smiles"]:
                    avertissements.append(
                        f"{info['nom']} : {info['note']} Choisissez une petite "
                        "molécule, ou fournissez un SMILES."
                    )
                    return None, info["nom"], "catalogue", avertissements
                return (info["smiles"], info["nom"],
                        f"catalogue de la plateforme — {info['note']}",
                        avertissements)

    return None, "", "", avertissements


def _chercher_cible(consigne: str) -> tuple[
    Cible | None, str, str | None, list[Cible], list[str]
]:
    """Rend (cible, origine, segment, candidats, avertissements)."""
    avertissements: list[str] = []

    # 1. Un gène nommé explicitement
    for cle, cible in CIBLES.items():
        if re.search(rf"\b{re.escape(_sans_accents(cle))}\b", consigne):
            return cible, f"gène {cible.gene} nommé dans la consigne", None, [], []

    # 2. Un alias courant
    ALIAS = {
        "cox-2": "PTGS2", "cox2": "PTGS2", "cyclooxygenase 2": "PTGS2",
        "cox-1": "PTGS1", "cox1": "PTGS1", "cyclooxygenase 1": "PTGS1",
        "pompe a protons": "ATP4A", "pompe à protons": "ATP4A",
        "h+/k+ atpase": "ATP4A", "atpase gastrique": "ATP4A",
        "recepteur de la gastrine": "CCKBR", "gastrine": "CCKBR",
        "5-ht3": "HTR3A", "serotonine 3": "HTR3A",
        "tnf-alpha": "TNF", "tnf alpha": "TNF",
        "integrine alpha4": "ITGA4", "jak": "JAK1",
        "guanylate cyclase": "GUCY2C", "mucine": "MUC2",
        "claudine": "CLDN2", "occludine": "OCLN",
    }
    for alias, gene in ALIAS.items():
        if _sans_accents(alias) in consigne and gene in CIBLES:
            return (CIBLES[gene],
                    f"« {alias} » reconnu comme {gene}", None, [], [])

    # 3. Un segment du tube digestif : plusieurs cibles possibles
    for cle, info in TUBE_DIGESTIF.items():
        noms = [_sans_accents(cle), _sans_accents(info["nom"])]
        if cle == "estomac":
            noms += ["gastrique", "gastro"]
        elif cle == "colon":
            noms += ["colique", "colorectal"]
        elif cle == "oesophage":
            noms += ["oesophagien"]
        elif cle == "rectum":
            noms += ["rectal", "rectocolite"]
        elif cle == "duodenum":
            noms += ["duodenal"]
        for nom in noms:
            if re.search(rf"\b{re.escape(nom)}", consigne):
                candidats = [
                    c for c in CIBLES.values()
                    if cle in c.segments and c.compartiment != "cytosol"
                ] or [c for c in CIBLES.values() if cle in c.segments]
                if not candidats:
                    continue
                avertissements.append(
                    f"Vous avez indiqué un tissu ({info['nom']}) et non une "
                    f"cible précise. {len(candidats)} cibles y sont exprimées : "
                    "l'amarrage porte sur une protéine, pas sur un tissu. "
                    "Choisissez-en une."
                )
                return None, f"segment {info['nom']}", cle, candidats, avertissements

    return None, "", None, [], avertissements


def lire_consigne(texte: str) -> Plan:
    """Analyse une consigne libre et rend le plan de docking."""
    brut = (texte or "").strip()
    consigne = _sans_accents(brut)
    plan = Plan()

    if not brut:
        plan.raison = "Consigne vide."
        return plan

    smiles, nom, origine, av1 = _chercher_molecule(consigne, brut)
    plan.molecule, plan.nom_molecule, plan.source_molecule = smiles, nom, origine
    plan.avertissements += av1

    cible, source, segment, candidats, av2 = _chercher_cible(consigne)
    plan.cible, plan.source_cible = cible, source
    plan.segment, plan.candidats_cibles = segment, candidats
    plan.avertissements += av2

    # Un identifiant PDB écrit dans la consigne : 4 caractères, un chiffre
    # puis trois alphanumériques, comme 3LN1.
    for mot in brut.split():
        mot = mot.strip(",;:.()").upper()
        if re.fullmatch(r"[1-9][A-Z0-9]{3}", mot) and mot not in {
            "COX1", "COX2", "5HT3"
        }:
            plan.identifiant_pdb = mot
            break

    # Cohérence entre la molécule et la cible retenue
    if plan.cible and plan.nom_molecule:
        cle = next(
            (k for k, v in MOLECULES.items() if v["nom"] == plan.nom_molecule),
            None,
        )
        if cle and MOLECULES[cle]["cibles"]:
            attendues = MOLECULES[cle]["cibles"]
            if plan.cible.gene not in attendues:
                plan.avertissements.append(
                    f"{plan.nom_molecule} agit habituellement sur "
                    f"{', '.join(attendues)}, pas sur {plan.cible.gene}. "
                    "L'amarrage se fera quand même : un score défavorable sera "
                    "alors une information, pas une erreur."
                )

    # Motif de la décision, écrit en clair
    morceaux = []
    if plan.molecule:
        morceaux.append(f"molécule : {plan.nom_molecule} ({plan.source_molecule})")
    else:
        morceaux.append("molécule non reconnue")
    if plan.cible:
        morceaux.append(f"cible : {plan.cible.gene} — {plan.source_cible}")
    elif plan.candidats_cibles:
        morceaux.append(f"cible à préciser parmi {len(plan.candidats_cibles)}")
    else:
        morceaux.append("cible non reconnue")
    if plan.identifiant_pdb:
        morceaux.append(f"structure imposée : PDB {plan.identifiant_pdb}")
    plan.raison = " · ".join(morceaux)

    return plan


def suggestions() -> list[str]:
    """Quelques consignes d'exemple, pour montrer ce qui est compris."""
    return [
        "amarre le célécoxib sur COX-2",
        "docking de l'oméprazole sur la pompe à protons de l'estomac",
        "teste l'ibuprofène sur PTGS1",
        "ondansétron sur le récepteur 5-HT3",
        "indométacine sur COX-1, structure 3N8Y",
        "CC(=O)OC1=CC=CC=C1C(O)=O sur PTGS2",
    ]


def executer(plan: Plan, nb_conformeres: int = 6, nb_departs: int = 10,
             numero_poche: int = 1, nb_recherches: int = 3) -> dict[str, Any]:
    """Lance l'amarrage décrit par le plan."""
    if not plan.complet:
        raise ValueError(
            "Plan incomplet : il faut une molécule et une cible précises."
        )
    from pgi.moleculaire import docking as DK

    return DK.docker(
        accession=plan.cible.accession,
        smiles=plan.molecule,
        nom_ligand=plan.nom_molecule or "ligand",
        identifiant_pdb=plan.identifiant_pdb,
        chaine="A",
        numero_poche=numero_poche,
        nb_conformeres=nb_conformeres,
        nb_departs=nb_departs,
        nb_recherches=nb_recherches,
    )
