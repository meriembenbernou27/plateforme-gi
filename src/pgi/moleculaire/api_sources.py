"""Accès aux bases de données biologiques publiques et gratuites.

Toutes les sources utilisées ici sont ouvertes et sans clé d'authentification :

* **UniProt**        — séquences et annotations fonctionnelles (CC BY 4.0)
* **RCSB PDB**       — structures expérimentales (domaine public)
* **AlphaFold DB**   — structures prédites (CC BY 4.0)
* **ChEMBL**         — bioactivités mesurées (CC BY-SA 3.0)
* **PubChem**        — propriétés physico-chimiques (domaine public)
* **InterPro**       — domaines protéiques (CC0)

Chaque réponse est mise en cache sur disque : les API publiques imposent des
limites de débit, et une analyse relancée ne doit pas les solliciter deux fois.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import requests

from pgi.config import DOSSIER_CACHE

# Les API publiques demandent un agent identifiable. On n'y met aucune donnée
# personnelle : seulement le nom de l'outil.
AGENT = "PlateformeGI/1.0 (recherche preclinique; outil interne)"

DELAI_ENTRE_APPELS = 0.34  # s, soit environ 3 requêtes par seconde
_dernier_appel = {"t": 0.0}

URLS = {
    "uniprot": "https://rest.uniprot.org",
    "pdb_data": "https://data.rcsb.org/rest/v1/core",
    "pdb_search": "https://search.rcsb.org/rcsbsearch/v2/query",
    "pdb_fichier": "https://files.rcsb.org/download",
    "alphafold": "https://alphafold.ebi.ac.uk/api",
    "alphafold_fichier": "https://alphafold.ebi.ac.uk/files",
    "chembl": "https://www.ebi.ac.uk/chembl/api/data",
    "pubchem": "https://pubchem.ncbi.nlm.nih.gov/rest/pug",
    "interpro": "https://www.ebi.ac.uk/interpro/api",
}


class ErreurAPI(RuntimeError):
    """Une source publique n'a pas répondu comme attendu."""


def _cle_cache(url: str, params: dict | None) -> Path:
    brut = url + json.dumps(params or {}, sort_keys=True)
    empreinte = hashlib.sha256(brut.encode()).hexdigest()[:24]
    return DOSSIER_CACHE / f"{empreinte}.json"


def _limiter_debit() -> None:
    ecoule = time.time() - _dernier_appel["t"]
    if ecoule < DELAI_ENTRE_APPELS:
        time.sleep(DELAI_ENTRE_APPELS - ecoule)
    _dernier_appel["t"] = time.time()


def requete(
    url: str,
    params: dict | None = None,
    cache: bool = True,
    texte: bool = False,
    delai: int = 30,
) -> Any:
    """Appelle une API publique, avec cache disque et limitation de débit."""
    chemin = _cle_cache(url, params)
    if cache and chemin.exists():
        charge = json.loads(chemin.read_text(encoding="utf-8"))
        return charge["contenu"]

    _limiter_debit()
    reponse = requests.get(
        url, params=params, headers={"User-Agent": AGENT,
                                     "Accept": "text/plain" if texte
                                     else "application/json"},
        timeout=delai,
    )
    if reponse.status_code == 404:
        raise ErreurAPI(f"Ressource absente ({url})")
    if not reponse.ok:
        raise ErreurAPI(f"Erreur {reponse.status_code} sur {url}")

    contenu = reponse.text if texte else reponse.json()
    if cache:
        chemin.write_text(
            json.dumps({"url": url, "params": params, "contenu": contenu},
                       ensure_ascii=False),
            encoding="utf-8",
        )
    return contenu


# --------------------------------------------------------------------------
# UniProt
# --------------------------------------------------------------------------


def uniprot(accession: str) -> dict[str, Any]:
    """Fiche UniProt complète d'une protéine."""
    return requete(f"{URLS['uniprot']}/uniprotkb/{accession}.json")


def sequence_uniprot(accession: str) -> str:
    """Séquence en acides aminés, en une lettre."""
    return uniprot(accession)["sequence"]["value"]


def annotations_uniprot(accession: str) -> dict[str, Any]:
    """Extrait ce qui sert à l'analyse : topologie, domaines, glycosylation.

    La topologie importe pour les épitopes : seul un domaine extracellulaire
    est accessible à un anticorps circulant.
    """
    fiche = uniprot(accession)
    caracteristiques = fiche.get("features", [])
    utiles: dict[str, list] = {
        "topologie": [], "domaines": [], "glycosylation": [],
        "sites_actifs": [], "ponts_disulfure": [], "helices_transmembranaires": [],
        "peptide_signal": [],
    }
    correspondance = {
        "Topological domain": "topologie",
        "Transmembrane": "helices_transmembranaires",
        "Domain": "domaines",
        "Glycosylation": "glycosylation",
        "Active site": "sites_actifs",
        "Binding site": "sites_actifs",
        "Disulfide bond": "ponts_disulfure",
        "Signal": "peptide_signal",
    }
    for c in caracteristiques:
        cle = correspondance.get(c.get("type"))
        if not cle:
            continue
        debut = c.get("location", {}).get("start", {}).get("value")
        fin = c.get("location", {}).get("end", {}).get("value")
        utiles[cle].append(
            {
                "debut": debut,
                "fin": fin,
                "description": c.get("description", ""),
            }
        )
    noms = fiche.get("proteinDescription", {})
    nom_recommande = (
        noms.get("recommendedName", {}).get("fullName", {}).get("value")
        or (noms.get("submissionNames") or [{}])[0]
        .get("fullName", {})
        .get("value", accession)
    )
    return {
        "accession": accession,
        "nom": nom_recommande,
        "gene": (fiche.get("genes") or [{}])[0].get("geneName", {}).get("value", "—"),
        "organisme": fiche.get("organism", {}).get("scientificName", "—"),
        "longueur": fiche.get("sequence", {}).get("length"),
        "sequence": fiche.get("sequence", {}).get("value"),
        "masse_Da": fiche.get("sequence", {}).get("molWeight"),
        "caracteristiques": utiles,
        "fonction": next(
            (
                c["texts"][0]["value"]
                for c in fiche.get("comments", [])
                if c.get("commentType") == "FUNCTION" and c.get("texts")
            ),
            "",
        ),
        "localisation": [
            loc["location"]["value"]
            for c in fiche.get("comments", [])
            if c.get("commentType") == "SUBCELLULAR LOCATION"
            for loc in c.get("subcellularLocations", [])
        ],
    }


# --------------------------------------------------------------------------
# Structures : PDB et AlphaFold
# --------------------------------------------------------------------------


def structures_pdb_pour(accession: str) -> list[str]:
    """Identifiants PDB expérimentaux associés à une protéine UniProt."""
    fiche = uniprot(accession)
    return [
        ref["id"]
        for ref in fiche.get("uniProtKBCrossReferences", [])
        if ref.get("database") == "PDB"
    ]


def detail_pdb(identifiant: str) -> dict[str, Any]:
    """Métadonnées d'une structure : méthode, résolution, titre."""
    d = requete(f"{URLS['pdb_data']}/entry/{identifiant}")
    return {
        "identifiant": identifiant,
        "titre": d.get("struct", {}).get("title", ""),
        "methode": (d.get("exptl") or [{}])[0].get("method", "—"),
        "resolution": (d.get("rcsb_entry_info", {}) or {}).get(
            "resolution_combined", [None]
        )[0],
        "poids_moleculaire": (d.get("rcsb_entry_info", {}) or {}).get(
            "molecular_weight"
        ),
        "nb_entites_polymere": (d.get("rcsb_entry_info", {}) or {}).get(
            "polymer_entity_count"
        ),
        "date": d.get("rcsb_accession_info", {}).get("initial_release_date", "")[:10],
    }


def telecharger_pdb(identifiant: str, dossier: Path | None = None) -> Path:
    """Télécharge un fichier PDB expérimental."""
    dossier = Path(dossier) if dossier else DOSSIER_CACHE / "structures"
    dossier.mkdir(parents=True, exist_ok=True)
    chemin = dossier / f"{identifiant.upper()}.pdb"
    if chemin.exists():
        return chemin
    contenu = requete(
        f"{URLS['pdb_fichier']}/{identifiant.lower()}.pdb", texte=True, cache=False
    )
    chemin.write_text(contenu, encoding="utf-8")
    return chemin


def alphafold(accession: str) -> dict[str, Any] | None:
    """Métadonnées du modèle AlphaFold d'une protéine, s'il existe."""
    try:
        reponse = requete(f"{URLS['alphafold']}/prediction/{accession}")
    except ErreurAPI:
        return None
    if not reponse:
        return None
    m = reponse[0]
    return {
        "accession": accession,
        "version": m.get("latestVersion"),
        "url_pdb": m.get("pdbUrl"),
        "url_cif": m.get("cifUrl"),
        "url_pae": m.get("paeDocUrl"),
        "longueur": m.get("uniprotEnd"),
    }


def telecharger_alphafold(accession: str, dossier: Path | None = None) -> Path | None:
    """Télécharge la structure AlphaFold, utile quand aucune structure
    expérimentale n'existe (cas fréquent pour les récepteurs membranaires)."""
    meta = alphafold(accession)
    if not meta or not meta.get("url_pdb"):
        return None
    dossier = Path(dossier) if dossier else DOSSIER_CACHE / "structures"
    dossier.mkdir(parents=True, exist_ok=True)
    chemin = dossier / f"AF_{accession}.pdb"
    if chemin.exists():
        return chemin
    contenu = requete(meta["url_pdb"], texte=True, cache=False)
    chemin.write_text(contenu, encoding="utf-8")
    return chemin


# --------------------------------------------------------------------------
# ChEMBL : bioactivités mesurées
# --------------------------------------------------------------------------


def chembl_cible_depuis_uniprot(accession: str) -> list[dict[str, Any]]:
    """Cibles ChEMBL correspondant à une protéine UniProt."""
    d = requete(
        f"{URLS['chembl']}/target.json",
        params={"target_components__accession": accession, "limit": 20},
    )
    return [
        {
            "chembl_id": t["target_chembl_id"],
            "nom": t.get("pref_name"),
            "type": t.get("target_type"),
            "organisme": t.get("organism"),
        }
        for t in d.get("targets", [])
    ]


def chembl_bioactivites(
    cible_chembl: str, limite: int = 150, types: tuple[str, ...] = ("IC50", "Ki", "EC50")
) -> "Any":
    """Bioactivités mesurées contre une cible : la vraie donnée expérimentale.

    C'est ce qui permet de confronter un score de docking à la réalité : une
    affinité calculée n'a de sens que comparée à des mesures publiées.
    """
    import pandas as pd

    lignes = []
    for type_mesure in types:
        try:
            d = requete(
                f"{URLS['chembl']}/activity.json",
                params={
                    "target_chembl_id": cible_chembl,
                    "standard_type": type_mesure,
                    "limit": limite,
                },
            )
        except ErreurAPI:
            continue
        for a in d.get("activities", []):
            if a.get("standard_value") is None:
                continue
            lignes.append(
                {
                    "Molécule": a.get("molecule_chembl_id"),
                    "Type": a.get("standard_type"),
                    "Valeur": float(a["standard_value"]),
                    "Unité": a.get("standard_units"),
                    "pChEMBL": a.get("pchembl_value"),
                    "Essai": a.get("assay_description", "")[:110],
                    "Organisme": a.get("assay_organism"),
                    "Référence": a.get("document_chembl_id"),
                }
            )
    df = pd.DataFrame(lignes)
    if not df.empty and "pChEMBL" in df:
        df["pChEMBL"] = pd.to_numeric(df["pChEMBL"], errors="coerce")
        df = df.sort_values("pChEMBL", ascending=False, na_position="last")
    return df.reset_index(drop=True)


def chembl_molecule(chembl_id: str) -> dict[str, Any]:
    """Fiche d'une molécule : structure, propriétés, stade de développement."""
    d = requete(f"{URLS['chembl']}/molecule/{chembl_id}.json")
    props = d.get("molecule_properties") or {}
    structures = d.get("molecule_structures") or {}
    return {
        "chembl_id": chembl_id,
        "nom": d.get("pref_name") or chembl_id,
        "smiles": structures.get("canonical_smiles"),
        "inchi_cle": structures.get("standard_inchi_key"),
        "masse": props.get("full_mwt"),
        "logp": props.get("alogp"),
        "donneurs_H": props.get("hbd"),
        "accepteurs_H": props.get("hba"),
        "tpsa": props.get("psa"),
        "liaisons_rotatives": props.get("rtb"),
        "respecte_lipinski": props.get("num_ro5_violations") == 0
        if props.get("num_ro5_violations") is not None
        else None,
        "violations_lipinski": props.get("num_ro5_violations"),
        "phase_max": d.get("max_phase"),
        "voie_administration": d.get("oral") and "orale" or "autre",
    }


# --------------------------------------------------------------------------
# PubChem
# --------------------------------------------------------------------------


def pubchem_par_nom(nom: str) -> dict[str, Any]:
    """Propriétés physico-chimiques d'une molécule, cherchée par son nom."""
    proprietes = (
        "MolecularFormula,MolecularWeight,CanonicalSMILES,XLogP,"
        "TPSA,HBondDonorCount,HBondAcceptorCount,RotatableBondCount,Complexity"
    )
    d = requete(
        f"{URLS['pubchem']}/compound/name/{requests.utils.quote(nom)}"
        f"/property/{proprietes}/JSON"
    )
    p = d["PropertyTable"]["Properties"][0]
    return {
        "cid": p.get("CID"),
        "nom_recherche": nom,
        "formule": p.get("MolecularFormula"),
        "masse": p.get("MolecularWeight"),
        "smiles": p.get("CanonicalSMILES"),
        "logp": p.get("XLogP"),
        "tpsa": p.get("TPSA"),
        "donneurs_H": p.get("HBondDonorCount"),
        "accepteurs_H": p.get("HBondAcceptorCount"),
        "liaisons_rotatives": p.get("RotatableBondCount"),
        "complexite": p.get("Complexity"),
    }


def pubchem_conformere_3d(cid: int, dossier: Path | None = None) -> Path | None:
    """Récupère un conformère 3D calculé par PubChem, au format SDF."""
    dossier = Path(dossier) if dossier else DOSSIER_CACHE / "ligands"
    dossier.mkdir(parents=True, exist_ok=True)
    chemin = dossier / f"CID_{cid}_3d.sdf"
    if chemin.exists():
        return chemin
    try:
        contenu = requete(
            f"{URLS['pubchem']}/compound/cid/{cid}/SDF",
            params={"record_type": "3d"}, texte=True, cache=False,
        )
    except ErreurAPI:
        return None
    chemin.write_text(contenu, encoding="utf-8")
    return chemin


# --------------------------------------------------------------------------
# État des sources
# --------------------------------------------------------------------------


def verifier_sources() -> "Any":
    """Teste la disponibilité de chaque API et renvoie un tableau d'état."""
    import pandas as pd

    essais = [
        ("UniProt", lambda: uniprot("P01375")["primaryAccession"], "CC BY 4.0"),
        ("RCSB PDB", lambda: detail_pdb("1TNF")["identifiant"], "domaine public"),
        ("AlphaFold DB", lambda: (alphafold("P01375") or {}).get("version", "—"),
         "CC BY 4.0"),
        ("ChEMBL", lambda: chembl_cible_depuis_uniprot("P01375")[0]["chembl_id"],
         "CC BY-SA 3.0"),
        ("PubChem", lambda: pubchem_par_nom("omeprazole")["cid"], "domaine public"),
    ]
    lignes = []
    for nom, essai, licence in essais:
        debut = time.time()
        try:
            valeur = essai()
            lignes.append({"Source": nom, "État": "disponible",
                           "Réponse": str(valeur)[:40], "Licence": licence,
                           "Délai (s)": round(time.time() - debut, 2)})
        except Exception as e:
            lignes.append({"Source": nom, "État": "indisponible",
                           "Réponse": f"{type(e).__name__}: {str(e)[:60]}",
                           "Licence": licence,
                           "Délai (s)": round(time.time() - debut, 2)})
    return pd.DataFrame(lignes)
