"""Cibles moléculaires exprimées dans les tissus du tube digestif.

Chaque entrée porte un identifiant UniProt réel, vérifiable. La sélection est
restreinte à ce qui interagit effectivement avec la muqueuse digestive, selon
les trois domaines autorisés : physiologie, immunologie, biochimie.

Pour chaque cible sont précisés :

* le **segment** du tube digestif où elle s'exprime ;
* son **compartiment** : extracellulaire, membranaire ou intracellulaire — ce
  qui détermine si un anticorps peut l'atteindre ;
* son **accessibilité immunitaire**, qui conditionne la pertinence d'une
  prédiction d'épitope ;
* le **domaine** d'étude dont elle relève.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Compartiment = Literal["extracellulaire", "membranaire", "intracellulaire",
                       "jonction_serree", "mucus"]


@dataclass(frozen=True)
class Cible:
    accession: str
    gene: str
    nom: str
    segments: tuple[str, ...]
    compartiment: Compartiment
    domaine: str
    role: str
    accessible_anticorps: bool
    medicaments: tuple[str, ...] = ()
    note_epitope: str = ""


CIBLES: dict[str, Cible] = {
    # ------------------------------------------------------------------
    # Physiologie de la sécrétion et de l'absorption
    # ------------------------------------------------------------------
    "ATP4A": Cible(
        "P20648", "ATP4A", "Pompe à protons H+/K+-ATPase, sous-unité alpha",
        ("estomac",), "membranaire", "physiologie",
        "Sécrétion acide gastrique : échange H+ luminal contre K+. Cible des "
        "inhibiteurs de la pompe à protons.",
        accessible_anticorps=False,
        medicaments=("oméprazole", "pantoprazole", "ésoméprazole", "vonoprazan"),
        note_epitope="Dix hélices transmembranaires ; les boucles "
                     "extracytoplasmiques sont courtes. Cible d'auto-anticorps "
                     "dans la gastrite auto-immune.",
    ),
    "CCKBR": Cible(
        "P32239", "CCKBR", "Récepteur de la gastrine / CCK-B",
        ("estomac",), "membranaire", "physiologie",
        "Médie l'effet de la gastrine sur la cellule pariétale : sécrétion "
        "acide et trophicité de la muqueuse.",
        accessible_anticorps=True,
        medicaments=("netazépide", "proglumide"),
        note_epitope="RCPG à sept domaines transmembranaires ; seules les trois "
                     "boucles extracellulaires et l'extrémité N-terminale sont "
                     "accessibles.",
    ),
    "SLC15A1": Cible(
        "P46059", "SLC15A1", "Transporteur de peptides PepT1",
        ("duodenum", "jejunum_ileon"), "membranaire", "physiologie",
        "Absorption des di- et tripeptides au pôle apical de l'entérocyte. "
        "Voie d'entrée de nombreux médicaments peptidomimétiques.",
        accessible_anticorps=True,
        medicaments=("valaciclovir", "céfalexine", "énalapril"),
        note_epitope="Détermine la biodisponibilité orale : un médicament "
                     "reconnu par PepT1 est absorbé activement.",
    ),
    "HTR3A": Cible(
        "P46098", "HTR3A", "Récepteur 5-HT3 de la sérotonine",
        ("estomac", "duodenum", "colon"), "membranaire", "physiologie",
        "Canal ionique neuronal du système entérique : motricité, nausées, "
        "vomissements.",
        accessible_anticorps=True,
        medicaments=("ondansétron", "granisétron", "alosétron"),
    ),
    "GUCY2C": Cible(
        "P25092", "GUCY2C", "Guanylate cyclase C",
        ("duodenum", "jejunum_ileon", "colon"), "membranaire", "physiologie",
        "Régule la sécrétion hydro-électrolytique intestinale. Expression "
        "strictement limitée à l'épithélium intestinal.",
        accessible_anticorps=True,
        medicaments=("linaclotide", "plécanatide"),
        note_epitope="Spécificité tissulaire remarquable : cible privilégiée "
                     "d'immunothérapie du cancer colorectal.",
    ),
    # ------------------------------------------------------------------
    # Barrière épithéliale et mucus
    # ------------------------------------------------------------------
    "MUC2": Cible(
        "Q02817", "MUC2", "Mucine 2",
        ("jejunum_ileon", "colon", "rectum"), "mucus", "biochimie",
        "Mucine gélifiante majeure du côlon : constitue la double couche de "
        "mucus qui sépare le microbiote de l'épithélium.",
        accessible_anticorps=True,
        note_epitope="Très glycosylée (domaines PTS répétés) : la glycosylation "
                     "masque la plupart des épitopes peptidiques.",
    ),
    "CLDN2": Cible(
        "P57739", "CLDN2", "Claudine-2",
        ("duodenum", "jejunum_ileon", "colon"), "jonction_serree", "physiologie",
        "Forme un pore paracellulaire perméable aux cations et à l'eau. "
        "Surexprimée dans les maladies inflammatoires de l'intestin.",
        accessible_anticorps=True,
        note_epitope="Deux boucles extracellulaires seulement, très courtes.",
    ),
    "OCLN": Cible(
        "Q16625", "OCLN", "Occludine",
        ("estomac", "duodenum", "jejunum_ileon", "colon"), "jonction_serree",
        "physiologie",
        "Protéine de jonction serrée : contrôle la perméabilité paracellulaire "
        "et l'étanchéité de la barrière.",
        accessible_anticorps=True,
    ),
    "CDH17": Cible(
        "Q12864", "CDH17", "Cadhérine-17 (cadhérine intestinale, LI)",
        ("duodenum", "jejunum_ileon", "colon", "rectum"), "membranaire",
        "biochimie",
        "Adhésion intercellulaire propre à l'épithélium intestinal. Marqueur "
        "d'origine digestive en anatomopathologie.",
        accessible_anticorps=True,
        note_epitope="Sept domaines cadhérine extracellulaires, largement "
                     "accessibles : bonne cible d'anticorps.",
    ),
    # ------------------------------------------------------------------
    # Immunologie de la muqueuse
    # ------------------------------------------------------------------
    "TNF": Cible(
        "P01375", "TNF", "Facteur de nécrose tumorale alpha",
        ("duodenum", "jejunum_ileon", "colon", "rectum"), "extracellulaire",
        "immunologie",
        "Cytokine pro-inflammatoire centrale de la maladie de Crohn et de la "
        "rectocolite hémorragique.",
        accessible_anticorps=True,
        medicaments=("infliximab", "adalimumab", "golimumab", "certolizumab"),
        note_epitope="Homotrimère soluble : les épitopes des anticorps "
                     "thérapeutiques sont conformationnels, situés à "
                     "l'interface entre deux monomères.",
    ),
    "ITGA4": Cible(
        "P13612", "ITGA4", "Intégrine alpha-4",
        ("jejunum_ileon", "colon"), "membranaire", "immunologie",
        "S'associe à la bêta-7 pour former l'intégrine alpha4bêta7, qui dirige "
        "les lymphocytes vers la muqueuse intestinale.",
        accessible_anticorps=True,
        medicaments=("natalizumab", "védolizumab"),
        note_epitope="L'épitope du védolizumab est conformationnel et n'existe "
                     "que sur l'hétérodimère alpha4bêta7 assemblé.",
    ),
    "ITGB7": Cible(
        "P26010", "ITGB7", "Intégrine bêta-7",
        ("jejunum_ileon", "colon"), "membranaire", "immunologie",
        "Partenaire de l'alpha-4 ; reconnaît MAdCAM-1 sur l'endothélium "
        "intestinal.",
        accessible_anticorps=True,
        medicaments=("védolizumab", "etrolizumab"),
    ),
    "MADCAM1": Cible(
        "Q13477", "MADCAM1", "Adressine vasculaire mucosale 1",
        ("jejunum_ileon", "colon"), "membranaire", "immunologie",
        "Ligand endothélial de l'alpha4bêta7 : porte d'entrée des lymphocytes "
        "dans la muqueuse digestive.",
        accessible_anticorps=True,
        medicaments=("ontamalimab",),
    ),
    "IL12B": Cible(
        "P29460", "IL12B", "Sous-unité p40 des interleukines 12 et 23",
        ("jejunum_ileon", "colon"), "extracellulaire", "immunologie",
        "Sous-unité commune à l'IL-12 et à l'IL-23 : oriente la réponse "
        "lymphocytaire Th1 et Th17 dans l'inflammation intestinale.",
        accessible_anticorps=True,
        medicaments=("ustékinumab", "briakinumab"),
    ),
    "IL23A": Cible(
        "Q9NPF7", "IL23A", "Sous-unité p19 de l'interleukine 23",
        ("jejunum_ileon", "colon"), "extracellulaire", "immunologie",
        "Sous-unité spécifique de l'IL-23, voie Th17 de la maladie de Crohn.",
        accessible_anticorps=True,
        medicaments=("risankizumab", "guselkumab", "mirikizumab"),
    ),
    "NOD2": Cible(
        "Q9HC29", "NOD2", "Récepteur NOD2",
        ("jejunum_ileon",), "intracellulaire", "immunologie",
        "Capteur cytosolique du muramyl-dipeptide bactérien. Ses variants sont "
        "le principal facteur de susceptibilité génétique à la maladie de Crohn.",
        accessible_anticorps=False,
        note_epitope="Strictement cytosolique : inaccessible à un anticorps. "
                     "Seule une approche lymphocytaire T aurait un sens.",
    ),
    "TLR4": Cible(
        "O00206", "TLR4", "Récepteur de type Toll 4",
        ("colon", "rectum"), "membranaire", "immunologie",
        "Reconnaît le lipopolysaccharide des bactéries à Gram négatif. "
        "Surexprimé dans la muqueuse inflammatoire.",
        accessible_anticorps=True,
    ),
    "JAK1": Cible(
        "P23458", "JAK1", "Janus kinase 1",
        ("colon", "rectum"), "intracellulaire", "immunologie",
        "Transduit le signal de nombreuses cytokines inflammatoires. Cible des "
        "inhibiteurs oraux dans la rectocolite hémorragique.",
        accessible_anticorps=False,
        medicaments=("tofacitinib", "upadacitinib", "filgotinib"),
        note_epitope="Intracellulaire : accessible seulement à une petite "
                     "molécule, pas à un anticorps.",
    ),
    # ------------------------------------------------------------------
    # Oncologie digestive
    # ------------------------------------------------------------------
    "EGFR": Cible(
        "P00533", "EGFR", "Récepteur du facteur de croissance épidermique",
        ("colon", "rectum"), "membranaire", "biochimie",
        "Voie de prolifération majeure du cancer colorectal. L'efficacité des "
        "anticorps anti-EGFR dépend du statut RAS.",
        accessible_anticorps=True,
        medicaments=("cétuximab", "panitumumab"),
        note_epitope="Le cétuximab reconnaît le domaine III extracellulaire ; "
                     "l'épitope est conformationnel.",
    ),
    "ERBB2": Cible(
        "P04626", "ERBB2", "Récepteur HER2",
        ("estomac", "oesophage"), "membranaire", "biochimie",
        "Amplifié dans une partie des adénocarcinomes gastriques et de la "
        "jonction œso-gastrique.",
        accessible_anticorps=True,
        medicaments=("trastuzumab", "trastuzumab deruxtécan"),
        note_epitope="Le trastuzumab se lie au domaine IV juxtamembranaire.",
    ),
    "VEGFA": Cible(
        "P15692", "VEGFA", "Facteur de croissance de l'endothélium vasculaire A",
        ("colon", "rectum", "estomac"), "extracellulaire", "biochimie",
        "Angiogenèse tumorale ; cible des traitements anti-angiogéniques du "
        "cancer colorectal métastatique.",
        accessible_anticorps=True,
        medicaments=("bévacizumab", "ramucirumab", "aflibercept"),
    ),
    "CEACAM5": Cible(
        "P06731", "CEACAM5", "Antigène carcino-embryonnaire CEA",
        ("colon", "rectum"), "membranaire", "biochimie",
        "Marqueur tumoral du cancer colorectal, utilisé pour le suivi. Ancré "
        "par un GPI à la face apicale.",
        accessible_anticorps=True,
        note_epitope="Fortement glycosylé ; les épitopes utiles sont portés par "
                     "les domaines de type immunoglobuline.",
    ),
    "PTGS2": Cible(
        "P35354", "PTGS2", "Cyclo-oxygénase 2 (COX-2)",
        ("estomac", "colon", "rectum"), "intracellulaire", "biochimie",
        "Synthèse des prostaglandines inflammatoires. Son inhibition explique "
        "à la fois l'effet anti-inflammatoire et la toxicité gastrique des AINS.",
        accessible_anticorps=False,
        medicaments=("célécoxib", "étoricoxib", "aspirine"),
        note_epitope="Enzyme du réticulum endoplasmique : seule une petite "
                     "molécule atteint son site actif.",
    ),
    "PTGS1": Cible(
        "P23219", "PTGS1", "Cyclo-oxygénase 1 (COX-1)",
        ("estomac", "duodenum"), "intracellulaire", "physiologie",
        "Forme constitutive : produit les prostaglandines qui protègent la "
        "muqueuse gastrique. Son inhibition cause l'ulcère sous AINS.",
        accessible_anticorps=False,
        medicaments=("aspirine", "ibuprofène", "indométacine"),
    ),
    "TP53": Cible(
        "P04637", "TP53", "Protéine p53",
        ("oesophage", "estomac", "colon", "rectum"), "intracellulaire",
        "biochimie",
        "Le gène le plus fréquemment muté dans les cancers digestifs ; contrôle "
        "l'arrêt du cycle cellulaire et l'apoptose.",
        accessible_anticorps=False,
    ),
    # ------------------------------------------------------------------
    # Infection
    # ------------------------------------------------------------------
    "UREB_HELPY": Cible(
        "P69996", "ureB", "Uréase sous-unité bêta d'Helicobacter pylori",
        ("estomac",), "extracellulaire", "immunologie",
        "Neutralise l'acidité gastrique en hydrolysant l'urée : permet la "
        "colonisation de l'estomac. Antigène majeur de la réponse immune.",
        accessible_anticorps=True,
        note_epitope="Antigène vaccinal candidat ; épitopes linéaires bien "
                     "caractérisés dans la littérature.",
    ),
    "CAGA_HELPY": Cible(
        "P55980", "cagA", "Protéine CagA d'Helicobacter pylori",
        ("estomac",), "extracellulaire", "immunologie",
        "Injectée dans la cellule épithéliale par le système de sécrétion de "
        "type IV ; associée au risque d'adénocarcinome gastrique.",
        accessible_anticorps=True,
    ),
}


def par_segment(segment: str) -> list[Cible]:
    """Cibles exprimées dans un segment donné du tube digestif."""
    return [c for c in CIBLES.values() if segment in c.segments]


def par_domaine(domaine: str) -> list[Cible]:
    return [c for c in CIBLES.values() if c.domaine == domaine]


def accessibles_anticorps() -> list[Cible]:
    """Cibles qu'un anticorps peut réellement atteindre."""
    return [c for c in CIBLES.values() if c.accessible_anticorps]


def tableau() -> "Any":
    """Catalogue complet sous forme de tableau."""
    import pandas as pd

    from pgi.config import TUBE_DIGESTIF

    return pd.DataFrame(
        [
            {
                "Gène": c.gene,
                "UniProt": c.accession,
                "Protéine": c.nom,
                "Segments": ", ".join(
                    TUBE_DIGESTIF.get(s, {}).get("nom", s) for s in c.segments
                ),
                "Compartiment": c.compartiment,
                "Domaine": c.domaine,
                "Accessible aux anticorps": "oui" if c.accessible_anticorps else "non",
                "Médicaments connus": ", ".join(c.medicaments) or "—",
                "Rôle": c.role,
            }
            for c in CIBLES.values()
        ]
    )


def chercher(terme: str) -> list[Cible]:
    """Recherche libre dans le catalogue."""
    t = terme.lower().strip()
    return [
        c
        for c in CIBLES.values()
        if t in c.gene.lower()
        or t in c.nom.lower()
        or t in c.role.lower()
        or t in c.accession.lower()
        or any(t in m.lower() for m in c.medicaments)
    ]
