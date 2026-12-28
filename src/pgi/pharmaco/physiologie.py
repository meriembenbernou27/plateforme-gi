"""Paramètres physiologiques par espèce et transposition allométrique.

Les valeurs proviennent des compilations de référence en physiologie
comparée : Davies & Morris (*Pharm Res*, 1993) pour les poids d'organes et les
débits sanguins, Brown et al. (*Toxicol Ind Health*, 1997) pour les paramètres
physiologiques du rat et de la souris.

La transposition inter-espèces suit l'allométrie classique : la clairance varie
comme la masse à la puissance 0,75, les volumes de distribution comme la masse
à la puissance 1. Cette règle décrit correctement l'élimination hépatique et
rénale des petites molécules ; elle est moins fiable pour les anticorps
monoclonaux, dont l'élimination dépend du recyclage par le récepteur FcRn, et
pour les molécules à élimination saturable.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Espece:
    cle: str
    nom: str
    masse_kg: float
    volume_sanguin_L: float
    debit_hepatique_L_h: float
    debit_renal_L_h: float
    albumine_g_L: float
    ph_gastrique: float
    temps_transit_intestinal_h: float
    surface_absorption_m2: float
    #: Les trois marqueurs servent de valeurs de référence du sujet sain.
    reference_marqueurs: dict[str, float] = field(default_factory=dict)


ESPECES: dict[str, Espece] = {
    "rat": Espece(
        cle="rat",
        nom="Rat (Rattus norvegicus, souche Wistar)",
        masse_kg=0.25,
        volume_sanguin_L=0.0164,
        debit_hepatique_L_h=0.80,
        debit_renal_L_h=0.33,
        albumine_g_L=35.0,
        ph_gastrique=3.9,
        temps_transit_intestinal_h=3.5,
        surface_absorption_m2=0.0070,
        reference_marqueurs={
            "TNF_alpha_pg_mL": 12.0,
            "IL6_pg_mL": 25.0,
            "IL10_pg_mL": 30.0,
            "CRP_mg_L": 0.5,
            "calprotectine_ug_g": 20.0,
            "albumine_g_L": 35.0,
            "MPO_U_g": 8.0,
            "MDA_nmol_mg": 1.2,
            "glutathion_nmol_mg": 32.0,
            "SOD_U_mg": 18.0,
        },
    ),
    "souris": Espece(
        cle="souris",
        nom="Souris (Mus musculus, souche C57BL/6)",
        masse_kg=0.025,
        volume_sanguin_L=0.00176,
        debit_hepatique_L_h=0.131,
        debit_renal_L_h=0.0834,
        albumine_g_L=30.0,
        ph_gastrique=3.5,
        temps_transit_intestinal_h=1.5,
        surface_absorption_m2=0.0015,
        reference_marqueurs={
            "TNF_alpha_pg_mL": 10.0,
            "IL6_pg_mL": 20.0,
            "IL10_pg_mL": 25.0,
            "CRP_mg_L": 0.4,
            "calprotectine_ug_g": 15.0,
            "albumine_g_L": 30.0,
            "MPO_U_g": 6.0,
            "MDA_nmol_mg": 1.0,
            "glutathion_nmol_mg": 28.0,
            "SOD_U_mg": 16.0,
        },
    ),
    "humain": Espece(
        cle="humain",
        nom="Humain (Homo sapiens, adulte de référence)",
        masse_kg=70.0,
        volume_sanguin_L=5.2,
        debit_hepatique_L_h=90.0,
        debit_renal_L_h=66.0,
        albumine_g_L=42.0,
        ph_gastrique=1.8,
        temps_transit_intestinal_h=4.0,
        surface_absorption_m2=30.0,
        reference_marqueurs={
            "TNF_alpha_pg_mL": 8.0,
            "IL6_pg_mL": 3.0,
            "IL10_pg_mL": 5.0,
            "CRP_mg_L": 2.0,
            "calprotectine_ug_g": 50.0,
            "albumine_g_L": 42.0,
            "MPO_U_g": 10.0,
            "MDA_nmol_mg": 1.5,
            "glutathion_nmol_mg": 40.0,
            "SOD_U_mg": 20.0,
        },
    ),
}


EXPOSANT_CLAIRANCE = 0.75
EXPOSANT_VOLUME = 1.0


def transposer(
    valeur: float,
    de: str,
    vers: str,
    grandeur: str = "clairance",
    masse_de: float | None = None,
    masse_vers: float | None = None,
) -> float:
    """Transpose un paramètre pharmacocinétique d'une espèce à l'autre.

    ``grandeur`` vaut ``clairance`` (exposant 0,75), ``volume`` (exposant 1)
    ou ``temps`` (exposant 0,25, car un temps est un volume divisé par une
    clairance).
    """
    if de not in ESPECES or vers not in ESPECES:
        raise ValueError(f"Espèce inconnue. Choix : {list(ESPECES)}")
    m_de = masse_de or ESPECES[de].masse_kg
    m_vers = masse_vers or ESPECES[vers].masse_kg
    exposants = {"clairance": EXPOSANT_CLAIRANCE, "volume": EXPOSANT_VOLUME,
                 "temps": 0.25}
    if grandeur not in exposants:
        raise ValueError(f"Grandeur inconnue : {grandeur}")
    return float(valeur * (m_vers / m_de) ** exposants[grandeur])


def dose_equivalente_humaine(
    dose_animale_mg_kg: float, espece: str = "rat"
) -> dict[str, float]:
    """Convertit une dose animale en dose équivalente humaine.

    Méthode de la surface corporelle, recommandée par la FDA (*Guidance for
    Industry*, 2005) : le facteur Km rapporte la masse à la surface corporelle.
    Cette conversion sert au dimensionnement d'une étude, jamais à prescrire.
    """
    km = {"souris": 3.0, "rat": 6.0, "lapin": 12.0, "chien": 20.0,
          "singe": 12.0, "humain": 37.0}
    if espece not in km:
        raise ValueError(f"Espèce sans facteur Km : {espece}")
    deh = dose_animale_mg_kg * km[espece] / km["humain"]
    return {
        "dose_animale_mg_kg": dose_animale_mg_kg,
        "espece": espece,
        "facteur_km_animal": km[espece],
        "facteur_km_humain": km["humain"],
        "dose_equivalente_humaine_mg_kg": round(deh, 4),
        "dose_pour_adulte_70kg_mg": round(deh * 70, 2),
        "avertissement": (
            "Conversion de dimensionnement expérimental. Elle ne tient compte "
            "ni des différences de métabolisme, ni de la liaison aux protéines, "
            "ni de la sensibilité de la cible. Ne constitue pas une posologie."
        ),
    }
