"""Modèle pharmacocinétique et pharmacodynamique conditionné par les marqueurs.

Le modèle répond à la question posée en recherche préclinique : *un animal
dont les marqueurs immunologiques et biochimiques valent telles valeurs, et qui
porte telle atteinte du tube digestif, comment réagira-t-il à telle dose ?*

Structure du modèle
-------------------

1. **Pharmacocinétique** — modèle à deux compartiments avec absorption d'ordre 1
   pour la voie orale. Les équations sont intégrées numériquement.

2. **Modulation par l'état du sujet** — les paramètres de clairance et de
   réponse ne sont pas fixes : ils dépendent de l'état inflammatoire et
   nutritionnel. Ces relations sont documentées, non inventées :

   * l'hypoalbuminémie accélère l'élimination des anticorps monoclonaux, le
     recyclage par le FcRn étant partagé avec l'albumine (Fasanmade et al.,
     *Eur J Clin Pharmacol* 2009 ; Dotan et al., *Inflamm Bowel Dis* 2014) ;
   * une charge inflammatoire élevée augmente la clairance par disposition
     médiée par la cible (Ordás et al., *Clin Pharmacol Ther* 2012) ;
   * l'immunogénicité — apparition d'anticorps anti-médicament — multiplie la
     clairance par un facteur de 2 à 3 ;
   * l'inflammation réprime l'expression des cytochromes P450, ce qui ralentit
     au contraire l'élimination des petites molécules (Morgan, *Clin Pharmacol
     Ther* 2009).

3. **Pharmacodynamie** — modèle de réponse indirecte : le médicament n'agit pas
   sur le marqueur, il agit sur sa production ou sa dégradation. C'est ce qui
   explique le décalage entre le pic de concentration et le pic d'effet, que
   le modèle Emax direct ne sait pas reproduire.

Portée
------

Modèle **mécanistique**, non appris sur des données de patients. Il sert à
concevoir une expérience, explorer un schéma posologique et hiérarchiser des
hypothèses. Il n'a pas de valeur prédictive individuelle et ne doit servir à
aucune décision clinique.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd

from pgi.pharmaco.physiologie import ESPECES, transposer

VoieAdministration = Literal["orale", "intraveineuse", "sous_cutanee",
                             "intraperitoneale"]


# --------------------------------------------------------------------------
# Médicaments
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Medicament:
    """Paramètres d'un médicament agissant sur le tube digestif.

    Les valeurs sont celles de la littérature pharmacologique pour l'humain
    adulte ; le modèle les transpose ensuite à l'espèce demandée.
    """

    cle: str
    nom: str
    classe: str
    cible: str
    modalite: Literal["petite_molecule", "anticorps", "peptide"]
    #: Pharmacocinétique humaine de référence
    clairance_L_h: float
    volume_central_L: float
    volume_peripherique_L: float
    clairance_inter_L_h: float
    biodisponibilite_orale: float
    constante_absorption_h: float
    #: Pharmacodynamie
    ce50: float            # concentration produisant la moitié de l'effet, mg/L
    emax: float            # effet maximal, en fraction d'inhibition (0 à 1)
    coefficient_hill: float
    marqueur_cible: str
    sens_effet: Literal["inhibition_production", "stimulation_elimination"]
    #: Particularités
    liaison_irreversible: bool = False
    immunogene: bool = False
    substrat_cyp: bool = False
    note: str = ""


MEDICAMENTS: dict[str, Medicament] = {
    "infliximab": Medicament(
        cle="infliximab", nom="Infliximab", classe="anti-TNF (anticorps chimérique)",
        cible="TNF", modalite="anticorps",
        clairance_L_h=0.0125, volume_central_L=3.0, volume_peripherique_L=1.8,
        clairance_inter_L_h=0.075, biodisponibilite_orale=0.0,
        constante_absorption_h=0.0,
        ce50=1.4, emax=0.92, coefficient_hill=1.4,
        marqueur_cible="TNF_alpha_pg_mL",
        sens_effet="inhibition_production",
        immunogene=True,
        note="Demi-vie d'environ 8 à 10 jours. L'hypoalbuminémie et une forte "
             "charge inflammatoire accélèrent nettement l'élimination.",
    ),
    "adalimumab": Medicament(
        cle="adalimumab", nom="Adalimumab", classe="anti-TNF (anticorps humain)",
        cible="TNF", modalite="anticorps",
        clairance_L_h=0.0129, volume_central_L=4.4, volume_peripherique_L=2.6,
        clairance_inter_L_h=0.045, biodisponibilite_orale=0.0,
        constante_absorption_h=0.012,
        ce50=1.0, emax=0.90, coefficient_hill=1.3,
        marqueur_cible="TNF_alpha_pg_mL",
        sens_effet="inhibition_production",
        immunogene=True,
        note="Voie sous-cutanée, absorption lente (pic à 5 jours environ).",
    ),
    "vedolizumab": Medicament(
        cle="vedolizumab", nom="Védolizumab",
        classe="anti-intégrine alpha4bêta7", cible="ITGA4/ITGB7",
        modalite="anticorps",
        clairance_L_h=0.0069, volume_central_L=3.2, volume_peripherique_L=1.7,
        clairance_inter_L_h=0.048, biodisponibilite_orale=0.0,
        constante_absorption_h=0.0,
        ce50=1.5, emax=0.78, coefficient_hill=1.8,
        marqueur_cible="calprotectine_ug_g",
        sens_effet="inhibition_production",
        immunogene=True,
        note="Action limitée au tube digestif : bloque l'adressage des "
             "lymphocytes à la muqueuse intestinale, sans immunosuppression "
             "systémique marquée.",
    ),
    "ustekinumab": Medicament(
        cle="ustekinumab", nom="Ustékinumab", classe="anti-IL-12/23 p40",
        cible="IL12B", modalite="anticorps",
        clairance_L_h=0.0083, volume_central_L=2.8, volume_peripherique_L=1.6,
        clairance_inter_L_h=0.032, biodisponibilite_orale=0.0,
        constante_absorption_h=0.010,
        ce50=1.2, emax=0.82, coefficient_hill=1.5,
        marqueur_cible="IL6_pg_mL",
        sens_effet="inhibition_production",
        immunogene=True,
    ),
    "omeprazole": Medicament(
        cle="omeprazole", nom="Oméprazole",
        classe="inhibiteur de la pompe à protons", cible="ATP4A",
        modalite="petite_molecule",
        clairance_L_h=33.0, volume_central_L=22.0, volume_peripherique_L=8.0,
        clairance_inter_L_h=12.0, biodisponibilite_orale=0.40,
        constante_absorption_h=1.2,
        ce50=0.25, emax=0.95, coefficient_hill=1.0,
        marqueur_cible="ph_gastrique",
        sens_effet="stimulation_elimination",
        liaison_irreversible=True, substrat_cyp=True,
        note="Demi-vie plasmatique courte (une heure) mais effet prolongé : la "
             "liaison à la pompe est covalente, l'effet ne cesse qu'avec la "
             "synthèse de nouvelles pompes. Le modèle en tient compte par un "
             "compartiment d'effet à renouvellement lent.",
    ),
    "tofacitinib": Medicament(
        cle="tofacitinib", nom="Tofacitinib", classe="inhibiteur de JAK",
        cible="JAK1", modalite="petite_molecule",
        clairance_L_h=26.0, volume_central_L=87.0, volume_peripherique_L=30.0,
        clairance_inter_L_h=18.0, biodisponibilite_orale=0.74,
        constante_absorption_h=2.4,
        ce50=0.055, emax=0.86, coefficient_hill=1.2,
        marqueur_cible="CRP_mg_L",
        sens_effet="inhibition_production",
        substrat_cyp=True,
        note="Demi-vie de trois heures : l'effet suit de près la concentration, "
             "contrairement aux anticorps.",
    ),
    "celecoxib": Medicament(
        cle="celecoxib", nom="Célécoxib", classe="inhibiteur sélectif de COX-2",
        cible="PTGS2", modalite="petite_molecule",
        clairance_L_h=27.7, volume_central_L=400.0, volume_peripherique_L=120.0,
        clairance_inter_L_h=30.0, biodisponibilite_orale=0.40,
        constante_absorption_h=0.6,
        ce50=0.30, emax=0.88, coefficient_hill=1.1,
        marqueur_cible="CRP_mg_L",
        sens_effet="inhibition_production",
        substrat_cyp=True,
    ),
    "mesalazine": Medicament(
        cle="mesalazine", nom="Mésalazine (acide 5-aminosalicylique)",
        classe="aminosalicylé", cible="PTGS2 / PPAR-gamma",
        modalite="petite_molecule",
        clairance_L_h=18.0, volume_central_L=18.0, volume_peripherique_L=6.0,
        clairance_inter_L_h=7.0, biodisponibilite_orale=0.28,
        constante_absorption_h=0.9,
        ce50=2.2, emax=0.62, coefficient_hill=1.0,
        marqueur_cible="calprotectine_ug_g",
        sens_effet="inhibition_production",
        note="Agit surtout localement, au contact de la muqueuse colique : la "
             "concentration plasmatique reflète mal l'exposition du tissu cible.",
    ),
}


# --------------------------------------------------------------------------
# Sujet
# --------------------------------------------------------------------------

#: Atteintes du tube digestif reconnues, avec leur empreinte sur les marqueurs.
#: Les facteurs multiplicatifs traduisent l'ordre de grandeur rapporté dans les
#: modèles expérimentaux (colite au DSS ou au TNBS chez le rongeur) et dans les
#: cohortes humaines.
MALADIES: dict[str, dict[str, Any]] = {
    "saine": {
        "nom": "Muqueuse saine",
        "segment": None,
        "charge_inflammatoire": 0.0,
        "empreinte": {},
    },
    "colite_aigue": {
        "nom": "Colite aiguë (modèle DSS ou TNBS)",
        "segment": "colon",
        "charge_inflammatoire": 0.85,
        "empreinte": {"TNF_alpha_pg_mL": 5.5, "IL6_pg_mL": 7.0,
                      "calprotectine_ug_g": 14.0, "MPO_U_g": 6.0,
                      "albumine_g_L": 0.78, "CRP_mg_L": 9.0,
                      "glutathion_nmol_mg": 0.55, "MDA_nmol_mg": 2.6},
    },
    "colite_chronique": {
        "nom": "Rectocolite hémorragique en poussée",
        "segment": "colon",
        "charge_inflammatoire": 0.70,
        "empreinte": {"TNF_alpha_pg_mL": 3.8, "IL6_pg_mL": 4.5,
                      "calprotectine_ug_g": 11.0, "MPO_U_g": 4.2,
                      "albumine_g_L": 0.84, "CRP_mg_L": 6.0,
                      "glutathion_nmol_mg": 0.68, "MDA_nmol_mg": 2.0},
    },
    "crohn_ileale": {
        "nom": "Maladie de Crohn iléale",
        "segment": "jejunum_ileon",
        "charge_inflammatoire": 0.75,
        "empreinte": {"TNF_alpha_pg_mL": 4.2, "IL6_pg_mL": 5.0,
                      "calprotectine_ug_g": 9.0, "albumine_g_L": 0.80,
                      "CRP_mg_L": 8.0, "MDA_nmol_mg": 2.1},
    },
    "ulcere_gastrique": {
        "nom": "Ulcère gastrique",
        "segment": "estomac",
        "charge_inflammatoire": 0.40,
        "empreinte": {"TNF_alpha_pg_mL": 2.2, "IL6_pg_mL": 2.4,
                      "MPO_U_g": 3.0, "MDA_nmol_mg": 1.8,
                      "glutathion_nmol_mg": 0.62},
    },
    "gastrite_hp": {
        "nom": "Gastrite à Helicobacter pylori",
        "segment": "estomac",
        "charge_inflammatoire": 0.45,
        "empreinte": {"TNF_alpha_pg_mL": 2.6, "IL6_pg_mL": 3.0,
                      "MPO_U_g": 2.8, "CRP_mg_L": 2.5},
    },
    "oesophagite": {
        "nom": "Œsophagite par reflux",
        "segment": "oesophage",
        "charge_inflammatoire": 0.30,
        "empreinte": {"TNF_alpha_pg_mL": 1.8, "IL6_pg_mL": 2.0,
                      "MDA_nmol_mg": 1.5},
    },
    "mucite": {
        "nom": "Mucite digestive (toxicité de chimiothérapie)",
        "segment": "jejunum_ileon",
        "charge_inflammatoire": 0.80,
        "empreinte": {"TNF_alpha_pg_mL": 5.0, "IL6_pg_mL": 6.5,
                      "albumine_g_L": 0.72, "MPO_U_g": 5.0,
                      "glutathion_nmol_mg": 0.48},
    },
}


@dataclass
class Sujet:
    """Un animal ou un humain, avec son état biologique mesuré."""

    espece: str = "rat"
    masse_kg: float | None = None
    maladie: str = "saine"
    #: Marqueurs mesurés. Ceux qui ne sont pas fournis sont déduits de la
    #: maladie, à partir des valeurs de référence de l'espèce.
    marqueurs: dict[str, float] = field(default_factory=dict)
    anticorps_anti_medicament: bool = False
    inducteur_cyp: bool = False
    inhibiteur_cyp: bool = False

    def __post_init__(self):
        if self.espece not in ESPECES:
            raise ValueError(
                f"Espèce inconnue : {self.espece}. Choix : {list(ESPECES)}"
            )
        if self.maladie not in MALADIES:
            raise ValueError(
                f"Atteinte inconnue : {self.maladie}. Choix : {list(MALADIES)}"
            )
        if self.masse_kg is None:
            self.masse_kg = ESPECES[self.espece].masse_kg

    def marqueurs_complets(self) -> dict[str, float]:
        """Complète les marqueurs manquants à partir de la maladie déclarée."""
        reference = dict(ESPECES[self.espece].reference_marqueurs)
        empreinte = MALADIES[self.maladie]["empreinte"]
        attendus = {
            nom: valeur * empreinte.get(nom, 1.0) for nom, valeur in reference.items()
        }
        attendus.update(self.marqueurs)  # la mesure prime sur l'attendu
        return attendus

    def etat_inflammatoire(self) -> dict[str, Any]:
        """Quantifie l'inflammation à partir des marqueurs, pas de l'étiquette.

        Un animal étiqueté « colite » dont les marqueurs sont normaux n'est pas
        inflammé : c'est la mesure qui compte, et l'écart entre l'étiquette et
        la mesure est signalé.
        """
        mesures = self.marqueurs_complets()
        reference = ESPECES[self.espece].reference_marqueurs

        rapports = {}
        for nom in ("TNF_alpha_pg_mL", "IL6_pg_mL", "CRP_mg_L",
                    "calprotectine_ug_g", "MPO_U_g"):
            if nom in mesures and reference.get(nom):
                rapports[nom] = mesures[nom] / reference[nom]

        indice = float(np.mean([np.log2(max(r, 0.1)) for r in rapports.values()])) \
            if rapports else 0.0
        # Indice ramené entre 0 et 1 : 0 = normal, 1 = inflammation majeure
        charge = float(np.clip(indice / 4.0, 0.0, 1.0))

        albumine = mesures.get("albumine_g_L", reference.get("albumine_g_L", 40))
        rapport_albumine = albumine / reference.get("albumine_g_L", 40)

        attendue = MALADIES[self.maladie]["charge_inflammatoire"]
        desaccord = abs(charge - attendue) > 0.35

        return {
            "charge_inflammatoire_mesuree": round(charge, 3),
            "charge_attendue_pour_la_maladie": attendue,
            "rapports_aux_valeurs_de_reference": {
                k: round(v, 2) for k, v in rapports.items()
            },
            "albumine_g_L": round(albumine, 1),
            "rapport_albumine": round(rapport_albumine, 3),
            "hypoalbuminemie": rapport_albumine < 0.85,
            "desaccord_etiquette_mesure": desaccord,
            "commentaire": (
                f"Les marqueurs fournis indiquent une charge inflammatoire de "
                f"{charge:.2f}, alors que « {MALADIES[self.maladie]['nom']} » "
                f"laisse attendre {attendue:.2f}. Vérifier le stade de la "
                "maladie ou la qualité des dosages."
                if desaccord
                else "Marqueurs cohérents avec l'atteinte déclarée."
            ),
        }


# --------------------------------------------------------------------------
# Modulation des paramètres
# --------------------------------------------------------------------------


def parametres_ajustes(
    medicament: Medicament, sujet: Sujet
) -> dict[str, Any]:
    """Adapte les paramètres du médicament à l'espèce et à l'état du sujet."""
    espece = ESPECES[sujet.espece]
    masse = sujet.masse_kg
    etat = sujet.etat_inflammatoire()

    # Transposition allométrique depuis l'humain de référence
    cl = transposer(medicament.clairance_L_h, "humain", sujet.espece,
                    "clairance", 70.0, masse)
    v1 = transposer(medicament.volume_central_L, "humain", sujet.espece,
                    "volume", 70.0, masse)
    v2 = transposer(medicament.volume_peripherique_L, "humain", sujet.espece,
                    "volume", 70.0, masse)
    q = transposer(medicament.clairance_inter_L_h, "humain", sujet.espece,
                   "clairance", 70.0, masse)

    facteurs: dict[str, float] = {}

    if medicament.modalite == "anticorps":
        # Hypoalbuminémie : le FcRn recycle albumine et IgG par la même voie,
        # une albumine basse signale une capacité de recyclage réduite.
        f_alb = (1.0 / max(etat["rapport_albumine"], 0.45)) ** 0.9
        facteurs["albumine"] = round(f_alb, 3)
        # Charge inflammatoire : disposition médiée par la cible
        f_inf = 1.0 + 0.85 * etat["charge_inflammatoire_mesuree"]
        facteurs["charge_inflammatoire"] = round(f_inf, 3)
        if sujet.anticorps_anti_medicament and medicament.immunogene:
            facteurs["immunogenicite"] = 2.6
    else:
        # Petites molécules : l'inflammation réprime les cytochromes P450,
        # l'élimination ralentit.
        if medicament.substrat_cyp:
            f_cyp = 1.0 - 0.35 * etat["charge_inflammatoire_mesuree"]
            facteurs["repression_cyp_par_inflammation"] = round(f_cyp, 3)
            if sujet.inducteur_cyp:
                facteurs["inducteur_enzymatique"] = 1.8
            if sujet.inhibiteur_cyp:
                facteurs["inhibiteur_enzymatique"] = 0.45

    facteur_total = float(np.prod(list(facteurs.values()))) if facteurs else 1.0
    cl_ajustee = cl * facteur_total

    # Biodisponibilité orale : un transit accéléré et une muqueuse altérée
    # réduisent l'absorption.
    biodisponibilite = medicament.biodisponibilite_orale
    if biodisponibilite > 0:
        penalite = 1.0 - 0.30 * etat["charge_inflammatoire_mesuree"]
        biodisponibilite = float(np.clip(biodisponibilite * penalite, 0.02, 1.0))

    demi_vie = float(np.log(2) * (v1 + v2) / cl_ajustee) if cl_ajustee > 0 else np.inf

    return {
        "clairance_L_h": cl_ajustee,
        "clairance_de_base_L_h": cl,
        "facteurs_de_modulation": facteurs,
        "facteur_total": round(facteur_total, 3),
        "volume_central_L": v1,
        "volume_peripherique_L": v2,
        "clairance_inter_L_h": q,
        "biodisponibilite": biodisponibilite,
        "constante_absorption_h": medicament.constante_absorption_h,
        "demi_vie_terminale_h": round(demi_vie, 2),
        "etat": etat,
    }


# --------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------


@dataclass
class Posologie:
    dose_mg_kg: float
    voie: VoieAdministration = "orale"
    intervalle_h: float = 24.0
    nombre_doses: int = 1
    duree_perfusion_h: float = 0.0

    def doses_mg(self, masse_kg: float) -> list[tuple[float, float]]:
        """Instants d'administration et quantité, en milligrammes."""
        quantite = self.dose_mg_kg * masse_kg
        return [(i * self.intervalle_h, quantite) for i in range(self.nombre_doses)]


def simuler(
    medicament: Medicament | str,
    sujet: Sujet,
    posologie: Posologie,
    duree_h: float | None = None,
    pas_h: float = 0.05,
) -> dict[str, Any]:
    """Intègre le modèle pharmacocinétique et pharmacodynamique.

    Pharmacocinétique : deux compartiments, absorption d'ordre 1 si la voie
    est entérale. Pharmacodynamie : réponse indirecte, le médicament inhibant
    la production du marqueur ou stimulant son élimination.
    """
    from scipy.integrate import solve_ivp

    if isinstance(medicament, str):
        if medicament not in MEDICAMENTS:
            raise ValueError(
                f"Médicament inconnu : {medicament}. Choix : {list(MEDICAMENTS)}"
            )
        medicament = MEDICAMENTS[medicament]

    p = parametres_ajustes(medicament, sujet)
    if duree_h is None:
        duree_h = max(
            posologie.intervalle_h * posologie.nombre_doses
            + 6 * p["demi_vie_terminale_h"],
            24.0,
        )
        duree_h = min(duree_h, 24 * 120)  # au plus 120 jours

    cl, v1, v2, q = (p["clairance_L_h"], p["volume_central_L"],
                     p["volume_peripherique_L"], p["clairance_inter_L_h"])
    ka = p["constante_absorption_h"]
    entérale = posologie.voie in ("orale",)
    f = p["biodisponibilite"] if entérale else (
        0.70 if posologie.voie == "sous_cutanee" else 1.0
    )
    if posologie.voie == "sous_cutanee" and ka == 0.0:
        ka = 0.012  # absorption lente par défaut pour la voie sous-cutanée

    # État initial du marqueur
    marqueurs = sujet.marqueurs_complets()
    nom_marqueur = medicament.marqueur_cible
    if nom_marqueur == "ph_gastrique":
        base = ESPECES[sujet.espece].ph_gastrique
    else:
        base = marqueurs.get(
            nom_marqueur, ESPECES[sujet.espece].reference_marqueurs.get(nom_marqueur, 1.0)
        )
    # Renouvellement du marqueur : plus lent pour une cible tissulaire
    demi_vie_marqueur = {
        "TNF_alpha_pg_mL": 6.0, "IL6_pg_mL": 8.0, "CRP_mg_L": 19.0,
        "calprotectine_ug_g": 72.0, "ph_gastrique": 24.0,
    }.get(nom_marqueur, 24.0)
    kout = np.log(2) / demi_vie_marqueur
    kin = base * kout  # à l'état d'équilibre, kin = kout × base

    # Liaison irréversible : l'effet persiste au-delà de la présence du
    # médicament, le renouvellement de la cible devient limitant.
    if medicament.liaison_irreversible:
        kout = np.log(2) / 54.0  # renouvellement de la pompe à protons

    def systeme(t, y):
        depot, centre, peripherique, marqueur = y
        absorption = ka * depot if entérale or posologie.voie == "sous_cutanee" else 0.0
        concentration = centre / v1
        echange = q * (concentration - peripherique / v2)
        d_centre = absorption - cl * concentration - echange
        d_peripherique = echange

        effet = medicament.emax * (
            concentration**medicament.coefficient_hill
            / (medicament.ce50**medicament.coefficient_hill
               + concentration**medicament.coefficient_hill)
        ) if concentration > 0 else 0.0

        if medicament.sens_effet == "inhibition_production":
            d_marqueur = kin * (1 - effet) - kout * marqueur
        else:
            d_marqueur = kin - kout * marqueur * (1 + 9.0 * effet)
        return [-absorption, d_centre, d_peripherique, d_marqueur]

    temps = np.arange(0, duree_h + pas_h, pas_h)
    y = np.array([0.0, 0.0, 0.0, base])
    enregistrement = {"temps_h": [], "concentration_mg_L": [],
                      "peripherique_mg_L": [], "marqueur": []}

    instants = posologie.doses_mg(sujet.masse_kg)
    bornes = [t for t, _ in instants] + [duree_h]

    for i, (instant, quantite) in enumerate(instants):
        # Administration
        if entérale or posologie.voie == "sous_cutanee":
            y[0] += quantite * f
        else:
            y[1] += quantite * f

        fin = bornes[i + 1]
        if fin <= instant:
            continue
        evaluation = temps[(temps >= instant) & (temps <= fin)]
        if len(evaluation) == 0:
            continue
        solution = solve_ivp(
            systeme, (instant, fin), y, t_eval=evaluation,
            method="LSODA", rtol=1e-7, atol=1e-10, max_step=max(0.5, pas_h * 20),
        )
        enregistrement["temps_h"].extend(solution.t.tolist())
        enregistrement["concentration_mg_L"].extend((solution.y[1] / v1).tolist())
        enregistrement["peripherique_mg_L"].extend((solution.y[2] / v2).tolist())
        enregistrement["marqueur"].extend(solution.y[3].tolist())
        y = solution.y[:, -1].copy()

    profil = pd.DataFrame(enregistrement).drop_duplicates("temps_h")
    profil["temps_jours"] = profil["temps_h"] / 24.0
    profil["effet_%"] = 100 * medicament.emax * (
        profil["concentration_mg_L"] ** medicament.coefficient_hill
        / (medicament.ce50 ** medicament.coefficient_hill
           + profil["concentration_mg_L"] ** medicament.coefficient_hill)
    )
    profil["variation_marqueur_%"] = 100 * (profil["marqueur"] - base) / base

    conc = profil["concentration_mg_L"].to_numpy()
    t_h = profil["temps_h"].to_numpy()
    asc = float(np.trapezoid(conc, t_h)) if len(t_h) > 1 else 0.0
    i_max = int(np.argmax(conc))
    i_marqueur = int(np.argmin(profil["marqueur"].to_numpy())) \
        if medicament.sens_effet == "inhibition_production" \
        else int(np.argmax(profil["marqueur"].to_numpy()))

    indicateurs = {
        "Cmax (mg/L)": round(float(conc.max()), 4),
        "Tmax (h)": round(float(t_h[i_max]), 2),
        "ASC 0-fin (mg·h/L)": round(asc, 3),
        "Concentration résiduelle (mg/L)": round(float(conc[-1]), 5),
        "Demi-vie terminale (h)": p["demi_vie_terminale_h"],
        "Clairance ajustée (L/h)": round(cl, 5),
        "Facteur de modulation de la clairance": p["facteur_total"],
        "Effet maximal atteint (%)": round(float(profil["effet_%"].max()), 1),
        f"{nom_marqueur} initial": round(base, 3),
        f"{nom_marqueur} extrême": round(float(profil["marqueur"].iloc[i_marqueur]), 3),
        "Variation maximale du marqueur (%)": round(
            float(profil["variation_marqueur_%"].abs().max()), 1
        ),
        "Délai de l'effet maximal (h)": round(float(t_h[i_marqueur]), 2),
        "Décalage concentration / effet (h)": round(
            float(t_h[i_marqueur] - t_h[i_max]), 2
        ),
    }

    return {
        "medicament": medicament,
        "sujet": sujet,
        "posologie": posologie,
        "parametres": p,
        "profil": profil,
        "indicateurs": indicateurs,
        "marqueur_cible": nom_marqueur,
        "valeur_initiale": base,
        "interpretation": _interpreter(medicament, sujet, p, indicateurs),
        "avertissement": (
            "Simulation mécanistique de recherche. Les paramètres sont des "
            "valeurs de population transposées par allométrie : elles ne "
            "décrivent aucun individu réel. Aucune valeur clinique."
        ),
    }


def _interpreter(
    medicament: Medicament, sujet: Sujet, parametres: dict, indicateurs: dict
) -> str:
    """Rédige en clair ce que la simulation signifie."""
    etat = parametres["etat"]
    phrases = []

    charge = etat["charge_inflammatoire_mesuree"]
    if charge > 0.5:
        phrases.append(
            f"Charge inflammatoire élevée ({charge:.2f})."
        )
    if etat["hypoalbuminemie"] and medicament.modalite == "anticorps":
        phrases.append(
            f"Albumine à {etat['albumine_g_L']} g/L : le recyclage par le FcRn "
            "est réduit, l'anticorps est éliminé plus vite."
        )
    facteur = parametres["facteur_total"]
    if facteur > 1.3:
        phrases.append(
            f"La clairance est multipliée par {facteur:.2f} par rapport au "
            "sujet sain : l'exposition chute d'autant, et la dose standard "
            "risque d'être insuffisante."
        )
    elif facteur < 0.8:
        phrases.append(
            f"La clairance est réduite d'un facteur {facteur:.2f} : "
            "l'exposition augmente, surveiller la tolérance."
        )
    if sujet.anticorps_anti_medicament and medicament.immunogene:
        phrases.append(
            "Anticorps anti-médicament présents : perte de réponse attendue."
        )

    decalage = indicateurs["Décalage concentration / effet (h)"]
    if decalage > 2:
        phrases.append(
            f"L'effet maximal survient {decalage:.1f} h après le pic de "
            "concentration : la concentration mesurée au pic ne renseigne pas "
            "sur l'effet."
        )
    if medicament.liaison_irreversible:
        phrases.append(
            "Liaison covalente à la cible : l'effet persiste après "
            "l'élimination du médicament, jusqu'au renouvellement de la cible."
        )
    variation = indicateurs["Variation maximale du marqueur (%)"]
    phrases.append(
        f"Variation maximale attendue de {medicament.marqueur_cible} : "
        f"{variation:.0f} %."
    )
    if etat["desaccord_etiquette_mesure"]:
        phrases.append("Attention : " + etat["commentaire"])
    return " ".join(phrases)
