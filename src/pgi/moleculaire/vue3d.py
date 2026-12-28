"""Vue 3D interactive de l'interaction entre une cible et une molécule.

Le rendu s'appuie sur 3Dmol.js (Rego & Koes, *Bioinformatics* 2015), chargé
depuis un CDN et embarqué dans la page. Aucun paquet supplémentaire à
installer : il n'y a pas de roue binaire fiable de py3Dmol pour toutes les
versions de Python, et une dépendance de plus serait un obstacle de plus à
l'installation.

Ce qu'on voit :

- la protéine en ruban, translucide, pour situer le site dans la structure ;
- les résidus en contact en bâtonnets, colorés selon la nature du contact ;
- la molécule amarrée en bâtonnets épais ;
- les liaisons hydrogène en pointillés, avec leur distance ;
- en option, la surface de la poche.

Une réserve à garder en tête : une pose de docking est un **modèle**. La vue
est précise au centième d'ångström, ce qui donne une impression de certitude
que le calcul ne mérite pas. Les distances affichées sont celles de la pose
calculée, pas des distances mesurées.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

#: Couleur par nature de contact, cohérente avec le diagramme 2D.
COULEURS_CONTACT = {
    "liaison hydrogène": "#2dd4bf",
    "contact hydrophobe": "#fb923c",
    "contact de van der Waals": "#a78bfa",
    "contact polaire": "#22d3ee",
}

COULEUR_LIGAND = "#ec4899"


def bloc_pdb_ligand(
    coordonnees: np.ndarray,
    elements: Sequence[str],
    nom: str = "LIG",
) -> str:
    """Écrit la molécule amarrée au format PDB, pour 3Dmol.js.

    Les colonnes d'un fichier PDB sont à position fixe : un décalage d'un
    caractère et le fichier devient illisible. D'où le formatage explicite.
    """
    lignes = []
    for i, (position, element) in enumerate(zip(coordonnees, elements), start=1):
        x, y, z = (float(v) for v in position)
        element = element.strip().capitalize()
        nom_atome = f"{element}{i}"[:4]
        # Colonnes du format PDB : 1-6 HETATM, 7-11 numéro, 13-16 nom d'atome,
        # 17 altLoc, 18-20 résidu, 22 chaîne, 23-26 numéro de résidu,
        # 27 iCode, 31-54 coordonnées, 55-60 occupation, 61-66 facteur B,
        # 77-78 élément. L'altLoc et l'iCode sont vides mais doivent occuper
        # leur place : les omettre décale tout le reste de la ligne.
        lignes.append(
            f"HETATM{i:>5d} {nom_atome:<4s} {nom:>3s} X{1:>4d}    "
            f"{x:>8.3f}{y:>8.3f}{z:>8.3f}"
            f"{1.00:>6.2f}{0.00:>6.2f}          {element.upper():>2s}"
        )
    lignes.append("END")
    return "\n".join(lignes)


def _liaisons_hydrogene(
    coordonnees_ligand: np.ndarray,
    elements_ligand: Sequence[str],
    residus: Any,
    contacts: Any,
    seuil: float = 3.6,
) -> list[dict[str, Any]]:
    """Repère les paires donneur/accepteur assez proches pour être tracées.

    On ne trace que les contacts déjà qualifiés de liaison hydrogène par
    l'analyse, et seulement entre atomes polaires : relier deux carbones par
    un pointillé « liaison H » serait faux.
    """
    if contacts is None or len(contacts) == 0:
        return []

    polaires = {"N", "O", "S"}
    indices_polaires = [
        i for i, e in enumerate(elements_ligand)
        if e.strip().upper() in polaires
    ]
    if not indices_polaires:
        return []

    numeros_h = set(
        contacts.loc[
            contacts["Nature du contact"] == "liaison hydrogène", "Numéro"
        ].tolist()
    )
    if not numeros_h:
        return []

    traits = []
    for _, residu in residus.iterrows():
        if int(residu["numero"]) not in numeros_h:
            continue
        centre = np.array([residu["x"], residu["y"], residu["z"]], float)
        meilleure, distance_min = None, seuil
        for i in indices_polaires:
            d = float(np.linalg.norm(coordonnees_ligand[i] - centre))
            if d < distance_min:
                meilleure, distance_min = i, d
        if meilleure is not None:
            traits.append(
                {
                    "depart": [float(v) for v in coordonnees_ligand[meilleure]],
                    "arrivee": [float(v) for v in centre],
                    "distance": round(distance_min, 2),
                    "residu": f"{residu['residu']}{int(residu['numero'])}",
                }
            )
    return traits


def html_vue(
    chemin_pdb: str | Path,
    coordonnees_ligand: np.ndarray,
    elements_ligand: Sequence[str],
    contacts: Any = None,
    residus: Any = None,
    centre_poche: np.ndarray | None = None,
    nom_ligand: str = "ligand",
    chaine: str | None = None,
    hauteur: int = 540,
    surface_poche: bool = True,
) -> str:
    """Construit la page autonome de la vue 3D."""
    texte_pdb = Path(chemin_pdb).read_text(encoding="utf-8", errors="ignore")
    bloc_ligand = bloc_pdb_ligand(coordonnees_ligand, elements_ligand)

    # Résidus à montrer en bâtonnets, groupés par nature de contact
    par_nature: dict[str, list[int]] = {}
    if contacts is not None and len(contacts):
        for _, ligne in contacts.head(18).iterrows():
            par_nature.setdefault(
                ligne["Nature du contact"], []
            ).append(int(ligne["Numéro"]))

    traits_h = []
    if residus is not None and contacts is not None:
        traits_h = _liaisons_hydrogene(
            coordonnees_ligand, elements_ligand, residus, contacts
        )

    centre = (
        [float(v) for v in centre_poche]
        if centre_poche is not None
        else [float(v) for v in np.asarray(coordonnees_ligand).mean(axis=0)]
    )

    donnees = json.dumps(
        {
            "pdb": texte_pdb,
            "ligand": bloc_ligand,
            "parNature": par_nature,
            "couleurs": COULEURS_CONTACT,
            "couleurLigand": COULEUR_LIGAND,
            "traitsH": traits_h,
            "centre": centre,
            "chaine": chaine,
            "surfacePoche": bool(surface_poche),
            "nomLigand": nom_ligand,
        }
    )

    return f"""
<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<script src="https://cdn.jsdelivr.net/npm/3dmol@2.4.2/build/3Dmol-min.js"></script>
<style>
  html, body {{ margin: 0; padding: 0; background: #0a1f44; }}
  #enveloppe {{
    position: relative; width: 100%; height: {hauteur}px;
    border-radius: 14px; overflow: hidden; background: #0a1f44;
  }}
  #vue {{ width: 100%; height: 100%; position: relative; }}
  #legende {{
    position: absolute; left: 12px; bottom: 12px; z-index: 5;
    background: rgba(6,21,49,.82); backdrop-filter: blur(6px);
    border: 1px solid rgba(255,255,255,.14); border-radius: 10px;
    padding: .55rem .7rem; color: #fff;
    font: 500 11.5px/1.5 'Inter', -apple-system, system-ui, sans-serif;
  }}
  #legende .el {{ display: flex; align-items: center; gap: .45rem; }}
  #legende .pastille {{
    width: 10px; height: 10px; border-radius: 3px; flex: none;
  }}
  #boutons {{
    position: absolute; right: 12px; top: 12px; z-index: 5;
    display: flex; flex-direction: column; gap: .35rem;
  }}
  #boutons button {{
    background: rgba(6,21,49,.82); color: #fff; cursor: pointer;
    border: 1px solid rgba(255,255,255,.18); border-radius: 8px;
    padding: .34rem .62rem;
    font: 600 11.5px 'Inter', -apple-system, system-ui, sans-serif;
    transition: background .18s ease, border-color .18s ease;
  }}
  #boutons button:hover {{
    background: rgba(34,211,238,.26); border-color: #22d3ee;
  }}
  #aide {{
    position: absolute; left: 12px; top: 12px; z-index: 5;
    color: rgba(255,255,255,.64);
    font: 500 11px 'Inter', -apple-system, system-ui, sans-serif;
  }}
</style>
</head>
<body>
<div id="enveloppe">
  <div id="vue"></div>
  <div id="aide">Glissez pour tourner · molette pour zoomer · clic droit pour déplacer</div>
  <div id="boutons">
    <button onclick="basculerRuban()">Ruban</button>
    <button onclick="basculerSurface()">Surface</button>
    <button onclick="basculerEtiquettes()">Étiquettes</button>
    <button onclick="recentrer()">Recentrer</button>
    <button onclick="tourner()">Rotation</button>
  </div>
  <div id="legende"></div>
</div>

<script>
const D = {donnees};
const vue = $3Dmol.createViewer(document.getElementById("vue"),
                                {{backgroundColor: "#0a1f44"}});

// --- Récepteur -----------------------------------------------------------
vue.addModel(D.pdb, "pdb");
const selProt = D.chaine ? {{chain: D.chaine}} : {{}};
vue.setStyle(selProt, {{cartoon: {{color: "#7f9bc4", opacity: .58}}}});

// --- Résidus en contact, par nature --------------------------------------
const etiquettes = [];
Object.entries(D.parNature).forEach(([nature, numeros]) => {{
  const couleur = D.couleurs[nature] || "#9ca3af";
  const sel = Object.assign({{resi: numeros}}, selProt);
  vue.addStyle(sel, {{stick: {{radius: .17, colorscheme:
    {{prop: "elem", map: {{C: couleur, N: "#60a5fa", O: "#f87171", S: "#fbbf24"}}}}
  }}}});
  numeros.forEach(n => {{
    const atomes = vue.selectedAtoms(Object.assign({{resi: n, atom: "CA"}}, selProt));
    if (atomes.length) {{
      etiquettes.push(vue.addLabel(atomes[0].resn + n, {{
        position: atomes[0], fontSize: 10, fontColor: "white",
        backgroundColor: couleur, backgroundOpacity: .82,
        borderThickness: 0, inFront: true
      }}));
    }}
  }});
}});

// --- Molécule amarrée ----------------------------------------------------
vue.addModel(D.ligand, "pdb");
vue.setStyle({{resn: "LIG"}}, {{stick: {{radius: .26, colorscheme:
  {{prop: "elem", map: {{C: D.couleurLigand, N: "#60a5fa", O: "#f87171",
                        S: "#fbbf24", F: "#86efac", Cl: "#86efac"}}}}
}}}});

// --- Liaisons hydrogène --------------------------------------------------
D.traitsH.forEach(t => {{
  vue.addLine({{
    start: {{x: t.depart[0], y: t.depart[1], z: t.depart[2]}},
    end:   {{x: t.arrivee[0], y: t.arrivee[1], z: t.arrivee[2]}},
    dashed: true, radius: .045, color: "#2dd4bf"
  }});
  etiquettes.push(vue.addLabel(t.distance + " Å", {{
    position: {{
      x: (t.depart[0] + t.arrivee[0]) / 2,
      y: (t.depart[1] + t.arrivee[1]) / 2,
      z: (t.depart[2] + t.arrivee[2]) / 2
    }},
    fontSize: 9, fontColor: "#0a1f44",
    backgroundColor: "#2dd4bf", backgroundOpacity: .9,
    borderThickness: 0, inFront: true
  }}));
}});

// --- Surface de la poche -------------------------------------------------
let surface = null;
function ajouterSurface() {{
  const numeros = Object.values(D.parNature).flat();
  if (!numeros.length) return;
  surface = vue.addSurface($3Dmol.SurfaceType.VDW,
    {{opacity: .34, color: "#22d3ee"}},
    Object.assign({{resi: numeros}}, selProt));
}}
if (D.surfacePoche) ajouterSurface();

// --- Commandes -----------------------------------------------------------
let ruban = true, etiquettesVisibles = true, enRotation = false;

function basculerRuban() {{
  ruban = !ruban;
  vue.setStyle(selProt, ruban
    ? {{cartoon: {{color: "#7f9bc4", opacity: .58}}}}
    : {{}});
  Object.entries(D.parNature).forEach(([nature, numeros]) => {{
    const couleur = D.couleurs[nature] || "#9ca3af";
    vue.addStyle(Object.assign({{resi: numeros}}, selProt),
      {{stick: {{radius: .17, colorscheme:
        {{prop: "elem", map: {{C: couleur, N: "#60a5fa", O: "#f87171", S: "#fbbf24"}}}}
      }}}});
  }});
  vue.setStyle({{resn: "LIG"}}, {{stick: {{radius: .26, colorscheme:
    {{prop: "elem", map: {{C: D.couleurLigand, N: "#60a5fa", O: "#f87171",
                          S: "#fbbf24", F: "#86efac", Cl: "#86efac"}}}}
  }}}});
  vue.render();
}}

function basculerSurface() {{
  if (surface) {{ vue.removeSurface(surface); surface = null; }}
  else ajouterSurface();
  vue.render();
}}

function basculerEtiquettes() {{
  etiquettesVisibles = !etiquettesVisibles;
  etiquettes.forEach(l => etiquettesVisibles
    ? vue.setLabelStyle(l, {{inFront: true}})
    : vue.removeLabel(l));
  if (etiquettesVisibles) location.reload();
  else vue.render();
}}

function recentrer() {{
  vue.zoomTo({{resn: "LIG"}});
  vue.zoom(.82);
  vue.render();
}}

function tourner() {{
  enRotation = !enRotation;
  if (enRotation) vue.spin("y", .6); else vue.spin(false);
}}

// --- Légende -------------------------------------------------------------
const legende = document.getElementById("legende");
let html = '<div class="el"><span class="pastille" style="background:'
  + D.couleurLigand + '"></span>' + D.nomLigand + '</div>';
Object.keys(D.parNature).forEach(nature => {{
  html += '<div class="el"><span class="pastille" style="background:'
       + (D.couleurs[nature] || "#9ca3af") + '"></span>' + nature + '</div>';
}});
if (D.traitsH.length) {{
  html += '<div class="el"><span class="pastille" style="background:#2dd4bf">'
       + '</span>liaison H (pointillés)</div>';
}}
legende.innerHTML = html;

// --- Mise en place -------------------------------------------------------
vue.zoomTo({{resn: "LIG"}});
vue.zoom(.82);
vue.render();
</script>
</body>
</html>
"""


def afficher(resultat: dict[str, Any], hauteur: int = 540,
             surface_poche: bool = True) -> str:
    """Construit la vue depuis le dictionnaire rendu par `docking.docker`."""
    pose = resultat["meilleure_pose"]
    elements = resultat["conformeres_elements"][pose.conformere]
    return html_vue(
        chemin_pdb=resultat["structure"]["chemin"],
        coordonnees_ligand=pose.coordonnees,
        elements_ligand=elements,
        contacts=resultat.get("contacts"),
        residus=resultat.get("residus"),
        centre_poche=resultat["poche_retenue"].centre,
        nom_ligand=resultat["ligand"]["nom"],
        chaine=resultat["structure"].get("chaine"),
        hauteur=hauteur,
        surface_poche=surface_poche,
    )
