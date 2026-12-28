"""Thème visuel de la plateforme.

Parti pris : un héros sombre en dégradé, une typographie massive ponctuée
d'accents de couleur, des formes géométriques qui flottent en fond, et des
chiffres-clés mis en avant. Le contenu scientifique, lui, reste sur fond clair
et lisible : on ne lit pas un tableau de résultats sur du bleu nuit.

Chaque page appelle `appliquer_theme()` puis `heros()`.

Les animations respectent `prefers-reduced-motion` : un utilisateur qui a
demandé à son système de limiter les animations ne les verra pas. C'est un
réglage d'accessibilité — certaines personnes ont des vertiges ou des migraines
déclenchés par le mouvement.
"""

from __future__ import annotations

import streamlit as st

# --------------------------------------------------------------------------
# Palette
# --------------------------------------------------------------------------

NUIT = "#0a1f44"
NUIT_PROFOND = "#061531"
BLEU = "#123a7a"
CYAN = "#22d3ee"
TURQUOISE = "#2dd4bf"
MAGENTA = "#ec4899"
ORANGE = "#fb923c"
VIOLET = "#a78bfa"
FOND = "#f6f9fc"
SURFACE = "#ffffff"
TEXTE = "#0f1f3d"
TEXTE_DOUX = "#5a6b85"
BORDURE = "#dde6f0"

#: Deux couleurs d'accent par module : elles colorent le héros, les points
#: de ponctuation du titre et les éléments actifs de la page.
ACCENTS_MODULE = {
    "accueil": (CYAN, TURQUOISE),
    "imagerie": (TURQUOISE, CYAN),
    "pharmacologie": (CYAN, VIOLET),
    "moleculaire": (VIOLET, MAGENTA),
    "statistiques": (ORANGE, MAGENTA),
}


def _css() -> str:
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700&family=Inter:wght@400;500;600;700;800;900&display=swap');

:root {{
  --nuit: {NUIT};
  --nuit-profond: {NUIT_PROFOND};
  --bleu: {BLEU};
  --cyan: {CYAN};
  --turquoise: {TURQUOISE};
  --magenta: {MAGENTA};
  --orange: {ORANGE};
  --violet: {VIOLET};
  --fond: {FOND};
  --surface: {SURFACE};
  --texte: {TEXTE};
  --texte-doux: {TEXTE_DOUX};
  --bordure: {BORDURE};
  --ombre: 0 1px 2px rgba(10,31,68,.05), 0 6px 20px rgba(10,31,68,.07);
  --ombre-levee: 0 14px 38px rgba(10,31,68,.16), 0 3px 8px rgba(10,31,68,.08);
  --ombre-carte: 0 20px 48px rgba(6,21,49,.26);
  --rayon: 16px;
}}

/* ------------------------------------------------------------------ base */

.stApp {{ background: var(--fond); }}

html, body, [class*="st-"], .stMarkdown, p, li, label, input, textarea, button {{
  font-family: 'Inter', -apple-system, 'Segoe UI', system-ui, sans-serif;
  color: var(--texte);
}}

/* Les icônes de Streamlit sont des ligatures de la fonte Material : leur
   imposer Inter afficherait le nom de l'icône en toutes lettres. */
span[data-testid="stIconMaterial"], [data-testid="stExpanderIcon"],
.material-icons, .material-icons-outlined,
[class*="material-symbols"], [class*="MaterialIcon"] {{
  font-family: 'Material Symbols Rounded', 'Material Symbols Outlined',
               'Material Icons' !important;
  overflow: hidden !important;
  text-overflow: clip !important;
  white-space: nowrap !important;
}}

h1, h2, h3 {{ color: var(--texte); letter-spacing: -.022em; font-weight: 800; }}
h2 {{ font-size: 1.62rem; margin-top: 2.4rem; }}
h3 {{ font-size: 1.1rem; }}

.block-container {{ padding-top: 0 !important; max-width: 1400px; }}

/* Chevron coloré devant chaque titre de section */
.stMarkdown h2::before {{
  content: "";
  display: inline-block;
  width: 10px; height: 10px;
  margin-right: .6rem;
  vertical-align: middle;
  border-radius: 2px;
  background: linear-gradient(135deg, var(--a1), var(--a2));
  transform: rotate(45deg);
  animation: pgi-pivot .7s cubic-bezier(.34,1.56,.64,1) both;
}}

/* ------------------------------------------------------------ animations */

@keyframes pgi-monter {{
  from {{ opacity: 0; transform: translateY(18px); }}
  to   {{ opacity: 1; transform: none; }}
}}
@keyframes pgi-pivot {{
  from {{ opacity: 0; transform: rotate(0deg) scale(.4); }}
  to   {{ opacity: 1; transform: rotate(45deg) scale(1); }}
}}
@keyframes pgi-derive {{
  0%, 100% {{ background-position: 0% 50%; }}
  50%      {{ background-position: 100% 50%; }}
}}
@keyframes pgi-flotter {{
  0%, 100% {{ transform: translate(0, 0) rotate(0deg); }}
  33%      {{ transform: translate(14px, -20px) rotate(7deg); }}
  66%      {{ transform: translate(-10px, 12px) rotate(-5deg); }}
}}
@keyframes pgi-battement {{
  0%, 100% {{ transform: scale(1); opacity: .8; }}
  50%      {{ transform: scale(1.35); opacity: 1; }}
}}
@keyframes pgi-lueur {{
  0%   {{ transform: translateX(-130%) skewX(-18deg); }}
  100% {{ transform: translateX(240%) skewX(-18deg); }}
}}
@keyframes pgi-descendre {{
  0%, 100% {{ transform: translateY(0); opacity: .55; }}
  50%      {{ transform: translateY(11px); opacity: 1; }}
}}
@keyframes pgi-tracer {{
  to {{ stroke-dashoffset: 0; }}
}}
@keyframes pgi-compter {{
  from {{ opacity: 0; transform: translateY(10px) scale(.92); }}
  to   {{ opacity: 1; transform: none; }}
}}

/* Arrivée échelonnée du contenu */
.block-container div[data-testid="stVerticalBlock"] > div {{
  animation: pgi-monter .55s cubic-bezier(.22,1,.36,1) both;
}}

/* ---------------------------------------------------------------- héros */

.pgi-heros {{
  position: relative;
  overflow: hidden;
  margin: 0 0 2rem;
  padding: 3.4rem 3rem 3rem;
  border-radius: 0 0 28px 28px;
  background:
    radial-gradient(900px 420px at 78% 18%, rgba(34,211,238,.26), transparent 62%),
    radial-gradient(700px 400px at 12% 88%, rgba(45,212,191,.20), transparent 60%),
    linear-gradient(128deg, var(--nuit-profond) 0%, var(--nuit) 38%, var(--bleu) 100%);
  background-size: 100% 100%, 100% 100%, 220% 220%;
  animation: pgi-derive 20s ease-in-out infinite,
             pgi-monter .6s cubic-bezier(.22,1,.36,1) both;
  box-shadow: var(--ombre-carte);
}}

/* Trame de points, comme un champ de microscope */
.pgi-heros::before {{
  content: "";
  position: absolute; inset: 0;
  background-image: radial-gradient(circle, rgba(255,255,255,.13) 1px, transparent 1.5px);
  background-size: 26px 26px;
  mask-image: linear-gradient(105deg, #000 0%, transparent 52%);
  -webkit-mask-image: linear-gradient(105deg, #000 0%, transparent 52%);
  pointer-events: none;
}}

/* Voile de lumière qui balaie le héros */
.pgi-heros::after {{
  content: "";
  position: absolute; top: 0; bottom: 0; left: 0; width: 42%;
  background: linear-gradient(90deg, transparent, rgba(255,255,255,.12), transparent);
  animation: pgi-lueur 7s ease-in-out 1.4s infinite;
  pointer-events: none;
}}

.pgi-heros-contenu {{ position: relative; z-index: 2; max-width: 68%; }}
@media (max-width: 1100px) {{ .pgi-heros-contenu {{ max-width: 100%; }} }}

.pgi-surtitre {{
  display: inline-flex; align-items: center; gap: .5rem;
  font-family: 'Barlow Condensed', 'Inter', sans-serif;
  font-size: .95rem; font-weight: 700;
  letter-spacing: .17em; text-transform: uppercase;
  color: var(--a1);
  margin-bottom: 1rem;
}}
.pgi-surtitre::before {{
  content: ""; width: 9px; height: 9px; border-radius: 50%;
  background: var(--a1);
  box-shadow: 0 0 0 4px color-mix(in srgb, var(--a1) 26%, transparent);
  animation: pgi-battement 2.1s ease-in-out infinite;
}}

.pgi-heros h1 {{
  color: #fff !important;
  font-size: clamp(2.3rem, 4.6vw, 3.9rem);
  font-weight: 900;
  line-height: 1.04;
  letter-spacing: -.035em;
  margin: 0 0 1rem;
  max-width: 19ch;
}}
/* Streamlit enveloppe le texte d'un titre dans son propre <span>, qui porte
   la couleur sombre du thème : il faut la forcer sur ce span, pas seulement
   sur le h1, sinon le titre reste illisible sur le fond nuit. */
.pgi-heros h1,
.pgi-heros h1 span[data-heading-text],
.pgi-heros h1 > span {{ color: #fff !important; }}

/* Les points de ponctuation prennent la couleur d'accent. Déclarés après,
   et plus spécifiques, pour l'emporter sur la règle ci-dessus. */
.pgi-heros h1 span.pt,
.pgi-heros h1 span[data-heading-text] span.pt {{ color: var(--a1) !important; }}
.pgi-heros h1 span.pt2,
.pgi-heros h1 span[data-heading-text] span.pt2 {{ color: var(--a2) !important; }}

/* L'ancre de lien que Streamlit ajoute aux titres n'a rien à faire ici */
.pgi-heros h1 a, .pgi-heros h1 [data-testid="stHeaderActionElements"] {{
  display: none !important;
}}

.pgi-heros .pgi-chapeau {{
  color: rgba(255,255,255,.88);
  font-size: 1.07rem;
  line-height: 1.62;
  max-width: 60ch;
  margin: 0 0 1.5rem;
}}

/* ------------------------------------------------------- chiffres-clés */

.pgi-chiffres {{
  display: flex; flex-wrap: wrap; align-items: center;
  gap: .55rem 1.15rem;
  font-family: 'Barlow Condensed', 'Inter', sans-serif;
  font-size: 1.02rem; font-weight: 600;
  letter-spacing: .09em; text-transform: uppercase;
  color: rgba(255,255,255,.72);
}}
.pgi-chiffres .nb {{
  color: var(--a1);
  font-weight: 700;
  font-size: 1.18rem;
  margin-right: .26rem;
}}
.pgi-chiffres .sep {{ color: rgba(255,255,255,.3); }}
.pgi-chiffres span.bloc {{
  animation: pgi-compter .6s cubic-bezier(.22,1,.36,1) both;
}}
.pgi-chiffres span.bloc:nth-child(1) {{ animation-delay: .16s; }}
.pgi-chiffres span.bloc:nth-child(3) {{ animation-delay: .26s; }}
.pgi-chiffres span.bloc:nth-child(5) {{ animation-delay: .36s; }}
.pgi-chiffres span.bloc:nth-child(7) {{ animation-delay: .46s; }}

/* --------------------------------------------------- formes flottantes */

.pgi-forme {{
  position: absolute;
  z-index: 1;
  pointer-events: none;
  animation: pgi-flotter linear infinite;
}}
/* Les formes restent dans la moitié droite, au-delà du texte : une décoration
   qui passe derrière un paragraphe le rend illisible. */
.pgi-f1 {{ top: 9%;  right: 5%;   animation-duration: 15s; }}
.pgi-f2 {{ top: 68%; right: 8%;   animation-duration: 19s; animation-delay: -4s; }}
.pgi-f3 {{ top: 38%; right: 15%;  animation-duration: 23s; animation-delay: -8s; }}
.pgi-f4 {{ bottom: 6%; right: 28%; animation-duration: 17s; animation-delay: -2s; }}

/* Sous 1100 px le texte occupe toute la largeur : les formes gêneraient */
@media (max-width: 1100px) {{
  .pgi-forme {{ display: none; }}
}}

.pgi-forme svg path, .pgi-forme svg polyline {{
  stroke-dasharray: 420;
  stroke-dashoffset: 420;
  animation: pgi-tracer 2.3s ease-out .5s forwards;
}}

/* --------------------------------------------------- barre d'action */

.pgi-barre {{
  position: relative;
  z-index: 3;
  margin: -1.1rem 0 1.6rem;
  padding: 1.15rem 1.5rem;
  background: var(--surface);
  border-radius: var(--rayon);
  box-shadow: var(--ombre-levee);
  border: 1px solid var(--bordure);
  animation: pgi-monter .6s cubic-bezier(.22,1,.36,1) .18s both;
}}
.pgi-barre-titre {{
  font-weight: 800;
  font-size: 1.07rem;
  margin: 0 0 .15rem;
}}
.pgi-barre-note {{
  font-size: .86rem;
  color: var(--texte-doux);
  margin: 0;
}}

/* ------------------------------------------------- rangée de raccourcis */

.pgi-raccourcis {{
  display: flex; flex-wrap: wrap; gap: 1.6rem;
  margin-top: 1.6rem;
  position: relative; z-index: 2;
}}
.pgi-raccourci {{
  display: inline-flex; align-items: center; gap: .55rem;
  color: #fff;
  font-weight: 600;
  font-size: .95rem;
  padding-bottom: .22rem;
  border-bottom: 2px solid color-mix(in srgb, var(--a1) 60%, transparent);
  transition: border-color .22s ease, transform .22s ease;
}}
.pgi-raccourci:hover {{
  border-bottom-color: var(--a1);
  transform: translateY(-2px);
}}
.pgi-raccourci .ic {{ font-size: 1.05rem; }}

/* ------------------------------------------------- flèche de défilement */

.pgi-fleche {{
  display: block;
  margin: 1.5rem 0 0;
  width: 26px; height: 46px;
  position: relative; z-index: 2;
  animation: pgi-descendre 2.1s ease-in-out infinite;
}}

/* ---------------------------------------------------------------- cartes */

.pgi-carte {{
  position: relative;
  background: var(--surface);
  border: 1px solid var(--bordure);
  border-radius: var(--rayon);
  padding: 1.5rem 1.5rem 1.35rem;
  height: 100%;
  box-shadow: var(--ombre);
  transition: transform .3s cubic-bezier(.22,1,.36,1),
              box-shadow .3s ease, border-color .3s ease;
  overflow: hidden;
}}
.pgi-carte::before {{
  content: "";
  position: absolute; top: 0; left: 0; right: 0; height: 4px;
  background: linear-gradient(90deg, var(--c1), var(--c2));
  transform: scaleX(0); transform-origin: left;
  transition: transform .4s cubic-bezier(.22,1,.36,1);
}}
/* Halo coloré qui se révèle au survol */
.pgi-carte::after {{
  content: "";
  position: absolute; top: -40%; right: -30%;
  width: 230px; height: 230px; border-radius: 50%;
  background: radial-gradient(circle, color-mix(in srgb, var(--c1) 17%, transparent), transparent 68%);
  opacity: 0;
  transition: opacity .4s ease;
  pointer-events: none;
}}
.pgi-carte:hover {{
  transform: translateY(-7px);
  box-shadow: var(--ombre-levee);
  border-color: color-mix(in srgb, var(--c1) 42%, var(--bordure));
}}
.pgi-carte:hover::before {{ transform: scaleX(1); }}
.pgi-carte:hover::after  {{ opacity: 1; }}

.pgi-carte .pgi-icone {{
  display: inline-flex; align-items: center; justify-content: center;
  width: 46px; height: 46px;
  border-radius: 13px;
  font-size: 1.42rem;
  margin-bottom: .85rem;
  background: linear-gradient(135deg,
    color-mix(in srgb, var(--c1) 17%, transparent),
    color-mix(in srgb, var(--c2) 17%, transparent));
  transition: transform .34s cubic-bezier(.34,1.56,.64,1);
}}
.pgi-carte:hover .pgi-icone {{ transform: scale(1.12) rotate(-8deg); }}

.pgi-carte h3 {{ margin: 0 0 .45rem; font-size: 1.14rem; font-weight: 800; }}
.pgi-carte p {{
  margin: 0; font-size: .92rem; line-height: 1.62; color: var(--texte-doux);
}}
.pgi-carte .pgi-detail {{
  display: inline-block;
  margin-top: .95rem;
  padding: .26rem .66rem;
  border-radius: 7px;
  font-size: .76rem; font-weight: 700;
  letter-spacing: .035em; text-transform: uppercase;
  color: var(--c1);
  background: color-mix(in srgb, var(--c1) 11%, transparent);
}}

/* -------------------------------------------------------------- métriques */

div[data-testid="stMetric"] {{
  background: var(--surface);
  border: 1px solid var(--bordure);
  border-radius: 13px;
  padding: .95rem 1.1rem;
  box-shadow: var(--ombre);
  position: relative;
  overflow: hidden;
  transition: transform .24s cubic-bezier(.22,1,.36,1), box-shadow .24s ease;
}}
div[data-testid="stMetric"]::before {{
  content: ""; position: absolute; top: 0; left: 0; bottom: 0; width: 4px;
  background: linear-gradient(180deg, var(--a1), var(--a2));
}}
div[data-testid="stMetric"]:hover {{
  transform: translateY(-4px); box-shadow: var(--ombre-levee);
}}
div[data-testid="stMetricValue"] {{
  font-weight: 900; font-size: 1.75rem; letter-spacing: -.028em;
  color: var(--texte);
}}
div[data-testid="stMetricLabel"] p {{
  font-size: .73rem !important; font-weight: 700;
  letter-spacing: .07em; text-transform: uppercase;
  color: var(--texte-doux);
}}

/* ---------------------------------------------------------------- onglets */

.stTabs [data-baseweb="tab-list"] {{
  gap: .25rem; border-bottom: 1px solid var(--bordure);
}}
.stTabs [data-baseweb="tab"] {{
  border-radius: 10px 10px 0 0;
  padding: .6rem 1.1rem;
  font-weight: 600; font-size: .92rem;
  color: var(--texte-doux);
  transition: background .2s ease, color .2s ease;
}}
.stTabs [data-baseweb="tab"]:hover {{
  background: color-mix(in srgb, var(--a1) 10%, transparent);
  color: var(--texte);
}}
.stTabs [aria-selected="true"] {{
  color: var(--texte) !important; font-weight: 800;
  background: color-mix(in srgb, var(--a1) 13%, transparent);
}}
.stTabs [data-baseweb="tab-highlight"] {{
  background: linear-gradient(90deg, var(--a1), var(--a2));
  height: 3px; border-radius: 3px 3px 0 0;
}}
.stTabs [data-baseweb="tab-panel"] {{
  animation: pgi-monter .4s cubic-bezier(.22,1,.36,1) both;
  padding-top: 1.2rem;
}}

/* ---------------------------------------------------------------- boutons */

.stButton > button, .stDownloadButton > button {{
  border-radius: 10px; font-weight: 700; font-size: .9rem;
  border: 1.5px solid var(--bordure); padding: .52rem 1.2rem;
  transition: transform .2s cubic-bezier(.22,1,.36,1),
              box-shadow .2s ease, border-color .2s ease, color .2s ease;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
  transform: translateY(-2px);
  border-color: var(--a1); color: var(--texte);
  box-shadow: 0 7px 20px rgba(10,31,68,.13);
}}
.stButton > button[kind="primary"] {{
  background: linear-gradient(135deg, var(--nuit), var(--bleu));
  border: none; color: #fff;
  position: relative; overflow: hidden;
}}
.stButton > button[kind="primary"]::after {{
  content: ""; position: absolute; top: 0; bottom: 0; left: 0; width: 40%;
  background: linear-gradient(90deg, transparent, rgba(255,255,255,.26), transparent);
  transform: translateX(-130%);
  transition: transform .6s ease;
}}
.stButton > button[kind="primary"]:hover {{
  color: #fff;
  box-shadow: 0 10px 26px rgba(10,31,68,.3);
}}
.stButton > button[kind="primary"]:hover::after {{ transform: translateX(260%); }}

/* --------------------------------------------------------------- messages */

div[data-testid="stAlert"] {{
  border-radius: 13px; border: 1px solid var(--bordure);
  border-left-width: 4px; box-shadow: var(--ombre);
}}

/* --------------------------------------------------------------- tableaux */

div[data-testid="stDataFrame"] {{
  border-radius: 13px; overflow: hidden;
  border: 1px solid var(--bordure); box-shadow: var(--ombre);
}}

/* -------------------------------------------------------------- latérale */

section[data-testid="stSidebar"] {{
  background: linear-gradient(185deg, var(--nuit-profond) 0%, var(--nuit) 100%);
  border-right: none;
}}
section[data-testid="stSidebar"] * {{ color: rgba(255,255,255,.9); }}
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {{
  color: #fff !important; font-size: 1rem; font-weight: 800;
  letter-spacing: .04em; text-transform: uppercase;
}}
section[data-testid="stSidebar"] a {{
  border-radius: 9px; font-weight: 600;
  transition: background .2s ease, padding-left .2s ease;
}}
section[data-testid="stSidebar"] a:hover {{
  background: rgba(255,255,255,.1); padding-left: 1.35rem !important;
}}
section[data-testid="stSidebar"] [aria-current="page"] {{
  background: linear-gradient(90deg,
    color-mix(in srgb, var(--a1) 30%, transparent), transparent);
  border-left: 3px solid var(--a1);
}}
/* Les champs restent clairs : on doit lire ce qu'on saisit */
section[data-testid="stSidebar"] input,
section[data-testid="stSidebar"] [data-baseweb="select"] > div {{
  background: rgba(255,255,255,.95) !important;
  color: var(--texte) !important;
  border-radius: 9px;
}}
section[data-testid="stSidebar"] input {{ color: var(--texte) !important; }}
section[data-testid="stSidebar"] label p,
section[data-testid="stSidebar"] summary p {{
  white-space: normal !important; overflow: visible;
  text-overflow: clip; overflow-wrap: anywhere; line-height: 1.4;
}}
section[data-testid="stSidebar"] div[data-testid="stExpander"] {{
  background: rgba(255,255,255,.07);
  border: 1px solid rgba(255,255,255,.14);
  margin-bottom: .6rem;
}}

/* ------------------------------------------------------------- dépliants */

div[data-testid="stExpander"] {{
  border: 1px solid var(--bordure); border-radius: 13px;
  box-shadow: var(--ombre);
}}
div[data-testid="stExpander"] summary {{
  border-radius: 13px; transition: background .2s ease;
}}
div[data-testid="stExpander"] summary p {{
  white-space: normal !important; overflow: visible;
  text-overflow: clip; line-height: 1.4;
}}

/* --------------------------------------------------------------- attente */

.stSpinner > div {{ border-top-color: var(--a1) !important; }}
.stProgress > div > div > div > div {{
  background: linear-gradient(90deg, var(--a1), var(--a2), var(--a1));
  background-size: 220% 100%;
  animation: pgi-derive 1.5s linear infinite;
}}

/* ------------------------------------------------------- bande sombre */

.pgi-bande {{
  position: relative; overflow: hidden;
  margin-top: 3rem;
  padding: 2.1rem 2.3rem;
  border-radius: 20px;
  background: linear-gradient(126deg, var(--nuit-profond), var(--nuit) 55%, var(--bleu));
  color: rgba(255,255,255,.88);
  font-size: .9rem; line-height: 1.68;
  box-shadow: var(--ombre-carte);
}}
.pgi-bande::before {{
  content: ""; position: absolute; inset: 0;
  background-image: radial-gradient(circle, rgba(255,255,255,.1) 1px, transparent 1.4px);
  background-size: 24px 24px;
  mask-image: linear-gradient(255deg, #000, transparent 58%);
  -webkit-mask-image: linear-gradient(255deg, #000, transparent 58%);
}}
.pgi-bande > * {{ position: relative; z-index: 1; }}
.pgi-bande strong {{ color: #fff; }}
.pgi-bande h3 {{
  color: #fff !important; margin: 0 0 .8rem;
  font-size: 1.16rem; font-weight: 800;
}}

/* Streamlit : on masque ce qui n'a rien à faire ici */
div[data-testid="stToolbar"], #MainMenu, footer {{ visibility: hidden; }}
header[data-testid="stHeader"] {{ background: transparent; }}

/* --------------------------------------------------------- accessibilité */

@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{
    animation-duration: .001ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: .001ms !important;
  }}
  .pgi-carte:hover {{ transform: none; }}
  .pgi-forme {{ display: none; }}
}}
</style>
"""


# --------------------------------------------------------------------------
# Formes décoratives
# --------------------------------------------------------------------------

def _formes(a1: str, a2: str) -> str:
    """Quatre formes géométriques qui flottent en fond du héros."""
    return f"""
<div class="pgi-forme pgi-f1">
  <svg width="104" height="104" viewBox="0 0 104 104" fill="none">
    <rect x="3" y="3" width="98" height="98" rx="15"
          stroke="{a1}" stroke-opacity=".55" stroke-width="2"
          stroke-dasharray="7 9"/>
    <rect x="25" y="25" width="54" height="54" rx="9"
          fill="{a1}" fill-opacity=".14"/>
  </svg>
</div>
<div class="pgi-forme pgi-f2">
  <svg width="112" height="56" viewBox="0 0 112 56" fill="none">
    <path d="M4 34 Q18 4 32 34 T60 34 T88 34 T112 24"
          stroke="{a2}" stroke-width="4" stroke-linecap="round"
          stroke-opacity=".85"/>
  </svg>
</div>
<div class="pgi-forme pgi-f3">
  <svg width="74" height="68" viewBox="0 0 74 68" fill="none">
    <path d="M37 5 L70 62 L4 62 Z" stroke="{a1}" stroke-width="2.4"
          stroke-opacity=".5" stroke-linejoin="round"/>
  </svg>
</div>
<div class="pgi-forme pgi-f4">
  <svg width="128" height="88" viewBox="0 0 128 88" fill="none">
    <g fill="{a2}" fill-opacity=".3">
      {"".join(
        f'<circle cx="{8 + c * 15}" cy="{8 + r * 15}" r="2.6"/>'
        for r in range(6) for c in range(9)
      )}
    </g>
  </svg>
</div>
"""


# --------------------------------------------------------------------------
# API publique
# --------------------------------------------------------------------------

def appliquer_theme(module: str = "accueil") -> None:
    """Injecte le thème. À appeler une fois, en tête de chaque page."""
    a1, a2 = ACCENTS_MODULE.get(module, ACCENTS_MODULE["accueil"])
    st.session_state["_pgi_accents"] = (a1, a2)
    st.markdown(
        _css() + f"<style>:root{{--a1:{a1};--a2:{a2};}}</style>",
        unsafe_allow_html=True,
    )


def _accents() -> tuple[str, str]:
    return st.session_state.get("_pgi_accents", ACCENTS_MODULE["accueil"])


def heros(
    surtitre: str,
    titre_html: str,
    chapeau: str,
    chiffres: list[tuple[str, str]] | None = None,
    raccourcis: list[tuple[str, str]] | None = None,
    fleche: bool = False,
) -> None:
    """Bannière sombre, animée, en tête de page.

    `titre_html` peut contenir `<span class="pt">.</span>` pour colorer un
    point de ponctuation avec la première couleur d'accent, et `pt2` pour la
    seconde.
    `chiffres` : liste de (nombre, libellé), affichée en bandeau.
    `raccourcis` : liste de (icône, texte).
    """
    a1, a2 = _accents()

    bandeau = ""
    if chiffres:
        morceaux = []
        for i, (nombre, libelle) in enumerate(chiffres):
            if i:
                morceaux.append('<span class="sep">•</span>')
            morceaux.append(
                f'<span class="bloc"><span class="nb">{nombre}</span>{libelle}</span>'
            )
        bandeau = f'<div class="pgi-chiffres">{"".join(morceaux)}</div>'

    liens = ""
    if raccourcis:
        liens = '<div class="pgi-raccourcis">' + "".join(
            f'<span class="pgi-raccourci"><span class="ic">{ic}</span>{txt}</span>'
            for ic, txt in raccourcis
        ) + "</div>"

    fleche_html = ""
    if fleche:
        fleche_html = f"""
<svg class="pgi-fleche" viewBox="0 0 26 46" fill="none">
  <line x1="13" y1="2" x2="13" y2="36" stroke="{a1}" stroke-width="2"
        stroke-linecap="round" stroke-opacity=".8"/>
  <path d="M5 29 L13 40 L21 29" stroke="{a1}" stroke-width="2"
        stroke-linecap="round" stroke-linejoin="round"/>
</svg>"""

    st.markdown(
        f"""
<div class="pgi-heros">
  {_formes(a1, a2)}
  <div class="pgi-heros-contenu">
    <div class="pgi-surtitre">{surtitre}</div>
    <h1>{titre_html}</h1>
    <p class="pgi-chapeau">{chapeau}</p>
    {bandeau}
    {liens}
    {fleche_html}
  </div>
</div>
""",
        unsafe_allow_html=True,
    )


def barre_action(titre: str, note: str = "") -> None:
    """Carte blanche en relief, posée sous le héros."""
    sous = f'<p class="pgi-barre-note">{note}</p>' if note else ""
    st.markdown(
        f'<div class="pgi-barre"><p class="pgi-barre-titre">{titre}</p>{sous}</div>',
        unsafe_allow_html=True,
    )


def carte(icone: str, titre: str, texte: str, detail: str = "",
          couleurs: tuple[str, str] | None = None) -> None:
    """Carte de module, qui se soulève et s'illumine au survol."""
    c1, c2 = couleurs or _accents()
    bas = f'<span class="pgi-detail">{detail}</span>' if detail else ""
    st.markdown(
        f'<div class="pgi-carte" style="--c1:{c1};--c2:{c2}">'
        f'<span class="pgi-icone">{icone}</span>'
        f"<h3>{titre}</h3><p>{texte}</p>{bas}</div>",
        unsafe_allow_html=True,
    )


def bande(titre: str, contenu_html: str) -> None:
    """Bande sombre, pour une mise au point en bas de page."""
    st.markdown(
        f'<div class="pgi-bande"><h3>{titre}</h3>{contenu_html}</div>',
        unsafe_allow_html=True,
    )
