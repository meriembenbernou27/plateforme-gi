# Plateforme GI

Analyse du tube digestif : imagerie endoscopique, pharmacologie, docking
moléculaire et statistiques. Interface en français.

## En ligne

Déployée sur [Streamlit Community Cloud](https://share.streamlit.io).
Fichier principal : `app/Accueil.py`.

## Ce que fait la plateforme

- **Imagerie** — classification de 18 lésions digestives (EfficientNet-B0
  entraînée sur HyperKvasir, F1 macro 0,820 sur le jeu de test), avec Grad-CAM.
- **Pharmacologie** — modèle PK/PD conditionné par des marqueurs biologiques,
  rat et humain, en contexte de recherche uniquement.
- **Moléculaire** — 27 cibles du tube digestif, épitopes linéaires et
  conformationnels, docking avec la fonction de score d'AutoDock Vina.
- **Statistiques** — 19 tests, choisis par un agent à partir de vos données,
  avec figures 600 dpi et export Excel.

## Portée

Physiologie, immunologie, biochimie. **Recherche préclinique uniquement** :
aucun usage clinique ou diagnostique.

## Licence

MIT. Données HyperKvasir sous CC BY 4.0 (Borgli et al., *Scientific Data*, 2020).
