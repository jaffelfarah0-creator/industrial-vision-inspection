# Detection_Defaults_MVTec

Projet de détection, localisation et quantification de défauts sur MVTec AD.

## Environnement
Le pipeline est prévu pour être exécuté dans Kaggle Notebooks avec GPU activé.
Les fichiers sous `/kaggle/working/` sont temporaires : télécharger les résultats utiles ou les sauvegarder comme Output Kaggle.

## Organisation des sprints
Les anciens sprints 4, 5 et 6 sont regroupés en un seul sprint final : Industrialisation, surveillance et livraison.

## Pipeline
1. Entraînement PatchCore sur les images saines.
2. Prédiction sur les images test.
3. Segmentation de l'objet et alignement spatial.
4. Calibration des seuils sur un split `calib` séparé.
5. Évaluation finale sur `evalu`.
6. Post-traitement morphologique et quantification de surface.
7. Comparaison STFPM (si la cellule correspondante a été exécutée).
8. Journalisation SQLite, règles YAML et API FastAPI.
9. Analyse de dérive PSI/KS.
10. Export des résultats pour l'application Streamlit.

## Lancement
Ouvrir le notebook dans Kaggle, activer le GPU, puis exécuter les cellules dans l'ordre.
Lancer l'API uniquement si nécessaire :
`uvicorn api_main:app --host 0.0.0.0 --port 8000`

## Limites à valider
- Vérifier la compatibilité de la version Anomalib et les signatures des modèles.
- Valider les seuils YAML avec les données de calibration et les exigences qualité.
- Tester l'API, SQLite, Streamlit et l'export ONNX sur une session Kaggle propre.
- Ne pas considérer les métriques de calibration comme des performances finales.
- PaDiM et l'étude d'ablation complète ne sont pas inclus dans cette version.
