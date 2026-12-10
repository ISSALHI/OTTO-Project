# Données

Les données de la compétition ne sont **pas versionnées** dans ce dépôt : elles pèsent plus de 11 Go et sont soumises aux règles de Kaggle.

## Obtenir les données
- Page de la compétition : https://www.kaggle.com/competitions/otto-recommender-system/data
- Il faut accepter les règles de la compétition pour pouvoir télécharger les fichiers.

| Fichier | Taille | Contenu |
|---|---|---|
| `train.jsonl` | 10,5 Go | 12 899 779 sessions, 216,7 M événements (4 semaines) |
| `test.jsonl` | 0,37 Go | 1 671 803 sessions tronquées (1 semaine) |
| `sample_submission.csv` | 0,17 Go | format attendu (`session_type`, `labels`) |

Format d'une ligne : `{"session": 0, "events": [{"aid": 1517085, "ts": 1659304800025, "type": "clicks"}, ...]}`

## Sur Kaggle
*Add Input → Competitions → OTTO – Multi-Objective Recommender System*. Le notebook trouve les fichiers automatiquement sous `/kaggle/input`.
