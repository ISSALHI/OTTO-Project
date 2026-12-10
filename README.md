# OTTO – Multi-Objective Recommender System

Système de recommandation e-commerce multi-objectif (**clicks, carts, orders**) construit pour la compétition Kaggle [OTTO – Multi-Objective Recommender System](https://www.kaggle.com/competitions/otto-recommender-system). Le pipeline complet tient dans un notebook Kaggle et un package Python `src/`.

| | |
|---|---|
| **Auteur** | ISSALHI Yassine |
| **Formation** | Master BDSI – Université Sidi Mohamed Ben Abdellah |
| **Encadrant** | El Habib NFAOUI |
| **Année** | 2026-2027 |
| **Exécution** | Kaggle Notebooks (CPU, 31 Go RAM), mode `full` sur 100 % des données |

---

## Résultat Kaggle

| Soumission | Modèle | Public score | Private score |
|---|---|---|---|
| `submission.csv.gz` | LightGBM ranker (LambdaRank) | **0,58884** | **0,58850** |
| `submission.csv.gz` | LightGBM ranker (LambdaRank) | **0,59146** | **0,59154** |

<img width="1916" height="783" alt="Screenshot_5" src="https://github.com/user-attachments/assets/68f5dce9-c552-4dc2-a450-0fa5e91130e3" />


La compétition est terminée : la soumission est évaluée comme *late submission*. Elle reçoit un score officiel mais n'entre pas dans le classement.

**Métrique officielle : Recall@20 pondéré**

$$\text{Score} = 0{,}10 \cdot R_{clicks} + 0{,}30 \cdot R_{carts} + 0{,}60 \cdot R_{orders}$$

avec, pour chaque objectif *t* :

$$R_t = \frac{\sum_s |P_t(s) \cap G_t(s)|}{\sum_s \min(20, |G_t(s)|)}$$

---

## Le problème

Pour chaque session de test **tronquée** (1 671 803 sessions), il faut prédire jusqu'à **20 produits** pour chacun des trois objectifs :
- le **prochain clic** ;
- les produits **ajoutés au panier** ensuite ;
- les produits **commandés** ensuite.

Le catalogue compte **1,86 million** de produits, et le train contient **216,7 millions** d'événements.

---

## Architecture

```mermaid
flowchart LR
    subgraph P1["Partie 1 · Données et EDA"]
        A["train.jsonl 10,5 Go<br/>test.jsonl 0,37 Go"] --> B["Conversion en streaming<br/>JSONL → Parquet<br/>int32 / int8"]
    end
    subgraph P2["Partie 2 · Validation et features"]
        B --> C["Split temporel<br/>semaines 1-3 / semaine 4<br/>sessions tronquées au hasard"]
        C --> D["Features<br/>session · produit · session-produit"]
    end
    subgraph P3["Partie 3 · Modèles"]
        C --> E["3 matrices de co-visitation<br/>clicks · carts_orders · buy2buy"]
        E --> F["Génération de candidats<br/>historique + voisins<br/>~41 par session"]
        D --> G
        F --> G["LightGBM LambdaRank<br/>1 ranker par objectif"]
    end
    subgraph P4["Partie 4 · Soumission"]
        G --> H["Top-20 par objectif<br/>+ fallback popularité"]
        H --> I["submission.csv<br/>5 015 409 lignes<br/>11/11 contrôles OK"]
    end
```

### Pipeline en deux étages : rappel puis classement

```
                          ┌───────────────────────────── ÉTAGE 1 : RAPPEL ─────────────────────────────┐
 session tronquée ───────►│ historique (50 derniers produits)                                           │
 (ex. 3 clics, 1 panier)  │ + voisins co-visitation "clicks"        (40 meilleurs, 30 derniers produits) │──► ~41 candidats
                          │ + voisins co-visitation "carts_orders"  (40 meilleurs)                      │    par session
                          │ + voisins "buy2buy" des produits achetés (40 meilleurs)                     │
                          │ + voisins du dernier produit consulté   (40 meilleurs)                      │
                          └─────────────────────────────────────────────────────────────────────────────┘
                                                              │
                          ┌───────────────────────────── ÉTAGE 2 : CLASSEMENT ─────────────────────────┐
                          │ 56 features : co-visitation (cnt, poids, rang) · session · produit · récence │
                          │ 3 modèles LightGBM LambdaRank : clicks │ carts │ orders                      │──► top-20 × 3
                          └─────────────────────────────────────────────────────────────────────────────┘
                                                              │
                                    complété par les produits populaires de la semaine (0,21 %)
```

### Les 4 parties du notebook

| Partie | Contenu | Sorties |
|---|---|---|
| **0 – Code** | package `src/` écrit et importé | `src/*.py` |
| **1 – Données et EDA** | conversion streaming JSONL → Parquet, qualité, distributions, comportements | `artifacts/data/` |
| **2 – Validation et features** | split fidèle au protocole officiel, contrôles anti-fuite, features | `artifacts/valid/`, `artifacts/features/` |
| **3 – Modèles** | popularité, session, co-visitation, LightGBM LambdaRank, GRU4Rec (optionnel) | `artifacts/models/`, `results/` |
| **4 – Soumission** | métrique officielle, candidats et ranking sur le test, fallback, contrôles de format | `submission.csv` |

---

## Méthodologie

### 1. Données et EDA
- Les fichiers JSONL sont convertis **en streaming** en Parquet avec des types compacts (`int32` / `int8`). Les 216,7 M d'événements tiennent ainsi en **2,7 Go** de RAM.
- **Qualité des données :** aucune valeur manquante, événements triés, 0,2 % de doublons exacts (des double-clics, conservés). Les sessions de train et de test sont disjointes, et la semaine de test suit la période de train.

| | train | test |
|---|---|---|
| Sessions | 12 899 779 | 1 671 803 |
| Événements | 216 716 096 | 6 928 123 |
| Clicks / carts / orders | 89,9 % / 7,8 % / 2,4 % | 90,8 % / 8,2 % / 1,0 % |
| Événements par session (médiane) | 6 | 2 |
| Période (UTC) | 31/07 → 28/08/2022 | 28/08 → 04/09/2022 |

**Ce que l'EDA a montré**
- Le catalogue est très concentré : **1 %** des produits reçoivent **38 %** des événements.
- **91 %** des produits commandés avaient d'abord été mis au panier dans la session, et **84 %** avaient été cliqués.
- **38 %** des événements portent sur un produit déjà vu dans la session : l'historique de session est le signal le plus fort.

### 2. Validation sans fuite de données
Le protocole officiel est reproduit sur la **dernière semaine** du train : les sessions qui commencent après `split_ts` sont coupées à une position aléatoire (graine fixée). On obtient ainsi un historique et un « futur » à prédire.

- **Partie train :** 11,1 M sessions, coupées à `split_ts`, pour que rien de la semaine de validation n'entre dans les statistiques.
- **Sessions de validation :** 360 251 sessions, avec 6 contrôles automatiques anti-fuite (tous `[OK]`).
- **Réalisme :** la distribution des longueurs d'historique est quasi identique à celle du vrai test (médiane 2, 90e centile 9 dans les deux cas).
- Les sessions sont ensuite séparées en deux moitiés disjointes : **180 125** pour entraîner les rankers et **180 126** pour évaluer tous les modèles.

### 3. Features (calculées sur les données observées seulement)

| Famille | Exemples |
|---|---|
| Session `s_` | nombre de clics, paniers et commandes, durée, écart depuis le dernier événement, ratio de répétition |
| Produit `it_` (long terme et semaine) | popularité par type, taux de panier et de commande, rang de popularité, récence |
| Session-produit `si_` | interactions par type, poids de récence, poids récence × type, position depuis la fin |
| Co-visitation `cv_` | nombre de « votes », poids normalisé, poids pondéré par la récence, rang dans chaque source |

**Poids de récence :** $w(p) = 2^{0{,}1 + 0{,}9\,p/(n-1)} - 1$. **Poids par type :** click = 1, cart = 6, order = 3.

### 4. Co-visitation

| Matrice | Événements | Fenêtre | Poids | Utilisée pour |
|---|---|---|---|---|
| `clicks` | tous | 24 h | augmente avec la date (les paires récentes comptent plus) | clicks |
| `carts_orders` | tous | 24 h | type du produit cible (1 / 6 / 3) | carts, orders |
| `buy2buy` | carts et orders | 14 jours | 1 | carts, orders |

Seuls les **20 meilleurs voisins** de chaque produit sont conservés, dans des matrices creuses CSR (34 M de valeurs non nulles, 274 Mo). Chaque session est limitée à ses 30 derniers produits distincts, et chaque paire n'est comptée qu'une fois par session.

### 5. Learning to rank : LightGBM LambdaRank
- **Un modèle par objectif**, avec chaque session comme groupe de requête ; l'objectif LambdaRank optimise le classement à l'intérieur de chaque session.
- **Données d'entraînement :** tous les positifs, plus au maximum 20 négatifs par session.
- **Hyperparamètres :** 56 features, `learning_rate=0.05`, `num_leaves=63`, early stopping sur 10 % des sessions.
- **Itérations retenues :** clicks 136, carts 111, orders 50. Les modèles finaux sont réentraînés sur toutes les sessions de validation.

---

## Résultats de validation (180 126 sessions d'évaluation)

| Modèle | Clicks R@20 | Carts R@20 | Orders R@20 | **Weighted R@20** |
|---|---|---|---|---|
| **LightGBM ranker (LambdaRank)** | **0,5396** | **0,4282** | **0,6638** | **0,5807** |
| Co-visitation (heuristique) | 0,5274 | 0,4126 | 0,6536 | 0,5687 |
| Session (historique) | 0,3300 | 0,3174 | 0,5959 | 0,4857 |
| GRU4Rec (optionnel, 1 epoch) | 0,1910 | 0,1394 | 0,1631 | 0,1588 |
| Popularité (récente) | 0,0178 | 0,0208 | 0,0093 | 0,0136 |
| Popularité (par type) | 0,0085 | 0,0074 | 0,0059 | 0,0066 |
| Popularité (globale) | 0,0084 | 0,0061 | 0,0052 | 0,0058 |

**Plafond des candidats :** si le classement était parfait, le Recall@20 pondéré atteindrait **0,6188**. Le ranker en récupère 0,5807, soit **94 %** de ce maximum.

**Validation et Kaggle :** le score de validation (0,5807) est proche du score Kaggle (0,5885). Le protocole de validation reproduit donc fidèlement le test.

![Comparaison des modèles](figures/13_model_comparison.png)

---

## Structure du dépôt

```
OTTO-Project/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── OTTO_Multi_Objective_Recommender.ipynb   ← exécuté sur Kaggle (mode full), avec sorties
├── src/                                          ← package réutilisable (extrait du notebook)
│   ├── __init__.py
│   ├── config.py                ← constantes, modes debug/full, hyperparamètres
│   ├── utils.py                 ← chemins Kaggle/local, timers, mémoire, graines
│   ├── data_loader.py           ← conversion streaming JSONL → Parquet
│   ├── preprocessing.py         ← tri, positions, split de validation
│   ├── feature_engineering.py   ← features session / produit / session-produit
│   ├── candidate_generation.py  ← matrices de co-visitation, candidats
│   ├── recommender_models.py    ← popularité, session, heuristique, LightGBM, GRU4Rec
│   └── evaluation.py            ← métrique officielle, soumission, contrôles
├── results/                     ← tableaux CSV des résultats
├── figures/                     ← 15 figures (EDA, features, modèles)
├── docs/GITHUB_GUIDE.md
├── data/README.md               ← comment obtenir les données (non versionnées)
└── artifacts/README.md          ← sorties intermédiaires (non versionnées)
```

---

## Reproduire sur Kaggle

1. Crée un notebook Kaggle et importe `notebooks/OTTO_Multi_Objective_Recommender.ipynb` (*File → Import Notebook*).
2. Clique *Add Input → Competitions →* **OTTO – Multi-Objective Recommender System**. Le notebook trouve les fichiers tout seul sous `/kaggle/input`.
3. Pour un test rapide, mets `OTTO_RUN_MODE="debug"` : seulement 5 % des sessions d'entraînement sont utilisées. Pour les vrais résultats, garde `"full"`.
4. Lance **Run All**. En mode `full`, l'exécution dure **plusieurs heures** sur CPU (environ 3 à 5 h), surtout à cause des matrices de co-visitation.
5. Récupère `/kaggle/working/submission.csv` (782 Mo), ou sa version compressée `submission.csv.gz` (359 Mo), puis soumets-la sur la page *Submissions* de la compétition (*Late Submission*).

**Le package `src/` en local :**
```python
import sys; sys.path.insert(0, ".")
from src import config, data_loader, evaluation
evaluation.self_test()   # checks the official metric
```

---

## Analyse et limites

**Les forces du projet**
- Une architecture **rappel + classement** qui sépare bien les deux problèmes : trouver les bons produits (plafond de 0,619), puis les ordonner (0,581).
- Une validation fidèle au protocole officiel : l'écart entre validation et Kaggle est faible (0,581 contre 0,589).
- Un traitement efficace en mémoire : 216 M d'événements traités dans 31 Go de RAM, en streaming et par blocs.

**Les limites**
- **Le plafond des candidats** limite le score : 42 % des clics suivants ne sont pas parmi les candidats (rappel maximal des clicks : 0,578). Il faudrait plus de voisins ou de nouvelles sources.
- **GRU4Rec** n'a été entraîné qu'une epoch, avec un vocabulaire de 20 000 produits, à cause du budget de temps CPU. Il n'est pas comparable aux autres modèles.
- **Un seul ranker par objectif :** un ensemble de modèles ou un réglage plus fin des hyperparamètres pourrait gagner quelques millièmes.
- **Temps de calcul :** la co-visitation représente environ 45 min à 1 h par jeu de matrices sur CPU. Une version GPU (cuDF) l'accélérerait beaucoup.

**Pistes d'amélioration :** agrandir les sources de candidats, ajouter des features de co-visitation sur la semaine de test, faire un ensemble de rankers, et utiliser des embeddings (word2vec ou GRU entraîné plus longtemps) comme features.

---

## Références

- OTTO, *Multi-Objective Recommender System*, Kaggle 2022 : https://www.kaggle.com/competitions/otto-recommender-system
- Burges, *From RankNet to LambdaRank to LambdaMART: An Overview*, Microsoft Research, 2010.
- Ke et al., *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*, NeurIPS 2017.
- Hidasi et al., *Session-based Recommendations with Recurrent Neural Networks* (GRU4Rec), ICLR 2016.

## Licence

Code sous licence [MIT](LICENSE). Les données OTTO restent soumises aux règles de la compétition Kaggle.
