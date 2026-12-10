# Artefacts (non versionnés)

Le notebook écrit ses sorties intermédiaires dans `/kaggle/working/artifacts/` :

| Dossier | Contenu |
|---|---|
| `data/` | événements convertis en Parquet + `meta.json` |
| `valid/` | split de validation, historiques, labels |
| `features/valid/`, `features/test/` | tables de features |
| `models/` | rankers LightGBM (`ranker_clicks.txt`, `ranker_carts.txt`, `ranker_orders.txt`) et `model_info.json` |

Ces fichiers sont volumineux et entièrement reproductibles avec le notebook : ils sont exclus par le `.gitignore`. Les résultats chiffrés sont conservés dans [`../results/`](../results/).
