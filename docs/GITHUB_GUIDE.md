# Publier ce projet sur GitHub

Tu as deux méthodes. La **méthode A** ne demande rien d'installer ; la **méthode B** est la méthode classique en ligne de commande.

## Méthode A – Par le site GitHub (sans Git)

1. Connecte-toi sur https://github.com, puis clique **+ → New repository**.
2. Remplis le formulaire :
   - **Repository name** : `OTTO-Project`
   - Visibilité : **Public**, pour que le professeur puisse voir le dépôt
   - Ne coche **pas** « Add a README » : le README est déjà dans le dossier.
3. Clique **Create repository**, puis sur la page qui s'affiche, clique **uploading an existing file**.
4. Décompresse `OTTO-Project.zip` sur ton ordinateur, ouvre le dossier `OTTO-Project`, sélectionne **tout son contenu** (pas le dossier lui-même) et glisse-le dans la page.
5. Écris un message, par exemple `Initial commit: OTTO multi-objective recommender`, puis clique **Commit changes**.

Attention : avec le glisser-déposer, les fichiers cachés comme `.gitignore` peuvent ne pas être envoyés. Si c'est le cas, crée-le ensuite sur GitHub avec **Add file → Create new file**, nommé `.gitignore`, et colle son contenu.

## Méthode B – Avec Git (ligne de commande)

```bash
cd OTTO-Project
git init
git add .
git commit -m "Initial commit: OTTO multi-objective recommender"
git branch -M main
git remote add origin https://github.com/<ton-utilisateur>/OTTO-Project.git
git push -u origin main
```

GitHub demande un **token** à la place du mot de passe. Pour en créer un : *Settings → Developer settings → Personal access tokens*.

## Vérifier après la publication
- Le README s'affiche sur la page d'accueil du dépôt, avec les tableaux et les figures.
- Les notebooks s'ouvrent sur GitHub avec leurs sorties (cliquer sur un `.ipynb`).
- Aucun fichier `.parquet`, `.jsonl`, `submission.csv` ou `.zip` n'a été envoyé. GitHub refuse les fichiers de plus de 100 Mo, et ces fichiers sont exclus par le `.gitignore`.

## Partager avec le professeur
Envoie le lien `https://github.com/<ton-utilisateur>/OTTO-Project`. Si le dépôt est privé, ajoute-le dans *Settings → Collaborators*.
