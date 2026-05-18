# Classifieur Pokémon (Gen 1)


## 🚀 Démo en ligne

[Accéder à l'application Streamlit](https://pokemon-classification-pukre4y6vggqbynntptecx.streamlit.app/)

Projet de classification d'images Pokémon basé sur **PyTorch** et **MobileNetV2** en **transfer learning**.

L'objectif est de reconnaître automatiquement l'espèce d'un Pokémon à partir d'une image, sur un jeu de données organisé par dossiers de classes dans `PokemonData/`.

---

## 1. Objectif du projet

Ce projet met en place un pipeline complet de vision par ordinateur :

- inspection du dataset,
- préparation des splits train / validation / test,
- entraînement d'un modèle de classification,
- fine-tuning,
- évaluation avec accuracy, top-5 accuracy et matrice de confusion,
- export des poids et des labels.

Le projet a été développé dans un notebook principal :

- `pokemon_classifier.ipynb`

---

## 2. Document de conception initial

Cette section correspond au livrable de conception attendu avant l'implémentation complète.

### 2.1 Choix d'architecture

Nous avons retenu **MobileNetV2** avec poids pré-entraînés ImageNet.

### Justification

- le dataset est de taille modérée pour un entraînement from scratch,
- un CNN entraîné depuis zéro aurait demandé plus de données et plus de temps,
- MobileNetV2 est léger, rapide à entraîner et bien adapté à un usage sur notebook,
- le transfer learning permet de réutiliser des représentations déjà apprises sur un très grand corpus d'images,
- seules les dernières couches ont besoin d'être spécialisées sur les classes Pokémon.

### Schéma simplifié de l'architecture

```mermaid
flowchart LR
	A[Image RGB] --> B[Resize / Crop / Normalize]
	B --> C[MobileNetV2 backbone pré-entraîné]
	C --> D[Features globales]
	D --> E[Couche linéaire finale]
	E --> F[150 classes Pokémon]
```

### Stratégie retenue

1. geler le backbone MobileNetV2,
2. entraîner d'abord la tête de classification,
3. dégeler ensuite les features,
4. lancer un fine-tuning avec un learning rate plus faible.

---

## 3. Dataset

### Source

Source opérationnelle utilisée dans ce repo :

- dossier local `PokemonData/`

> **À compléter si nécessaire par l'équipe :** lien ou source d'origine du dataset (Kaggle, dataset partagé, drive, dépôt externe, etc.).

### Format

- type : **images**
- organisation : **1 dossier = 1 classe**
- extensions acceptées : `.jpg`, `.jpeg`, `.png`, `.bmp`, `.gif`, `.webp`

### Taille observée dans le projet

- **150 classes**
- **6820 images** au total d'après les splits enregistrés

### Répartition train / val / test

D'après `splits.json` :

- **train** : 5456 images
- **validation** : 682 images
- **test** : 682 images

Soit une répartition proche de :

- **80 % train**
- **10 % validation**
- **10 % test**

### Distribution des classes

Le notebook inspecte la distribution des classes avant le split.

Points importants :

- les classes ont été lues depuis les dossiers du dataset,
- le split est effectué avec `stratify=df["label"]`,
- cela permet de conserver une répartition cohérente des classes dans train / val / test.

---

## 4. Prétraitement des données

### Entraînement

- `RandomResizedCrop(224)`
- `RandomHorizontalFlip()`
- `ColorJitter(...)`
- conversion en tenseur
- normalisation ImageNet

### Validation / test

- `Resize(256)`
- `CenterCrop(224)`
- conversion en tenseur
- normalisation ImageNet

### Pourquoi ces transformations ?

- **augmentation** côté train pour améliorer la robustesse,
- pipeline plus stable côté validation / test pour mesurer les performances réelles,
- cohérence avec les poids pré-entraînés ImageNet.

---

## 5. Plan d'entraînement

### Stack utilisée

- **Python**
- **PyTorch**
- **Torchvision**
- **scikit-learn**
- **matplotlib**
- **Pandas / NumPy**

### Plateforme cible

Le notebook est compatible avec :

- exécution locale avec GPU si disponible,
- **Google Colab**,
- **Kaggle Notebooks**.

Le code choisit automatiquement :

```python
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

### Hyperparamètres actuels

- taille image : **224**
- batch size : **32**
- optimizer initial : **Adam**
- learning rate initial : **1e-3**
- loss : **CrossEntropyLoss**
- epochs phase 1 : **5**
- patience : **3**
- fine-tuning : **3 epochs**
- learning rate fine-tuning : **1e-4**

### Métriques suivies

- **Top-1 accuracy**
- **Top-5 accuracy**
- loss d'entraînement
- loss de validation

### Plan d'itération prévu

Ordre de priorité :

1. faire tourner un pipeline complet,
2. vérifier que la loss descend,
3. comparer train / validation,
4. ajuster learning rate / batch size / epochs,
5. affiner le fine-tuning si la validation continue d'augmenter,
6. analyser les erreurs avec matrice de confusion et exemples mal classés.

---

## 6. Résultats actuels

### Entraînement observé

Extraits des logs du notebook :

- Epoch 1 : train acc ≈ **0.3116** / val acc ≈ **0.6041**
- Epoch 2 : train acc ≈ **0.7355** / val acc ≈ **0.7170**
- Epoch 3 : train acc ≈ **0.8385** / val acc ≈ **0.7493**
- Epoch 4 : train acc ≈ **0.8754** / val acc ≈ **0.7742**
- Epoch 5 : train acc ≈ **0.9074** / val acc ≈ **0.8021**

### Évaluation test

- **Top-1 accuracy** : **0.9340**
- **Top-5 accuracy** : **0.9897**

### Baseline aléatoire

Avec **150 classes**, un baseline aléatoire vaut :

- `1 / 150 = 0.0067` soit **0,67 %**

Le modèle dépasse donc très largement le baseline aléatoire.

---

## Tests adversariaux

| Input | Comportement observé | Explication |
|---|---|---|
| Image PNG normale (happy path) : `OIP-2626002547.jpg` (Pikachu) | Prédit **Pikachu (98,5 %)**, top-5: Eevee/Weedle/Raichu (0,3 %) et Wigglytuff (0,1 %) | Exemple conforme au dataset, le modèle est très confiant |
| Image très basse résolution (5x5) | Prédiction instable, confiance artificiellement élevée | Le resize crée des artefacts, le softmax normalise toujours |
| Photo hors distribution (ex. selfie) | Prédit une classe Pokémon | Pas de détection hors-distribution, softmax force une classe |
| Image ambigüe (deux classes proches) | Top-1 incertain, top-5 inclut la bonne classe | Classes visuellement proches, incertitude naturelle |
| Image .tiff non supportée | Erreur de chargement ou refus | Formats attendus: JPG/PNG/WebP/BMP/GIF |


---

## 7. Analyse des performances

### Matrice de confusion

Le projet contient :

- une matrice de confusion globale,
- un zoom sur les classes les plus confondues,
- des matrices par blocs de 25 classes,
- un tableau des confusions principales.

Fichiers générés :

- `confusion_matrix_full.png`
- `confusion_matrix_block_1.png`
- `confusion_matrix_block_2.png`
- `confusion_matrix_block_3.png`
- `confusion_matrix_block_4.png`
- `confusion_matrix_block_5.png`
- `confusion_matrix_block_6.png`

### Analyse qualitative

Les erreurs observées concernent surtout des classes visuellement proches ou appartenant à des familles similaires, par exemple :

- `Poliwhirl` vs `Poliwrath`
- `Abra` vs `Alakazam`
- `Kadabra` vs `Hypno`
- `Onix` vs certaines classes roche / sol proches

### Conclusion intermédiaire

- le modèle converge correctement,
- la précision est élevée malgré le grand nombre de classes,
- les confusions restantes semblent cohérentes visuellement,
- l'analyse d'erreur est exploitable pour une amélioration future.

---

## 8. Réponses aux 3 questions qualité

### 1) Le modèle bat-il le baseline aléatoire ?

**Oui.**

- baseline aléatoire : **0,67 %**
- top-1 obtenu : **93,40 %**

### 2) La loss de validation est-elle inférieure à la loss d'entraînement ?

Pas systématiquement, ce qui est normal selon la phase d'entraînement. Il faut surtout regarder :

- si la validation progresse,
- si elle se stabilise,
- si un écart trop fort train/val apparaît.

À ce stade, le comportement global reste cohérent avec un modèle performant. Une surveillance plus fine des courbes complètes serait utile pour confirmer l'absence d'overfitting marqué.

### 3) Quelle configuration a produit le meilleur résultat ? Pourquoi ?

La meilleure configuration actuelle est :

- **MobileNetV2 pré-entraîné**
- **augmentation légère**
- **tête entraînée puis fine-tuning global**

Pourquoi :

- bon compromis entre temps d'entraînement et performance,
- adapté à un dataset de taille moyenne,
- meilleures performances qu'un point de départ from scratch attendu sur ce volume de données.

---

## 9. Répartition des rôles

> **À compléter / valider par l'équipe**

Proposition de structure :

- **Données / preprocessing** : _Nom à compléter_
- **Modèle / entraînement** : _Nom à compléter_
- **Évaluation / visualisations** : _Nom à compléter_
- **WebApp / démo** : _Nom à compléter_
- **README / soutenance** : _Nom à compléter_

Remarque : les rôles peuvent se croiser au cours du projet.

---

## 10. Questions ouvertes / décisions d'ingénierie

Points encore ouverts ou améliorables :

- comparer explicitement **transfer learning vs from scratch**,
- tester différentes intensités d'augmentation,
- ajouter éventuellement du **dropout** ou de la régularisation supplémentaire,
- tracer les courbes train / validation dans des figures sauvegardées,
- développer une **WebApp** pour la démonstration finale,
- documenter la **source d'origine exacte** du dataset.

---

## 11. Structure actuelle du repo

```text
.
├── PokemonData/
├── pokemon_classifier.ipynb
├── splits.json
├── labels.json
├── best_mobilenetv2.pth
├── mobilenetv2_final.pth
├── pokemon_mobilenetv2_bundle.pth
├── confusion_matrix_full.png
├── confusion_matrix_block_1.png
├── confusion_matrix_block_2.png
├── confusion_matrix_block_3.png
├── confusion_matrix_block_4.png
├── confusion_matrix_block_5.png
├── confusion_matrix_block_6.png
└── README.md
```

---

## 12. Comment lancer le projet

### Option 1 — VS Code / Jupyter

1. ouvrir le dossier du projet,
2. ouvrir `pokemon_classifier.ipynb`,
3. exécuter les cellules dans l'ordre.

### Option 2 — Colab / Kaggle

1. transférer le notebook et le dataset,
2. vérifier que `PokemonData/` est bien présent,
3. exécuter les cellules du notebook.

---

## 13. Fichiers de sortie

### Modèles

- `best_mobilenetv2.pth` : meilleur checkpoint validation
- `mobilenetv2_final.pth` : modèle final
- `pokemon_mobilenetv2_bundle.pth` : bundle avec poids + mapping labels

### Métadonnées

- `splits.json` : répartition train / val / test
- `labels.json` : index des classes

---

## 14. Limites connues

- pas encore de WebApp dans ce repo,
- pas encore de comparaison expérimentale formelle entre plusieurs architectures,
- pas encore de README avec noms définitifs des membres / rôles,
- source d'origine du dataset à renseigner précisément si demandée en soutenance.

---

## 15. Prochaines étapes

- compléter les noms de l'équipe dans la répartition des rôles,
- ajouter la source exacte du dataset,
- comparer au moins 2 configurations,
- éventuellement ajouter une interface d'inférence,
- produire le commit de jalon final avec le score retenu.

