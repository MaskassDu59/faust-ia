# Mini-GPT

Projet d'apprentissage : un mini-GPT codé de zéro en PyTorch (niveau caractère),
entraîné sur une fausse conversation au format `Toi: ...` / `Elle: ...`, un message par ligne.

Référence : la vidéo *« Let's build GPT »* d'Andrej Karpathy et nanoGPT.

## Règles de travail

- **Apprentissage avant tout** : je suis étudiant en BTS SIO et j'apprends.
  - Avancer par petites étapes, **une seule fonctionnalité à la fois**.
  - Expliquer chaque bloc de code important.
- **Commentaires en français**, en indiquant les dimensions des tenseurs (`B`, `T`, `C`).
- **Pas de bibliothèque toute faite** (pas de Hugging Face) : tout est codé à la main.
- **Matériel** :
  - Local = PyTorch CPU (Debian).
  - L'entraînement sérieux se fera plus tard sur Colab (GPU).
  - Le code détecte donc automatiquement le device (`cuda` / `cpu`).
- **Hyperparamètres** : tous regroupés en haut de `train.py` (ou dans `config.py`).
- **Vérification** : après chaque étape, indiquer quoi lancer pour vérifier que ça marche.
- **Git** : à la fin de chaque étape, proposer un `git commit` (avec un message en français
  qui résume l'étape).

## Structure

```
mini-gpt/
├── data/
│   ├── input.txt     # conversation brute (un message par ligne)
│   ├── train.bin     # données d'entraînement encodées
│   ├── val.bin       # données de validation encodées
│   └── meta.pkl      # vocabulaire (stoi / itos, vocab_size)
├── checkpoints/      # sauvegardes du modèle
├── prepare.py        # lit input.txt → encode → train.bin / val.bin / meta.pkl
├── model.py          # architecture du GPT
├── train.py          # boucle d'entraînement + hyperparamètres
└── chat.py           # discuter avec le modèle entraîné
```
