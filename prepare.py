"""
prepare.py — Préparation des données (niveau caractère).

Étapes :
  1. lire data/input.txt
  2. construire le vocabulaire : la liste de tous les caractères distincts
  3. définir encode (texte -> liste d'entiers) et decode (liste d'entiers -> texte)
  4. découper en entraînement / validation PAR CONVERSATIONS ENTIÈRES (90 / 10)
  5. sauvegarder data/train.bin, data/val.bin et data/meta.pkl

Lancement : python prepare.py
"""

import os
import pickle

import numpy as np

# ---------------------------------------------------------------------------
# Paramètres
# ---------------------------------------------------------------------------
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
INPUT_PATH = os.path.join(DATA_DIR, "input.txt")
TRAIN_RATIO = 0.9              # 90 % des conversations pour l'entraînement
SEPARATEUR = "\n\n"            # une ligne vide sépare deux conversations


# ---------------------------------------------------------------------------
# 1. Lecture du texte brut
# ---------------------------------------------------------------------------
with open(INPUT_PATH, "r", encoding="utf-8") as f:
    text = f.read()

# Windows écrit les fins de ligne en "\r\n" : on uniformise en "\n"
# pour que le découpage sur les lignes vides fonctionne partout.
text = text.replace("\r\n", "\n")

print(f"Nombre de caractères dans input.txt : {len(text):,}")


# ---------------------------------------------------------------------------
# 2. Vocabulaire des caractères
# ---------------------------------------------------------------------------
# set(text)   -> l'ensemble des caractères distincts (sans doublon)
# sorted(...) -> on les trie pour que l'ordre soit toujours le même
#                (sinon les numéros changeraient d'une exécution à l'autre)
chars = sorted(set(text))
vocab_size = len(chars)

print(f"Taille du vocabulaire : {vocab_size}")
print(f"Caractères : {''.join(chars)!r}")

# Deux dictionnaires de conversion :
#   stoi = "string to integer" : caractère -> numéro   ex. 'a' -> 29
#   itos = "integer to string" : numéro -> caractère   ex. 29 -> 'a'
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}


# ---------------------------------------------------------------------------
# 3. encode / decode
# ---------------------------------------------------------------------------
def encode(s):
    """Texte -> liste d'entiers. Ex. 'Toi' -> [26, 43, 37] (dépend du vocabulaire)"""
    return [stoi[c] for c in s]


def decode(ids):
    """Liste d'entiers -> texte. Ex. [26, 43, 37] -> 'Toi'"""
    return "".join(itos[i] for i in ids)


# Petit test : encoder puis décoder doit redonner exactement le texte de départ
exemple = "Toi: Salut, ça va ?"
assert decode(encode(exemple)) == exemple
print(f"Test encode/decode : {exemple!r} -> {encode(exemple)}")


# ---------------------------------------------------------------------------
# 4. Découpage entraînement / validation par conversations entières
# ---------------------------------------------------------------------------
# Pourquoi pas couper à 90 % des caractères, comme dans la vidéo ?
# Parce qu'on couperait une conversation en plein milieu : le début irait en
# entraînement et la fin en validation. En coupant entre deux conversations,
# la validation contient des conversations que le modèle n'a JAMAIS vues :
# la mesure de val_loss est donc plus honnête.
#
# .strip() enlève les espaces / retours à la ligne en trop au début et à la fin,
# et le "if c.strip()" ignore les morceaux vides (ex. plusieurs lignes vides d'affilée).
conversations = [c.strip() for c in text.split(SEPARATEUR) if c.strip()]
n_conv = len(conversations)

if n_conv < 2:
    raise SystemExit(
        "Erreur : il faut au moins 2 conversations séparées par une ligne vide "
        "dans data/input.txt pour faire un découpage train / val."
    )

# On garde l'ordre d'origine : les premières conversations pour l'entraînement,
# les dernières pour la validation. max(1, ...) garantit au moins 1 conversation
# de validation, et min(..., n_conv - 1) au moins 1 d'entraînement.
n_train = min(max(1, int(n_conv * TRAIN_RATIO)), n_conv - 1)
train_convs = conversations[:n_train]
val_convs = conversations[n_train:]

# On recolle les conversations avec la ligne vide entre elles :
# le modèle apprendra ainsi aussi où une conversation se termine.
train_text = SEPARATEUR.join(train_convs) + SEPARATEUR
val_text = SEPARATEUR.join(val_convs) + SEPARATEUR

print(f"Conversations : {n_conv} au total -> {len(train_convs)} train / {len(val_convs)} val")
print(f"Caractères    : {len(train_text):,} train / {len(val_text):,} val")


# ---------------------------------------------------------------------------
# 5. Sauvegarde
# ---------------------------------------------------------------------------
# On stocke les numéros dans un tableau numpy en uint16 (entier non signé sur
# 2 octets, valeurs de 0 à 65 535) : largement assez pour notre vocabulaire,
# et 4 fois plus léger que des int64.
# .tofile() écrit les octets bruts, sans en-tête : train.py les relira avec
# np.fromfile(..., dtype=np.uint16) ou np.memmap.
train_ids = np.array(encode(train_text), dtype=np.uint16)
val_ids = np.array(encode(val_text), dtype=np.uint16)

train_ids.tofile(os.path.join(DATA_DIR, "train.bin"))
val_ids.tofile(os.path.join(DATA_DIR, "val.bin"))

# meta.pkl garde le vocabulaire : train.py en a besoin pour vocab_size,
# et chat.py pour encoder ce qu'on tape et décoder ce que le modèle répond.
meta = {
    "vocab_size": vocab_size,
    "stoi": stoi,
    "itos": itos,
}
with open(os.path.join(DATA_DIR, "meta.pkl"), "wb") as f:
    pickle.dump(meta, f)

print("Fichiers écrits : data/train.bin, data/val.bin, data/meta.pkl")
