"""
prepare.py — Préparation des données (niveau caractère).

Par défaut (pré-entraînement + Faustine, UNE SEULE table de caractères) :
  1. lire data/input.txt (Faustine) et data/pretrain/corpus.txt (corpus, une phrase par ligne)
  2. construire le vocabulaire à partir des DEUX textes réunis
  3. Faustine : découpage train / val PAR CONVERSATIONS ENTIÈRES (90 / 10, inchangé)
               -> data/train.bin, data/val.bin
  4. corpus   : découpage train / val par PHRASES (99 / 1)
               -> data/pretrain/train.bin, data/pretrain/val.bin
  5. une seule table commune -> data/meta.pkl ET data/pretrain/meta.pkl (identiques)

Pourquoi une table commune ? Le modèle pré-entraîné sur le corpus associe un
numéro à chaque caractère (ex. 'a' -> 29). Pour qu'il puisse ensuite apprendre
Faustine (fine-tuning), les conversations doivent être encodées avec EXACTEMENT
les mêmes numéros. Sinon, pour lui, 'a' voudrait dire autre chose.

Option --faustine_seule : ancien comportement (table construite sur input.txt
seul, pas de corpus).

Lancement : python prepare.py
            python prepare.py --faustine_seule
            python prepare.py --help
"""

import argparse
import os
import pickle

import numpy as np

# ---------------------------------------------------------------------------
# Paramètres
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
TRAIN_RATIO = 0.9              # Faustine : 90 % des conversations pour l'entraînement
VAL_RATIO_CORPUS = 0.01        # corpus : 1 % des phrases pour la validation
SEED = 1337                    # graine du tirage des phrases de validation du corpus
SEPARATEUR = "\n\n"            # une ligne vide sépare deux conversations

parser = argparse.ArgumentParser(description="Prépare les données du mini-GPT.")
parser.add_argument("--input", default=os.path.join(ROOT, "data", "input.txt"),
                    help="conversations de Faustine")
parser.add_argument("--corpus", default=os.path.join(ROOT, "data", "pretrain", "corpus.txt"),
                    help="corpus de pré-entraînement (une phrase par ligne)")
parser.add_argument("--dest", default=os.path.join(ROOT, "data"),
                    help="dossier de sortie (le corpus va dans <dest>/pretrain/)")
parser.add_argument("--faustine_seule", action="store_true",
                    help="ancien comportement : table de Faustine seule, pas de corpus")
args = parser.parse_args()

DEST = args.dest
DEST_PRETRAIN = os.path.join(DEST, "pretrain")


# ---------------------------------------------------------------------------
# 1. Lecture des textes bruts
# ---------------------------------------------------------------------------
def lire(chemin):
    with open(chemin, "r", encoding="utf-8") as f:
        # Windows écrit les fins de ligne en "\r\n" : on uniformise en "\n"
        return f.read().replace("\r\n", "\n")


text = lire(args.input)
print(f"Faustine : {len(text):,} caractères ({args.input})")

corpus = None
if not args.faustine_seule:
    if not os.path.exists(args.corpus):
        raise SystemExit(f"Corpus introuvable : {args.corpus}\n"
                         "(ajoute --faustine_seule pour l'ancien comportement)")
    corpus = lire(args.corpus)
    print(f"Corpus   : {len(corpus):,} caractères ({args.corpus})")


# ---------------------------------------------------------------------------
# 2. Vocabulaire des caractères
# ---------------------------------------------------------------------------
# set(...)    -> l'ensemble des caractères distincts (sans doublon)
# L'opérateur | réunit deux ensembles : un caractère présent dans l'un OU
# l'autre texte fait partie de la table.
# sorted(...) -> on les trie pour que l'ordre soit toujours le même
#                (sinon les numéros changeraient d'une exécution à l'autre)
chars_faustine = set(text)
if corpus is None:
    chars = sorted(chars_faustine)
else:
    chars_corpus = set(corpus)
    chars = sorted(chars_faustine | chars_corpus)
vocab_size = len(chars)

print(f"Taille du vocabulaire : {vocab_size}")
print(f"Caractères : {''.join(chars)!r}")
if corpus is not None:
    # Utile pour repérer une normalisation ratée dans le corpus
    seulement_corpus = sorted(chars_corpus - chars_faustine)
    seulement_faustine = sorted(chars_faustine - chars_corpus)
    print(f"  absents de Faustine ({len(seulement_corpus)}) : {''.join(seulement_corpus)!r}")
    print(f"  absents du corpus   ({len(seulement_faustine)}) : {''.join(seulement_faustine)!r}")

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


# Version rapide pour les gros textes (30 Mo de corpus) : une liste Python de
# 30 millions d'entiers serait lente et prendrait ~1 Go de mémoire.
#  - s.encode("utf-32-le") donne 4 octets par caractère ; np.frombuffer les lit
#    comme des uint32 = le numéro Unicode de chaque caractère (ex. 'a' -> 97)
#  - table[numéro Unicode] = notre numéro à nous (une "table de correspondance")
#  - table[codes] applique la correspondance à TOUT le tableau d'un coup
#    (numpy fait la boucle en C, beaucoup plus vite qu'une boucle Python)
_table = np.zeros(max(ord(c) for c in chars) + 1, dtype=np.uint16)
for ch, i in stoi.items():
    _table[ord(ch)] = i


def encode_np(s):
    """Texte -> tableau numpy uint16 (même résultat que encode, en beaucoup plus rapide)."""
    codes = np.frombuffer(s.encode("utf-32-le"), dtype=np.uint32)
    return _table[codes]


# Petit test : encoder puis décoder doit redonner exactement le texte de départ,
# et les deux versions de encode doivent être d'accord.
exemple = "Toi: Salut, ça va ?"
assert decode(encode(exemple)) == exemple
assert encode_np(exemple).tolist() == encode(exemple)
print(f"Test encode/decode : {exemple!r} -> {encode(exemple)}")


# ---------------------------------------------------------------------------
# 4. Faustine : découpage entraînement / validation par conversations entières
# ---------------------------------------------------------------------------
# Pourquoi pas couper à 90 % des caractères, comme dans la vidéo ?
# Parce qu'on couperait une conversation en plein milieu : le début irait en
# entraînement et la fin en validation. En coupant entre deux conversations,
# la validation contient des conversations que le modèle n'a JAMAIS vues :
# la mesure de val_loss est donc plus honnête.
#
# Ce découpage ne dépend QUE de input.txt (pas de la table de caractères) :
# avec ou sans corpus, ce sont donc exactement les mêmes conversations en validation.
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

print(f"Faustine : {n_conv} conversations -> {len(train_convs)} train / {len(val_convs)} val")
print(f"           {len(train_text):,} car. train / {len(val_text):,} car. val")


# ---------------------------------------------------------------------------
# 5. Corpus : découpage entraînement / validation par phrases
# ---------------------------------------------------------------------------
# Le corpus contient une phrase par ligne, sans lien d'une phrase à l'autre.
# On tire 1 % des phrases AU HASARD (graine fixe -> toujours les mêmes) plutôt
# que de prendre les dernières : si le corpus est rangé par source (romans,
# sous-titres...), la validation représente ainsi tout le corpus.
if corpus is not None:
    phrases = [p for p in corpus.split("\n") if p.strip()]
    rng = np.random.default_rng(SEED)
    est_val = rng.random(len(phrases)) < VAL_RATIO_CORPUS   # tableau de booléens, ~1 % de True
    # On garde l'ordre d'origine à l'intérieur de chaque partie
    corpus_train = "\n".join(p for p, v in zip(phrases, est_val) if not v) + "\n"
    corpus_val = "\n".join(p for p, v in zip(phrases, est_val) if v) + "\n"
    n_val = int(est_val.sum())
    print(f"Corpus   : {len(phrases):,} phrases -> {len(phrases) - n_val:,} train / {n_val:,} val")
    print(f"           {len(corpus_train):,} car. train / {len(corpus_val):,} car. val")


# ---------------------------------------------------------------------------
# 6. Sauvegarde
# ---------------------------------------------------------------------------
# On stocke les numéros dans un tableau numpy en uint16 (entier non signé sur
# 2 octets, valeurs de 0 à 65 535) : largement assez pour notre vocabulaire,
# et 4 fois plus léger que des int64.
# .tofile() écrit les octets bruts, sans en-tête : train.py les relira avec
# np.fromfile(..., dtype=np.uint16).
os.makedirs(DEST, exist_ok=True)
encode_np(train_text).tofile(os.path.join(DEST, "train.bin"))
encode_np(val_text).tofile(os.path.join(DEST, "val.bin"))
ecrits = ["train.bin", "val.bin"]

if corpus is not None:
    os.makedirs(DEST_PRETRAIN, exist_ok=True)
    encode_np(corpus_train).tofile(os.path.join(DEST_PRETRAIN, "train.bin"))
    encode_np(corpus_val).tofile(os.path.join(DEST_PRETRAIN, "val.bin"))
    ecrits += ["pretrain/train.bin", "pretrain/val.bin"]

# meta.pkl garde le vocabulaire : train.py en a besoin pour vocab_size,
# et chat.py pour encoder ce qu'on tape et décoder ce que le modèle répond.
# train.py lit meta.pkl dans le dossier --data_dir : la table commune doit donc
# être à la fois dans data/ ET dans data/pretrain/, à l'identique.
meta = {
    "vocab_size": vocab_size,
    "stoi": stoi,
    "itos": itos,
}
# pickle.dumps (avec un s) transforme le dictionnaire en octets SANS écrire de
# fichier. On écrit ensuite ces MÊMES octets dans chaque dossier : les deux
# fichiers sont forcément identiques.
meta_octets = pickle.dumps(meta)
dossiers_meta = [DEST] if corpus is None else [DEST, DEST_PRETRAIN]
for dossier in dossiers_meta:
    with open(os.path.join(dossier, "meta.pkl"), "wb") as f:
        f.write(meta_octets)
ecrits.append("meta.pkl")
if corpus is not None:
    ecrits.append("pretrain/meta.pkl")

# Vérification : on relit les fichiers écrits et on les compare octet par octet
for dossier in dossiers_meta:
    with open(os.path.join(dossier, "meta.pkl"), "rb") as f:
        assert f.read() == meta_octets, f"{dossier}/meta.pkl ne correspond pas"

# En mode --faustine_seule, un ancien pretrain/meta.pkl utilise une autre table
# que le nouveau data/meta.pkl : les deux dossiers ne sont plus compatibles.
ancien_meta_pretrain = os.path.join(DEST_PRETRAIN, "meta.pkl")
if corpus is None and os.path.exists(ancien_meta_pretrain):
    with open(ancien_meta_pretrain, "rb") as f:
        if f.read() != meta_octets:
            print("ATTENTION : pretrain/meta.pkl (table commune) diffère du nouveau meta.pkl "
                  "(Faustine seule) : un modèle pré-entraîné ne pourra pas être fine-tuné sur ces données.")

print("Fichiers écrits dans " + DEST + " : " + ", ".join(ecrits))

# ---------------------------------------------------------------------------
# 7. Bilan
# ---------------------------------------------------------------------------
print()
print(f"Conversations de Faustine en validation : {len(val_convs)} (sur {n_conv})")
print(f"Taille du vocabulaire {'de Faustine' if corpus is None else 'commun'} : "
      f"{vocab_size} caractères")
if corpus is not None:
    print("meta.pkl identique dans data/ et data/pretrain/ : oui")
