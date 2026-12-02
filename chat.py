"""
chat.py — Discuter avec le modèle entraîné (format "Toi: ..." / "Elle: ...").

Charge <out_dir>/best.pt (les poids) et <out_dir>/meta.pkl (le vocabulaire),
tous deux écrits par train.py.

Lancement : python chat.py                               (dossier checkpoints/)
            python chat.py --out_dir checkpoints/essai2
Taper "quit" (ou Ctrl+D) pour sortir.
"""

import argparse
import os
import pickle

import torch

from model import BigramLanguageModel

# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Discuter avec le mini-GPT.")
parser.add_argument("--out_dir", type=str, default="checkpoints",
                    help="dossier contenant best.pt et meta.pkl (le --out_dir de train.py)")
parser.add_argument("--max_chars", type=int, default=200,
                    help="longueur max d'une réponse (en caractères)")
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"

# Même règle que train.py : chemin relatif -> par rapport au dossier du projet
ROOT = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(ROOT, args.out_dir)
CKPT_PATH = os.path.join(CKPT_DIR, "best.pt")
META_PATH = os.path.join(CKPT_DIR, "meta.pkl")

for chemin in (CKPT_PATH, META_PATH):
    if not os.path.exists(chemin):
        raise SystemExit(f"Fichier introuvable : {chemin}\n"
                         f"Lance d'abord : python train.py --out_dir {args.out_dir}")

# ---------------------------------------------------------------------------
# Vocabulaire (copié par train.py dans out_dir)
# ---------------------------------------------------------------------------
with open(META_PATH, "rb") as f:
    meta = pickle.load(f)
stoi, itos = meta["stoi"], meta["itos"]


def encode(s):
    # On ignore les caractères que le modèle n'a jamais vus (sinon KeyError)
    return [stoi[c] for c in s if c in stoi]


def decode(ids):
    return "".join(itos[i] for i in ids)


# ---------------------------------------------------------------------------
# Modèle : on le reconstruit avec les MÊMES arguments qu'à l'entraînement
# (model_args est stocké dans le checkpoint), puis on charge les poids.
# ---------------------------------------------------------------------------
# map_location : un checkpoint entraîné sur GPU (Colab) se charge aussi sur CPU
checkpoint = torch.load(CKPT_PATH, map_location=device)

# Sécurité : le vocabulaire doit être celui de l'entraînement. Sinon les numéros
# de caractères ne correspondent plus aux lignes de la table d'embedding.
if checkpoint["model_args"]["vocab_size"] != meta["vocab_size"]:
    raise SystemExit(f"meta.pkl ({meta['vocab_size']} car.) ne correspond pas au modèle "
                     f"({checkpoint['model_args']['vocab_size']} car.) : ré-entraîne le modèle.")
model = BigramLanguageModel(**checkpoint["model_args"]).to(device)
model.load_state_dict(checkpoint["model"])
model.eval()  # pas de dropout pendant la génération
print(f"Modèle chargé : {os.path.relpath(CKPT_PATH, ROOT)} "
      f"(étape {checkpoint['step']}, loss val {checkpoint['val_loss']:.4f}, device {device})")
print('Tape ton message ("quit" pour sortir).\n')

# ---------------------------------------------------------------------------
# Boucle de discussion
# ---------------------------------------------------------------------------
historique = ""  # toute la conversation, au format du fichier d'entraînement
fin_de_ligne = stoi.get("\n")

while True:
    try:
        message = input("Toi: ")
    except EOFError:  # Ctrl+D
        break
    if message.strip() == "quit":
        break

    # On ajoute notre message puis "Elle:" : le modèle n'a plus qu'à compléter la ligne.
    historique += f"Toi: {message}\nElle:"
    idx = torch.tensor([encode(historique)], dtype=torch.long, device=device)  # (1, T)

    # Génération caractère par caractère, jusqu'au retour à la ligne
    # (= fin du message d'Elle) ou max_chars.
    reponse_ids = []
    with torch.no_grad():
        for _ in range(args.max_chars):
            idx = model.generate(idx, 1)          # (1, T+1)
            prochain = idx[0, -1].item()
            if prochain == fin_de_ligne:
                break
            reponse_ids.append(prochain)

    reponse = decode(reponse_ids)
    print(f"Elle:{reponse}")
    historique += reponse + "\n"
