"""
train.py — Boucle d'entraînement (version minimale, modèle bigramme).

Lancement : python prepare.py   (une fois, pour créer les .bin)
            python train.py
"""

import math
import os
import pickle

import numpy as np
import torch

from model import BigramLanguageModel

# ---------------------------------------------------------------------------
# Hyperparamètres (tous regroupés ici)
# ---------------------------------------------------------------------------
batch_size = 32        # B : nombre de séquences par lot
block_size = 8         # T : longueur max d'une séquence (contexte)
n_embd = 32            # C : taille des vecteurs d'embedding
n_head = 4             # nombre de têtes d'attention (n_embd doit être divisible par n_head)
n_layer = 4            # nombre de blocs Transformer empilés
dropout = 0.1          # proportion de valeurs mises à zéro à l'entraînement (0 = désactivé)
max_iters = 500        # nombre d'étapes d'entraînement
eval_interval = 100    # tous les combien d'étapes on mesure la loss train/val
eval_iters = 50        # nombre de lots moyennés pour estimer la loss
learning_rate = 1e-2   # pas de l'optimiseur (assez grand : le bigramme est petit)
seed = 1337            # graine aléatoire -> résultats reproductibles

# Détection automatique du device : GPU (Colab) si dispo, sinon CPU (local)
device = "cuda" if torch.cuda.is_available() else "cpu"

torch.manual_seed(seed)

# ---------------------------------------------------------------------------
# Chargement des données
# ---------------------------------------------------------------------------
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

with open(os.path.join(DATA_DIR, "meta.pkl"), "rb") as f:
    meta = pickle.load(f)
vocab_size = meta["vocab_size"]
stoi, itos = meta["stoi"], meta["itos"]


def encode(s):
    return [stoi[c] for c in s]


def decode(ids):
    return "".join(itos[i] for i in ids)


# Les .bin contiennent des uint16 bruts (voir prepare.py).
# On les convertit en tenseurs int64 (le type attendu par nn.Embedding).
train_data = torch.from_numpy(
    np.fromfile(os.path.join(DATA_DIR, "train.bin"), dtype=np.uint16).astype(np.int64)
)
val_data = torch.from_numpy(
    np.fromfile(os.path.join(DATA_DIR, "val.bin"), dtype=np.uint16).astype(np.int64)
)

print(f"device : {device}")
print(f"vocab_size : {vocab_size} | train : {len(train_data):,} car. | val : {len(val_data):,} car.")


def get_batch(split):
    """
    Tire batch_size morceaux de block_size caractères au hasard.
    x : (B, T) les entrées
    y : (B, T) les cibles = x décalé d'un cran vers la droite
        -> y[b, t] est le caractère qui suit x[b, t]
    """
    data = train_data if split == "train" else val_data
    # positions de départ aléatoires (on s'arrête assez tôt pour avoir block_size+1 car.)
    ix = torch.randint(len(data) - block_size, (batch_size,))           # (B,)
    x = torch.stack([data[i:i + block_size] for i in ix])               # (B, T)
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])       # (B, T)
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss():
    """Loss moyenne sur eval_iters lots, pour train et val (moins bruitée qu'un seul lot)."""
    out = {}
    model.eval()   # mode évaluation : désactive le dropout pour mesurer la vraie loss
    for split in ("train", "val"):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()  # retour en mode entraînement
    return out


# ---------------------------------------------------------------------------
# Modèle et optimiseur
# ---------------------------------------------------------------------------
model = BigramLanguageModel(vocab_size, n_embd, block_size, n_head, n_layer, dropout).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"Paramètres : {n_params:,}")
print(f"Loss attendue au départ ≈ ln({vocab_size}) = {math.log(vocab_size):.4f}")

# AdamW : la version "moderne" de la descente de gradient, utilisée par nanoGPT
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

# ---------------------------------------------------------------------------
# Boucle d'entraînement
# ---------------------------------------------------------------------------
for step in range(max_iters + 1):

    # De temps en temps, on mesure où on en est
    if step % eval_interval == 0:
        losses = estimate_loss()
        print(f"étape {step:4d} | loss train {losses['train']:.4f} | loss val {losses['val']:.4f}")
    if step == max_iters:
        break

    # 1. un lot de données
    xb, yb = get_batch("train")
    # 2. passe avant : prédictions + erreur
    _, loss = model(xb, yb)
    # 3. on remet les gradients à zéro (sinon PyTorch les additionne d'une étape à l'autre)
    optimizer.zero_grad(set_to_none=True)
    # 4. rétropropagation : calcule comment chaque paramètre influence la loss
    loss.backward()
    # 5. on ajuste les paramètres dans le sens qui fait baisser la loss
    optimizer.step()

# ---------------------------------------------------------------------------
# Génération d'un exemple
# ---------------------------------------------------------------------------
model.eval()   # IMPORTANT : désactive le dropout pour générer
contexte = torch.tensor([encode("Toi:")], dtype=torch.long, device=device)  # (1, 4)
sortie = model.generate(contexte, max_new_tokens=300)                       # (1, 304)
print("\n--- Exemple de génération ---")
print(decode(sortie[0].tolist()))
