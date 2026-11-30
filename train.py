"""
train.py — Boucle d'entraînement.

  - évalue régulièrement la loss train ET val (moyenne sur plusieurs lots)
  - sauvegarde le meilleur modèle (loss val la plus basse) dans checkpoints/best.pt
  - affiche un exemple de génération à chaque évaluation
  - trace les courbes de loss dans checkpoints/loss.png

Lancement : python prepare.py   (une fois, pour créer les .bin)
            python train.py
"""

import math
import os
import pickle

import matplotlib
matplotlib.use("Agg")  # pas de fenêtre : on écrit directement le PNG (marche aussi sur Colab / serveur)
import matplotlib.pyplot as plt
import numpy as np
import torch

from model import BigramLanguageModel

# ---------------------------------------------------------------------------
# Hyperparamètres (tous regroupés ici)
# ---------------------------------------------------------------------------
# --- modèle
batch_size = 32        # B : nombre de séquences par lot
block_size = 8         # T : longueur max d'une séquence (contexte)
n_embd = 32            # C : taille des vecteurs d'embedding
n_head = 4             # nombre de têtes d'attention (n_embd doit être divisible par n_head)
n_layer = 4            # nombre de blocs Transformer empilés
dropout = 0.1          # proportion de valeurs mises à zéro à l'entraînement (0 = désactivé)
# --- entraînement
max_iters = 500        # nombre d'étapes d'entraînement
learning_rate = 1e-2   # pas de l'optimiseur
seed = 1337            # graine aléatoire -> résultats reproductibles
# --- évaluation / sauvegarde
eval_interval = 100    # tous les combien d'étapes on mesure la loss train/val
eval_iters = 50        # nombre de lots moyennés pour estimer la loss
sample_tokens = 200    # longueur de l'exemple généré à chaque évaluation
sample_prompt = "Toi:" # début de l'exemple généré

# Détection automatique du device : GPU (Colab) si dispo, sinon CPU (local)
device = "cuda" if torch.cuda.is_available() else "cpu"

torch.manual_seed(seed)

# ---------------------------------------------------------------------------
# Chemins
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
CKPT_DIR = os.path.join(ROOT, "checkpoints")
CKPT_PATH = os.path.join(CKPT_DIR, "best.pt")
PLOT_PATH = os.path.join(CKPT_DIR, "loss.png")
os.makedirs(CKPT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Chargement des données
# ---------------------------------------------------------------------------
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
    """
    Loss moyenne sur eval_iters lots, pour train et val.
    Un seul lot donne une loss très bruitée (ça dépend des 32 morceaux tirés) :
    la moyenne sur 50 lots donne une mesure fiable pour comparer les étapes.
    """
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


@torch.no_grad()
def sample(max_new_tokens):
    """Génère un exemple de texte à partir de sample_prompt."""
    # fork_rng : on travaille sur une COPIE de l'état du générateur aléatoire,
    # restaurée à la sortie du "with". Ainsi, générer un exemple ne change pas
    # les lots tirés ensuite : l'entraînement reste identique avec ou sans exemples.
    devices = [torch.cuda.current_device()] if device == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        model.eval()   # IMPORTANT : pas de dropout pendant la génération
        contexte = torch.tensor([encode(sample_prompt)], dtype=torch.long, device=device)  # (1, T0)
        sortie = model.generate(contexte, max_new_tokens)                                 # (1, T0 + n)
        model.train()
    return decode(sortie[0].tolist())


def save_plot(steps, train_losses, val_losses, best_step, best_val):
    """Trace les courbes de loss train / val et les enregistre en PNG."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(steps, train_losses, marker="o", label="train")
    ax.plot(steps, val_losses, marker="o", label="val")
    # Repère : la loss d'un modèle qui devine au hasard
    ax.axhline(math.log(vocab_size), color="gray", linestyle="--", linewidth=1,
               label=f"hasard : ln({vocab_size}) = {math.log(vocab_size):.2f}")
    # Le point sauvegardé dans best.pt
    ax.scatter([best_step], [best_val], color="red", zorder=5, s=80,
               label=f"meilleur (étape {best_step}) : {best_val:.4f}")
    ax.set_xlabel("étape")
    ax.set_ylabel("loss (cross-entropy)")
    ax.set_title("Courbes de loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=100)
    plt.close(fig)  # libère la mémoire (sinon les figures s'accumulent)


# ---------------------------------------------------------------------------
# Modèle et optimiseur
# ---------------------------------------------------------------------------
# On garde les arguments du modèle dans un dictionnaire : ils sont sauvegardés
# dans le checkpoint pour que chat.py puisse reconstruire exactement le même modèle.
model_args = dict(
    vocab_size=vocab_size,
    n_embd=n_embd,
    block_size=block_size,
    n_head=n_head,
    n_layer=n_layer,
    dropout=dropout,
)
model = BigramLanguageModel(**model_args).to(device)  # ** "déplie" le dictionnaire en arguments
n_params = sum(p.numel() for p in model.parameters())
print(f"Paramètres : {n_params:,}")
print(f"Loss attendue au départ ≈ ln({vocab_size}) = {math.log(vocab_size):.4f}")

# AdamW : la version "moderne" de la descente de gradient, utilisée par nanoGPT
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

# ---------------------------------------------------------------------------
# Boucle d'entraînement
# ---------------------------------------------------------------------------
best_val_loss = float("inf")   # +infini : la première évaluation sera forcément "meilleure"
best_step = 0
historique = {"step": [], "train": [], "val": []}

for step in range(max_iters + 1):

    # --- Évaluation régulière (et à la toute dernière étape)
    if step % eval_interval == 0 or step == max_iters:
        losses = estimate_loss()
        historique["step"].append(step)
        historique["train"].append(losses["train"])
        historique["val"].append(losses["val"])

        message = f"étape {step:4d} | loss train {losses['train']:.4f} | loss val {losses['val']:.4f}"

        # On ne sauvegarde que si le modèle est MEILLEUR sur la validation.
        # Si la loss val remonte (sur-apprentissage), best.pt garde la meilleure version.
        if losses["val"] < best_val_loss:
            best_val_loss = losses["val"]
            best_step = step
            checkpoint = {
                "model": model.state_dict(),   # tous les poids (un dictionnaire de tenseurs)
                "model_args": model_args,      # pour reconstruire le modèle
                "step": step,
                "val_loss": best_val_loss,
            }
            torch.save(checkpoint, CKPT_PATH)
            message += "  -> sauvegardé"
        print(message)

        # Exemple de génération pour "voir" les progrès
        print("  " + sample(sample_tokens).replace("\n", "\n  "))
        print()

        # Courbes mises à jour à chaque évaluation (utile si on interrompt avec Ctrl+C)
        save_plot(historique["step"], historique["train"], historique["val"],
                  best_step, best_val_loss)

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

print(f"Meilleure loss val : {best_val_loss:.4f} (étape {best_step})")
print(f"Modèle sauvegardé  : {os.path.relpath(CKPT_PATH, ROOT)}")
print(f"Courbes de loss    : {os.path.relpath(PLOT_PATH, ROOT)}")
