"""
train.py — Boucle d'entraînement.

  - évalue régulièrement la loss train ET val (moyenne sur plusieurs lots)
  - sauvegarde le meilleur modèle (loss val la plus basse) dans <out_dir>/best.pt
  - affiche un exemple de génération à chaque évaluation
  - trace les courbes de loss dans <out_dir>/loss.png
  - copie le vocabulaire (meta.pkl) dans <out_dir>/meta.pkl
  - écrit le bilan de l'entraînement dans <out_dir>/resume.json
  - sauvegarde l'état complet (poids + optimiseur + étape) dans <out_dir>/ckpt.pt
    à chaque évaluation, pour pouvoir reprendre avec --resume si Colab coupe

Lancement : python prepare.py   (une fois, pour créer les .bin)
            python train.py                       (valeurs par défaut)
            python train.py --max_iters 2000 --out_dir checkpoints/essai2
            python train.py --help                (liste des options)

Pré-entraînement puis fine-tuning :
            python train.py --data_dir data/pretrain --out_dir checkpoints/pre
            python train.py --data_dir data --init_from checkpoints/pre/best.pt --out_dir checkpoints/fine
Reprise après coupure (même commande + --resume) :
            python train.py --data_dir data/pretrain --out_dir checkpoints/pre --resume
"""

import argparse
import datetime
import json
import math
import os
import pickle
import shutil
import time

import matplotlib
matplotlib.use("Agg")  # pas de fenêtre : on écrit directement le PNG (marche aussi sur Colab / serveur)
import matplotlib.pyplot as plt
import numpy as np
import torch

from model import BigramLanguageModel

# ---------------------------------------------------------------------------
# Hyperparamètres (tous regroupés ici)
# ---------------------------------------------------------------------------
# Les valeurs par défaut sont écrites dans argparse : on peut les changer
# en ligne de commande sans toucher au code, par ex. sur Colab :
#   python train.py --n_layer 6 --n_head 6 --n_embd 384 --block_size 256 --out_dir checkpoints/gros
# "python train.py --help" affiche la liste complète.
parser = argparse.ArgumentParser(description="Entraîne le mini-GPT.")
# --- modèle
parser.add_argument("--batch_size", type=int, default=32,
                    help="B : nombre de séquences par lot")
parser.add_argument("--block_size", type=int, default=64,
                    help="T : longueur max d'une séquence (contexte)")
parser.add_argument("--n_embd", type=int, default=64,
                    help="C : taille des vecteurs d'embedding")
parser.add_argument("--n_head", type=int, default=2,
                    help="nombre de têtes d'attention (n_embd doit être divisible par n_head)")
parser.add_argument("--n_layer", type=int, default=2,
                    help="nombre de blocs Transformer empilés")
parser.add_argument("--dropout", type=float, default=0.1,
                    help="proportion de valeurs mises à zéro à l'entraînement (0 = désactivé)")
# --- entraînement
parser.add_argument("--max_iters", type=int, default=500,
                    help="nombre d'étapes d'entraînement")
parser.add_argument("--learning_rate", type=float, default=1e-2,
                    help="pas de l'optimiseur")
# --- évaluation / sauvegarde
parser.add_argument("--eval_interval", type=int, default=100,
                    help="tous les combien d'étapes on mesure la loss train/val")
parser.add_argument("--eval_iters", type=int, default=50,
                    help="nombre de lots moyennés pour estimer la loss")
parser.add_argument("--out_dir", type=str, default="checkpoints",
                    help="dossier où écrire best.pt, ckpt.pt, loss.png, meta.pkl et resume.json")
# --- données / point de départ
parser.add_argument("--data_dir", type=str, default="data",
                    help="dossier contenant train.bin et val.bin "
                         "(data = Faustine, data/pretrain = corpus)")
parser.add_argument("--init_from", type=str, default=None,
                    help="best.pt dont on charge les POIDS au départ (fine-tuning) ; "
                         "l'architecture vient de ce fichier, l'étape et l'optimiseur repartent de zéro")
parser.add_argument("--resume", action="store_true",
                    help="reprend l'entraînement interrompu depuis <out_dir>/ckpt.pt "
                         "(poids, optimiseur, étape, historique)")
args = parser.parse_args()

# On recopie dans des variables simples : le reste du code ne change pas.
batch_size = args.batch_size
block_size = args.block_size
n_embd = args.n_embd
n_head = args.n_head
n_layer = args.n_layer
dropout = args.dropout
max_iters = args.max_iters
learning_rate = args.learning_rate
eval_interval = args.eval_interval
eval_iters = args.eval_iters

# Réglages fixes (pas en ligne de commande)
seed = 1337            # graine aléatoire -> résultats reproductibles
sample_tokens = 200    # longueur de l'exemple généré à chaque évaluation
sample_prompt = "Toi:" # début de l'exemple généré

# Vérification précoce : sinon l'erreur n'apparaîtrait qu'à la création du modèle
if n_embd % n_head != 0:
    parser.error(f"n_embd ({n_embd}) doit être divisible par n_head ({n_head})")

# Détection automatique du device : GPU (Colab) si dispo, sinon CPU (local)
device = "cuda" if torch.cuda.is_available() else "cpu"

torch.manual_seed(seed)

# ---------------------------------------------------------------------------
# Chemins
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
# Un chemin relatif (--data_dir, --out_dir, --init_from) est pris par rapport
# au dossier du projet ; un chemin absolu (ex. /content/drive/... sur Colab)
# est utilisé tel quel (os.path.join ignore ROOT si le 2e chemin est absolu).
DATA_DIR = os.path.join(ROOT, args.data_dir)
CKPT_DIR = os.path.join(ROOT, args.out_dir)
CKPT_PATH = os.path.join(CKPT_DIR, "best.pt")     # meilleur modèle (poids seuls) -> chat.py
STATE_PATH = os.path.join(CKPT_DIR, "ckpt.pt")    # état complet (dernière évaluation) -> --resume
PLOT_PATH = os.path.join(CKPT_DIR, "loss.png")
RESUME_PATH = os.path.join(CKPT_DIR, "resume.json")
os.makedirs(CKPT_DIR, exist_ok=True)

# meta.pkl : prepare.py écrit UNE table commune dans data/. Pour
# --data_dir data/pretrain, on ne la trouve donc pas dans le dossier lui-même :
# on regarde alors dans le dossier parent.
META_PATH = os.path.join(DATA_DIR, "meta.pkl")
if not os.path.exists(META_PATH):
    META_PATH = os.path.join(os.path.dirname(os.path.normpath(DATA_DIR)), "meta.pkl")
if not os.path.exists(META_PATH):
    raise SystemExit(f"meta.pkl introuvable dans {DATA_DIR} ni dans son dossier parent : "
                     "lance d'abord prepare.py")

# Copie du vocabulaire à côté du checkpoint : le dossier devient autonome,
# chat.py n'a besoin que de lui (même si data/ change ou n'existe pas).
shutil.copy(META_PATH, os.path.join(CKPT_DIR, "meta.pkl"))

# ---------------------------------------------------------------------------
# Chargement des données
# ---------------------------------------------------------------------------
with open(META_PATH, "rb") as f:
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
print(f"données : {os.path.relpath(DATA_DIR, ROOT)} | vocabulaire : {os.path.relpath(META_PATH, ROOT)}")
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


def save_resume(termine):
    """
    Écrit le bilan de l'entraînement dans resume.json.
    Appelée à chaque évaluation (termine=False) puis à la fin (termine=True) :
    si Colab coupe la session en plein milieu, le fichier contient
    tout ce qui a été mesuré jusqu'à la dernière évaluation.
    """
    resume = {
        "termine": termine,                    # False = entraînement interrompu (ou en cours)
        "debut": debut_date,                   # date/heure de lancement
        "duree_s": round(time.time() - debut, 1),  # durée totale (ou jusqu'ici) en secondes
        "reglages": vars(args),                # tous les arguments argparse -> dictionnaire
        "seed": seed,
        # d'où vient le modèle : None = partie de zéro, sinon le best.pt chargé
        "init_from": args.init_from,
        # étapes auxquelles l'entraînement a été repris avec --resume (vide = jamais coupé)
        "reprises": reprises,
        "modele": {
            "n_params": n_params,
            "device": device,
            # nom du GPU (ex. "Tesla T4" sur Colab), None si on est sur CPU
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        },
        "donnees": {
            "data_dir": args.data_dir,
            "meta": os.path.relpath(META_PATH, ROOT),
            "train_caracteres": len(train_data),
            "val_caracteres": len(val_data),
            "vocab_size": vocab_size,
        },
        "meilleur": {"val_loss": best_val_loss, "step": best_step},
        # une entrée par évaluation : zip parcourt les 4 listes en parallèle
        "evaluations": [
            {"step": st, "train_loss": tr, "val_loss": va, "temps_s": te}
            for st, tr, va, te in zip(historique["step"], historique["train"],
                                      historique["val"], historique["temps"])
        ],
    }
    # Écriture "atomique" : on écrit d'abord un fichier temporaire, puis on le
    # renomme. Si la session coupe PENDANT l'écriture, l'ancien resume.json
    # reste intact au lieu d'être à moitié écrit (donc illisible).
    tmp = RESUME_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(resume, f, indent=2, ensure_ascii=False)  # ensure_ascii=False : garde les accents
    os.replace(tmp, RESUME_PATH)


def save_state(step):
    """
    Sauvegarde l'état COMPLET de l'entraînement dans ckpt.pt (écrasé à chaque fois).
    best.pt ne suffit pas pour reprendre : il ne contient que les poids. Pour
    continuer exactement là où on s'était arrêté, il faut aussi :
      - l'état de l'optimiseur : AdamW garde pour chaque paramètre une moyenne
        des gradients passés (sa "mémoire") ; repartir sans elle secoue le modèle
      - l'étape atteinte, le meilleur score, l'historique des loss, la durée
      - l'état du générateur aléatoire (pour tirer la même suite de lots)
    """
    etat = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "model_args": model_args,
        "step": step,                     # l'évaluation de cette étape est déjà faite
        "best_val_loss": best_val_loss,
        "best_step": best_step,
        "historique": historique,
        "reprises": reprises,
        "debut_date": debut_date,
        "duree_s": time.time() - debut,
        "data_dir": args.data_dir,
        "init_from": args.init_from,
        "rng_cpu": torch.get_rng_state(),
    }
    # Même principe que resume.json : fichier temporaire puis renommage,
    # pour ne jamais laisser un ckpt.pt à moitié écrit si Colab coupe.
    tmp = STATE_PATH + ".tmp"
    torch.save(etat, tmp)
    os.replace(tmp, STATE_PATH)


# ---------------------------------------------------------------------------
# Modèle et optimiseur
# ---------------------------------------------------------------------------
# Trois façons de démarrer :
#   1. de zéro (par défaut)       : poids aléatoires
#   2. --init_from <best.pt>      : poids d'un autre entraînement (fine-tuning),
#                                   mais étape 0 et optimiseur neuf
#   3. --resume                   : on reprend <out_dir>/ckpt.pt là où il s'était arrêté
etat = None   # contenu de ckpt.pt si --resume
if args.resume:
    if not os.path.exists(STATE_PATH):
        raise SystemExit(f"--resume : {os.path.relpath(STATE_PATH, ROOT)} introuvable")
    # map_location : un ckpt.pt écrit sur GPU (Colab) se recharge aussi sur CPU
    etat = torch.load(STATE_PATH, map_location=device)
    # Reprendre sur d'autres données n'aurait pas de sens : on refuse.
    if etat["data_dir"] != args.data_dir:
        raise SystemExit(f"--resume : ckpt.pt a été entraîné sur --data_dir {etat['data_dir']}, "
                         f"pas sur {args.data_dir}")
    model_args = etat["model_args"]
    print(f"Reprise de {os.path.relpath(STATE_PATH, ROOT)} à l'étape {etat['step']}")
elif args.init_from:
    init_path = os.path.join(ROOT, args.init_from)
    if os.path.isdir(init_path):           # on accepte aussi le dossier qui contient best.pt
        init_path = os.path.join(init_path, "best.pt")
    init = torch.load(init_path, map_location=device)
    # L'architecture (nombre de couches, taille des vecteurs...) est imposée par
    # les poids qu'on charge : un tenseur (64, 64) ne rentre pas dans une case (128, 128).
    # Seul le dropout peut changer (il n'a pas de poids) : on prend celui de la ligne de commande.
    model_args = dict(init["model_args"], dropout=dropout)
    # Vérification du vocabulaire : si le meta.pkl de l'entraînement d'origine
    # n'est pas le même que celui des données, les numéros de caractères ne
    # veulent pas dire la même chose -> le fine-tuning n'aurait aucun sens.
    init_meta = os.path.join(os.path.dirname(init_path), "meta.pkl")
    if os.path.exists(init_meta):
        with open(init_meta, "rb") as f:
            if pickle.load(f)["stoi"] != stoi:
                raise SystemExit(f"--init_from : le vocabulaire de {init_meta} diffère de "
                                 f"{os.path.relpath(META_PATH, ROOT)} (relance prepare.py "
                                 "sans --faustine_seule ?)")
    elif model_args["vocab_size"] != vocab_size:
        raise SystemExit(f"--init_from : vocab_size {model_args['vocab_size']} ≠ {vocab_size}")
    print(f"Poids initiaux : {os.path.relpath(init_path, ROOT)} "
          f"(étape {init['step']}, loss val {init['val_loss']:.4f})")
else:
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

if args.resume or args.init_from:
    # Les --n_layer, --n_embd... de la ligne de commande sont ignorés dans ce cas
    print("Architecture reprise du checkpoint : "
          + ", ".join(f"{k}={v}" for k, v in model_args.items()))
    # get_batch utilise la variable globale block_size : elle doit suivre le modèle
    block_size = model_args["block_size"]

model = BigramLanguageModel(**model_args).to(device)  # ** "déplie" le dictionnaire en arguments
if etat is not None:
    model.load_state_dict(etat["model"])
elif args.init_from:
    model.load_state_dict(init["model"])
n_params = sum(p.numel() for p in model.parameters())
print(f"Paramètres : {n_params:,}")
print(f"Loss attendue au départ ≈ ln({vocab_size}) = {math.log(vocab_size):.4f}"
      + (" (si le modèle partait de zéro)" if etat is not None or args.init_from else ""))

# AdamW : la version "moderne" de la descente de gradient, utilisée par nanoGPT
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

# ---------------------------------------------------------------------------
# Boucle d'entraînement
# ---------------------------------------------------------------------------
# Chronomètre : time.time() = secondes écoulées depuis 1970 ;
# la différence entre deux appels donne une durée.
debut = time.time()
debut_date = datetime.datetime.now().isoformat(timespec="seconds")  # ex. "2026-12-03T14:05:12"

if etat is None:
    best_val_loss = float("inf")   # +infini : la première évaluation sera forcément "meilleure"
    best_step = 0
    historique = {"step": [], "train": [], "val": [], "temps": []}
    reprises = []
    start_step = 0
else:
    # On restaure tout ce que save_state() avait mis de côté
    optimizer.load_state_dict(etat["optimizer"])
    # Le learning rate est rangé DANS l'état de l'optimiseur : on applique
    # celui de la ligne de commande (permet de le changer à la reprise).
    for groupe in optimizer.param_groups:
        groupe["lr"] = learning_rate
    best_val_loss = etat["best_val_loss"]
    best_step = etat["best_step"]
    historique = etat["historique"]
    start_step = etat["step"]
    reprises = etat["reprises"] + [start_step]
    debut_date = etat["debut_date"]
    # Astuce : on "recule" le chronomètre de la durée déjà faite,
    # ainsi les temps de l'historique et duree_s continuent de s'additionner.
    debut = time.time() - etat["duree_s"]
    torch.set_rng_state(etat["rng_cpu"].cpu())
    if args.init_from != etat["init_from"]:
        print(f"Remarque : --init_from ignoré à la reprise (ckpt.pt : {etat['init_from']})")
        args.init_from = etat["init_from"]

for step in range(start_step, max_iters + 1):

    # --- Évaluation régulière (et à la toute dernière étape)
    # À la reprise, l'évaluation de start_step a déjà été faite avant la coupure.
    deja_evalue = etat is not None and step == start_step
    if (step % eval_interval == 0 or step == max_iters) and not deja_evalue:
        losses = estimate_loss()
        historique["step"].append(step)
        historique["train"].append(losses["train"])
        historique["val"].append(losses["val"])
        historique["temps"].append(round(time.time() - debut, 1))  # secondes depuis le début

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
        # Bilan mis à jour à chaque évaluation (rien de perdu si Colab coupe)
        save_resume(termine=False)
        # État complet pour --resume
        save_state(step)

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

# Bilan final : même contenu, mais termine=True et la durée totale
save_resume(termine=True)

print(f"Meilleure loss val : {best_val_loss:.4f} (étape {best_step})")
print(f"Durée totale       : {time.time() - debut:.1f} s")
print(f"Modèle sauvegardé  : {os.path.relpath(CKPT_PATH, ROOT)}")
print(f"Courbes de loss    : {os.path.relpath(PLOT_PATH, ROOT)}")
print(f"Bilan              : {os.path.relpath(RESUME_PATH, ROOT)}")
print(f"Pour discuter      : python chat.py --out_dir {args.out_dir}")
