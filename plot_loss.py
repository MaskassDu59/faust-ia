"""
plot_loss.py — Trace les courbes de loss train / val (loss.png).

Utilisé de deux façons :
  - par train.py, à chaque évaluation (fonction tracer_courbes)
  - seul, pour regénérer loss.png à partir du resume.json d'un entraînement
    déjà fait (sans rien réentraîner) :

Lancement : python plot_loss.py checkpoints/essai7
            python plot_loss.py checkpoints/essai5 checkpoints/pretrain   (plusieurs dossiers)
"""

import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")  # pas de fenêtre : on écrit directement le PNG (marche aussi sur Colab / serveur)
import matplotlib.pyplot as plt

MARGE = 0.05   # 5 % de marge au-dessus et au-dessous des courbes


def tracer_courbes(steps, train_losses, val_losses, best_step, best_val, vocab_size, chemin):
    """Trace les courbes de loss train / val et les enregistre en PNG dans chemin."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(steps, train_losses, marker="o", label="train")
    ax.plot(steps, val_losses, marker="o", label="val")
    # Le point sauvegardé dans best.pt
    ax.scatter([best_step], [best_val], color="red", zorder=5, s=80,
               label=f"meilleur (étape {best_step}) : {best_val:.4f}")
    # Repère : la loss d'un modèle qui devine au hasard. On ne trace plus la
    # ligne (elle étirait l'axe Y jusqu'à ~4.8) : juste une entrée de légende.
    # ax.plot([], [], ...) = une courbe SANS points, qui n'apparaît que dans la légende.
    ax.plot([], [], linestyle="none",
            label=f"hasard : ln({vocab_size}) = {math.log(vocab_size):.2f}")

    # --- Échelle de l'axe Y calculée sur les données utiles
    # La loss de l'étape 0 (modèle pas encore entraîné) est bien plus haute que
    # tout le reste : elle écraserait les courbes en bas. On l'ignore pour
    # calculer l'échelle (le point sort du cadre, ce n'est pas grave).
    utiles = [l for s, tr, va in zip(steps, train_losses, val_losses) if s != 0 for l in (tr, va)]
    if utiles:   # au tout début de l'entraînement, il n'y a que l'étape 0 : échelle automatique
        bas, haut = min(utiles), max(utiles)
        # marge de 5 % de la plage ; si toutes les valeurs sont égales (plage nulle),
        # 5 % de la valeur elle-même pour ne pas avoir un axe de hauteur 0
        marge = MARGE * (haut - bas) or MARGE * abs(haut) or 0.1
        ax.set_ylim(bas - marge, haut + marge)

    ax.set_xlabel("étape")
    ax.set_ylabel("loss (cross-entropy)")
    ax.set_title("Courbes de loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(chemin, dpi=100)
    plt.close(fig)  # libère la mémoire (sinon les figures s'accumulent)


def depuis_resume(dossier):
    """Relit <dossier>/resume.json (écrit par train.py) et regénère <dossier>/loss.png."""
    with open(os.path.join(dossier, "resume.json"), encoding="utf-8") as f:
        resume = json.load(f)
    evals = resume["evaluations"]
    chemin = os.path.join(dossier, "loss.png")
    tracer_courbes(
        steps=[e["step"] for e in evals],
        train_losses=[e["train_loss"] for e in evals],
        val_losses=[e["val_loss"] for e in evals],
        best_step=resume["meilleur"]["step"],
        best_val=resume["meilleur"]["val_loss"],
        vocab_size=resume["donnees"]["vocab_size"],
        chemin=chemin,
    )
    return chemin


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage : python plot_loss.py <dossier_checkpoint> [autres dossiers...]")
    for dossier in sys.argv[1:]:
        print("écrit :", depuis_resume(dossier))
