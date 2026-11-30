"""
model.py — Architecture du mini-GPT (codée à la main en PyTorch).

Étape 1 : modèle BIGRAMME.
Il prédit le caractère suivant en ne regardant QUE le caractère actuel.
C'est le modèle de langage le plus simple possible : il nous sert à valider
tout le pipeline (données -> entraînement -> génération) avant d'ajouter
l'attention.

Notations des dimensions :
  B = batch_size  (nombre de séquences traitées en parallèle)
  T = time        (longueur de chaque séquence, au plus block_size)
  C = channels    (ici = vocab_size : un score par caractère possible)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()
        # Une table de taille (vocab_size, vocab_size) :
        # la ligne i contient les scores ("logits") du caractère qui suit le caractère i.
        # Ex. la ligne de 'T' doit apprendre à donner un gros score à 'o' (pour "Toi").
        # nn.Embedding(n, d) = une table de n lignes de d nombres, apprise à l'entraînement.
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        """
        idx     : (B, T) entiers — les caractères d'entrée
        targets : (B, T) entiers — pour chaque position, le caractère qui suit (ou None)

        Renvoie :
          logits : (B, T, C) — scores bruts pour le caractère suivant
          loss   : scalaire (ou None si pas de targets)
        """
        # On va chercher, pour chaque caractère de idx, sa ligne dans la table.
        logits = self.token_embedding_table(idx)  # (B, T) -> (B, T, C)

        if targets is None:
            return logits, None

        # F.cross_entropy attend des logits en (N, C) et des cibles en (N,).
        # On "aplatit" donc batch et temps en une seule dimension N = B*T :
        # chaque position devient un exemple indépendant.
        B, T, C = logits.shape
        logits_flat = logits.view(B * T, C)        # (B*T, C)
        targets_flat = targets.view(B * T)         # (B*T,)

        # cross_entropy = -ln(probabilité donnée au bon caractère), moyennée sur N.
        # (elle applique elle-même le softmax : on lui donne les logits bruts)
        loss = F.cross_entropy(logits_flat, targets_flat)

        return logits, loss

    @torch.no_grad()  # pas besoin de calculer les gradients pendant la génération
    def generate(self, idx, max_new_tokens):
        """
        idx : (B, T) — contexte de départ
        Ajoute max_new_tokens caractères, un par un, et renvoie (B, T + max_new_tokens).
        """
        for _ in range(max_new_tokens):
            logits, _ = self(idx)                  # (B, T, C)
            # On ne garde que la prédiction de la DERNIÈRE position :
            # c'est elle qui donne le caractère suivant.
            logits = logits[:, -1, :]              # (B, C)
            # softmax : transforme les scores en probabilités (positives, somme = 1)
            probs = F.softmax(logits, dim=-1)      # (B, C)
            # On TIRE au hasard selon ces probabilités (pas forcément le plus probable :
            # sinon le texte serait toujours identique et tournerait en boucle).
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            # On colle le nouveau caractère à la suite.
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)
        return idx
