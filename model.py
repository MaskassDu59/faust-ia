"""
model.py — Architecture du mini-GPT (codée à la main en PyTorch).

Étape 1 : modèle BIGRAMME (le caractère suivant ne dépend que du caractère actuel).
Étape 2 : + embedding de position (préparation du Transformer).
          Sans attention, le modèle reste un bigramme : chaque position ne voit
          toujours que son propre caractère, mais sait maintenant OÙ il se trouve.

Notations des dimensions :
  B = batch_size  (nombre de séquences traitées en parallèle)
  T = time        (longueur de chaque séquence, au plus block_size)
  C = channels    (taille des vecteurs : n_embd, ou vocab_size pour les logits)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size, n_embd, block_size):
        super().__init__()
        self.block_size = block_size

        # Embedding des CARACTÈRES : table (vocab_size, n_embd).
        # La ligne i est un vecteur de n_embd nombres qui représente le caractère i
        # ("ce que je suis"). nn.Embedding(n, d) = une table de n lignes de d nombres,
        # apprise à l'entraînement.
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)

        # Embedding des POSITIONS : table (block_size, n_embd).
        # La ligne t est un vecteur qui représente "être à la position t" dans la séquence
        # ("où je suis"). Indispensable plus tard : l'attention, à elle seule, ne sait pas
        # dans quel ordre sont les caractères.
        self.position_embedding_table = nn.Embedding(block_size, n_embd)

        # Couche linéaire finale ("tête du modèle de langage") :
        # transforme le vecteur de taille n_embd en un score par caractère du vocabulaire.
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        """
        idx     : (B, T) entiers — les caractères d'entrée
        targets : (B, T) entiers — pour chaque position, le caractère qui suit (ou None)

        Renvoie :
          logits : (B, T, C) — scores bruts pour le caractère suivant
          loss   : scalaire (ou None si pas de targets)
        """
        B, T = idx.shape

        # "Ce que je suis" : le vecteur de chaque caractère
        tok_emb = self.token_embedding_table(idx)                  # (B, T) -> (B, T, n_embd)
        # "Où je suis" : le vecteur de chaque position 0, 1, ..., T-1
        positions = torch.arange(T, device=idx.device)             # (T,)
        pos_emb = self.position_embedding_table(positions)         # (T, n_embd)
        # On ADDITIONNE les deux. pos_emb (T, n_embd) est "diffusé" (broadcasting)
        # sur les B séquences du lot : chaque séquence reçoit les mêmes positions.
        x = tok_emb + pos_emb                                      # (B, T, n_embd)

        # Scores pour le caractère suivant
        logits = self.lm_head(x)                                   # (B, T, vocab_size)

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
            # La table des positions n'a que block_size lignes : on ne garde donc que
            # les block_size derniers caractères comme contexte (sinon erreur d'index).
            idx_cond = idx[:, -self.block_size:]   # (B, T) avec T <= block_size
            logits, _ = self(idx_cond)             # (B, T, C)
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
