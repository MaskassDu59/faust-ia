"""
model.py — Architecture du mini-GPT (codée à la main en PyTorch).

Étape 1 : modèle BIGRAMME (le caractère suivant ne dépend que du caractère actuel).
Étape 2 : + embedding de position (préparation du Transformer).
          Sans attention, le modèle reste un bigramme : chaque position ne voit
          toujours que son propre caractère, mais sait maintenant OÙ il se trouve.
Étape 3 : + une tête de self-attention : chaque position peut enfin "regarder"
          les caractères qui la précèdent.
Étape 4 : multi-head attention : plusieurs têtes plus petites en parallèle.
Étape 5 : + feed-forward : après avoir communiqué, chaque position "réfléchit" seule.
Étape 6 : + connexions résiduelles et LayerNorm, regroupées dans un Block.
Étape 7 : n_layer blocs empilés les uns sur les autres.
Étape 8 : + dropout (régularisation contre le sur-apprentissage).

Notations des dimensions :
  B = batch_size  (nombre de séquences traitées en parallèle)
  T = time        (longueur de chaque séquence, au plus block_size)
  C = channels    (taille des vecteurs : n_embd, ou vocab_size pour les logits)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Head(nn.Module):
    """
    Une tête de self-attention "causale" (masquée).

    Idée : chaque position t fabrique trois vecteurs à partir de son x :
      - query (q) : "ce que je cherche"
      - key   (k) : "ce que je contiens"
      - value (v) : "ce que je transmets si on me choisit"
    Le score entre t et une position précédente s vaut q_t · k_s (produit scalaire) :
    grand si ce que t cherche ressemble à ce que s contient.
    La sortie de t est la moyenne des v_s pondérée par ces scores (après softmax),
    en ne regardant QUE les positions s <= t (jamais le futur).
    """

    def __init__(self, n_embd, head_size, block_size, dropout):
        super().__init__()
        self.head_size = head_size
        # Trois projections linéaires n_embd -> head_size (sans biais, comme nanoGPT)
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        # Masque triangulaire inférieur (block_size, block_size) :
        #   1 0 0 0
        #   1 1 0 0      ligne t = position qui regarde
        #   1 1 1 0      colonne s = position regardée
        #   1 1 1 1      1 = autorisé (s <= t), 0 = interdit (le futur)
        # register_buffer : ce n'est pas un paramètre appris, mais il suit le modèle
        # sur le bon device (.to(device)) et est sauvegardé avec lui.
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

        # Dropout sur les poids d'attention (voir explication dans Block)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape                       # x : (B, T, n_embd)
        k = self.key(x)                         # (B, T, hs)   hs = head_size
        q = self.query(x)                       # (B, T, hs)

        # Scores d'affinité entre chaque paire de positions :
        # (B, T, hs) @ (B, hs, T) -> (B, T, T)
        # wei[b, t, s] = q_t · k_s
        # On divise par sqrt(head_size) : sinon les scores deviennent très grands, le
        # softmax devient presque "tout ou rien" (one-hot) et le modèle apprend mal.
        wei = q @ k.transpose(-2, -1) * self.head_size ** -0.5   # (B, T, T)

        # On interdit de regarder le futur : les cases au-dessus de la diagonale
        # passent à -inf, qui donnera une probabilité de 0 après le softmax.
        # [:T, :T] car la séquence peut être plus courte que block_size (génération).
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))  # (B, T, T)

        # Softmax sur la dernière dimension : chaque ligne devient des poids
        # positifs dont la somme vaut 1 ("à quel point je regarde chaque position").
        wei = F.softmax(wei, dim=-1)            # (B, T, T)
        # Dropout : à l'entraînement, certains liens "t regarde s" sont coupés au
        # hasard -> le modèle ne peut pas compter sur une seule position précise.
        wei = self.dropout(wei)                 # (B, T, T)

        # Moyenne pondérée des values :
        # (B, T, T) @ (B, T, hs) -> (B, T, hs)
        v = self.value(x)                       # (B, T, hs)
        out = wei @ v                           # (B, T, hs)
        return out


class MultiHeadAttention(nn.Module):
    """
    Plusieurs têtes d'attention en parallèle, dont on colle (concatène) les sorties.

    Chaque tête a ses propres key/query/value : elle peut donc apprendre à chercher
    autre chose (ex. une tête suit "qui parle", une autre "la lettre d'avant",
    une autre la ponctuation...). Avec une seule tête, une position ne pouvait
    poser qu'UNE question à la fois.

    n_head têtes de taille head_size -> sortie de taille n_head * head_size (= n_embd).
    """

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        # On découpe n_embd entre les têtes : ex. 32 = 4 têtes x 8.
        # Le coût total reste le même qu'une seule grosse tête de 32.
        assert n_embd % n_head == 0, "n_embd doit être divisible par n_head"
        head_size = n_embd // n_head
        # nn.ModuleList : une liste de modules que PyTorch "voit"
        # (leurs paramètres sont entraînés et déplacés sur le device).
        # Une liste Python normale [] ne marcherait pas !
        self.heads = nn.ModuleList(
            [Head(n_embd, head_size, block_size, dropout) for _ in range(n_head)]
        )
        # Projection finale : mélange les sorties des têtes avant de les ajouter
        # au flux résiduel (voir Block). Sans elle, chaque tête écrirait toujours
        # dans "ses" 8 cases du vecteur.
        self.proj = nn.Linear(n_embd, n_embd)
        # Dropout sur ce que l'attention ajoute au flux résiduel
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x : (B, T, n_embd)
        # Chaque tête renvoie (B, T, head_size) ; on les colle sur la dernière
        # dimension (dim=-1) : n_head x (B, T, head_size) -> (B, T, n_head * head_size)
        out = torch.cat([h(x) for h in self.heads], dim=-1)    # (B, T, n_embd)
        return self.dropout(self.proj(out))                    # (B, T, n_embd)


class FeedForward(nn.Module):
    """
    Petit réseau appliqué à CHAQUE position séparément (aucune communication ici).

    L'attention = les positions échangent de l'information entre elles.
    Le feed-forward = chaque position traite seule l'information qu'elle a reçue.

    Linear : on ÉLARGIT à 4 * n_embd (comme dans le papier "Attention is all you need"
             et nanoGPT) : plus de place pour calculer
    ReLU   : non-linéarité, max(0, x). Sans elle, empiler des Linear revient à
             une seule grosse Linear : le modèle ne pourrait apprendre que des
             relations "en ligne droite".
    Linear : on revient à n_embd (projection) pour pouvoir ajouter le résultat
             au flux résiduel (voir Block).
    """

    def __init__(self, n_embd, dropout):
        super().__init__()
        # nn.Sequential : enchaîne les couches dans l'ordre donné
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),   # (B, T, n_embd)   -> (B, T, 4*n_embd)
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),   # (B, T, 4*n_embd) -> (B, T, n_embd)
            nn.Dropout(dropout),             # sur ce que le feed-forward ajoute au flux résiduel
        )

    def forward(self, x):
        # nn.Linear agit sur la DERNIÈRE dimension : les B*T positions sont
        # traitées indépendamment, avec les mêmes poids.
        return self.net(x)          # (B, T, n_embd) -> (B, T, n_embd)


class Block(nn.Module):
    """
    Un bloc Transformer : communication (attention) puis calcul (feed-forward),
    chacun avec une LayerNorm AVANT et une connexion résiduelle AUTOUR.

        x ──┬──► LayerNorm ──► Attention ──►(+)──┬──► LayerNorm ──► FeedForward ──►(+)──►
            └────────────────────────────────┘   └───────────────────────────────────┘
                  connexion résiduelle                   connexion résiduelle

    Connexion résiduelle : x = x + f(x) au lieu de x = f(x).
      - x est une "autoroute" (le flux résiduel) qui traverse tout le réseau ;
        chaque sous-couche ne fait qu'y AJOUTER une correction.
      - Pendant la rétropropagation, une addition laisse passer le gradient tel quel :
        il arrive intact jusqu'aux premières couches, même dans un réseau profond.
        Sans ça, il se perd (devient minuscule) en traversant couche après couche.

    LayerNorm : pour chaque position, normalise ses n_embd valeurs
    (moyenne 0, écart-type 1), puis applique une échelle et un décalage appris.
      - Garde les valeurs dans une plage raisonnable, quelle que soit la profondeur
        -> entraînement plus stable.
      - Placée AVANT chaque sous-couche ("pre-norm"), comme dans GPT-2 / nanoGPT
        (le papier original la mettait après).

    Dropout (dans l'attention et le feed-forward) : à l'ENTRAÎNEMENT, met à zéro
    une fraction `dropout` des valeurs au hasard (et multiplie les autres par
    1 / (1 - dropout) pour garder la même moyenne).
      - Le modèle ne peut pas compter sur un neurone précis : il doit apprendre
        des règles robustes au lieu de "réciter" les données par coeur.
      - En ÉVALUATION / génération (model.eval()), le dropout est désactivé.
    """

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.sa = MultiHeadAttention(n_embd, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffwd = FeedForward(n_embd, dropout)

    def forward(self, x):
        # x : (B, T, n_embd) — toutes les étapes gardent cette forme,
        # c'est ce qui permet d'additionner (x + ...).
        x = x + self.sa(self.ln1(x))       # communication   (B, T, n_embd)
        x = x + self.ffwd(self.ln2(x))     # calcul          (B, T, n_embd)
        return x


class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size, n_embd, block_size, n_head, n_layer, dropout):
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

        # n_layer blocs Transformer empilés (attention + feed-forward,
        # avec LayerNorm et connexions résiduelles).
        # nn.Sequential les enchaîne : la sortie du bloc 1 entre dans le bloc 2, etc.
        # Possible car chaque bloc garde la forme (B, T, n_embd).
        # Chaque bloc a ses PROPRES poids (ce n'est pas le même bloc répété).
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)]
        )

        # LayerNorm finale, avant lm_head (comme GPT-2 / nanoGPT) :
        # avec les connexions résiduelles, x n'est jamais normalisé directement,
        # on le remet donc à l'échelle une dernière fois.
        self.ln_f = nn.LayerNorm(n_embd)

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

        # n_layer blocs Transformer à la suite : à chaque bloc, les positions
        # communiquent (attention) puis calculent (feed-forward)
        x = self.blocks(x)                                         # (B, T, n_embd)

        # Normalisation finale
        x = self.ln_f(x)                                           # (B, T, n_embd)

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
