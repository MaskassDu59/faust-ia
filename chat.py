"""
chat.py — Discuter avec le modèle entraîné (format "Toi: ..." / "Elle: ...").

Charge <ckpt_dir>/best.pt (les poids) et <ckpt_dir>/meta.pkl (le vocabulaire),
tous deux écrits par train.py. Tourne sur CPU, même si le modèle a été
entraîné sur GPU (Colab).

Modes :
  python chat.py                                       boucle de chat (tape /aide)
  python chat.py --debug                               idem + contexte envoyé au modèle
  python chat.py --message "T'as fini le tp ?"         une seule réponse
  python chat.py --message "Salut ça va ?" --comparer  même message, plusieurs réglages
  python chat.py --brut                                texte libre (sans arrêt à la ligne)

Modèle : sans --ckpt_dir, on prend le DERNIER entraînement (le best.pt le plus
         récent dans checkpoints/). Sinon : python chat.py --ckpt_dir checkpoints/essai3

Réglages : --temperature 0.8 --top_k 20 --top_p 0.9 --seed 1337 --marge 100
           (python chat.py --help pour la liste complète)

Ce fichier peut aussi être IMPORTÉ (ex. par check_recitation.py) : l'import ne
lance pas le chat, seul "python chat.py" le fait (voir main() tout en bas).
Utilisation depuis un autre script :
    import chat
    chat.charger_modele()                       # dernier entraînement
    chat.charger_modele("checkpoints/essai3")   # ou un dossier précis
    contexte = chat.construire_contexte([], "Salut", limite=156)
    reponse = chat.generer_reponse(contexte, temperature=0.8, top_k=20, top_p=None)
"""

import argparse
import math
import os
import pickle

import torch
import torch.nn.functional as F

from assemble import normaliser   # même nettoyage que les données d'entraînement
from model import BigramLanguageModel

device = "cpu"  # le modèle tourne sur le PC, en CPU

# Dossier du projet : les chemins relatifs (--ckpt_dir) sont pris par rapport à lui
ROOT = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# Vérification des réglages (utilisée par la ligne de commande ET par /temp, /topk, /topp)
# Chaque fonction renvoie la valeur à utiliser, ou lève ValueError avec un message clair.
# ---------------------------------------------------------------------------
def verifier_temperature(t):
    """Température : un nombre fini strictement positif."""
    if not (math.isfinite(t) and t > 0):
        raise ValueError("la température doit être un nombre > 0")
    return t


def verifier_top_k(k):
    """Top-k : entier >= 0 ; 0 -> None (désactivé)."""
    if k < 0:
        raise ValueError("top-k doit être >= 0 (0 = désactivé)")
    return k if k > 0 else None


def verifier_top_p(p):
    """Top-p : dans ]0, 1] ; 0 -> None (désactivé)."""
    if p == 0:
        return None
    if not 0 < p <= 1:
        raise ValueError("top-p doit être entre 0 et 1 (0 = désactivé)")
    return p


# ---------------------------------------------------------------------------
# Chargement du modèle et du vocabulaire
# ---------------------------------------------------------------------------
# Variables globales du module, remplies par charger_modele().
# Les fonctions plus bas (encode, generer_reponse...) les utilisent directement.
model = None              # le GPT, poids chargés, en mode eval
checkpoint = None         # le dictionnaire de best.pt (step, val_loss, model_args...)
chemin_checkpoint = None  # chemin complet de best.pt
meta = None               # le dictionnaire de meta.pkl
stoi, itos = None, None   # stoi : caractère -> numéro, itos : numéro -> caractère
block_size = None         # longueur max du contexte du modèle
n_params = None           # nombre de paramètres


def dernier_checkpoint():
    """
    Dossier du best.pt le plus récent dans checkpoints/ (checkpoints/ lui-même
    ou un sous-dossier : essai2, essai3, colab_gros...).
    train.py réécrit best.pt à chaque amélioration : le plus récent est donc
    celui du dernier entraînement lancé.
    """
    racine = os.path.join(ROOT, "checkpoints")
    candidats = []
    # os.walk parcourt racine et tous ses sous-dossiers :
    # pour chacun, il donne (chemin du dossier, sous-dossiers, fichiers)
    for dossier, _, fichiers in os.walk(racine):
        if "best.pt" in fichiers:
            candidats.append(dossier)
    if not candidats:
        raise SystemExit("Aucun best.pt dans checkpoints/ : lance d'abord train.py "
                         "(ou indique un dossier avec --ckpt_dir).")
    # getmtime = date de dernière modification ; max garde le plus récent
    return max(candidats, key=lambda d: os.path.getmtime(os.path.join(d, "best.pt")))


def charger_modele(ckpt_dir=None):
    """
    Charge <ckpt_dir>/best.pt et meta.pkl sur CPU et remplit les variables globales.
    ckpt_dir=None : prend automatiquement le dernier entraînement.
    """
    # "global" : on modifie les variables du module, pas des copies locales
    global model, checkpoint, chemin_checkpoint, meta, stoi, itos, block_size, n_params

    if ckpt_dir is None:
        ckpt_dir = dernier_checkpoint()
        print(f"Modèle : dernier entraînement trouvé -> {os.path.relpath(ckpt_dir, ROOT)}")

    # Même règle que train.py : chemin relatif -> par rapport au dossier du projet
    dossier = os.path.join(ROOT, ckpt_dir)
    chemin_checkpoint = os.path.join(dossier, "best.pt")
    chemin_meta = os.path.join(dossier, "meta.pkl")
    for chemin in (chemin_checkpoint, chemin_meta):
        if not os.path.exists(chemin):
            raise SystemExit(f"Fichier introuvable : {chemin}")

    # Modèle : on le reconstruit avec les MÊMES arguments qu'à l'entraînement
    # (model_args est stocké dans le checkpoint), puis on charge les poids.
    # map_location="cpu" : les tenseurs sauvegardés sur GPU (Colab) sont ramenés
    # en mémoire CPU. Sans ça, torch.load chercherait une carte graphique -> erreur.
    checkpoint = torch.load(chemin_checkpoint, map_location="cpu")

    model_args = checkpoint["model_args"]   # dict : vocab_size, n_embd, block_size, n_head, n_layer, dropout
    model = BigramLanguageModel(**model_args).to(device)
    model.load_state_dict(checkpoint["model"])  # on remplace les poids aléatoires par ceux appris
    model.eval()  # mode évaluation : désactive le dropout pendant la génération

    block_size = model_args["block_size"]
    n_params = sum(p.numel() for p in model.parameters())

    # Vocabulaire (copié par train.py à côté du checkpoint)
    with open(chemin_meta, "rb") as f:
        meta = pickle.load(f)
    stoi, itos = meta["stoi"], meta["itos"]

    # Sécurité : le vocabulaire doit être celui de l'entraînement. Sinon les numéros
    # de caractères ne correspondent plus aux lignes de la table d'embedding.
    if meta["vocab_size"] != model_args["vocab_size"]:
        raise SystemExit(f"meta.pkl ({meta['vocab_size']} car.) ne correspond pas au modèle "
                         f"({model_args['vocab_size']} car.)")


def encode(s):
    """Texte -> liste de numéros. Les caractères inconnus du modèle sont ignorés."""
    return [stoi[c] for c in s if c in stoi]


def decode(ids):
    """Liste de numéros -> texte."""
    return "".join(itos[i] for i in ids)


# ---------------------------------------------------------------------------
# Nettoyage des messages tapés
# ---------------------------------------------------------------------------
def nettoyer_message(message):
    """
    Met un message tapé au format des données d'entraînement.
    Renvoie (message_propre, caracteres_ignores).
    """
    # Une réplique = UNE ligne : un "\n" au milieu ferait croire au modèle
    # que le message est fini (voir l'arrêt au "\n" dans generer_reponse).
    message = message.replace("\r", " ").replace("\n", " ")
    # Même normalisation que assemble.py : apostrophes courbes -> droites, etc.
    message = normaliser(message)

    # On retire les caractères que le modèle n'a jamais vus (emojis rares...)
    gardes, ignores = [], []
    for c in message:
        if c in stoi:
            gardes.append(c)
        elif c not in ignores:
            ignores.append(c)

    # Retirer un caractère peut laisser deux espaces ("ok 🦄 top" -> "ok  top") :
    # on renormalise pour les fusionner et enlever les espaces au bord.
    return normaliser("".join(gardes)), ignores


def afficher_ignores(ignores):
    """Affiche la liste des caractères retirés du message (s'il y en a)."""
    if ignores:
        # repr() pour les caractères invisibles (ex. le "joint" des emojis composés)
        visibles = [c if c.isprintable() else repr(c) for c in ignores]
        print(f"(caractères ignorés : {' '.join(visibles)})")


# ---------------------------------------------------------------------------
# Génération
# ---------------------------------------------------------------------------
def echantillonner(logits, temperature, top_k=None, top_p=None):
    """
    Choisit le caractère suivant à partir des scores bruts du modèle.
    logits      : (1, vocab_size) — scores de la dernière position
    temperature : > 0
    top_k       : None, ou nombre de caractères gardés
    top_p       : None, ou probabilité cumulée gardée (dans ]0, 1])
    Renvoie idx_next : (1, 1) — l'indice du caractère tiré.
    """
    # 1. Température : on divise les scores avant le softmax.
    #    T < 1 -> écarts amplifiés -> le plus probable domine (texte plus sage)
    #    T > 1 -> écarts écrasés   -> choix plus variés (texte plus fou)
    logits = logits / temperature                                 # (1, vocab_size)

    # 2. Top-k : on ne garde que les k meilleurs scores.
    if top_k is not None:
        k = min(top_k, logits.size(-1))      # pas plus que la taille du vocabulaire
        # torch.topk renvoie les k plus grandes valeurs, triées : la dernière
        # (indice k-1) est le "seuil" à atteindre pour être gardé.
        valeurs, _ = torch.topk(logits, k)                        # (1, k)
        seuil = valeurs[:, [-1]]                                  # (1, 1)
        # Tout ce qui est sous le seuil -> -inf -> probabilité 0 après softmax
        logits = logits.masked_fill(logits < seuil, float("-inf"))   # (1, vocab_size)

    # 3. Top-p : on garde les plus probables jusqu'à dépasser top_p en cumulé.
    if top_p is not None:
        probs = F.softmax(logits, dim=-1)                         # (1, vocab_size)
        # Tri décroissant : probs_triees[0, 0] est la plus grande probabilité,
        # indices_tries dit à quel caractère correspond chaque case triée.
        probs_triees, indices_tries = torch.sort(probs, descending=True)  # (1, vocab_size) x2
        cumul = torch.cumsum(probs_triees, dim=-1)                # (1, vocab_size)
        # On retire un caractère si le cumul AVANT lui atteint déjà top_p :
        # le caractère qui fait dépasser top_p est donc gardé, et le premier
        # (cumul avant lui = 0) est TOUJOURS gardé.
        a_retirer_trie = (cumul - probs_triees) >= top_p          # (1, vocab_size) booléens
        # On remet le masque dans l'ordre d'origine des caractères :
        # a_retirer[indices_tries[j]] = a_retirer_trie[j]
        a_retirer = torch.zeros_like(a_retirer_trie)
        a_retirer.scatter_(-1, indices_tries, a_retirer_trie)     # (1, vocab_size)
        logits = logits.masked_fill(a_retirer, float("-inf"))     # (1, vocab_size)

    # 4. Probabilités puis tirage au hasard
    probs = F.softmax(logits, dim=-1)                             # (1, vocab_size), somme = 1
    return torch.multinomial(probs, num_samples=1)                # (1, 1)


@torch.no_grad()  # pas d'entraînement ici : inutile de calculer les gradients
def caractere_suivant(idx, temperature, top_k, top_p):
    """Contexte idx (1, T) -> indice (1, 1) du caractère suivant, tiré avec les réglages."""
    # La table des positions n'a que block_size lignes : on ne garde que les
    # block_size derniers caractères comme contexte (sinon erreur d'index).
    idx_cond = idx[:, -block_size:]              # (1, T') avec T' <= block_size
    logits, _ = model(idx_cond)                  # (1, T', vocab_size)
    # Seule la DERNIÈRE position nous intéresse : elle prédit le caractère suivant.
    logits = logits[:, -1, :]                    # (1, vocab_size)
    return echantillonner(logits, temperature, top_k, top_p)   # (1, 1)


def generer(prompt, max_new, temperature, top_k=None, top_p=None):
    """Mode --brut : ajoute max_new caractères à prompt, sans s'arrêter à la ligne."""
    idx = torch.tensor([encode(prompt)], dtype=torch.long, device=device)  # (1, T)
    for _ in range(max_new):
        idx_next = caractere_suivant(idx, temperature, top_k, top_p)       # (1, 1)
        idx = torch.cat((idx, idx_next), dim=1)                            # (1, T+1)
    return decode(idx[0].tolist())


def generer_reponse(contexte, temperature, top_k=None, top_p=None, max_car=200):
    """
    Complète `contexte` (qui finit par "Elle:") jusqu'à la fin de la ligne.
    S'arrête au premier "\\n" (Faustine a fini son message) ou après max_car caractères.
    Renvoie seulement la réponse, sans l'espace du début.
    """
    fin_de_ligne = stoi["\n"]   # numéro du caractère "retour à la ligne"
    idx = torch.tensor([encode(contexte)], dtype=torch.long, device=device)  # (1, T)
    reponse_ids = []             # numéros des caractères de la réponse

    for _ in range(max_car):
        idx_next = caractere_suivant(idx, temperature, top_k, top_p)       # (1, 1)
        # Retour à la ligne = fin du message de Faustine : on s'arrête
        # (sans l'ajouter à la réponse).
        if idx_next.item() == fin_de_ligne:
            break
        reponse_ids.append(idx_next.item())
        idx = torch.cat((idx, idx_next), dim=1)                            # (1, T+1)

    # Le modèle écrit d'abord l'espace qui suit "Elle:" -> on l'enlève
    return decode(reponse_ids).strip()


# ---------------------------------------------------------------------------
# Contexte (historique)
# ---------------------------------------------------------------------------
def construire_contexte(historique, message, limite):
    """
    historique : liste de tours, ex. ["Toi: Salut", "Elle: Coucou", ...]
    message    : le nouveau message (déjà nettoyé)
    limite     : nombre max de caractères du prompt (block_size - marge)
    Renvoie le prompt "tour1\\ntour2\\n...\\nToi: <message>\\nElle:"
    d'au plus `limite` caractères.
    """
    # Format des données : toujours UN espace après "Toi:" et "Elle:".
    # On s'arrête à "Elle:" : le modèle écrit lui-même l'espace qui suit.
    fin = f"Toi: {message}\nElle:"   # toujours présent : c'est ce qu'elle doit compléter
    tours = list(historique)          # copie : on ne modifie pas le vrai historique

    # On essaie avec tous les tours, puis on retire le plus ANCIEN (tours[0])
    # un par un, jusqu'à ce que ça rentre.
    while tours:
        contexte = "\n".join(tours + [fin])
        if len(contexte) <= limite:
            return contexte
        tours.pop(0)                  # retire un tour ENTIER, le plus ancien

    # Plus aucun tour d'historique : seulement le message
    if len(fin) <= limite:
        return fin

    # Dernier recours : le message seul est trop long -> on garde la FIN
    # (qui contient "\nElle:", indispensable pour que le modèle réponde)
    return fin[-limite:]


# ---------------------------------------------------------------------------
# Affichage et commandes
# ---------------------------------------------------------------------------
AIDE = """Commandes :
  /reset       vide l'historique (elle oublie la conversation)
  /temp 0.7    change la température (> 0)
  /topk 20     change le top-k (0 = désactivé)
  /topp 0.9    change le top-p (entre 0 et 1, 0 = désactivé)
  /reglages    affiche les réglages actuels
  /debug       affiche / cache le contexte envoyé au modèle
  /aide        affiche cette aide
  /quit        quitte (Ctrl+C ou Ctrl+D aussi)"""


def texte_reglages(reglages):
    """Les réglages actuels sur une ligne."""
    return (f"température {reglages['temperature']} | "
            f"top-k {reglages['top_k'] or 'désactivé'} | "
            f"top-p {reglages['top_p'] or 'désactivé'} | "
            f"seed {reglages['seed']} | debug {'oui' if reglages['debug'] else 'non'}")


def afficher_banniere(reglages, marge, limite_prompt):
    """Résumé du modèle chargé et des réglages, au lancement."""
    infos = [f"{n_params:,} paramètres", f"block_size {block_size}",
             f"vocab {meta['vocab_size']}"]
    if "step" in checkpoint:
        infos.append(f"étape {checkpoint['step']}")
    if "val_loss" in checkpoint:
        infos.append(f"loss val {checkpoint['val_loss']:.4f}")
    print("=" * 70)
    print(f"  Mini-GPT — modèle : {os.path.relpath(chemin_checkpoint, ROOT)}")
    print(f"  {' | '.join(infos)}")
    print(f"  Réglages : {texte_reglages(reglages)}")
    print(f"  Marge : {marge} (prompt <= {limite_prompt} caractères)")
    print("=" * 70)


def afficher_debug(contexte):
    """Affiche le contexte exact envoyé au modèle (mode debug)."""
    print("-" * 25 + f" contexte ({len(contexte)} car.) " + "-" * 25)
    print(contexte)
    print("-" * 70)


def lire_nombre(texte, conversion):
    """Convertit le texte d'une commande en nombre (int ou float), sinon ValueError en français."""
    try:
        return conversion(texte.replace(",", "."))   # accepte "0,7" comme "0.7"
    except ValueError:
        sorte = "un nombre entier" if conversion is int else "un nombre"
        raise ValueError(f"{texte!r} n'est pas {sorte}") from None


def executer_commande(ligne, reglages, historique):
    """Exécute une commande "/...". Renvoie False s'il faut quitter, True sinon."""
    morceaux = ligne.split()
    nom = morceaux[0].lower()

    if nom == "/quit":
        return False
    elif nom == "/aide":
        print(AIDE)
    elif nom == "/reset":
        historique.clear()   # vide la liste elle-même (pas une copie)
        print("(historique vidé : elle a tout oublié)")
    elif nom == "/reglages":
        print(f"({texte_reglages(reglages)})")
    elif nom == "/debug":
        reglages["debug"] = not reglages["debug"]
        print(f"(debug {'activé' if reglages['debug'] else 'désactivé'})")
    elif nom in ("/temp", "/topk", "/topp"):
        exemples = {"/temp": "/temp 0.7", "/topk": "/topk 20", "/topp": "/topp 0.9"}
        if len(morceaux) != 2:
            print(f"(erreur : il faut exactement une valeur, ex. {exemples[nom]})")
            return True
        valeur = morceaux[1]
        try:
            if nom == "/temp":
                reglages["temperature"] = verifier_temperature(lire_nombre(valeur, float))
            elif nom == "/topk":
                reglages["top_k"] = verifier_top_k(lire_nombre(valeur, int))
            else:
                reglages["top_p"] = verifier_top_p(lire_nombre(valeur, float))
        except ValueError as erreur:
            # Les réglages ne sont PAS modifiés si la valeur est invalide
            print(f"(erreur : {erreur})")
        else:
            print(f"({texte_reglages(reglages)})")
    else:
        print(f"(commande inconnue : {nom} — tape /aide)")
    return True


# ---------------------------------------------------------------------------
# Programme principal (seulement avec "python chat.py", pas à l'import)
# ---------------------------------------------------------------------------
def main():
    """Lit les arguments, charge le modèle et lance le mode demandé."""
    parser = argparse.ArgumentParser(description="Discuter avec le mini-GPT.")
    parser.add_argument("--ckpt_dir", type=str, default=None,
                        help="dossier contenant best.pt et meta.pkl "
                             "(par défaut : le dernier entraînement dans checkpoints/)")
    parser.add_argument("--seed", type=int, default=1337,
                        help="graine aléatoire (même graine = même texte)")
    parser.add_argument("--temperature", type=float, default=0.8,
                        help="< 1 : plus prudent, > 1 : plus créatif / chaotique")
    parser.add_argument("--top_k", type=int, default=20,
                        help="garde seulement les k caractères les plus probables (0 = désactivé)")
    parser.add_argument("--top_p", type=float, default=0,
                        help="garde les caractères les plus probables jusqu'à p en cumulé, "
                             "entre 0 et 1 (0 = désactivé, par défaut)")
    parser.add_argument("--marge", type=int, default=100,
                        help="caractères gardés libres pour la réponse dans la fenêtre block_size")
    parser.add_argument("--debug", action="store_true",
                        help="affiche le contexte exact envoyé au modèle avant chaque réponse")
    parser.add_argument("--message", type=str, default=None,
                        help="une seule réponse à ce message (sans --message : boucle de chat)")
    parser.add_argument("--comparer", action="store_true",
                        help="avec --message : une réponse par réglage (température / top-k / top-p)")
    parser.add_argument("--brut", action="store_true",
                        help="génération brute : texte libre à partir de \"Toi: \"")
    parser.add_argument("--max_new", type=int, default=300,
                        help="nombre de caractères à générer (mode --brut)")
    args = parser.parse_args()

    # Réglages modifiables pendant le chat (par les commandes "/").
    # top_k / top_p valent None quand le filtre est désactivé.
    try:
        reglages = {
            "temperature": verifier_temperature(args.temperature),
            "top_k": verifier_top_k(args.top_k),
            "top_p": verifier_top_p(args.top_p),
            "debug": args.debug,
            "seed": args.seed,     # affichée seulement, pas modifiable par commande
        }
    except ValueError as erreur:
        parser.error(str(erreur))

    if args.comparer and args.message is None:
        parser.error("--comparer s'utilise avec --message")

    # La graine AVANT le chargement : la création du modèle tire aussi des nombres
    # au hasard (poids initiaux), on garde donc exactement le même ordre qu'avant.
    torch.manual_seed(args.seed)
    charger_modele(args.ckpt_dir)

    # Le prompt ne doit pas dépasser block_size - marge caractères
    if not 0 <= args.marge < block_size:
        parser.error(f"--marge doit être entre 0 et {block_size - 1} (block_size = {block_size})")
    limite_prompt = block_size - args.marge

    afficher_banniere(reglages, args.marge, limite_prompt)

    if args.brut:
        # Texte libre, sans arrêt au retour à la ligne
        print(generer("Toi: ", args.max_new, reglages["temperature"],
                      reglages["top_k"], reglages["top_p"]))

    elif args.message is not None:
        # Une seule réponse (avec --comparer : une par réglage)
        message, ignores = nettoyer_message(args.message)
        afficher_ignores(ignores)
        if not message:
            raise SystemExit("Message vide après nettoyage : rien à envoyer.")
        prompt = construire_contexte([], message, limite_prompt)
        if reglages["debug"]:
            afficher_debug(prompt)

        if args.comparer:
            # Même message, plusieurs réglages, MÊME seed pour chacun
            # -> les différences viennent uniquement des réglages.
            print(f"Toi: {message}\n")
            print(f"{'temp':>5} {'top-k':>6} {'top-p':>6} | réponse")
            print("-" * 70)
            for temperature in (0.5, 0.8, 1.0):
                for top_k, top_p in ((None, None), (20, None), (None, 0.9)):
                    torch.manual_seed(args.seed)    # on repart du même hasard
                    reponse = generer_reponse(prompt, temperature, top_k, top_p)
                    print(f"{temperature:>5} {top_k or '-':>6} {top_p or '-':>6} | Elle: {reponse}")
                print()
        else:
            reponse = generer_reponse(prompt, reglages["temperature"],
                                      reglages["top_k"], reglages["top_p"])
            print(f"Toi: {message}")
            print(f"Elle: {reponse}")

    else:
        # Boucle de chat avec historique
        print("Tape ton message, ou /aide pour les commandes.\n")
        historique = []   # liste de tours, au format exact des données

        # Le try entoure TOUTE la boucle : Ctrl+C quitte proprement même s'il arrive
        # pendant que Faustine écrit sa réponse (pas seulement pendant input()).
        try:
            while True:
                saisie = input("Toi: ").strip()

                # Commande : traitée ici, jamais envoyée au modèle
                if saisie.startswith("/"):
                    if not executer_commande(saisie, reglages, historique):
                        break
                    continue

                message, ignores = nettoyer_message(saisie)
                afficher_ignores(ignores)
                if not message:   # vide (ou vide après nettoyage) : on ignore
                    continue

                contexte = construire_contexte(historique, message, limite_prompt)
                if reglages["debug"]:
                    afficher_debug(contexte)

                reponse = generer_reponse(contexte, reglages["temperature"],
                                          reglages["top_k"], reglages["top_p"])
                print(f"Elle: {reponse}")

                # On mémorise l'échange (les deux tours), avec le message NETTOYÉ
                historique.append(f"Toi: {message}")
                historique.append(f"Elle: {reponse}")

        except (KeyboardInterrupt, EOFError):
            # Ctrl+C -> KeyboardInterrupt, Ctrl+D -> EOFError
            print()   # passe à la ligne après le "Toi: " resté affiché
        print("À plus !")


if __name__ == "__main__":
    main()
