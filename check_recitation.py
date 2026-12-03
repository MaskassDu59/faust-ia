"""
check_recitation.py — Faustine invente-t-elle ses réponses, ou récite-t-elle ses données ?

Pour chaque message de test, on génère quelques réponses (sans historique,
comme après un /reset), puis on compare chaque réponse au texte d'ENTRAÎNEMENT :
  - exacte           : la réponse est identique à une réplique "Elle:" des données
  - quasi-récitation : un seul morceau recopié couvre au moins --seuil (80 %) de la réponse
  - originale        : sinon
Les réponses très courtes (< --min_car caractères) sont mises à part : "Ouais"
est forcément dans les données, ça ne prouve rien.

Référence : on fait les mêmes mesures sur les vraies répliques "Elle:" de la
VALIDATION (écrites "normalement", jamais vues à l'entraînement). Ça dit combien
de recopie est "normale" vu les tics de langage et les phrases courantes.

Modèle : le dernier entraînement (best.pt le plus récent dans checkpoints/),
         ou un dossier précis avec --ckpt_dir checkpoints/essai3

Lancement : python check_recitation.py                     (messages de tests/messages.txt)
            python check_recitation.py --depuis_val        (messages "Toi:" de la validation)
            python check_recitation.py --help
Résultats : affichés + écrits dans resultats/recitation_<date>_<heure>[_val].md
"""

import argparse
import os
import pickle
import random
from collections import Counter
from datetime import datetime

import numpy as np
import torch

import chat   # chargement du modèle, nettoyage, contexte, génération

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
RESULTATS_DIR = os.path.join(ROOT, "resultats")
CATEGORIES = ("exacte", "quasi-récitation", "originale")


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------
def lire_arguments():
    """Lit et vérifie les arguments de la ligne de commande."""
    parser = argparse.ArgumentParser(description="Mesure la récitation des données par le modèle.")
    # --- modèle et génération (mêmes valeurs par défaut que chat.py)
    parser.add_argument("--ckpt_dir", type=str, default=None,
                        help="dossier contenant best.pt et meta.pkl "
                             "(par défaut : le dernier entraînement dans checkpoints/)")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=20, help="0 = désactivé")
    parser.add_argument("--top_p", type=float, default=0, help="0 = désactivé")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--marge", type=int, default=100,
                        help="caractères gardés libres pour la réponse (comme chat.py)")
    # --- messages de test
    parser.add_argument("--messages", type=str, default="tests/messages.txt",
                        help="fichier de messages, un par ligne")
    parser.add_argument("--depuis_val", action="store_true",
                        help="messages \"Toi:\" tirés au hasard dans la validation (au lieu de --messages)")
    parser.add_argument("--n_val", type=int, default=30,
                        help="nombre de messages tirés avec --depuis_val")
    parser.add_argument("--n_par_message", type=int, default=3,
                        help="nombre de réponses générées par message")
    # --- analyse
    parser.add_argument("--seuil", type=float, default=0.8,
                        help="ratio à partir duquel une réponse est une quasi-récitation")
    parser.add_argument("--min_car", type=int, default=10,
                        help="les réponses plus courtes sont ignorées dans les pourcentages")
    parser.add_argument("--n_exemples", type=int, default=5,
                        help="nombre d'exemples affichés par catégorie")
    args = parser.parse_args()

    # On réutilise les vérifications de chat.py (mêmes règles que /temp, /topk, /topp)
    try:
        args.temperature = chat.verifier_temperature(args.temperature)
        args.top_k = chat.verifier_top_k(args.top_k)     # 0 -> None
        args.top_p = chat.verifier_top_p(args.top_p)     # 0 -> None
    except ValueError as erreur:
        parser.error(str(erreur))
    if not 0 < args.seuil <= 1:
        parser.error("--seuil doit être entre 0 et 1")
    if args.n_par_message < 1 or args.n_val < 1:
        parser.error("--n_par_message et --n_val doivent être >= 1")
    return args


# ---------------------------------------------------------------------------
# Données d'entraînement et de validation
# ---------------------------------------------------------------------------
def charger_textes():
    """
    Décode data/train.bin et data/val.bin (écrits par prepare.py) avec data/meta.pkl.
    Ce sont exactement les textes vus / pas vus par le modèle à l'entraînement.
    Renvoie (texte_train, texte_val).
    """
    with open(os.path.join(DATA_DIR, "meta.pkl"), "rb") as f:
        meta_data = pickle.load(f)

    # Sécurité : si le vocabulaire de data/ diffère de celui du modèle, data/ a
    # changé depuis l'entraînement : la comparaison ne voudrait plus rien dire.
    if meta_data["stoi"] != chat.stoi:
        print("ATTENTION : data/meta.pkl diffère du meta.pkl du checkpoint : les données "
              "de data/ ne sont peut-être pas celles de l'entraînement.\n")

    textes = []
    for nom in ("train.bin", "val.bin"):
        ids = np.fromfile(os.path.join(DATA_DIR, nom), dtype=np.uint16)
        textes.append("".join(meta_data["itos"][int(i)] for i in ids))
    return textes[0], textes[1]


def lignes_non_vides(texte):
    """Découpe un texte en lignes, sans les lignes vides (séparateurs de conversations)."""
    return [ligne for ligne in texte.split("\n") if ligne]


def contenus(lignes, locuteur):
    """Contenu des lignes d'un locuteur, sans le préfixe : "Elle: Ouais" -> "Ouais"."""
    return [ligne[len(locuteur):] for ligne in lignes if ligne.startswith(locuteur)]


# ---------------------------------------------------------------------------
# Mesure de la récitation
# ---------------------------------------------------------------------------
def plus_long_passage_commun(phrase, corpus):
    """
    Plus long morceau de `phrase` qu'on retrouve tel quel dans `corpus`.

    Pour chaque position de départ, on essaie seulement de BATTRE le record :
    on teste un morceau d'un caractère de plus que le meilleur trouvé, et on
    l'allonge tant qu'il est présent dans le corpus. Si "abc" n'est pas dans
    le corpus, "abcd" ne peut pas y être non plus : inutile d'aller plus loin.
    """
    meilleur = ""
    for debut in range(len(phrase)):
        fin = debut + len(meilleur) + 1
        while fin <= len(phrase) and phrase[debut:fin] in corpus:
            meilleur = phrase[debut:fin]
            fin += 1
    return meilleur


class Comparateur:
    """Compare des phrases au texte d'entraînement (exacte / quasi-récitation / originale)."""

    def __init__(self, lignes_train, seuil, min_car):
        self.lignes_train = lignes_train
        self.seuil = seuil
        self.min_car = min_car
        # Répliques "Elle:" de l'entraînement, avec leur nombre d'apparitions
        self.repliques_elle = Counter(contenus(lignes_train, "Elle: "))
        # Corpus de recherche : le contenu de TOUTES les lignes (Toi et Elle,
        # sans préfixe), une par ligne. Une réponse ne contient pas de "\n",
        # donc un passage trouvé ne peut pas déborder sur deux lignes.
        self.corpus = "\n".join(ligne.split(": ", 1)[-1] for ligne in lignes_train)

    def origine(self, passage):
        """Première ligne d'entraînement (avec son locuteur) qui contient `passage`."""
        for ligne in self.lignes_train:
            if passage in ligne.split(": ", 1)[-1]:
                return ligne
        return ""

    def analyser(self, phrase):
        """Mesure une phrase et renvoie un dictionnaire de résultats."""
        passage = plus_long_passage_commun(phrase, self.corpus)
        ratio = len(passage) / len(phrase) if phrase else 0.0

        if len(phrase) < self.min_car:
            categorie = "courte"
        elif phrase in self.repliques_elle:
            categorie = "exacte"
        elif ratio >= self.seuil:
            categorie = "quasi-récitation"
        else:
            categorie = "originale"

        return {
            "phrase": phrase,
            "categorie": categorie,
            "passage": passage,
            "ratio": ratio,
            "vue": self.repliques_elle.get(phrase, 0),   # nb de fois dans les données
            "origine": self.origine(passage) if passage else "",
        }


def resumer(resultats):
    """Pourcentages par catégorie et ratio moyen, sans les réponses courtes."""
    analysees = [r for r in resultats if r["categorie"] != "courte"]
    n = len(analysees)
    resume = {"total": len(resultats), "courtes": len(resultats) - n, "analysees": n}
    for categorie in CATEGORIES:
        nb = sum(r["categorie"] == categorie for r in analysees)
        resume[categorie] = 100 * nb / n if n else 0.0
    resume["ratio_moyen"] = sum(r["ratio"] for r in analysees) / n if n else 0.0
    return resume


# ---------------------------------------------------------------------------
# Messages de test
# ---------------------------------------------------------------------------
def lire_messages(args, lignes_val):
    """Liste des messages à envoyer (fichier, ou tirage dans la validation), déjà nettoyés."""
    if args.depuis_val:
        # sorted(set(...)) : sans doublon et dans un ordre fixe -> tirage reproductible
        candidats = sorted(set(contenus(lignes_val, "Toi: ")))
        bruts = random.Random(args.seed).sample(candidats, min(args.n_val, len(candidats)))
        source = f"{len(bruts)} messages \"Toi:\" tirés au hasard dans la validation"
    else:
        chemin = os.path.join(ROOT, args.messages)
        with open(chemin, encoding="utf-8") as f:
            bruts = [l.strip() for l in f if l.strip() and not l.lstrip().startswith("#")]
        source = f"fichier {args.messages} ({len(bruts)} messages)"

    messages = []
    for brut in bruts:
        message, ignores = chat.nettoyer_message(brut)   # même nettoyage que dans le chat
        if ignores:
            print(f"(message {brut[:40]!r} : caractères ignorés {' '.join(ignores)})")
        if message:
            messages.append(message)
    return messages, source


# ---------------------------------------------------------------------------
# Affichage et rapport
# ---------------------------------------------------------------------------
def coupe(texte, n=70):
    """Raccourcit un texte trop long pour l'affichage."""
    return texte if len(texte) <= n else texte[:n - 1] + "…"


def tableau_resume(res_modele, res_ref):
    """Lignes du tableau de résumé (modèle vs référence), au format Markdown."""
    def pct(r, cle):
        return f"{r[cle]:.1f} %"
    lignes = [
        "| | Faustine (réponses générées) | Référence (vraies répliques de validation) |",
        "|---|---|---|",
        f"| Phrases analysées | {res_modele['analysees']} | {res_ref['analysees']} |",
        f"| Courtes ignorées | {res_modele['courtes']} | {res_ref['courtes']} |",
        f"| Exactes | {pct(res_modele, 'exacte')} | {pct(res_ref, 'exacte')} |",
        f"| Quasi-récitations | {pct(res_modele, 'quasi-récitation')} | {pct(res_ref, 'quasi-récitation')} |",
        f"| Originales | {pct(res_modele, 'originale')} | {pct(res_ref, 'originale')} |",
        f"| Ratio moyen | {res_modele['ratio_moyen']:.2f} | {res_ref['ratio_moyen']:.2f} |",
    ]
    return lignes


def lignes_exemples(resultats, n_exemples):
    """Quelques exemples (sans doublon) de chaque catégorie, en texte simple."""
    lignes = []
    for categorie in CATEGORIES:
        choisis = [r for r in resultats if r["categorie"] == categorie]
        # Les plus "recopiées" d'abord ; un même texte n'est montré qu'une fois
        choisis.sort(key=lambda r: r["ratio"], reverse=True)
        uniques = list({r["phrase"]: r for r in choisis}.values())[:n_exemples]
        lignes.append(f"--- {categorie} ({len(choisis)}) ---")
        for r in uniques:
            if "message" in r:
                lignes.append(f"  Toi: {r['message']}")
            lignes.append(f"  Elle: {r['phrase']}")
            if categorie == "exacte":
                lignes.append(f"      -> réplique identique, vue {r['vue']} fois dans l'entraînement")
            else:
                lignes.append(f"      -> passage commun ({len(r['passage'])}/{len(r['phrase'])} car., "
                              f"{r['ratio']:.0%}) : «{r['passage']}»")
                lignes.append(f"         d'origine : {coupe(r['origine'], 90)}")
        lignes.append("")
    return lignes


def md(texte):
    """Échappe un texte pour une cellule de tableau Markdown."""
    return texte.replace("|", "\\|")


def ecrire_rapport(chemin, args, source, res_modele, res_ref, resultats, resultats_ref):
    """Écrit le rapport complet en Markdown."""
    ck = chat.checkpoint
    lignes = [
        f"# Test de récitation — {datetime.now():%d/%m/%Y %H:%M}",
        "",
        "## Réglages",
        "",
        f"- Modèle : `{os.path.relpath(chat.chemin_checkpoint, ROOT)}`"
        f" (étape {ck.get('step', '?')}, loss val {ck.get('val_loss', float('nan')):.4f})",
        f"- Messages : {source}, {args.n_par_message} réponse(s) par message, sans historique",
        f"- Température {args.temperature} | top-k {args.top_k or 'désactivé'} | "
        f"top-p {args.top_p or 'désactivé'} | seed {args.seed} | marge {args.marge}",
        f"- Seuil de quasi-récitation : {args.seuil} | réponses ignorées si < {args.min_car} caractères",
        "",
        "## Résumé",
        "",
        *tableau_resume(res_modele, res_ref),
        "",
        "Pourcentages calculés sans les phrases courtes. Ratio = longueur du plus long "
        "passage recopié / longueur de la phrase.",
        "",
        "## Exemples (Faustine)",
        "",
        "```",
        *lignes_exemples(resultats, args.n_exemples),
        "```",
        "",
        "## Exemples (référence : vraies répliques de validation)",
        "",
        "```",
        *lignes_exemples(resultats_ref, args.n_exemples),
        "```",
        "",
        "## Toutes les réponses",
        "",
        "| # | Toi | Elle (réponse générée) | Catégorie | Passage commun le plus long | Long. | Ratio |",
        "|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(resultats, start=1):
        lignes.append(f"| {i} | {md(r['message'])} | {md(r['phrase'])} | {r['categorie']} | "
                      f"{md(r['passage'])} | {len(r['passage'])}/{len(r['phrase'])} | {r['ratio']:.2f} |")

    os.makedirs(os.path.dirname(chemin), exist_ok=True)
    with open(chemin, "w", encoding="utf-8") as f:
        f.write("\n".join(lignes) + "\n")


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------
def main():
    """Génère les réponses, les compare à l'entraînement et écrit le rapport."""
    args = lire_arguments()

    # Même ordre que chat.py : graine, puis chargement du modèle
    torch.manual_seed(args.seed)
    chat.charger_modele(args.ckpt_dir)
    if not 0 <= args.marge < chat.block_size:
        raise SystemExit(f"--marge doit être entre 0 et {chat.block_size - 1}")
    limite_prompt = chat.block_size - args.marge

    texte_train, texte_val = charger_textes()
    lignes_train, lignes_val = lignes_non_vides(texte_train), lignes_non_vides(texte_val)
    comparateur = Comparateur(lignes_train, args.seuil, args.min_car)
    print(f"Entraînement : {len(texte_train):,} car., {len(comparateur.repliques_elle):,} "
          f"répliques \"Elle:\" différentes | validation : {len(texte_val):,} car.")

    messages, source = lire_messages(args, lignes_val)
    print(f"Messages : {source}, {args.n_par_message} réponse(s) chacun\n")

    # --- 1. Réponses de Faustine
    resultats = []
    for i, message in enumerate(messages, start=1):
        # Sans historique, comme après un /reset
        contexte = chat.construire_contexte([], message, limite_prompt)
        print(f"[{i}/{len(messages)}] Toi: {coupe(message, 60)}")
        for _ in range(args.n_par_message):
            reponse = chat.generer_reponse(contexte, args.temperature, args.top_k, args.top_p)
            r = comparateur.analyser(reponse)
            r["message"] = message
            resultats.append(r)
            print(f"      Elle: {coupe(reponse, 60):<62} {r['categorie']:<16} {r['ratio']:.2f}")

    # --- 2. Référence : les vraies répliques "Elle:" de la validation
    resultats_ref = [comparateur.analyser(p) for p in contenus(lignes_val, "Elle: ")]

    # --- 3. Résumé
    res_modele, res_ref = resumer(resultats), resumer(resultats_ref)
    print("\n" + "=" * 90)
    print("RÉSUMÉ")
    print("=" * 90)
    for ligne in tableau_resume(res_modele, res_ref):
        if not ligne.startswith("|---"):
            print("  ".join(cellule.strip().ljust(28) for cellule in ligne.strip("|").split("|")))
    ecart = res_modele["exacte"] + res_modele["quasi-récitation"] \
        - res_ref["exacte"] - res_ref["quasi-récitation"]
    print(f"\nRécitation (exactes + quasi) : {ecart:+.1f} points par rapport à la référence")

    print("\nEXEMPLES (Faustine)\n")
    print("\n".join(lignes_exemples(resultats, args.n_exemples)))

    # --- 4. Rapport
    # Date + heure à la seconde : deux lancements ne s'écrasent jamais.
    # Suffixe "_val" pour reconnaître les tests faits avec --depuis_val.
    suffixe = "_val" if args.depuis_val else ""
    chemin = os.path.join(RESULTATS_DIR, f"recitation_{datetime.now():%Y-%m-%d_%H%M%S}{suffixe}.md")
    ecrire_rapport(chemin, args, source, res_modele, res_ref, resultats, resultats_ref)
    print(f"Rapport complet : {os.path.relpath(chemin, ROOT)}")


if __name__ == "__main__":
    main()
