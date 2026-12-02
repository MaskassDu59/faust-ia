"""
assemble.py — Assemble les lots de conversations en un seul data/input.txt.

Étapes :
  1. lit tous les fichiers data/raw/*.txt (un lot = un fichier)
  2. normalise les caractères (apostrophes, guillemets, espaces spéciaux...)
  3. vérifie le format : chaque ligne commence par "Toi: " ou "Elle: "
  4. retire les conversations en double
  5. MÉLANGE les conversations (graine fixe) : sinon prepare.py mettrait
     en validation uniquement les dernières situations générées
  6. écrit data/input.txt + affiche des statistiques

Lancement : python assemble.py
Puis      : python prepare.py
"""

import glob
import os
import random
import re
from collections import Counter

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(ROOT, "data", "raw")
OUT_PATH = os.path.join(ROOT, "data", "input.txt")
SEED = 1337
SEPARATEUR = "\n\n"            # même séparateur que prepare.py
LOCUTEURS = ("Toi: ", "Elle: ")
SEUIL_RARE = 20                # un caractère vu moins de 20 fois est signalé

# Remplacements pour garder un vocabulaire petit et cohérent
REMPLACEMENTS = {
    "’": "'", "‘": "'", "ʼ": "'",    # apostrophes courbes -> droite
    "“": '"', "”": '"', "«": '"', "»": '"',
    "…": "...",                                # … -> ...
    "–": "-", "—": "-",                   # tirets longs -> -
    " ": " ", " ": " ", "\t": " ",        # espaces insécables / tabulations
    "️": "",                                   # sélecteur de variante des emojis
}


def normaliser(texte):
    """Uniformise les caractères (apostrophes, guillemets, espaces...) d'un texte.
    Aussi utilisée par chat.py pour nettoyer les messages tapés."""
    texte = texte.replace("\r\n", "\n")
    for avant, apres in REMPLACEMENTS.items():
        texte = texte.replace(avant, apres)
    texte = re.sub(r" {2,}", " ", texte)            # espaces multiples
    texte = re.sub(r"[ ]+\n", "\n", texte)          # espaces en fin de ligne
    texte = re.sub(r"\n{3,}", "\n\n", texte)        # max une ligne vide d'affilée
    return texte.strip()


def main():
    """Lit data/raw/, vérifie, dédoublonne, mélange et écrit data/input.txt."""
    conversations, erreurs = [], []
    fichiers = sorted(glob.glob(os.path.join(RAW_DIR, "*.txt")))
    if not fichiers:
        raise SystemExit(f"Aucun fichier .txt dans {RAW_DIR}")

    for chemin in fichiers:
        with open(chemin, encoding="utf-8") as f:
            texte = normaliser(f.read())
        for i, conv in enumerate(texte.split(SEPARATEUR), start=1):
            lignes = [l.strip() for l in conv.strip().split("\n")]
            # une ligne valide = "Toi: " ou "Elle: " suivi d'au moins un caractère
            mauvaises = [l for l in lignes
                         if not any(l.startswith(p) and l[len(p):].strip() for p in LOCUTEURS)]
            if mauvaises:
                erreurs.append(f"{os.path.basename(chemin)} conv {i} : {mauvaises[0][:60]!r}")
                continue
            if not any(l.startswith("Elle: ") for l in lignes):
                erreurs.append(f"{os.path.basename(chemin)} conv {i} : aucune réplique de Elle")
                continue
            conversations.append("\n".join(lignes))

    # Doublons exacts
    avant = len(conversations)
    conversations = list(dict.fromkeys(conversations))
    doublons = avant - len(conversations)

    # Mélange reproductible
    random.Random(SEED).shuffle(conversations)

    sortie = SEPARATEUR.join(conversations) + "\n"
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write(sortie)

    # ---------------------------------------------------------------------------
    # Statistiques
    # ---------------------------------------------------------------------------
    compte = Counter(sortie)
    lignes = sortie.count("\n") - 2 * (len(conversations) - 1)
    repliques_elle = Counter(l for c in conversations for l in c.split("\n") if l.startswith("Elle: "))

    print(f"Fichiers lus         : {len(fichiers)}")
    print(f"Conversations gardées : {len(conversations)}  (doublons retirés : {doublons})")
    print(f"Taille               : {len(sortie.encode('utf-8')) / 1024:.0f} Ko  ({len(sortie):,} caractères)")
    print(f"Vocabulaire          : {len(compte)} caractères")
    rares = sorted((c for c, n in compte.items() if n < SEUIL_RARE), key=compte.get)
    if rares:
        print(f"Caractères rares (<{SEUIL_RARE}) : " + " ".join(f"{c!r}x{compte[c]}" for c in rares))
    print("Répliques de Elle les plus répétées :")
    for ligne, n in repliques_elle.most_common(8):
        if n > 1:
            print(f"  {n:3d}x  {ligne[:70]}")
    if erreurs:
        print(f"\n{len(erreurs)} conversation(s) rejetée(s) (format invalide) :")
        for e in erreurs[:20]:
            print("  -", e)


# Ce bloc ne s'exécute que si on lance "python assemble.py".
# Un "from assemble import normaliser" (dans chat.py) ne lance donc PAS l'assemblage.
if __name__ == "__main__":
    main()
