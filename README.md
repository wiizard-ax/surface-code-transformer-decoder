# Décodeur neuronal pour le code de surface (d = 3)

Entraîner un réseau de neurones à corriger les erreurs d'un qubit logique protégé par un code de surface, puis le comparer au décodeur standard du domaine, le *Minimum-Weight Perfect Matching* (MWPM, via PyMatching).

![Taux d'erreur logique en fonction du taux d'erreur physique](results/ler_vs_p.png)

## Résultat

Avec un bruit *circuit-level* (portes, mesures et réinitialisations bruitées), sur des syndromes jamais vus à l'entraînement :

| p physique | MWPM d=3 | MLP d=3 | Transformer d=3 | Gain des réseaux vs MWPM |
|---|---|---|---|---|
| 0,1 % | 7,7·10⁻⁴ | **6,3·10⁻⁴** | **6,3·10⁻⁴** | −18 % |
| 0,3 % | 6,5·10⁻³ | **5,5·10⁻³** | **5,5·10⁻³** | −15 à −16 % |
| 0,6 % | 2,41·10⁻² | **2,09·10⁻²** | **2,10·10⁻²** | −13 % |
| 1,0 % | 5,88·10⁻² | **5,30·10⁻²** | **5,27·10⁻²** | −10 % |

**Les deux réseaux font 8 à 18 % d'erreurs logiques en moins que MWPM** sur toute la plage p ∈ [0,1 % ; 1,5 %], y compris à p = 1,5 %, en dehors de la plage d'entraînement. La différence est très significative : sur les tirs où un seul des deux décodeurs a raison, le réseau gagne 1,5 à 2,8 fois plus souvent (test de McNemar, z > 11 pour chaque p et chaque réseau ; données dans `results/ler_vs_p.csv`).

**Le MLP et le Transformer arrivent au même niveau**, à moins de 1 % l'un de l'autre pour chaque p, ce qui est dans l'incertitude statistique. Deux architectures très différentes convergent vers le même taux d'erreur : c'est un indice que, à d = 3, on s'approche de ce qu'il est possible d'extraire du syndrome. Pour le confirmer, il faudrait comparer à un décodeur de maximum de vraisemblance exact.

Repère : MWPM en distance 5 croise MWPM en distance 3 vers p ≈ 0,6 %, c'est le **seuil** du code pour ce modèle de bruit. En dessous, augmenter la distance gagne beaucoup plus (×5,6 à p = 0,1 %) qu'un meilleur décodeur à distance fixe.

## Méthode

1. **Simulation (Stim).** Circuit `surface_code:rotated_memory_z`, d = 3 (17 qubits physiques), 3 tours de mesure des stabilisateurs. Un même taux p pour toutes les sources de bruit : dépolarisation après chaque CNOT et sur les données à chaque tour, erreurs de mesure et de réinitialisation. Chaque tir produit 24 **détecteurs** (comparaisons entre deux mesures successives d'un même stabilisateur) et 1 bit d'**observable** (le qubit logique a-t-il été retourné ?).
2. **Référence (PyMatching).** Stim convertit le circuit en *detector error model*. PyMatching en fait un graphe et cherche l'appariement de poids minimal. Ce décodeur est optimal seulement si chaque erreur allume au plus 2 détecteurs, indépendamment des autres. Or le bruit des CNOT crée des corrélations (erreurs Y, erreurs à 2 qubits) que la décomposition en arêtes perd.
3. **Décodeurs neuronaux (PyTorch).** Classification binaire : 24 bits → P(retournement logique), entropie croisée binaire.
   - **MLP** : 3 couches cachées de 256, 138 k paramètres.
   - **Transformer** : un token par détecteur (valeur + projection des coordonnées (x, y, t) + identité), token [CLS], 3 couches, d_model = 64, 152 k paramètres.
4. **Entraînement.** Données générées à la volée, donc chaque batch est neuf et il n'y a pas de sur-apprentissage. Chaque batch mélange p ∈ {0,2 ; 0,4 ; … ; 1,2 %}, si bien qu'un seul modèle couvre toute la courbe sans connaître p. AdamW, warm-up puis cosinus, batch de 2 048. MLP : 30 000 pas sur CPU (61 M exemples). Transformer : 20 000 pas sur GPU GTX 1660 (41 M exemples).
5. **Évaluation.** Pour chaque p, 0,5 à 2 millions de tirs neufs (autres graines que l'entraînement), décodés par MWPM et par les réseaux **sur les mêmes tirs**. Barres d'erreur binomiales.

## Limites (honnêtes)

- **Petite distance.** À d = 3 il n'existe que 2²⁴ ≈ 16 M syndromes possibles : le réseau approxime en gros le décodeur de maximum de vraisemblance. Passer à d ≥ 5 demande beaucoup plus de données et d'architecture (c'est le cœur des travaux type AlphaQubit). Ici, le réseau ne bat que MWPM **à distance égale**.
- **Référence volontairement standard.** Il existe des décodeurs plus forts que MWPM simple, qui exploitent eux aussi les corrélations : *correlated matching*, *belief-matching*, réseaux de tenseurs. Ils seraient la prochaine comparaison à faire.
- **Pas d'avantage du Transformer à d = 3.** Avec 24 détecteurs, un MLP voit tout le syndrome d'un coup et suffit. L'intérêt de l'attention (structure spatio-temporelle, nombre de détecteurs variable) ne peut apparaître qu'à plus grande distance, ce qui n'est pas testé ici.
- **Mémoire Z uniquement.** Seules les erreurs qui retournent Z_L sont mesurées ; un vrai décodeur traite aussi la base X.
- **Pas de contrainte de latence.** Un décodeur réel doit suivre le rythme du matériel (~1 µs par tour sur supraconducteurs) ; ce n'est pas évalué ici.

## Reproduire

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
# GPU NVIDIA : installer d'abord PyTorch avec CUDA (sélecteur sur pytorch.org),
# sinon pip installe une version CPU uniquement
pip install -r requirements.txt

pytest -q                                          # 5 tests de bon sens (physique)
python src/train.py --model mlp --steps 30000      # ~10 min sur CPU
python src/train.py --model transformer --steps 20000   # GPU fortement recommandé
python src/evaluate.py                             # courbe + CSV dans results/
```

`python src/evaluate.py --quick` fait un essai rapide avec 20× moins de tirs.

## Structure

```
src/circuits.py   circuit Stim + échantillonnage (détecteurs, observable)
src/mwpm.py       décodeur de référence PyMatching
src/models.py     MLP et Transformer
src/train.py      entraînement sur données générées à la volée
src/evaluate.py   balayage en p, comparaison appariée, graphique
tests/            vérifications : pas d'événement sans bruit, d=5 < d=3 sous le seuil…
results/          ler_vs_p.png, ler_vs_p.csv, historiques d'entraînement
```

## Références

- C. Gidney, *Stim: a fast stabilizer circuit simulator*, Quantum 5, 497 (2021).
- O. Higgott, C. Gidney, *Sparse Blossom: correcting a million errors per core second with minimum-weight matching* (PyMatching 2), 2023.
- A. G. Fowler et al., *Surface codes: Towards practical large-scale quantum computation*, PRA 86, 032324 (2012).
- J. Bausch et al., *Learning high-accuracy error decoding for quantum processors* (AlphaQubit), Nature 635 (2024).
