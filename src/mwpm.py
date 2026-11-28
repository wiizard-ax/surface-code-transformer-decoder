"""
mwpm.py — Décodeur de référence : Minimum-Weight Perfect Matching (PyMatching).

Principe :
  1. Stim convertit le circuit bruité en "detector error model" (DEM) : la liste
     de tous les mécanismes d'erreur élémentaires, chacun avec sa probabilité,
     les détecteurs qu'il allume et s'il retourne l'observable logique.
  2. PyMatching en fait un graphe : nœuds = détecteurs, arêtes = erreurs
     (poids = log((1-p)/p), donc une erreur rare coûte cher).
  3. Pour un syndrome donné, il apparie les détecteurs allumés deux à deux (ou
     avec le bord) en minimisant le poids total = l'explication la plus probable,
     SI les erreurs étaient indépendantes et n'allumaient que ≤ 2 détecteurs.

Limite (argument clé en entretien) : une erreur Y ou une erreur à 2 qubits
après un CNOT allume parfois > 2 détecteurs. Stim la "décompose" en arêtes
indépendantes, ce qui perd la corrélation. MWPM est donc sous-optimal en
bruit circuit-level : c'est la marge que le réseau de neurones peut exploiter.
"""

from __future__ import annotations

import numpy as np
import pymatching
import stim


class MWPMDecoder:
    def __init__(self, circuit: stim.Circuit):
        # decompose_errors=True : découpe les erreurs à > 2 détecteurs en arêtes
        # (obligatoire pour obtenir un graphe, au prix de la corrélation perdue).
        dem = circuit.detector_error_model(decompose_errors=True)
        self.matching = pymatching.Matching.from_detector_error_model(dem)

    def predict(self, dets: np.ndarray) -> np.ndarray:
        """Prédit le bit logique (0/1) pour chaque tir. dets : (shots, n_det)."""
        return self.matching.decode_batch(dets)[:, 0].astype(np.uint8)
