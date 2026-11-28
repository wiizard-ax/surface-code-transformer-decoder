"""
circuits.py — Génération des circuits de code de surface et échantillonnage des syndromes.

Tout ce qui touche à la physique (le code correcteur, le modèle de bruit) est ici.
Le reste du projet (réseau de neurones, MWPM) ne voit que des tableaux de bits.
"""

from __future__ import annotations

import numpy as np
import stim


# ---------------------------------------------------------------------------
# 1. Construction du circuit
# ---------------------------------------------------------------------------
# On utilise le générateur intégré de Stim : "surface_code:rotated_memory_z".
#   - "rotated" : la version compacte du code de surface (d² qubits de données,
#     d²-1 qubits ancillas). Pour d=3 : 9 + 8 = 17 qubits physiques.
#   - "memory_z" : expérience de mémoire. On prépare |0_L>, on mesure les
#     stabilisateurs pendant `rounds` tours, puis on mesure tous les qubits de
#     données en base Z. La question : l'état logique a-t-il été retourné ?
#
# Modèle de bruit "circuit-level" (le plus réaliste des modèles standards) avec
# un seul paramètre p appliqué partout :
#   - dépolarisant à 2 qubits après chaque CNOT     (after_clifford_depolarization)
#   - dépolarisant sur les données avant chaque tour (before_round_data_depolarization)
#   - erreur de mesure (bit flip)                   (before_measure_flip_probability)
#   - erreur de réinitialisation                    (after_reset_flip_probability)
# Ce modèle crée des erreurs CORRÉLÉES (un CNOT bruité peut toucher 2 qubits),
# ce qui est justement là où un réseau de neurones peut battre MWPM.

def make_circuit(distance: int, p: float, rounds: int | None = None) -> stim.Circuit:
    """Circuit Stim d'une expérience de mémoire Z sur un code de surface tourné."""
    if rounds is None:
        rounds = distance  # convention standard : d tours de mesure
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


# ---------------------------------------------------------------------------
# 2. Échantillonnage
# ---------------------------------------------------------------------------
# Stim ne renvoie pas les mesures brutes mais des "détecteurs" : un détecteur
# est la parité (XOR) de deux mesures successives d'un même stabilisateur.
# Sans erreur, tous les détecteurs valent 0. Un détecteur à 1 ("événement de
# détection") signale qu'une erreur s'est produite près de lui dans
# l'espace-temps. Pour d=3, rounds=3 : 24 détecteurs.
#
# L'"observable" est la valeur logique mesurée à la fin (1 bit) : 1 signifie
# que les erreurs ont retourné le qubit logique. C'est l'étiquette que le
# décodeur doit prédire à partir des détecteurs.

class SyndromeSampler:
    """Échantillonneur rapide (détecteurs, observable) pour un circuit donné."""

    def __init__(self, circuit: stim.Circuit, seed: int | None = None):
        self.circuit = circuit
        # compile_detector_sampler pré-compile le circuit : ensuite chaque
        # appel à sample() coûte quelques µs par tir (Stim est en C++, SIMD).
        self._sampler = circuit.compile_detector_sampler(seed=seed)

    def sample(self, shots: int) -> tuple[np.ndarray, np.ndarray]:
        dets, obs = self._sampler.sample(shots, separate_observables=True)
        # dets : (shots, num_detectors) bool ; obs : (shots, 1) bool
        return dets.astype(np.uint8), obs[:, 0].astype(np.uint8)


def detector_coordinates(circuit: stim.Circuit) -> np.ndarray:
    """Coordonnées (x, y, t) de chaque détecteur, normalisées dans [0, 1].

    Utilisées par le Transformer comme encodage de position : le réseau sait
    ainsi OÙ et QUAND chaque détecteur se trouve dans le volume espace-temps.
    """
    coords = circuit.get_detector_coordinates()
    arr = np.array([coords[i] for i in range(circuit.num_detectors)], dtype=np.float32)
    span = arr.max(axis=0) - arr.min(axis=0)
    span[span == 0] = 1.0
    return (arr - arr.min(axis=0)) / span
