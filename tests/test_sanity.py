"""
Tests de bon sens (pytest). Ils vérifient la physique avant de faire confiance
aux chiffres : un décodeur qui "bat MWPM" à cause d'un bug serait désastreux
en entretien.

    pytest -q
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from circuits import SyndromeSampler, detector_coordinates, make_circuit  # noqa: E402
from models import build_model  # noqa: E402
from mwpm import MWPMDecoder  # noqa: E402


def test_dimensions_d3():
    c = make_circuit(3, 0.01)
    # 4 détecteurs Z au tour 1, 8 aux tours 2 et 3, 4 en fin (mesure des données)
    assert c.num_detectors == 24
    assert c.num_observables == 1
    assert detector_coordinates(c).shape == (24, 3)


def test_sans_bruit_aucun_evenement():
    dets, obs = SyndromeSampler(make_circuit(3, 0.0), seed=0).sample(1000)
    assert dets.sum() == 0 and obs.sum() == 0


def test_mwpm_meilleur_que_rien():
    # "Ne rien corriger" se trompe à chaque fois que obs = 1.
    c = make_circuit(3, 0.005)
    dets, obs = SyndromeSampler(c, seed=1).sample(50_000)
    ler_mwpm = (MWPMDecoder(c).predict(dets) != obs).mean()
    assert ler_mwpm < obs.mean() / 3


def test_sous_le_seuil_d5_bat_d3():
    # Sous le seuil (~0,7 % pour ce modèle de bruit), plus de distance = mieux.
    p, n = 0.003, 200_000
    lers = []
    for d in (3, 5):
        c = make_circuit(d, p)
        dets, obs = SyndromeSampler(c, seed=2).sample(n)
        lers.append((MWPMDecoder(c).predict(dets) != obs).mean())
    assert lers[1] < lers[0]


def test_modeles_forme_sortie():
    c = make_circuit(3, 0.01)
    coords = torch.from_numpy(detector_coordinates(c))
    x = torch.from_numpy(SyndromeSampler(c, seed=3).sample(8)[0]).float()
    for name in ("mlp", "transformer"):
        assert build_model(name, 24, coords)(x).shape == (8,)
