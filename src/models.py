"""
models.py — Deux décodeurs neuronaux.

Formulation : classification binaire.
  entrée  : vecteur de N détecteurs (0/1), N = 24 pour d=3, 3 tours
  sortie  : un logit ; sigmoïde(logit) = P(le qubit logique a été retourné)
  décision: on corrige (on inverse la mesure logique) si P > 0.5

On compare deux architectures :
  - MLPDecoder         : baseline simple, ignore la géométrie.
  - TransformerDecoder : chaque détecteur est un token ; l'attention permet
                         de relier des détecteurs éloignés dans l'espace-temps
                         (idée proche d'AlphaQubit, DeepMind/Google 2024, en
                         beaucoup plus petit).
"""

from __future__ import annotations

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Baseline : perceptron multicouche
# ---------------------------------------------------------------------------
class MLPDecoder(nn.Module):
    def __init__(self, n_detectors: int, hidden: int = 256, depth: int = 3, dropout: float = 0.0):
        super().__init__()
        layers: list[nn.Module] = []
        d_in = n_detectors
        for _ in range(depth):
            layers += [nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout)]
            d_in = hidden
        layers.append(nn.Linear(d_in, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, dets: torch.Tensor) -> torch.Tensor:
        # dets : (B, N) float -> logits (B,)
        return self.net(dets).squeeze(-1)


# ---------------------------------------------------------------------------
# Transformer sur les détecteurs
# ---------------------------------------------------------------------------
class TransformerDecoder(nn.Module):
    """
    Construction de chaque token i :
        token_i = Embedding(valeur du détecteur i ∈ {0,1})
                + Linear(coordonnées (x, y, t) du détecteur i)   <- position physique
                + Embedding(indice i)                            <- identité (bord, type)
    On ajoute un token [CLS] appris ; sa sortie finale passe dans une tête
    linéaire qui donne le logit. Pas de masque : chaque détecteur voit tous
    les autres (24 tokens, l'attention O(N²) est négligeable ici).
    """

    def __init__(
        self,
        coords: torch.Tensor,          # (N, 3) coordonnées normalisées
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.0,
    ):
        super().__init__()
        n_det = coords.shape[0]
        self.register_buffer("coords", coords.float())          # pas un paramètre
        self.register_buffer("idx", torch.arange(n_det))

        self.value_emb = nn.Embedding(2, d_model)
        self.coord_proj = nn.Linear(3, d_model)
        self.index_emb = nn.Embedding(n_det, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,   # pre-LN : entraînement plus stable
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers,
                                             enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, dets: torch.Tensor) -> torch.Tensor:
        B = dets.shape[0]
        pos = self.coord_proj(self.coords) + self.index_emb(self.idx)      # (N, D)
        tok = self.value_emb(dets.long()) + pos.unsqueeze(0)               # (B, N, D)
        x = torch.cat([self.cls.expand(B, -1, -1), tok], dim=1)            # (B, N+1, D)
        x = self.encoder(x)
        return self.head(self.norm(x[:, 0])).squeeze(-1)                   # (B,)


def build_model(name: str, n_detectors: int, coords: torch.Tensor) -> nn.Module:
    if name == "mlp":
        return MLPDecoder(n_detectors)
    if name == "transformer":
        return TransformerDecoder(coords)
    raise ValueError(f"Modèle inconnu : {name}")
