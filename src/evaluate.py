"""
evaluate.py — Courbe "taux d'erreur logique vs taux d'erreur physique".

Usage :
    python src/evaluate.py                 # tous les modèles présents dans checkpoints/
    python src/evaluate.py --quick         # moins de tirs, pour tester

Pour chaque p :
  * on tire N syndromes NEUFS (graine différente de l'entraînement) ;
  * MWPM et les réseaux décodent EXACTEMENT les mêmes tirs (comparaison
    appariée) ;
  * on compte aussi les désaccords : n_nn_only = tirs où seul le réseau a
    raison, n_mwpm_only = tirs où seul MWPM a raison. C'est la base d'un test
    de McNemar, plus fin que comparer deux taux avec leurs barres d'erreur.
  * MWPM en distance 5 sert de repère : il montre l'effet du seuil
    (sous le seuil, augmenter d réduit l'erreur logique).

Taux d'erreur logique (LER) = fraction de tirs où la correction proposée ne
correspond pas au vrai retournement logique, pour une expérience de d tours.
Barre d'erreur : écart-type binomial sqrt(L(1-L)/N).
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from circuits import SyndromeSampler, detector_coordinates, make_circuit
from models import build_model
from mwpm import MWPMDecoder

ROOT = Path(__file__).resolve().parent.parent
PS = [0.001, 0.002, 0.003, 0.004, 0.006, 0.008, 0.010, 0.012, 0.015]

# Palette catégorielle validée (ordre fixe) + marqueurs/traits pour ne pas
# dépendre de la couleur seule (daltonisme, impression N&B).
STYLE = {
    "MWPM d=3":        dict(color="#257de0", marker="o", ls="-"),
    "MLP d=3":         dict(color="#f47230", marker="s", ls="-"),
    "Transformer d=3": dict(color="#00b894", marker="^", ls="-"),
    "MWPM d=5":        dict(color="#666666", marker="D", ls="--"),
}


def load_nn(name: str, circuit, device):
    path = ROOT / "checkpoints" / f"{name}_d3.pt"
    if not path.exists():
        return None
    ckpt = torch.load(path, map_location=device)
    coords = torch.from_numpy(detector_coordinates(circuit))
    model = build_model(name, ckpt["n_det"], coords).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def nn_predict(model, dets: np.ndarray, device, bs: int = 32_768) -> np.ndarray:
    out = []
    for i in range(0, len(dets), bs):
        x = torch.from_numpy(dets[i:i + bs]).float().to(device)
        out.append((model(x) > 0).to(torch.uint8).cpu().numpy())
    return np.concatenate(out)


def n_shots(p: float, quick: bool) -> int:
    # Plus p est petit, plus les erreurs logiques sont rares : il faut plus de
    # tirs pour en compter assez (on vise >~ 100 erreurs pour ~10 % de précision).
    base = 2_000_000 if p <= 0.002 else 500_000
    return base // 20 if quick else base


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    c0 = make_circuit(3, PS[0])
    models = {f"{k.upper() if k == 'mlp' else k.capitalize()} d=3": m
              for k in ["mlp", "transformer"] if (m := load_nn(k, c0, device)) is not None}
    print("Réseaux chargés :", list(models) or "aucun")

    rows = []
    for p in PS:
        N = n_shots(p, args.quick)
        c3 = make_circuit(3, p)
        dets, obs = SyndromeSampler(c3, seed=10_000 + int(p * 1e5)).sample(N)
        mwpm_ok = MWPMDecoder(c3).predict(dets) == obs

        row = {"p": p, "shots": N, "MWPM d=3": 1 - mwpm_ok.mean()}
        for name, model in models.items():
            nn_ok = nn_predict(model, dets, device) == obs
            row[name] = 1 - nn_ok.mean()
            key = name.split()[0].lower()
            row[f"{key}_only_correct"] = int((nn_ok & ~mwpm_ok).sum())
            row[f"mwpm_only_correct_vs_{key}"] = int((mwpm_ok & ~nn_ok).sum())

        c5 = make_circuit(5, p)
        d5, o5 = SyndromeSampler(c5, seed=20_000 + int(p * 1e5)).sample(N)
        row["MWPM d=5"] = float((MWPMDecoder(c5).predict(d5) != o5).mean())

        rows.append(row)
        print("  ".join(f"{k}={v:.5g}" if isinstance(v, float) else f"{k}={v}"
                        for k, v in row.items()))

    # --- CSV -----------------------------------------------------------------
    out_csv = ROOT / "results" / "ler_vs_p.csv"
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # --- Graphique -------------------------------------------------------------
    series = ["MWPM d=3", *models, "MWPM d=5"]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7, 7.5), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1.3]})
    ps = np.array([r["p"] for r in rows])
    Ns = np.array([r["shots"] for r in rows])
    for s in series:
        L = np.array([r[s] for r in rows])
        err = np.sqrt(L * (1 - L) / Ns)
        st = STYLE[s]
        ax.errorbar(ps, L, yerr=err, label=s, color=st["color"], marker=st["marker"],
                    ls=st["ls"], lw=2, ms=6, capsize=2)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_ylabel("Taux d'erreur logique (par expérience de d tours)")
    ax.set_title("Code de surface, bruit circuit-level : décodeur neuronal vs MWPM")
    ax.grid(True, which="major", color="#e5e5e5", lw=0.8)
    ax.legend(frameon=False)

    # Panneau du bas : gain relatif = LER_NN / LER_MWPM (< 1 : le réseau gagne)
    ax2.axhline(1.0, color="#666666", lw=1, ls=":")
    for s in models:
        ratio = np.array([r[s] / r["MWPM d=3"] for r in rows])
        st = STYLE[s]
        ax2.plot(ps, ratio, color=st["color"], marker=st["marker"], lw=2, ms=6, label=s)
    ax2.set_ylabel("LER réseau / LER MWPM")
    ax2.set_xlabel("Taux d'erreur physique p")
    ax2.grid(True, which="major", color="#e5e5e5", lw=0.8)
    for a in (ax, ax2):
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out_png = ROOT / "results" / "ler_vs_p.png"
    fig.savefig(out_png, dpi=160)
    print(f"Écrit : {out_csv} et {out_png}")


if __name__ == "__main__":
    main()
