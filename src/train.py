"""
train.py — Entraînement d'un décodeur neuronal sur des syndromes générés à la volée.

Usage :
    python src/train.py --model mlp --steps 20000
    python src/train.py --model transformer --steps 20000

Choix importants (à savoir défendre) :
  * Données infinies : Stim génère ~10^6 tirs/s, donc chaque batch est NEUF.
    Pas de dataset figé => pas de sur-apprentissage au sens classique ; la
    seule limite est le temps de calcul.
  * Mélange de taux d'erreur : chaque batch contient des tirs à plusieurs p.
    Un seul modèle sert ensuite pour toute la courbe, sans connaître p.
    On s'arrête à p = 1,2 % : au-delà, on est au-dessus du seuil, le code
    n'aide plus et ces exemples ne font qu'ajouter du bruit d'étiquette.
  * Perte : entropie croisée binaire (BCEWithLogits). C'est l'objectif naturel
    pour estimer P(flip | syndrome) ; le décodeur optimal (MAP) est obtenu en
    seuillant cette probabilité à 0,5.
  * Validation : sur un jeu FIXE, on compare au MWPM sur exactement les mêmes
    tirs (comparaison appariée, moins de variance).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from circuits import SyndromeSampler, detector_coordinates, make_circuit
from models import build_model
from mwpm import MWPMDecoder

ROOT = Path(__file__).resolve().parent.parent


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():       # GPU des Mac Apple Silicon
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mlp", "transformer"], default="mlp")
    ap.add_argument("--distance", type=int, default=3)
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--train-ps", type=float, nargs="+",
                    default=[0.002, 0.004, 0.006, 0.008, 0.010, 0.012])
    ap.add_argument("--val-p", type=float, default=0.006)
    ap.add_argument("--val-shots", type=int, default=200_000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = get_device()
    print(f"Appareil : {device}")

    # --- 1. Un échantillonneur Stim par taux d'erreur d'entraînement --------
    # La géométrie (nombre et position des détecteurs) ne dépend pas de p :
    # seules les probabilités changent. On peut donc mélanger les tirs.
    samplers = [SyndromeSampler(make_circuit(args.distance, p), seed=args.seed + i)
                for i, p in enumerate(args.train_ps)]
    ref_circuit = make_circuit(args.distance, args.val_p)
    n_det = ref_circuit.num_detectors
    coords = torch.from_numpy(detector_coordinates(ref_circuit))
    print(f"d={args.distance} : {n_det} détecteurs par tir")

    # --- 2. Jeu de validation fixe + score MWPM de référence ---------------
    val_sampler = SyndromeSampler(ref_circuit, seed=12345)
    val_dets, val_obs = val_sampler.sample(args.val_shots)
    mwpm_val_ler = float((MWPMDecoder(ref_circuit).predict(val_dets) != val_obs).mean())
    print(f"[val p={args.val_p}] LER MWPM = {mwpm_val_ler:.5f}")
    val_x = torch.from_numpy(val_dets).float()
    val_y = torch.from_numpy(val_obs)

    # --- 3. Modèle, optimiseur, planning du taux d'apprentissage -----------
    model = build_model(args.model, n_det, coords).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Modèle {args.model} : {n_params:,} paramètres")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    warmup = min(500, args.steps // 10)

    def lr_lambda(step: int) -> float:
        # warm-up linéaire puis décroissance cosinus : standard pour Transformers
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, args.steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    loss_fn = nn.BCEWithLogitsLoss()

    @torch.no_grad()
    def evaluate() -> float:
        model.eval()
        preds = []
        for i in range(0, len(val_x), 16_384):
            logits = model(val_x[i:i + 16_384].to(device))
            preds.append((logits > 0).cpu())
        model.train()
        return float((torch.cat(preds).to(torch.uint8) != val_y).float().mean())

    # --- 4. Boucle d'entraînement ------------------------------------------
    per_p = args.batch // len(samplers)
    best_ler, history = 1.0, []
    ckpt_path = ROOT / "checkpoints" / f"{args.model}_d{args.distance}.pt"
    ckpt_path.parent.mkdir(exist_ok=True)
    t0 = time.time()
    running = 0.0

    for step in range(1, args.steps + 1):
        batch = [s.sample(per_p) for s in samplers]
        x = torch.from_numpy(np.concatenate([b[0] for b in batch])).float().to(device)
        y = torch.from_numpy(np.concatenate([b[1] for b in batch])).float().to(device)

        loss = loss_fn(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        running += loss.item()

        if step % args.eval_every == 0 or step == args.steps:
            ler = evaluate()
            avg_loss = running / args.eval_every
            running = 0.0
            history.append({"step": step, "loss": avg_loss, "val_ler": ler})
            flag = ""
            if ler < best_ler:
                best_ler = ler
                torch.save({"state_dict": model.state_dict(), "args": vars(args),
                            "n_det": n_det}, ckpt_path)
                flag = "  <- meilleur, sauvegardé"
            print(f"step {step:6d} | loss {avg_loss:.4f} | LER val {ler:.5f} "
                  f"(MWPM {mwpm_val_ler:.5f}) | {time.time() - t0:5.0f}s{flag}")

    out = ROOT / "results" / f"train_history_{args.model}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"history": history, "mwpm_val_ler": mwpm_val_ler,
                               "best_val_ler": best_ler, "n_params": n_params}, indent=2))
    print(f"Terminé. Meilleur LER val = {best_ler:.5f} vs MWPM {mwpm_val_ler:.5f}")


if __name__ == "__main__":
    main()
