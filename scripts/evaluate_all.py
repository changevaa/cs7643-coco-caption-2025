import os
import json
import torch
import argparse

from src.utils import load_experiment
from src.evaluate import evaluate
from src.evaluate_batched import evaluate_batched


def evaluate_all(root_dir="checkpoints",
                 data_dir="data/processed",
                 device="cuda",
                 batched=False,
                 batch_size=16):

    print(f"[INFO] Evaluating all experiments under: {root_dir}")
    print(f"[INFO] Batched mode: {batched} (batch_size={batch_size})")

    for experiment_family in os.listdir(root_dir):
        family_dir = os.path.join(root_dir, experiment_family)
        if not os.path.isdir(family_dir):
            continue

        for run_name in os.listdir(family_dir):
            run_dir = os.path.join(family_dir, run_name)
            if not os.path.isdir(run_dir):
                continue

            exp_name = f"{experiment_family}/{run_name}"
            eval_path = os.path.join(run_dir, "eval_results.json")

            print("=" * 80)
            print(f"[INFO] Evaluating: {exp_name}")
            print("=" * 80)

            if os.path.exists(eval_path):
                print(f"[SKIP] eval_results.json exists → skipping.")
                continue

            try:
                model, tokenizer, meta, config = load_experiment(run_dir, device=device)
            except Exception as e:
                print(f"[ERROR] Could not load experiment: {e}")
                continue

            try:
                if batched:
                    evaluate_batched(
                        model=model,
                        tokenizer=tokenizer,
                        data_dir=data_dir,
                        save_dir=run_dir,
                        device=device,
                        batch_size=batch_size
                    )
                else:
                    evaluate(
                        model=model,
                        tokenizer=tokenizer,
                        data_dir=data_dir,
                        save_dir=run_dir,
                        device=device
                    )

            except Exception as e:
                print(f"[ERROR] Evaluation failed for {exp_name}: {e}")
                continue

            print(f"[OK] Evaluation complete → {eval_path}")

    print("[DONE] All experiments evaluated")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", type=str, default="checkpoints")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--batched", action="store_true",
                        help="Use batched evaluation instead of per-image eval")

    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    evaluate_all(
        root_dir=args.root_dir,
        data_dir=args.data_dir,
        device=device,
        batched=args.batched,
        batch_size=args.batch_size
    )

"""
Unbatched (original) — default
python evaluate_all.py

Batched evaluation
python evaluate_all.py --batched

With custom batch size
python evaluate_all.py --batched --batch_size 32

Specify custom paths
python evaluate_all.py --root_dir /content/drive/MyDrive/Colab_Checkpoints/ --data_dir data/processed --batched --batch_size 32
"""
