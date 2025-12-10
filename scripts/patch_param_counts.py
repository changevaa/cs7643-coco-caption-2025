import os
import json
import torch
from src.utils import load_experiment, count_encoder_decoder_params
from src.utils import classify_param

def patch_all_params(root="checkpoints"):

    print(f"[INFO] Patching all derived parameter counts under: {root}\n")

    for family in os.listdir(root):
        family_dir = os.path.join(root, family)
        if not os.path.isdir(family_dir):
            continue

        for run_name in os.listdir(family_dir):
            run_dir = os.path.join(family_dir, run_name)
            if not os.path.isdir(run_dir):
                continue

            eval_path = os.path.join(run_dir, "eval_results.json")
            if not os.path.exists(eval_path):
                print(f"[SKIP] No eval_results.json for {family}/{run_name}")
                continue

            print(f"[PATCH] {family}/{run_name}")

            # Load eval_results.json
            try:
                with open(eval_path, "r") as f:
                    eval_data = json.load(f)
            except Exception as e:
                print(f"[WARN] Cannot read eval_results.json: {e}")
                continue

            # Load model
            try:
                model, tokenizer, meta, cfg = load_experiment(run_dir, device="cpu")
            except Exception as e:
                print(f"[WARN] Could not load model: {e}")
                continue

            # Debug log file
            debug_path = os.path.join(run_dir, "param_debug_log.txt")
            debug_lines = []

            for name, p in model.named_parameters():
                category = classify_param(name)
                grad = "TRAINABLE" if p.requires_grad else "frozen"
                debug_lines.append(f"{name:80s}  {str(p.numel()):12s}  {grad:10s}  →  {category}\n")

            with open(debug_path, "w") as df:
                df.write("=== Parameter Classification Debug Log ===\n")
                df.write(f"Run: {family}/{run_name}\n\n")
                for line in debug_lines:
                    df.write(line)

            # Compute aggregated param counts
            new_params = count_encoder_decoder_params(model)

            # Update eval_results.json
            eval_data["derived_params"] = new_params

            try:
                with open(eval_path, "w") as f:
                    json.dump(eval_data, f, indent=2)
            except Exception as e:
                print(f"[ERROR] Could not write updated eval_results.json: {e}")
                continue

            print(f"[OK] Updated → {eval_path}")
            print(f"[LOG] Param classification written → {debug_path}\n")

    print("\n[DONE] Parameter counts patched for all runs.\n")

if __name__ == "__main__":
    patch_all_params("/content/drive/MyDrive/Colab_Checkpoints/")
