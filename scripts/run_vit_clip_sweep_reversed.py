#!/usr/bin/env python3
import os
import subprocess
import yaml

CONFIG_DIR = "configs/"
CHECKPOINT_ROOT = "checkpoints/"
START_IDX = 29
END_IDX = 68   # reversed sweep will iterate from END to START

def config_completed(output_dir):
    if not os.path.isdir(output_dir):
        return False

    for sub in os.listdir(output_dir):
        run_path = os.path.join(output_dir, sub)
        if not os.path.isdir(run_path):
            continue
        cfg_path = os.path.join(run_path, "config_trained.yaml")
        if os.path.exists(cfg_path):
            return True

    return False


def main():
    print(f"[INFO] Running REVERSE sweep for experiment_{END_IDX} → experiment_{START_IDX}")

    for idx in range(END_IDX, START_IDX - 1, -1):  #  reversed
        prefix = f"experiment_{idx}_"

        cfg_files = [
            f for f in os.listdir(CONFIG_DIR)
            if f.startswith(prefix) and f.endswith(".yaml")
        ]

        if not cfg_files:
            print(f"[WARN] No config found for experiment_{idx}, skipping.")
            continue

        cfg_file = cfg_files[0]
        cfg_path = os.path.join(CONFIG_DIR, cfg_file)

        with open(cfg_path, "r") as f:
            config = yaml.safe_load(f)

        output_dir = config["paths"]["output_dir"]

        if config_completed(output_dir):
            print(f"[SKIP] {cfg_file} already completed → {output_dir}")
            continue

        print(f"\n[RUN] Starting {cfg_file}")
        cmd = ["python", "-m", "src.train", "--config", cfg_path]

        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError as e:
            print(f"[ERROR] Training failed for {cfg_file}: {e}")
            continue

    print("\n=== REVERSE SWEEP COMPLETE ===\n")


if __name__ == "__main__":
    main()
