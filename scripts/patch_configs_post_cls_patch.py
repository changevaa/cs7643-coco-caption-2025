import os
import yaml
import json
import re
import glob

def patch_vision_mode_in_checkpoint(checkpoint_dir, vision_mode):

    config_path = os.path.join(checkpoint_dir, "config_trained.yaml")
    metadata_path = os.path.join(checkpoint_dir, "metadata.yaml")

    if not os.path.exists(config_path):
        print(f"[SKIP] No config_trained.yaml found in {checkpoint_dir}")
        return False

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    if "encoder_params" not in config["model"]:
        config["model"]["encoder_params"] = {}

    config["model"]["encoder_params"]["vision_mode"] = vision_mode

    with open(config_path, "w") as f:
        yaml.safe_dump(config, f)

    if os.path.exists(metadata_path):
        with open(metadata_path, "r") as f:
            metadata = yaml.safe_load(f)

        metadata["encoder_params"] = metadata.get("encoder_params", {})
        metadata["encoder_params"]["vision_mode"] = vision_mode

        with open(metadata_path, "w") as f:
            yaml.safe_dump(metadata, f)

    print(f"[OK] Patched vision_mode={vision_mode} → {checkpoint_dir}")
    return True


def patch_all_checkpoints(base_dir):
    exp_dirs = glob.glob(os.path.join(base_dir, "experiment_*/*"))

    exp_regex = re.compile(r"experiment_(\d+)")

    for ckpt in exp_dirs:
        m = exp_regex.search(ckpt)
        if not m:
            continue

        exp_num = int(m.group(1))

        if 40 <= exp_num <= 59:
            mode = "patch"
        else:
            mode = "cls"

        patch_vision_mode_in_checkpoint(ckpt, mode)


# Test with patch_vision_mode_in_checkpoint("/content/drive/MyDrive/Colab_Checkpoints/experiment_64_clipencoder_last12_t5base_full/20251203_213739", "cls")
# patch_all_checkpoints("/content/drive/MyDrive/Colab_Checkpoints")