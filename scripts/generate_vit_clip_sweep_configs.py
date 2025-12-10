#!/usr/bin/env python3
import os
import yaml

CONFIG_DIR = "configs/"
START_IDX = 29

# Sweep Grid

ENCODERS = [
    {
        "encoder": "ViTEncoder",
        "model_name": "google/vit-base-patch16-224",
        "train_last_n_layers": [2, 4, 8, 12],
    },
    {
        "encoder": "CLIPEncoder",
        "model_name": "openai/clip-vit-base-patch16",
        "train_last_n_layers": [2, 4, 8, 12],
    },
]

DECODERS = [
    {
        "name": "t5base_full",
        "t5_name": "t5-base",
        "decoder_params": {"freeze_decoder": False},
        "lr": 0.00005,
    },
    {
        "name": "t5base_partial6",
        "t5_name": "t5-base",
        "decoder_params": {"trainable_decoder_layers": 6},
        "lr": 0.00005,
    },
    {
        "name": "t5base_lora8",
        "t5_name": "t5-base",
        "decoder_params": {
            "use_lora": True,
            "lora_rank": 8,
            "lora_alpha": 16,
            "lora_dropout": 0.1,
        },
        "lr": 0.0001,
    },
    {
        "name": "t5large_lora16",
        "t5_name": "t5-large",
        "decoder_params": {
            "use_lora": True,
            "lora_rank": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.1,
        },
        "lr": 0.0001,
    },
    {
        "name": "t5large_lora32",
        "t5_name": "t5-large",
        "decoder_params": {
            "use_lora": True,
            "lora_rank": 32,
            "lora_alpha": 32,
            "lora_dropout": 0.1,
        },
        "lr": 0.0001,
    },
]

# LR override logic for full encoder training
def choose_lr(train_last_n, base_lr):
    if train_last_n == 12:
        return 0.00005
    return base_lr


#  Config Generator
def main():
    os.makedirs(CONFIG_DIR, exist_ok=True)

    idx = START_IDX

    for enc in ENCODERS:
        encoder_class = enc["encoder"]
        encoder_model = enc["model_name"]

        for depth in enc["train_last_n_layers"]:
            for dec in DECODERS:

                lr = choose_lr(depth, dec["lr"])

                exp_name = (
                    f"experiment_{idx}_"
                    f"{encoder_class.lower()}_"
                    f"last{depth}_"
                    f"{dec['name']}"
                )

                output_dir = f"/content/drive/MyDrive/Colab_Checkpoints/{exp_name}"

                cfg = {
                    "model": {
                        "encoder": encoder_class,
                        "encoder_params": {
                            "model_name": encoder_model,
                            "train_last_n_layers": depth,
                        },
                        "t5_name": dec["t5_name"],
                        "image_size": 224,
                        "decoder_params": dec["decoder_params"],
                    },
                    "training": {
                        "epochs": 20,
                        "batch_size": 64,
                        "lr": lr,
                        "preview_val": True,
                    },
                    "paths": {
                        "output_dir": output_dir,
                        "data_dir": "data/processed",
                    },
                }

                config_path = os.path.join(CONFIG_DIR, f"{exp_name}.yaml")
                with open(config_path, "w") as f:
                    yaml.safe_dump(cfg, f)

                print(f"[OK] Wrote {config_path}")
                idx += 1

    print("\n DONE: Generated all sweep configs \n")


if __name__ == "__main__":
    main()
