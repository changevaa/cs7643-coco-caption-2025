import os, json, yaml
from src.utils import load_experiment, load_yaml, count_encoder_decoder_params



def extract_metadata_from_config(config):
    model_cfg = config["model"]
    enc_cfg = model_cfg.get("encoder_params", {})
    dec_cfg = model_cfg.get("decoder_params", {})

    enc_type = model_cfg["encoder"]
    enc_variant = enc_cfg.get("model_name")

    if "Res" in enc_type:
        family = "CNN"
        encoder_total_layers = 4  
    elif "CLIP" in enc_type:
        family = "CLIP"
        encoder_total_layers = 12  
    elif "ViT" in enc_type:
        family = "ViT"
        encoder_total_layers = 12  
    else:
        family = "Unknown"
        encoder_total_layers = None

    if enc_cfg.get("fine_tune_all_encoder_layers"):
        enc_ft_coarse = "full"
    elif enc_cfg.get("freeze_encoder_entirely"):
        enc_ft_coarse = "frozen"
    elif "freeze_until" in enc_cfg or "train_last_n_layers" in enc_cfg:
        enc_ft_coarse = "partial"
    else:
        if "Res" in enc_type:
            enc_ft_coarse = "partial"
        else:
            enc_ft_coarse = "unknown"

    if enc_cfg.get("fine_tune_all_encoder_layers"):
        enc_ft_detail = "full"
    elif enc_cfg.get("freeze_encoder_entirely"):
        enc_ft_detail = "frozen"
    elif "freeze_until" in enc_cfg:
        enc_ft_detail = f"partial_train_L{enc_cfg['freeze_until'] + 1}"
    elif "train_last_n_layers" in enc_cfg:
        enc_ft_detail = f"partial_last_{enc_cfg['train_last_n_layers']}"
    else:
        if "Res" in enc_type:
            enc_ft_detail = "partial_train_L4"
            enc_cfg["freeze_until"] = 3
        else:
            enc_ft_detail = "unknown"


    def compute_encoder_trainable_layers(enc_type, enc_cfg):
        if "Res" in enc_type:
            if enc_cfg.get("fine_tune_all_encoder_layers"):
                return 4
            if enc_cfg.get("freeze_encoder_entirely"):
                return 0
            if "freeze_until" in enc_cfg:
                return 4 - enc_cfg["freeze_until"]
            return None


        if "vit" in enc_type.lower() or "clip" in enc_type.lower():
            if enc_cfg.get("fine_tune_all_encoder_layers"):
                return encoder_total_layers
            if enc_cfg.get("freeze_encoder_entirely"):
                return 0
            if "train_last_n_layers" in enc_cfg:
                return enc_cfg["train_last_n_layers"]
            return None

        return None

    encoder_trainable_layers = compute_encoder_trainable_layers(enc_type, enc_cfg)


    if dec_cfg.get("use_lora"):
        dec_ft_coarse = "lora"
    elif dec_cfg.get("freeze_decoder"):
        dec_ft_coarse = "frozen"
    elif "trainable_decoder_layers" in dec_cfg:
        dec_ft_coarse = "partial"
    else:
        dec_ft_coarse = "full"


    if dec_cfg.get("use_lora"):
        dec_ft_detail = f"lora_r{dec_cfg.get('lora_rank', 'unknown')}"
    elif dec_cfg.get("freeze_decoder"):
        dec_ft_detail = "frozen"
    elif "trainable_decoder_layers" in dec_cfg:
        dec_ft_detail = f"partial_last_{dec_cfg['trainable_decoder_layers']}"
    else:
        dec_ft_detail = "full"


    t5_name = model_cfg["t5_name"]
    t5_layers = {"t5-small": 6, "t5-base": 12, "t5-large": 24}.get(t5_name, None)

    def compute_decoder_trainable_layers(dec_cfg, t5_layers):
        if dec_cfg.get("use_lora"):
            return 1 
        if dec_cfg.get("freeze_decoder"):
            return 0
        if "trainable_decoder_layers" in dec_cfg:
            return dec_cfg["trainable_decoder_layers"]
        return t5_layers 

    decoder_trainable_layers = compute_decoder_trainable_layers(dec_cfg, t5_layers)
    decoder_total_layers = t5_layers

    
    if encoder_total_layers and encoder_trainable_layers is not None:
        encoder_trainable_fraction = encoder_trainable_layers / encoder_total_layers
    else:
        encoder_trainable_fraction = None

    if decoder_total_layers and decoder_trainable_layers is not None:
        decoder_trainable_fraction = decoder_trainable_layers / decoder_total_layers
    else:
        decoder_trainable_fraction = None



    return {
        "encoder_type": enc_type,
        "encoder_variant": enc_variant,
        "encoder_family": family,
        "decoder_type": t5_name,

        "encoder_finetune_strategy": enc_ft_coarse,
        "encoder_finetune_detail": enc_ft_detail,
        "decoder_finetune_strategy": dec_ft_coarse,
        "decoder_finetune_detail": dec_ft_detail,

        "encoder_total_layers": encoder_total_layers,
        "encoder_trainable_layers": encoder_trainable_layers,
        "encoder_trainable_fraction": encoder_trainable_fraction,
        "decoder_total_layers": decoder_total_layers,
        "decoder_trainable_layers": decoder_trainable_layers,
        "decoder_trainable_fraction": decoder_trainable_fraction,

        "resolution": model_cfg.get("image_size"),
        "epochs": config["training"].get("epochs"),
        "batch_size": config["training"].get("batch_size"),
        "lr": config["training"].get("lr"),
    }


def build_index(root="checkpoints", index_path=None):

    if index_path is None:
        index_path = os.path.join(root, "experiment_index.json")

    print(f"[INFO] Building index from root: {root}")
    print(f"[INFO] Output path: {index_path}")

    index = []

    for experiment_name in os.listdir(root):
        experiment_dir = os.path.join(root, experiment_name)
        if not os.path.isdir(experiment_dir):
            continue

        for run_name in os.listdir(experiment_dir):
            run_dir = os.path.join(experiment_dir, run_name)
            if not os.path.isdir(run_dir):
                continue

            cfg_path = os.path.join(run_dir, "config_trained.yaml")
            if not os.path.exists(cfg_path):
                print(f"[skip] No config_trained.yaml for {experiment_name}/{run_name}")
                continue

            config = load_yaml(cfg_path)
            meta = extract_metadata_from_config(config)

            eval_path = os.path.join(run_dir, "eval_results.json")
            has_eval = os.path.exists(eval_path)

            scores = {}
            derived = {}

            if has_eval:
                with open(eval_path, "r") as f:
                    eval_data = json.load(f)

                scores = eval_data.get("scores", {})

                if "derived_params" in eval_data:
                    derived.update(eval_data["derived_params"])


            entry = {
                "experiment": f"{experiment_name}/{run_name}",
                "experiment_family": experiment_name,
                "run_name": run_name,
                "path": run_dir,
                "config_path": cfg_path,
                "eval_path": eval_path,
                "has_eval": has_eval,
                **meta,
                **scores,
                **derived,
            }

            index.append(entry)

    with open(index_path, "w") as f:
        json.dump(index, f, indent=2)

    print(f"[OK] Index built: {len(index)} runs → {index_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", type=str, default="checkpoints",
                        help="Folder containing experiment subfolders")
    parser.add_argument("--index_path", type=str, default=None,
                        help="Where to save experiment_index.json. Defaults to <checkpoints>/experiment_index.json")

    args = parser.parse_args()

    build_index(root=args.checkpoints, index_path=args.index_path)