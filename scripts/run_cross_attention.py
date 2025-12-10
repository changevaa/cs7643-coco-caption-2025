import os
import torch
from transformers import T5TokenizerFast
from PIL import Image
import matplotlib.pyplot as plt

from src.utils import load_experiment
from src.inference import load_image
from src.interpretability import (
    cross_attention_to_image,
    plot_cross_attention_overlay
)


def run_cross_attention(
    checkpoint_path,
    image_path,
    max_new_tokens=32,
    device="cuda"
):


    img_id = os.path.splitext(os.path.basename(image_path))[0]
    save_dir = os.path.join(checkpoint_path, "vis", img_id)
    os.makedirs(save_dir, exist_ok=True)

    print(f"[Saving outputs →] {save_dir}")

    model, tokenizer, _meta, _config = load_experiment(checkpoint_path, device=device)
    model.eval()

    img_tensor = load_image(image_path).to(device)

    vision_out = model.vision_encoder(img_tensor)
    img_embeds = vision_out["image_embeds"]

    if img_embeds.dim() == 2:
        img_embeds = img_embeds.unsqueeze(1)

    projected = model.projector(img_embeds)  

    generated_ids = []
    decoder_input_ids = torch.tensor(
        [[model.t5.config.decoder_start_token_id]],
        device=device
    )

    for step in range(max_new_tokens):

        outputs = model.t5(
            encoder_outputs=(projected,),     
            decoder_input_ids=decoder_input_ids,
            output_attentions=True,
            return_dict=True,
        )

        cross_attn_layers = outputs.cross_attentions  
        last_cross = cross_attn_layers[-1][0]         

        heatmap = cross_attention_to_image(last_cross)

        next_token = outputs.logits[:, -1, :].argmax(-1)
        word = tokenizer.decode(next_token, skip_special_tokens=True)
        if word == "":
            word = f"token_{step}"

        save_path = os.path.join(save_dir, f"step_{step}_{word}.png")
        plot_cross_attention_overlay(img_tensor, heatmap, save_path)
        print(f"[Saved] {save_path}")

        generated_ids.append(int(next_token))

        if next_token.item() == tokenizer.eos_token_id:
            break

        decoder_input_ids = torch.cat(
            [decoder_input_ids, next_token.unsqueeze(0)], dim=1
        )

    caption = tokenizer.decode(generated_ids, skip_special_tokens=True)
    print("\nFinal Caption:", caption)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--max_new_tokens", type=int, default=32)

    args = parser.parse_args()

    run_cross_attention(
        checkpoint_path=args.checkpoint,
        image_path=args.image,
        max_new_tokens=args.max_new_tokens,
    )
