"""
Combined Visualization Script for ViT Interpretability

Usage (in Colab):
    python -m scripts.run_vis_combined_flat \
        --checkpoint checkpoints/your_experiment \
        --image path/to/image.jpg \
        --word bird
"""

import os
import argparse

import torch
import matplotlib.pyplot as plt

from src.interpretability import (
    get_vit_self_attention,
    attention_rollout,
    rollout_to_image,
    token_gradient_map,
    attngrad,
    GradCAM,
)
from src.utils import load_experiment
from src.inference import load_image, generate_caption


def visualize_all(
    model,
    tokenizer,
    img,
    target_word,
    save_path=None,
    device="cuda"
):

    img_tensor = img.to(device)

    caption = generate_caption(model, tokenizer, img)
    print("Generated Caption:", caption)

    print("Computing ViT attention rollout...")
    attns = get_vit_self_attention(model, img_tensor)

    if attns is None:
        print("Using Grad-CAM because model has no self-attention.")
        cam = GradCAM(model.vision_encoder)
        cam.save(img_tensor, save_path)
        return

    roll = attention_rollout(attns[0])
    roll_map = rollout_to_image(roll, 224)

    print(f"Computing gradient map for '{target_word}'...")
    grad_map = token_gradient_map(model, tokenizer, img, target_word, device)

    print(f"Computing attention x gradient for '{target_word}'...")
    combined_map = attngrad(
        model,
        tokenizer,
        img,
        target_word,
        image_size=224,
        device=device
    )

    img_np = img[0].detach().permute(1, 2, 0).cpu().numpy()
    img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    titles = [
        "ViT Attention Rollout",
        f"Grad Map for '{target_word}'",
        f"Attn x Grad for '{target_word}'"
    ]
    maps = [roll_map, grad_map, combined_map]

    for ax, heat, title in zip(axes, maps, titles):
        ax.imshow(img_np)
        ax.imshow(heat, cmap="inferno", alpha=0.45)
        ax.set_title(title, fontsize=14)
        ax.axis("off")

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"\nSaved visualization → {save_path}\n")

    plt.show()


def main():
    parser = argparse.ArgumentParser(
        description="Run combined visualization for ViT interpretability"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to experiment checkpoint directory"
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to input image"
    )
    parser.add_argument(
        "--word",
        type=str,
        default="bird",
        help="Target word for gradient visualization"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run on (cuda/cpu)"
    )
    args = parser.parse_args()

    print("ViT Interpretability Visualization")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Image: {args.image}")
    print(f"Target word: {args.word}")
    print(f"Device: {args.device}")

    print("Loading model...")
    model, tokenizer, meta, config = load_experiment(
        args.checkpoint,
        device=args.device
    )

    print("Loading image...")
    img = load_image(args.image)

    save_dir = args.checkpoint
    os.makedirs(save_dir, exist_ok=True)

    img_id = os.path.basename(args.image).replace(".jpg", "").replace(".png", "")
    save_path = os.path.join(save_dir, f"vis_{img_id}_{args.word}.png")

    visualize_all(
        model,
        tokenizer,
        img,
        target_word=args.word,
        save_path=save_path,
        device=args.device,
    )


if __name__ == "__main__":
    main()
