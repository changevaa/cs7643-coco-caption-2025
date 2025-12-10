import os
import torch
import matplotlib.pyplot as plt

from src.interpretability import (
    get_vit_self_attention,
    attention_rollout,
    rollout_to_image,
    token_gradient_map,
    attngrad,
    smooth_heatmap,
    token_gradient_map_smooth,
    integrated_gradients,
    GradCAM
)

from src.utils import load_experiment
from src.inference import load_image, generate_caption



def visualize_all(model, tokenizer, img, target_word, save_path=None, device="cuda"):

    img_tensor = img.to(device)
    caption = generate_caption(model, tokenizer, img)
    print("Caption:", caption)

    # Encoder attention rollout
    attns = get_vit_self_attention(model, img_tensor)
    if attns is None:
        print("Using Grad-CAM because model has no self-attention.")
        cam = GradCAM(model.vision_encoder)
        cam.save(img_tensor, save_path)
        return
    else:
        roll = attention_rollout(attns[0])
        roll_map = rollout_to_image(roll, 224)
        roll_map = smooth_heatmap(roll_map)

    grad_sg = token_gradient_map_smooth(
        model, tokenizer, img, target_word, device=device
    )
    grad_sg = smooth_heatmap(grad_sg)

    grad_ig = integrated_gradients(
        model, tokenizer, img, target_word, device=device
    )
    grad_ig = smooth_heatmap(grad_ig)

    combined = roll_map * grad_sg
    combined = (combined - combined.min()) / (combined.max() - combined.min() + 1e-8)

    # Plot
    img_np = img[0].permute(1, 2, 0).cpu().numpy()
    img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)

    titles = [
        "ViT Attention Rollout",
        f"SmoothGrad for '{target_word}'",
        f"Integrated Gradients for '{target_word}'",
        f"Attn x SmoothGrad"
    ]
    maps = [roll_map, grad_sg, grad_ig, combined]

    fig, axes = plt.subplots(1, 4, figsize=(24, 6))
    for ax, heat, title in zip(axes, maps, titles):
        ax.imshow(img_np)
        ax.imshow(heat, cmap="inferno", alpha=0.45)
        ax.set_title(title, fontsize=14)
        ax.axis("off")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"[OK] Saved figure to {save_path}")

    plt.show()


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--word", type=str, default="bird")
    parser.add_argument("--device", type=str, default="cuda")

    args = parser.parse_args()

    model, tokenizer, meta, config = load_experiment(args.checkpoint, device=args.device)

    img = load_image(args.image)  # (1,3,H,W)

    save_dir = args.checkpoint
    os.makedirs(save_dir, exist_ok=True)
    img_id = os.path.basename(args.image).replace(".jpg", "")
    save_path = os.path.join(save_dir, f"vis_smoothed_{img_id}_{args.word}.png")

    visualize_all(
        model, tokenizer,
        img,
        target_word=args.word,
        save_path=save_path,
        device=args.device,
    )


if __name__ == "__main__":
    main()

"""
python -m scripts.run_vis_combined \
    --checkpoint checkpoints/experiment_07_clip_2layer/20251201_230942 \
    --image data/processed/images/000000409025.jpg \
    --word man

"""