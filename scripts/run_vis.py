from src.interpretability import (
    get_vit_self_attention,
    attention_rollout,
    rollout_to_image,
    plot_attention_overlay,
    token_gradient_map,
    attngrad,
)
from src.utils import load_experiment
from src.inference import load_image, generate_caption
import torch

CHECKPOINT = "checkpoints/experiment_07_clip_2layer/20251201_230942"

device = "cuda" if torch.cuda.is_available() else "cpu"
model, tokenizer, meta, config = load_experiment(CHECKPOINT, device=device)


img = load_image("data/processed/images/000000409025.jpg")  # (1,3,H,W)
target_word = "snow"

caption = generate_caption(model, tokenizer, img)
print("Caption:", caption)


# Vision-only Attention Rollout
raw_attns = get_vit_self_attention(model, img.to(device))

attn_mats = [a[0] for a in raw_attns]

roll = attention_rollout(attn_mats)

roll_map = rollout_to_image(roll, 224)

plot_attention_overlay(img[0], roll_map)


# Token-level Gradient Attribution
grad_map = token_gradient_map(model, tokenizer, img, target_word, device=device)
plot_attention_overlay(img[0], grad_map)


# Combined Attn x Grad
combined_map = attngrad(
    model, tokenizer, img, target_word,
    image_size=224, device=device
)
plot_attention_overlay(img[0], combined_map)
