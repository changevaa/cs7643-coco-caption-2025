"""
Batch Visualization Script for Multiple Checkpoints and Images

This script automatically:
1. Iterates through checkpoints and images
2. Generates captions
3. Extracts key words from captions
4. Runs visualization for selected words
5. Organizes outputs


"""

import os
import argparse
import glob
import subprocess
from collections import Counter
import re

from src.utils import load_experiment
from src.inference import load_image, generate_caption


def extract_keywords_from_caption(caption, num_words=2):
    stop_words = {
        'a', 'an', 'the', 'is', 'are', 'was', 'were', 'in', 'on', 'at',
        'to', 'for', 'of', 'with', 'by', 'from', 'and', 'or', 'but',
        'this', 'that', 'these', 'those', 'next', 'sitting', 'standing'
    }
    
    words = re.findall(r'\b[a-z]+\b', caption.lower())
    
    keywords = [w for w in words if w not in stop_words and len(w) > 2]
    
    unique_keywords = []
    for word in keywords:
        if word not in unique_keywords:
            unique_keywords.append(word)
        if len(unique_keywords) >= num_words:
            break
    
    return unique_keywords[:num_words]


def run_visualization(checkpoint, image_path, word, device="cuda"):
    cmd = [
        "python", "-m", "scripts.run_vis_combined_flat",
        "--checkpoint", checkpoint,
        "--image", image_path,
        "--word", word,
        "--device", device
    ]
    
    print(f"  Running: {' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True, capture_output=False)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error running visualization: {e}")
        return False


def batch_visualize_auto(checkpoints, images, words_per_caption=2, device="cuda"):

    
    results = []
    
    for ckpt_idx, checkpoint in enumerate(checkpoints, 1):
        print(f"Checkpoint {ckpt_idx}/{len(checkpoints)}: {checkpoint}")
        
        try:
            model, tokenizer, meta, config = load_experiment(checkpoint, device=device)
            print(f" Model loaded successfully\n")
        except Exception as e:
            print(f" Failed to load checkpoint: {e}")
            continue
        
        for img_idx, image_path in enumerate(images, 1):
            print(f"\n[Image {img_idx}/{len(images)}] {image_path}")
            
            try:
                img = load_image(image_path)
                caption = generate_caption(model, tokenizer, img)
                print(f"Caption: {caption}")
                
                keywords = extract_keywords_from_caption(caption, words_per_caption)
                print(f"Keywords: {keywords}")
                
                for word in keywords:
                    print(f"\n  Visualizing: '{word}'")
                    success = run_visualization(checkpoint, image_path, word, device)
                    
                    results.append({
                        'checkpoint': checkpoint,
                        'image': image_path,
                        'caption': caption,
                        'word': word,
                        'success': success
                    })
                
            except Exception as e:
                print(f" Error processing image: {e}")
                continue
    
    print("BATCH PROCESSING COMPLETE")
    print(f"Total visualizations attempted: {len(results)}")
    print(f"Successful: {sum(1 for r in results if r['success'])}")
    print(f"Failed: {sum(1 for r in results if not r['success'])}")
    
    return results


def batch_visualize_manual(checkpoints, images, words, device="cuda"):

    print("BATCH VISUALIZATION - MANUAL MODE")
    print(f"Words to visualize: {words}\n")
    
    results = []
    
    for ckpt_idx, checkpoint in enumerate(checkpoints, 1):
        print(f"Checkpoint {ckpt_idx}/{len(checkpoints)}: {checkpoint}")
        
        # Load model to show caption (optional)
        try:
            model, tokenizer, meta, config = load_experiment(checkpoint, device=device)
            print(f" Model loaded successfully\n")
            show_caption = True
        except Exception as e:
            print(f" Could not load model for caption generation: {e}")
            show_caption = False
        
        for img_idx, image_path in enumerate(images, 1):
            print(f"\n[Image {img_idx}/{len(images)}] {image_path}")
            
            # Optionally show caption
            if show_caption:
                try:
                    img = load_image(image_path)
                    caption = generate_caption(model, tokenizer, img)
                    print(f"Caption: {caption}")
                except Exception as e:
                    print(f" Could not generate caption: {e}")
            
            # Run visualization for each specified word
            for word in words:
                print(f"\n  Visualizing: '{word}'")
                success = run_visualization(checkpoint, image_path, word, device)
                
                results.append({
                    'checkpoint': checkpoint,
                    'image': image_path,
                    'word': word,
                    'success': success
                })
    
    # Print summary
    print("BATCH PROCESSING COMPLETE")
    print(f"Total visualizations attempted: {len(results)}")
    print(f"Successful: {sum(1 for r in results if r['success'])}")
    print(f"Failed: {sum(1 for r in results if not r['success'])}")
    
    return results


