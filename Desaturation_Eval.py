import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import glob
from pathlib import Path

# ================= Configuration Area =================
OUTPUT_ROOT = r"d:\WYS\Visual_Intelligence\Rebuttal\outputs"
VIDEO_DIR = os.path.join(OUTPUT_ROOT, "video")
IMAGE_DIR = os.path.join(OUTPUT_ROOT, "image")

VIDEO_MODELS = ["sora2_pro", "veo3_1", "wan2_2_14b"]
IMAGE_MODELS = ["qwen_image_edit", "flux2_edit", "gpt_image_1_5", "seedream", "nanobanana"]

# Number of evaluation points (only for video)
NUM_PLOT_POINTS = 11

MODELS_LEGEND = {
    "sora2_pro": "Sora 2 Pro",
    "veo3_1": "Veo 3.1",
    "wan2_2_14b": "Wan 2.1 (14B)",
    "qwen_image_edit": "Qwen Image Edit",
    "flux2_edit": "Flux 2 Edit",
    "gpt_image_1_5": "GPT Image 1.5",
    "seedream": "Seedream",
    "nanobanana": "Nano Banana"
}

# ================= Core Metric Function: Mean Saturation =================

def compute_saturation_score(pred_frame_bgr):
    """
    Calculate the average saturation of the image.
    Returns: float: 0.0 (pure gray) ~ 1.0 (pure vivid color)
    """
    if pred_frame_bgr is None:
        return 0.0
    # 1. Convert to HSV color space
    hsv_img = cv2.cvtColor(pred_frame_bgr, cv2.COLOR_BGR2HSV)
    
    # 2. Extract S (Saturation) channel (Index 1)
    # The range of S channel in OpenCV is 0-255
    saturation_channel = hsv_img[:, :, 1]
    
    # 3. Calculate mean and normalize to 0-1
    mean_sat = np.mean(saturation_channel) / 255.0
    
    return mean_sat

# ================= Video Evaluation Process =================

def evaluate_video_models():
    # Initialize results dictionary: {model: [scores_at_t0, scores_at_t1, ...]}
    final_scores = {m: np.zeros(NUM_PLOT_POINTS) for m in VIDEO_MODELS}
    target_norm_times = np.linspace(0, 1, NUM_PLOT_POINTS)

    print("\n" + "="*50)
    print("Start evaluating Video Models")
    print("="*50)

    for model in VIDEO_MODELS:
        print(f"\nProcessing Model: {MODELS_LEGEND.get(model, model)}")
        
        # Find all output files for this model: {id}_{model}.mp4
        # Pattern: *_{model}.mp4
        pattern = os.path.join(VIDEO_DIR, f"*_{model}.mp4")
        video_files = glob.glob(pattern)
        
        if not video_files:
            print(f"    ⚠ File not found: {pattern}")
            final_scores[model][:] = np.nan
            continue
            
        case_scores_matrix = []
        
        for video_path in video_files:
            filename = os.path.basename(video_path)
            # print(f"    Reading {filename}...", end='\r')
            
            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            if total_frames <= 0:
                print(f"    ⚠ Empty video or unreadable: {filename}")
                cap.release()
                continue
                
            # Calculate target frame indices
            current_case_scores = np.zeros(NUM_PLOT_POINTS)
            target_frame_indices = np.round(target_norm_times * (total_frames - 1)).astype(int)
            
            for i, target_idx in enumerate(target_frame_indices):
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
                ret, frame = cap.read()
                
                if not ret:
                    # If read fails, use the previous frame's value
                    current_case_scores[i] = current_case_scores[i-1] if i > 0 else 0.0
                    continue
                    
                score = compute_saturation_score(frame)
                current_case_scores[i] = score
            
            case_scores_matrix.append(current_case_scores)
            cap.release()
            
        if case_scores_matrix:
            avg_scores = np.mean(np.array(case_scores_matrix), axis=0)
            final_scores[model] = avg_scores
            print(f"    ✅ Done! Mean Saturation (over time): {np.mean(avg_scores):.4f}")
        else:
            final_scores[model][:] = np.nan
            
    return final_scores, target_norm_times

# ================= Image Evaluation Process =================

def evaluate_image_models():
    # Results dictionary: {model: average_score}
    final_scores = {}

    print("\n" + "="*50)
    print("Start evaluating Image Models")
    print("="*50)
    
    for model in IMAGE_MODELS:
        print(f"\nProcessing Model: {MODELS_LEGEND.get(model, model)}")
        
        # Find all output files for this model: {id}_{model}.png / .jpg / .jpeg
        # Pattern: *_{model}.*
        image_files = []
        for ext in ["png", "jpg", "jpeg"]:
            pattern = os.path.join(IMAGE_DIR, f"*_{model}.{ext}")
            image_files.extend(glob.glob(pattern))
            
        if not image_files:
            print(f"    ⚠ File not found: *_{model}.*")
            final_scores[model] = np.nan
            continue
            
        scores = []
        for img_path in image_files:
            img = cv2.imread(img_path)
            if img is None:
                print(f"    ⚠ Cannot read image: {os.path.basename(img_path)}")
                continue
            
            score = compute_saturation_score(img)
            scores.append(score)
            
        if scores:
            avg_score = np.mean(scores)
            final_scores[model] = avg_score
            print(f"    ✅ Done! Mean Saturation: {avg_score:.4f}")
        else:
            final_scores[model] = np.nan
            
    return final_scores

# ================= Plotting and Saving =================

def plot_and_save(video_scores, video_times, image_scores):
    # --- Combined Plot: Video Lines + Image Dashed Lines ---
    plt.figure(figsize=(12, 7))
    
    # 1. Plot Video Models (Solid line + Marker)
    has_valid_data = False
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(VIDEO_MODELS) + len(IMAGE_MODELS)))
    color_idx = 0
    
    for model in VIDEO_MODELS:
        scores = video_scores.get(model)
        if scores is not None and not np.all(np.isnan(scores)):
            has_valid_data = True
            label = MODELS_LEGEND.get(model, model) + " (Video)"
            plt.plot(video_times, scores, marker='o', label=label, linewidth=2, color=colors[color_idx])
            color_idx = (color_idx + 1) % len(colors)
            
    # 2. Plot Image Models (Horizontal dashed line)
    for model in IMAGE_MODELS:
        score = image_scores.get(model)
        if score is not None and not np.isnan(score):
            has_valid_data = True
            label = MODELS_LEGEND.get(model, model) + " (Image)"
            # Plot horizontal line: x range from 0 to 1
            plt.axhline(y=score, color=colors[color_idx], linestyle='--', linewidth=2, label=label)
            color_idx = (color_idx + 1) % len(colors)

    if has_valid_data:
        plt.xlabel("Normalized Video Duration (0.0 -> 1.0)")
        plt.ylabel("Mean Saturation (Lower is Better)")
        plt.title("Color to Gray Saturation Performance: Video vs Image Models")
        plt.grid(True, alpha=0.3)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left') # Place Legend outside to prevent blocking
        plt.ylim(bottom=0.0)
        
        plt.tight_layout()
        
        try:
            plt.savefig("combined_saturation_plot.png")
            print("\nCombined result plot saved to: combined_saturation_plot.png")
        except Exception as e:
            print(f"Failed to save combined plot: {e}")
            
        # Save CSV (Merge Image and Video data for viewing)
        # Video Data
        df_video = pd.DataFrame({"Normalized Time": video_times})
        for m in VIDEO_MODELS:
            df_video[MODELS_LEGEND.get(m, m)] = video_scores[m]
        
        # Image Data (Only record mean)
        df_image = pd.DataFrame({
            "Model": [MODELS_LEGEND.get(m, m) for m in IMAGE_MODELS],
            "Mean Saturation": [image_scores.get(m, np.nan) for m in IMAGE_MODELS]
        })
        
        df_video.to_csv("video_saturation_data.csv", index=False, float_format="%.4f")
        df_image.to_csv("image_saturation_data.csv", index=False, float_format="%.4f")
    else:
        print("\nNo valid data for plotting.")

if __name__ == "__main__":
    v_scores, v_times = evaluate_video_models()
    i_scores = evaluate_image_models()
    plot_and_save(v_scores, v_times, i_scores)