import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import glob
import json
from pathlib import Path

# ================= Configuration Area =================
OUTPUT_ROOT = r"d:\WYS\Visual_Intelligence\Rebuttal\outputs"
VIDEO_DIR = os.path.join(OUTPUT_ROOT, "video")
IMAGE_DIR = os.path.join(OUTPUT_ROOT, "image")
DATASET_PATH = r"d:\WYS\Visual_Intelligence\Rebuttal\visual_intelligence_dataset.json"
BASE_DIR = os.path.dirname(DATASET_PATH)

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

# ================= Dataset Loading =================
def load_dataset_map():
    """Returns a dict {id: absolute_gt_path}"""
    if not os.path.exists(DATASET_PATH):
        print(f"Dataset not found at {DATASET_PATH}")
        return {}
        
    with open(DATASET_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    mapping = {}
    for item in data:
        tid = item.get('id')
        eval_path = item.get('eval_image_path') # e.g., "Assets/DepthEstimation/gt/1.jpg"
        if tid and eval_path:
            abs_path = os.path.join(BASE_DIR, eval_path)
            mapping[tid] = abs_path
    return mapping

ID_TO_GT_PATH = load_dataset_map()

# ================= Core Metric Function: RMSE =================

def compute_rmse(pred_bgr, gt_gray):
    """
    Calculate RMSE between prediction and GT.
    Will align size (pred resize to gt size).
    """
    if pred_bgr is None or gt_gray is None:
        return 0.5 # Default bad score

    # 1. Convert to grayscale
    pred_gray = cv2.cvtColor(pred_bgr, cv2.COLOR_BGR2GRAY)
    
    # 2. Align size (Resize GT to Pred size or Pred to GT size? Usually Pred to GT if GT is ground truth standard)
    # However, for video evaluation over time, video resolution might vary. 
    # To be consistent, let's resize GT to Pred dimensions as in previous script logic
    h, w = pred_gray.shape[:2]
    gt_h, gt_w = gt_gray.shape[:2]
    
    if (h, w) != (gt_h, gt_w):
        gt_resized = cv2.resize(gt_gray, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        gt_resized = gt_gray

    # 3. Normalize to 0-1 float
    pred_norm = pred_gray.astype(np.float32) / 255.0
    gt_norm = gt_resized.astype(np.float32) / 255.0
    
    # 4. Calculate RMSE
    mse = np.mean((pred_norm - gt_norm) ** 2)
    rmse = np.sqrt(mse)
    
    return rmse

# ================= Video Evaluation Process =================

def evaluate_video_models():
    final_scores = {m: np.zeros(NUM_PLOT_POINTS) for m in VIDEO_MODELS}
    target_norm_times = np.linspace(0, 1, NUM_PLOT_POINTS)

    print("\n" + "="*50)
    print("Start evaluating Video Models")
    print("="*50)

    for model in VIDEO_MODELS:
        print(f"\nProcessing Model: {MODELS_LEGEND.get(model, model)}")
        
        case_scores_matrix = []
        
        # Iterate over known IDs in dataset
        for item_id, gt_path in ID_TO_GT_PATH.items():
            if not os.path.exists(gt_path):
                # print(f"    ⚠ GT missing for ID {item_id}: {gt_path}")
                continue
                
            # Load GT once
            gt_img = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE) # Read as gray directly
            if gt_img is None:
                continue

            # Look for video file: {id}_{model}.mp4
            video_path = os.path.join(VIDEO_DIR, f"{item_id}_{model}.mp4")
            
            if not os.path.exists(video_path):
                continue
            
            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            if total_frames <= 0:
                cap.release()
                continue
            
            current_case_scores = np.zeros(NUM_PLOT_POINTS)
            target_indices = np.round(target_norm_times * (total_frames - 1)).astype(int)
            
            for i, tidx in enumerate(target_indices):
                cap.set(cv2.CAP_PROP_POS_FRAMES, tidx)
                ret, frame = cap.read()
                
                if not ret:
                    current_case_scores[i] = current_case_scores[i-1] if i > 0 else 0.5
                    continue
                
                rmse = compute_rmse(frame, gt_img)
                current_case_scores[i] = rmse
            
            case_scores_matrix.append(current_case_scores)
            cap.release()
            
        if case_scores_matrix:
            avg_scores = np.mean(np.array(case_scores_matrix), axis=0)
            final_scores[model] = avg_scores
            print(f"    ✅ Done! Mean RMSE: {np.mean(avg_scores):.4f}")
        else:
            final_scores[model][:] = np.nan
            print(f"    ⚠ No valid data")

    return final_scores, target_norm_times

# ================= Image Evaluation Process =================

def evaluate_image_models():
    final_scores = {}

    print("\n" + "="*50)
    print("Start evaluating Image Models")
    print("="*50)
    
    for model in IMAGE_MODELS:
        print(f"\nProcessing Model: {MODELS_LEGEND.get(model, model)}")
        
        scores = []
        
        for item_id, gt_path in ID_TO_GT_PATH.items():
            if not os.path.exists(gt_path):
                continue
                
            gt_img = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
            if gt_img is None:
                continue
                
            # Look for image file: {id}_{model}.png/jpg/jpeg
            image_path = None
            for ext in ["png", "jpg", "jpeg"]:
                p = os.path.join(IMAGE_DIR, f"{item_id}_{model}.{ext}")
                if os.path.exists(p):
                    image_path = p
                    break
            
            if not image_path:
                continue
                
            img = cv2.imread(image_path)
            if img is None:
                continue
            
            rmse = compute_rmse(img, gt_img)
            scores.append(rmse)
            
        if scores:
            avg_score = np.mean(scores)
            final_scores[model] = avg_score
            print(f"    ✅ Done! Mean RMSE: {avg_score:.4f}")
        else:
            final_scores[model] = np.nan
            print(f"    ⚠ No valid data")
            
    return final_scores

# ================= Plotting and Saving =================

def plot_and_save(video_scores, video_times, image_scores):
    plt.figure(figsize=(12, 7))
    
    has_valid_data = False
    colors = plt.cm.tab10(np.linspace(0, 1, len(VIDEO_MODELS) + len(IMAGE_MODELS)))
    color_idx = 0
    
    # Video Lines
    for model in VIDEO_MODELS:
        scores = video_scores.get(model)
        if scores is not None and not np.all(np.isnan(scores)):
            has_valid_data = True
            label = MODELS_LEGEND.get(model, model) + " (Video)"
            plt.plot(video_times, scores, marker='o', label=label, linewidth=2, color=colors[color_idx])
            color_idx = (color_idx + 1) % len(colors)
            
    # Image Dashed Lines
    for model in IMAGE_MODELS:
        score = image_scores.get(model)
        if score is not None and not np.isnan(score):
            has_valid_data = True
            label = MODELS_LEGEND.get(model, model) + " (Image)"
            plt.axhline(y=score, color=colors[color_idx], linestyle='--', linewidth=2, label=label)
            color_idx = (color_idx + 1) % len(colors)

    if has_valid_data:
        plt.xlabel("Normalized Video Duration (0.0 -> 1.0)")
        plt.ylabel("Average RMSE (Lower is Better)")
        plt.title("Depth Estimation Consistency: Video vs Image Models (RMSE)")
        plt.grid(True, alpha=0.3)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.ylim(bottom=0.0, top=1.0) # RMSE is typically within 0-1 range
        plt.tight_layout()
        
        try:
            plt.savefig("combined_depth_rmse_plot.png")
            print("\nCombined result plot saved to: combined_depth_rmse_plot.png")
        except Exception as e:
            print(f"Failed to save combined plot: {e}")
            
        # Video CSV
        df_video = pd.DataFrame({"Normalized Time": video_times})
        for m in VIDEO_MODELS:
            df_video[MODELS_LEGEND.get(m, m)] = video_scores[m]
        df_video.to_csv("video_depth_rmse.csv", index=False, float_format="%.4f")
        
        # Image CSV
        df_image = pd.DataFrame({
            "Model": [MODELS_LEGEND.get(m, m) for m in IMAGE_MODELS],
            "Mean RMSE": [image_scores.get(m, np.nan) for m in IMAGE_MODELS]
        })
        df_image.to_csv("image_depth_rmse.csv", index=False, float_format="%.4f")
        
    else:
        print("\nNo valid data for plotting.")

if __name__ == "__main__":
    v_scores, v_times = evaluate_video_models()
    i_scores = evaluate_image_models()
    plot_and_save(v_scores, v_times, i_scores)