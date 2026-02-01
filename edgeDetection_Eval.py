import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize
from scipy.ndimage import distance_transform_edt
import pandas as pd
import glob
import json
from pathlib import Path
import concurrent.futures
import time

# ================= Configuration Area =================
OUTPUT_ROOT = r"d:\WYS\Visual_Intelligence\Rebuttal\outputs"
VIDEO_DIR = os.path.join(OUTPUT_ROOT, "video")
IMAGE_DIR = os.path.join(OUTPUT_ROOT, "image")
DATASET_PATH = r"d:\WYS\Visual_Intelligence\Rebuttal\visual_intelligence_dataset.json"
BASE_DIR = os.path.dirname(DATASET_PATH)

VIDEO_MODELS = ["sora2_pro", "veo3_1", "wan2_2_14b"]
IMAGE_MODELS = ["qwen_image_edit", "flux2_edit", "gpt_image_1_5", "seedream", "nanobanana"]

# Number of evaluation points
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
        eval_path = item.get('eval_image_path')
        if tid and eval_path:
            abs_path = os.path.join(BASE_DIR, eval_path)
            mapping[tid] = abs_path
    return mapping

ID_TO_GT_PATH = load_dataset_map()

# ================= Core Metric Function: OIS =================

def compute_ois_for_frame(pred_img_gray, gt_img_binary, max_dist_ratio=0.0075):
    """
    Calculate the OIS score for a single frame.
    pred_img_gray: Prediction image (0-255), assuming already inverted (edge is bright)
    gt_img_binary: Ground truth image (0 or 1), edge is 1
    """
    if np.sum(gt_img_binary) == 0:
        return 0.0
        
    height, width = pred_img_gray.shape
    diagonal = np.sqrt(height**2 + width**2)
    max_dist = max_dist_ratio * diagonal
    
    scores = []
    # Use fewer thresholds to speed up
    thresholds = np.linspace(0, 255, 10)[1:-1]
    
    dst_to_gt = distance_transform_edt(1 - gt_img_binary)

    for th in thresholds:
        binary_pred = (pred_img_gray >= th).astype(np.uint8)
        thinned_pred = skeletonize(binary_pred.astype(bool)).astype(np.uint8)
        
        n_pred = np.sum(thinned_pred)
        n_gt = np.sum(gt_img_binary)
        
        if n_pred == 0:
            scores.append(0.0)
            continue
            
        # Precision
        matched_pred_mask = (dst_to_gt * thinned_pred) <= max_dist
        tp_pred = np.sum(matched_pred_mask & (thinned_pred == 1))
        precision = tp_pred / (n_pred + 1e-8)

        # Recall
        dst_to_pred = distance_transform_edt(1 - thinned_pred)
        matched_gt_mask = (dst_to_pred * gt_img_binary) <= max_dist
        tp_gt = np.sum(matched_gt_mask & (gt_img_binary == 1))
        recall = tp_gt / (n_gt + 1e-8)

        # F1
        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)
        scores.append(f1)
    
    return max(scores) if scores else 0.0

def process_frame_metric(pred_bgr, gt_edges):
    # Preprocessing (Inversion: Assuming model output is white background with black lines, need to convert to black background with white lines for calculation)
    gray = cv2.cvtColor(pred_bgr, cv2.COLOR_BGR2GRAY)
    inverted_gray = cv2.bitwise_not(gray)
    
    # Align size
    h, w = inverted_gray.shape
    gt_h, gt_w = gt_edges.shape
    if (h, w) != (gt_h, gt_w):
        gt_resized = cv2.resize(gt_edges, (w, h), interpolation=cv2.INTER_NEAREST)
    else:
        gt_resized = gt_edges
        
    return compute_ois_for_frame(inverted_gray, gt_resized)

# ================= Parallel Task Functions =================

def process_single_video(video_path, gt_path):
    """
    Process a single video task, returning an array of OIS scores for NUM_PLOT_POINTS time points.
    """
    try:
        # Prevent internal opencv multithreading contention in worker
        cv2.setNumThreads(0)
        
        if not os.path.exists(gt_path):
            return None
        
        # Read GT
        gt_img = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
        if gt_img is None:
            return None
        gt_edges = cv2.Canny(gt_img, 50, 150) // 255
        
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames <= 0:
            cap.release()
            return None
            
        target_norm_times = np.linspace(0, 1, NUM_PLOT_POINTS)
        target_indices = np.round(target_norm_times * (total_frames - 1)).astype(int)
        
        scores = np.zeros(NUM_PLOT_POINTS)
        
        # Read sequentially to improve reading efficiency
        # Record current pointer position
        current_pos = -1
        
        for i, tidx in enumerate(target_indices):
            if tidx != current_pos + 1:
               cap.set(cv2.CAP_PROP_POS_FRAMES, tidx)
            
            ret, frame = cap.read()
            current_pos = tidx
            
            if not ret:
                scores[i] = scores[i-1] if i > 0 else 0.0
                continue
            
            ois = process_frame_metric(frame, gt_edges)
            scores[i] = ois
            
        cap.release()
        return scores
    except Exception as e:
        print(f"Error processing video {video_path}: {e}")
        return None

def process_single_image(image_path, gt_path):
    """
    Process a single image task, returning a single OIS score.
    """
    try:
        cv2.setNumThreads(0)
        
        if not os.path.exists(gt_path):
            return None
            
        gt_img = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
        if gt_img is None:
            return None
        gt_edges = cv2.Canny(gt_img, 50, 150) // 255
        
        img = cv2.imread(image_path)
        if img is None:
            return None
            
        ois = process_frame_metric(img, gt_edges)
        return ois
    except Exception as e:
        print(f"Error processing image {image_path}: {e}")
        return None

# ================= Video Evaluation Process (Parallel Version) =================

def evaluate_video_models():
    final_scores = {m: np.zeros(NUM_PLOT_POINTS) for m in VIDEO_MODELS}
    target_norm_times = np.linspace(0, 1, NUM_PLOT_POINTS)

    print("\n" + "="*50)
    print("Start evaluating Video Models - Metric: OIS [Parallel]")
    print("="*50)

    # Create ProcessPoolExecutor
    # Avoid frequent creation and destruction of pools in the loop
    with concurrent.futures.ProcessPoolExecutor() as executor:
        for model in VIDEO_MODELS:
            print(f"\nScanning tasks for model: {MODELS_LEGEND.get(model, model)}...")
            
            # 1. Collect all tasks
            futures = {}
            for item_id, gt_path in ID_TO_GT_PATH.items():
                video_path = os.path.join(VIDEO_DIR, f"{item_id}_{model}.mp4")
                if os.path.exists(video_path) and os.path.exists(gt_path):
                    f = executor.submit(process_single_video, video_path, gt_path)
                    futures[f] = item_id
            
            if not futures:
                print(f"    ⚠ No valid video tasks found")
                final_scores[model][:] = np.nan
                continue
                
            print(f"    Submitted {len(futures)} video processing tasks...")
            
            case_scores_matrix = []
            completed_count = 0
            
            for f in concurrent.futures.as_completed(futures):
                scores = f.result()
                completed_count += 1
                if scores is not None:
                    case_scores_matrix.append(scores)
                print(f"    Progress: {completed_count}/{len(futures)}", end='\r')
                
            print(" " * 40, end='\r')
            
            if case_scores_matrix:
                avg_scores = np.mean(np.array(case_scores_matrix), axis=0)
                final_scores[model] = avg_scores
                print(f"    ✅ Done! Mean OIS: {np.mean(avg_scores):.4f}")
            else:
                final_scores[model][:] = np.nan
                print(f"    ⚠ No valid results returned from all tasks")

    return final_scores, target_norm_times

# ================= Image Evaluation Process (Parallel Version) =================

def evaluate_image_models():
    final_scores = {}

    print("\n" + "="*50)
    print("Start evaluating Image Models - Metric: OIS [Parallel]")
    print("="*50)
    
    with concurrent.futures.ProcessPoolExecutor() as executor:
        for model in IMAGE_MODELS:
            print(f"\nScanning tasks for model: {MODELS_LEGEND.get(model, model)}...")
            
            futures = {}
            for item_id, gt_path in ID_TO_GT_PATH.items():
                if not os.path.exists(gt_path):
                    continue
                
                image_path = None
                for ext in ["png", "jpg", "jpeg"]:
                    p = os.path.join(IMAGE_DIR, f"{item_id}_{model}.{ext}")
                    if os.path.exists(p):
                        image_path = p
                        break
                
                if image_path:
                    f = executor.submit(process_single_image, image_path, gt_path)
                    futures[f] = item_id
            
            if not futures:
                print(f"    ⚠ No valid image tasks found")
                final_scores[model] = np.nan
                continue

            scores = []
            completed_count = 0
            
            for f in concurrent.futures.as_completed(futures):
                res = f.result()
                completed_count += 1
                if res is not None:
                    scores.append(res)
                print(f"    Progress: {completed_count}/{len(futures)}", end='\r')

            print(" " * 40, end='\r')
            
            if scores:
                avg_score = np.mean(scores)
                final_scores[model] = avg_score
                print(f"    ✅ Done! Mean OIS: {avg_score:.4f}")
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
        plt.ylabel("Average OIS Score (Higher is Better)")
        plt.title("Edge Detection Performance: Video vs Image Models (OIS)")
        plt.grid(True, alpha=0.3)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.ylim(0.0, 1.0)
        plt.tight_layout()
        
        try:
            plt.savefig("combined_edge_ois_plot.png")
            print("\nCombined result plot saved to: combined_edge_ois_plot.png")
        except Exception as e:
            print(f"Failed to save combined plot: {e}")
            
        # Video CSV
        df_video = pd.DataFrame({"Normalized Time": video_times})
        for m in VIDEO_MODELS:
            df_video[MODELS_LEGEND.get(m, m)] = video_scores[m]
        df_video.to_csv("video_edge_ois.csv", index=False, float_format="%.4f")
        
        # Image CSV
        df_image = pd.DataFrame({
            "Model": [MODELS_LEGEND.get(m, m) for m in IMAGE_MODELS],
            "Mean OIS": [image_scores.get(m, np.nan) for m in IMAGE_MODELS]
        })
        df_image.to_csv("image_edge_ois.csv", index=False, float_format="%.4f")
        
    else:
        print("\nNo valid data for plotting.")

if __name__ == "__main__":
    # ProcessPoolExecutor on Windows must run under if __name__ == "__main__" protection
    v_scores, v_times = evaluate_video_models()
    i_scores = evaluate_image_models()
    plot_and_save(v_scores, v_times, i_scores)