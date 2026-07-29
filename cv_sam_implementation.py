# =============================================================================
# SAM Glove Instance Segmentation + COCO mAP Evaluation
# Runs locally on an NVIDIA GPU — no Colab required
# =============================================================================

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend — saves figures to disk

import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
from scipy.optimize import linear_sum_assignment
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as mask_utils
from tqdm import tqdm
import os
import gc
import json

# =============================================================================
# SECTION 1 — PATHS AND PARAMETERS  (edit these to match your folder layout)
# =============================================================================

RGB_IMAGES_DIR   = './dataset/rgb'
DEPTH_IMAGES_DIR = './dataset/depth_raw'
COCO_JSON_PATH   = './dataset/annotations/instances_merged.json'
OUTPUT_DIR       = './output_sam'

# Bin region of interest — pixels outside this box are ignored
BIN_ROI = {'x1': 218, 'y1': 0, 'x2': 664, 'y2': 327}

# Full image size from the RealSense (width x height)
FULL_IMAGE_W = 848
FULL_IMAGE_H = 480

# SAM mask generator thresholds
PRED_IOU_THRESH        = 0.88
STABILITY_SCORE_THRESH = 0.92
MIN_MASK_REGION_AREA   = 500   # ignore masks smaller than this many pixels

# SAM model — vit_h gives the best quality, needs ~2.4 GB VRAM
CHECKPOINT_PATH = './sam_vit_h_4b8939.pth'
MODEL_TYPE      = 'vit_h'

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, 'visualisations'), exist_ok=True)

# =============================================================================
# SECTION 2 — LOAD SAM MODEL
# =============================================================================

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {DEVICE}')

print(f'Loading SAM {MODEL_TYPE} from {CHECKPOINT_PATH} ...')
sam = sam_model_registry[MODEL_TYPE](checkpoint=CHECKPOINT_PATH)
sam.to(device=DEVICE)
sam.eval()

# Configure the automatic mask generator
# points_per_side: grid of prompt points SAM uses to find masks
# crop_n_layers: also segments at zoomed-in crops to catch smaller objects
mask_generator = SamAutomaticMaskGenerator(
    model=sam,
    pred_iou_thresh=PRED_IOU_THRESH,
    stability_score_thresh=STABILITY_SCORE_THRESH,
    min_mask_region_area=MIN_MASK_REGION_AREA,
    points_per_side=16,
    points_per_batch=64,
    box_nms_thresh=0.7,
    crop_n_layers=1,
    crop_nms_thresh=0.7,
    crop_overlap_ratio=512 / 1500,
    crop_n_points_downscale_factor=2,
    output_mode='binary_mask',
)
print('SAM loaded and ready.\n')

# =============================================================================
# SECTION 3 — IMAGE LOADING UTILITIES
# =============================================================================

def load_and_crop_rgb(image_path, roi):
    """Load an RGB image and crop it to the bin ROI."""
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image[roi['y1']:roi['y2'], roi['x1']:roi['x2']]


def load_and_crop_depth(depth_path, roi):
    """Load a 16-bit depth PNG (values in mm) and crop to the bin ROI."""
    depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)  # uint16, mm
    return depth[roi['y1']:roi['y2'], roi['x1']:roi['x2']]


def normalize_depth_for_visualization(depth_image, min_val=400, max_val=650):
    """Scale depth values to 0-255 for display."""
    return np.interp(depth_image, (min_val, max_val), (0, 255)).astype(np.uint8)

# =============================================================================
# SECTION 4 — DEPTH-BASED OVERLAP RESOLUTION
# Closer gloves (lower depth value) win overlapping pixels
# =============================================================================

def process_masks_with_depth(masks, cropped_depth_image):
    """
    For each pair of overlapping SAM masks, assign the overlapping pixels
    to whichever glove is closer to the camera (has the lower mean depth).
    Returns a cleaned list of non-overlapping masks.
    """
    if not masks:
        return []

    # Compute mean depth for every mask — ignore invalid (zero) depth readings
    mask_depths = []
    for i, mask_data in enumerate(masks):
        seg = mask_data['segmentation']
        valid_px = cropped_depth_image[seg > 0]
        valid_px = valid_px[valid_px > 0]
        depth_val = float(np.mean(valid_px)) if len(valid_px) > 0 else np.inf
        mask_depths.append((depth_val, i))

    # Sort closest-first so closer masks paint over farther ones
    mask_depths.sort(key=lambda x: x[0])

    # Label map: each pixel gets the id of the mask that owns it
    label_map = np.zeros(cropped_depth_image.shape, dtype=np.int32)
    for depth_val, original_idx in mask_depths:
        seg = masks[original_idx]['segmentation']
        uncovered = (seg > 0) & (label_map == 0)
        label_map[uncovered] = original_idx + 1  # +1 so 0 stays as background

    # Rebuild individual masks from the label map
    output_masks = []
    
    # Define an elliptical structuring element (kernel) for smooth, rounded glove edges
    # A 3x3 or 5x5 kernel is ideal for removing small boundary spurs or sealing minor voids
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    
    for depth_val, original_idx in mask_depths:
        resolved_seg = (label_map == (original_idx + 1))
        
        if resolved_seg.sum() > MIN_MASK_REGION_AREA:
            # === ADVANCED MASK REFINEMENT KERNEL OPERATION ===
            # Convert binary boolean mask to an 8-bit unsigned integer array for OpenCV
            binary_mask = resolved_seg.astype(np.uint8)
            
            # Apply morphological OPENING to remove standalone background noise/spurs
            refined_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
            
            # Apply morphological CLOSING to seal small internal fractures/voids within the glove
            refined_mask = cv2.morphologyEx(refined_mask, cv2.MORPH_CLOSE, kernel)
            
            # Cast back to boolean representation
            final_seg = refined_mask > 0
            
            # Double check that the mask still meets the minimum area requirement after refinement
            if final_seg.sum() > MIN_MASK_REGION_AREA:
                m = masks[original_idx]
                output_masks.append({
                    'segmentation': final_seg,
                    'mean_depth':   depth_val,
                    # Combined confidence score used later as COCO prediction score
                    'score': float(m['predicted_iou'] * m['stability_score'])
                })

    return output_masks

# =============================================================================
# SECTION 5 — COCO JSON GROUND TRUTH LOADING
# =============================================================================

print(f'Loading COCO ground truth from {COCO_JSON_PATH} ...')
coco_gt = COCO(COCO_JSON_PATH)

# Build a lookup: filename → image_id so we can find annotations by filename
filename_to_id = {
    img['file_name']: img['id']
    for img in coco_gt.dataset['images']
}

# Only process images that are both in the COCO JSON and exist on disk
images_to_process = []
for fname, img_id in filename_to_id.items():
    rgb_path = os.path.join(RGB_IMAGES_DIR, fname)
    if os.path.exists(rgb_path):
        images_to_process.append((fname, img_id))
    else:
        print(f'  ⚠ {fname} is in COCO JSON but not found in {RGB_IMAGES_DIR} — skipping')

images_to_process = sorted(images_to_process, key=lambda x: x[0])
print(f'Found {len(images_to_process)} images to evaluate.\n')

if not images_to_process:
    raise FileNotFoundError(
        'No matching images found. Check that RGB_IMAGES_DIR filenames '
        'match the file_name field inside your COCO JSON.'
    )

# =============================================================================
# SECTION 6 — MAIN EVALUATION LOOP
# For each image: run SAM → depth fusion → convert to COCO format
# =============================================================================

# coco_predictions: collects all predictions across all images for COCOeval
coco_predictions = []

# Manual TP/FP/FN counters at IoU 0.5 (kept alongside COCOeval for extra detail)
total_tp_50 = 0
total_fp_50 = 0
total_fn_50 = 0
total_tp_75 = 0
total_fp_75 = 0
total_fn_75 = 0
dataset_ious = []

# Store first 5 image results for visualisation later
viz_results = []

print('Starting evaluation loop...')
for i, (rgb_filename, img_id) in enumerate(
        tqdm(images_to_process, desc='Evaluating')):

    # ── Load images ──────────────────────────────────────────────────────────
    rgb_path   = os.path.join(RGB_IMAGES_DIR,   rgb_filename)
    # Depth filename: assume same filename as RGB (both saved by collection script)
    depth_path = os.path.join(DEPTH_IMAGES_DIR, rgb_filename)

    has_depth = os.path.exists(depth_path)
    cropped_rgb = load_and_crop_rgb(rgb_path, BIN_ROI)

    # Convert cropped image to the raw layout SAM expects
    rgb_for_sam = np.ascontiguousarray(cropped_rgb)

    # 1. RUN SAM FIRST
    raw_masks = mask_generator.generate(rgb_for_sam)

    # ── Depth overlap resolution ──────────────────────────────────────────────
    if has_depth:
        cropped_depth = load_and_crop_depth(depth_path, BIN_ROI)
        resolved_masks = process_masks_with_depth(raw_masks, cropped_depth)
    else:
        # No depth — convert raw SAM masks and apply morphological refinement
        resolved_masks = []
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        for m in raw_masks:
            if m['segmentation'].sum() > MIN_MASK_REGION_AREA:
                binary_m = m['segmentation'].astype(np.uint8)
                refined_m = cv2.morphologyEx(binary_m, cv2.MORPH_OPEN, kernel)
                refined_m = cv2.morphologyEx(refined_m, cv2.MORPH_CLOSE, kernel)
                
                if refined_m.sum() > MIN_MASK_REGION_AREA:
                    resolved_masks.append({
                        'segmentation': refined_m > 0,
                        'mean_depth':   0,
                        'score':        float(m['predicted_iou'] * m['stability_score'])
                    })

    print(f'  {rgb_filename}: {len(raw_masks)} raw → '
          f'{len(resolved_masks)} after depth resolution')

    # ── Convert SAM masks to COCO prediction format ───────────────────────────
    # SAM ran on the ROI crop, so we need to pad each mask back to the full
    # image size before encoding it for COCOeval
    for m in resolved_masks:
        roi_mask = m['segmentation'].astype(np.uint8)

        # Create a full-size blank mask and insert the ROI mask at the right place
        full_mask = np.zeros((FULL_IMAGE_H, FULL_IMAGE_W), dtype=np.uint8)
        full_mask[
            BIN_ROI['y1']:BIN_ROI['y2'],
            BIN_ROI['x1']:BIN_ROI['x2']
        ] = roi_mask

        # Encode to RLE (run-length encoding) — the format COCOeval expects
        rle = mask_utils.encode(np.asfortranarray(full_mask))
        rle['counts'] = rle['counts'].decode('utf-8')  # must be a string for JSON

        coco_predictions.append({
            'image_id':    img_id,
            'category_id': 1,           # 1 = glove (only one class)
            'segmentation': rle,
            'score':       m['score']   # SAM confidence used as detection score
        })

    # ── Manual TP/FP/FN at IoU 0.5 and 0.75 (per image) ────────────────────
    # Load ground truth masks for this image from the COCO JSON
    ann_ids = coco_gt.getAnnIds(imgIds=img_id)
    anns    = coco_gt.loadAnns(ann_ids)

    gt_masks = []
    for ann in anns:
        # Convert COCO polygon annotation to a binary mask
        gt_mask = coco_gt.annToMask(ann)
        # Crop to ROI for comparison with SAM output
        gt_crop = gt_mask[
            BIN_ROI['y1']:BIN_ROI['y2'],
            BIN_ROI['x1']:BIN_ROI['x2']
        ]
        if gt_crop.sum() > MIN_MASK_REGION_AREA:
            gt_masks.append(gt_crop)

    pred_segs = [m['segmentation'] for m in resolved_masks]

    def manual_match(pred_list, gt_list, iou_thresh):
        """
        Match predicted masks to ground truth masks using Hungarian algorithm.
        Returns (tp, fp, fn, matched_pairs).
        """
        if not pred_list or not gt_list:
            return 0, len(pred_list), len(gt_list), []

        # Build IoU matrix: rows = predictions, cols = ground truth
        iou_mat = np.zeros((len(pred_list), len(gt_list)))
        for pi, p in enumerate(pred_list):
            for gi, g in enumerate(gt_list):
                inter = np.logical_and(p, g).sum()
                union = np.logical_or(p, g).sum()
                iou_mat[pi, gi] = inter / union if union > 0 else 0.0

        # Hungarian matching finds the globally optimal one-to-one assignment
        row_ind, col_ind = linear_sum_assignment(1 - iou_mat)

        matched_p, matched_g, pairs = set(), set(), []
        tp = 0
        for r, c in zip(row_ind, col_ind):
            if iou_mat[r, c] >= iou_thresh:
                tp += 1
                matched_p.add(r)
                matched_g.add(c)
                pairs.append({'pred_mask': pred_list[r],
                              'gt_mask':   gt_list[c],
                              'iou':       iou_mat[r, c]})
        fp = len(pred_list) - len(matched_p)
        fn = len(gt_list)   - len(matched_g)
        return tp, fp, fn, pairs

    tp50, fp50, fn50, pairs50 = manual_match(pred_segs, gt_masks, 0.5)
    tp75, fp75, fn75, _       = manual_match(pred_segs, gt_masks, 0.75)

    total_tp_50 += tp50
    total_fp_50 += fp50
    total_fn_50 += fn50
    total_tp_75 += tp75
    total_fp_75 += fp75
    total_fn_75 += fn75

    for pair in pairs50:
        dataset_ious.append(pair['iou'])

    # ── Store first 5 images for visualisation ───────────────────────────────
    if len(viz_results) < 5:
        depth_vis = None
        if has_depth:
            d_norm    = normalize_depth_for_visualization(cropped_depth)
            depth_col = cv2.applyColorMap(d_norm, cv2.COLORMAP_TURBO)
            depth_vis = cv2.cvtColor(depth_col, cv2.COLOR_BGR2RGB)
        viz_results.append({
            'filename':      rgb_filename,
            'cropped_rgb':   cropped_rgb.copy(),
            'depth_vis':     depth_vis,
            'pred_masks':    pred_segs,
            'gt_masks':      gt_masks,
            'matched_pairs': pairs50,
        })

    # ── Free memory after every image ────────────────────────────────────────
    del cropped_rgb, raw_masks, resolved_masks, pred_segs, gt_masks
    if has_depth:
        del cropped_depth, rgb_for_sam
    gc.collect()

print('\nEvaluation loop finished.\n')

# =============================================================================
# SECTION 7 — COCO OFFICIAL mAP EVALUATION
# This gives the standard AP@0.5, AP@0.75, mAP@0.50:0.95 used in papers
# =============================================================================

print('Running COCOeval...')
if not coco_predictions:
    print('⚠ No predictions were generated — cannot run COCOeval.')
else:
    try:
        coco_dt   = coco_gt.loadRes(coco_predictions)
        evaluator = COCOeval(coco_gt, coco_dt, iouType='segm')
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()

        ap50    = evaluator.stats[1]
        ap75    = evaluator.stats[2]
        map_all = evaluator.stats[0]

        print('\n========== SAM — Official COCO Evaluation ==========')
        print(f'  mAP @ IoU 0.50:0.95 : {map_all:.4f}')
        print(f'  mAP @ IoU 0.50      : {ap50:.4f}')
        print(f'  mAP @ IoU 0.75      : {ap75:.4f}')
        print('=====================================================\n')

    except Exception as e:
        print(f'COCOeval failed: {e}')
        ap50 = ap75 = map_all = 0.0

# =============================================================================
# SECTION 8 — MANUAL PRECISION / RECALL / F1 (IoU 0.5 and 0.75)
# =============================================================================

def prf(tp, fp, fn):
    """Compute Precision, Recall, F1 from counts."""
    p  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f1

p50, r50, f50 = prf(total_tp_50, total_fp_50, total_fn_50)
p75, r75, f75 = prf(total_tp_75, total_fp_75, total_fn_75)
mean_iou      = float(np.mean(dataset_ious)) if dataset_ious else 0.0

print('========== Manual Metrics (Hungarian matching) ==========')
print(f'  At IoU 0.50:  Precision={p50:.4f}  Recall={r50:.4f}  F1={f50:.4f}')
print(f'  At IoU 0.75:  Precision={p75:.4f}  Recall={r75:.4f}  F1={f75:.4f}')
print(f'  Mean matched IoU : {mean_iou:.4f}')
print(f'  TP/FP/FN @0.50   : {total_tp_50} / {total_fp_50} / {total_fn_50}')
print(f'  TP/FP/FN @0.75   : {total_tp_75} / {total_fp_75} / {total_fn_75}')
print('=========================================================\n')

# Save metrics to JSON so you can paste numbers into your report
metrics_out = {
    'coco_eval': {
        'mAP_50_95': round(float(map_all), 4),
        'AP50':      round(float(ap50),    4),
        'AP75':      round(float(ap75),    4),
    },
    'manual_eval': {
        'iou_0.50': {'precision': round(p50, 4), 'recall': round(r50, 4), 'f1': round(f50, 4),
                     'tp': total_tp_50, 'fp': total_fp_50, 'fn': total_fn_50},
        'iou_0.75': {'precision': round(p75, 4), 'recall': round(r75, 4), 'f1': round(f75, 4),
                     'tp': total_tp_75, 'fp': total_fp_75, 'fn': total_fn_75},
        'mean_iou': round(mean_iou, 4),
    }
}
metrics_path = os.path.join(OUTPUT_DIR, 'evaluation_metrics.json')
with open(metrics_path, 'w') as f:
    json.dump(metrics_out, f, indent=2)
print(f'Metrics saved to {metrics_path}\n')

# =============================================================================
# SECTION 9 — SIDE-BY-SIDE VISUALISATION
# Saves RGB | Depth | GT masks | Predicted masks for the first 5 images
# Green = correctly matched prediction, Red = false positive
# =============================================================================

def generate_random_color():
    return np.random.randint(0, 256, size=3, dtype=np.uint8)

def draw_masks_on_axis(ax, rgb, masks, matched_masks=None, title=''):
    """
    Overlay masks on an RGB image on a matplotlib axis.
    If matched_masks is provided, matched ones are green and unmatched are red.
    """
    ax.imshow(rgb)
    ax.set_title(title, fontsize=10)
    ax.axis('off')
    np.random.seed(42)
    for mask in masks:
        if matched_masks is not None:
            # Check if this mask was matched to a ground truth
            is_match = any(np.array_equal(mask, mp['pred_mask'])
                           for mp in matched_masks)
            color = np.array([0, 220, 0], dtype=np.uint8) if is_match \
                    else np.array([220, 0, 0], dtype=np.uint8)
        else:
            color = generate_random_color()
        overlay = np.zeros_like(rgb, dtype=np.uint8)
        overlay[mask] = color
        ax.imshow(overlay, alpha=0.45)
        cnts, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            c = c.squeeze()
            if c.ndim == 2:
                ax.plot(c[:, 0], c[:, 1], color='white', linewidth=1)


print('Saving visualisations...')
for idx, vr in enumerate(viz_results):
    ncols = 4 if vr['depth_vis'] is not None else 3
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 4))
    fig.suptitle(vr['filename'], fontsize=11)

    col = 0
    # Panel 1 — original RGB
    axes[col].imshow(vr['cropped_rgb'])
    axes[col].set_title('RGB Input')
    axes[col].axis('off')
    col += 1

    # Panel 2 — depth colourmap (if available)
    if vr['depth_vis'] is not None:
        axes[col].imshow(vr['depth_vis'])
        axes[col].set_title('Depth Map')
        axes[col].axis('off')
        col += 1

    # Panel 3 — ground truth masks
    draw_masks_on_axis(axes[col], vr['cropped_rgb'],
                       vr['gt_masks'], title='Ground Truth')
    col += 1

    # Panel 4 — SAM predictions (green = TP, red = FP)
    draw_masks_on_axis(axes[col], vr['cropped_rgb'],
                       vr['pred_masks'],
                       matched_masks=vr['matched_pairs'],
                       title='SAM Predictions\n(green=TP  red=FP)')

    plt.tight_layout()
    save_path = os.path.join(
        OUTPUT_DIR, 'visualisations', f'result_{idx+1}_{vr["filename"]}')
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    del fig
    gc.collect()
    print(f'  Saved: {save_path}')

print('\n✓ All done.')
print(f'  Visualisations → {OUTPUT_DIR}/visualisations/')
print(f'  Metrics JSON   → {metrics_path}')