# ==============================================================================
# SECTION 1 — IMPORTS AND CONFIG
# ==============================================================================
import os
import random
import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
import cv2

import torch
import torch.utils.data
from torch.utils.data import DataLoader, random_split
import torchvision
from torchvision.transforms import functional as F
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# Set fixed random seeds across all libraries to ensure reproducible splits and training
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

# Global configuration constants for hyperparameter tuning
NUM_EPOCHS = 30
BATCH_SIZE = 2
LEARNING_RATE = 0.0005
MOMENTUM = 0.9
WEIGHT_DECAY = 0.0005
SCORE_THRESHOLD = 0.5
TRAIN_SPLIT = 0.8
VAL_SPLIT = 0.1
TEST_SPLIT = 0.1

# Configure target acceleration hardware
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[INFO] Execution hardware targeting: {DEVICE}")

# ==============================================================================
# SECTION 2 — GLOVEDATSET CLASS
# ==============================================================================
class GloveDataset(torch.utils.data.Dataset):
    """
    Custom Dataset class designed to parse COCO annotations, load matching RGB-D frames,
    and apply runtime geometric and photometric augmentations for model training.
    """
    def __init__(self, data_dir, transforms=None):
        self.data_dir = data_dir
        self.transforms = transforms
        
        # Resolve internal dataset subdirectory routes
        self.rgb_dir = os.path.join(data_dir, "rgb")
        self.depth_dir = os.path.join(data_dir, "depth_raw")
        self.ann_file = os.path.join(data_dir, "annotations", "instances_merged.json")
        
        # Initialize the COCO API instance
        self.coco = COCO(self.ann_file)
        self.image_ids = list(self.coco.imgs.keys())
        
        # Filter out any image IDs that do not contain valid target annotations
        self.valid_image_ids = []
        for img_id in self.image_ids:
            ann_ids = self.coco.getAnnIds(imgIds=img_id)
            if len(ann_ids) > 0:
                self.valid_image_ids.append(img_id)
        
        print(f"[DATASET] Found {len(self.image_ids)} images. Retained {len(self.valid_image_ids)} annotated samples.")

    def __len__(self):
        return len(self.valid_image_ids)

    def __getitem__(self, idx):
        img_id = self.valid_image_ids[idx]
        img_info = self.coco.loadImgs(img_id)[0]
        file_name = img_info['file_name']
        
        # Load the 3-channel BGR image and convert to RGB format
        img_path = os.path.join(self.rgb_dir, file_name)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width, _ = image.shape
        
        # Fetch all target structural instances for this specific image ID
        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        anns = self.coco.loadAnns(ann_ids)
        
        boxes = []
        masks = []
        labels = []
        
        for ann in anns:
            # Extract bounding boxes formatted as [xmin, ymin, width, height]
            bbox = ann['bbox']
            xmin, ymin, w, h = bbox
            xmax = xmin + w
            ymax = ymin + h
            
            # Guard clause against degenerate or inverted bounding box structures
            if xmax <= xmin or ymax <= ymin:
                continue
                
            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(1) # Dataset enforces a single foreground 'glove' class ID mapping
            
            # Generate a binary mask layout from standard COCO polygon coordinates
            mask = self.coco.annToMask(ann)
            masks.append(mask)
            
        # Convert parsed object properties into exact PyTorch target Tensor structures
        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        masks = torch.as_tensor(np.array(masks), dtype=torch.uint8)
        image_id = torch.tensor([img_id])
        
        # Compute bounding box areas
        area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])
        iscrowd = torch.zeros((len(anns),), dtype=torch.int64)
        
        target = {
            "boxes": boxes,
            "labels": labels,
            "masks": masks,
            "image_id": image_id,
            "area": area,
            "iscrowd": iscrowd
        }
        
        # Apply transforms if available
        if self.transforms is not None:
            image, target = self.transforms(image, target)
            
        return image, target

def get_train_transforms(image, target):
    """Applies training-stage online data augmentations to prevent overfitting."""
    # Convert image from raw NumPy array layout to PyTorch tensor format
    image = F.to_tensor(image)
    
    # Photometric augmentation: Randomly adjust color properties
    if random.random() > 0.5:
        image = F.adjust_brightness(image, brightness_factor=random.uniform(0.8, 1.2))
        image = F.adjust_contrast(image, contrast_factor=random.uniform(0.8, 1.2))
        
    # Geometric augmentation: Random Horizontal Mirroring
    if random.random() > 0.5:
        image = F.hflip(image)
        masks = target["masks"]
        boxes = target["boxes"]
        
        # Flip masks horizontally along the width axis
        masks = torch.flip(masks, dims=[2])
        target["masks"] = masks
        
        # Re-map bounding box horizontal limits
        _, _, width = image.shape
        xmin = width - boxes[:, 2]
        xmax = width - boxes[:, 0]
        boxes[:, 0] = xmin
        boxes[:, 2] = xmax
        target["boxes"] = boxes

    # Standardize normalization profiles against ImageNet stats
    image = F.normalize(image, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    return image, target

def get_val_test_transforms(image, target):
    """Executes basic operational data conversions required for validation tracking."""
    image = F.to_tensor(image)
    image = F.normalize(image, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    return image, target

# ==============================================================================
# SECTION 3 — MODEL SETUP FUNCTION
# ==============================================================================
def get_model(num_classes):
    """
    Initializes a Mask R-CNN model configuration using a ResNet-50 backbone
    and updates prediction heads to support customized class counts.
    """
    # Instantiate backbone network using pre-trained weights
    model = torchvision.models.detection.maskrcnn_resnet50_fpn(weights="MaskRCNN_ResNet50_FPN_Weights.COCO_V1")
    
    # Update object classification head to adapt to the specialized glove target profile
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    
    # Update pixel segmentation head to construct custom foreground masks
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, hidden_layer, num_classes)
    
    return model

# ==============================================================================
# SECTION 4 — TRAINING AND EVALUATION LOOPS
# ==============================================================================
def train_one_epoch(model, optimizer, data_loader, device, epoch):
    """Executes a single processing pass over the active training partition."""
    model.train()
    epoch_loss = 0
    
    for step, (images, targets) in enumerate(data_loader):
        # Shift data structures to targeted GPU compute device
        images = list(image.to(device) for image in images)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        
        # Clear residual calculation parameters
        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())
        
        optimizer.zero_grad()
        losses.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()
        
        epoch_loss += losses.item()
        
        if step % 10 == 0:
            print(f"Epoch [{epoch}], Step [{step}/{len(data_loader)}], Loss: {losses.item():.4f}")
            
    return epoch_loss / len(data_loader)

@torch.no_grad()
def evaluate(model, data_loader, device):
    """Monitors performance stability by tracking loss markers over the validation split."""
    # Mask R-CNN returns target metrics inside train mode only
    model.train()
    val_loss = 0
    
    for images, targets in data_loader:
        images = list(image.to(device) for image in images)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        
        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())
        val_loss += losses.item()
        
    return val_loss / len(data_loader)

# ==============================================================================
# SECTION 5 — INFERENCE AND VISUALISATION
# ==============================================================================
@torch.no_grad()
def run_inference(model, test_dataset, data_dir, output_dir):
    """Processes verification images to extract raw instance segmentation shapes."""
    model.eval()
    results_dir = os.path.join(output_dir, "test_results")
    os.makedirs(results_dir, exist_ok=True)
    
    coco = test_dataset.dataset.coco
    raw_predictions = {}
    
    for idx in test_dataset.indices:
        img_id = test_dataset.dataset.valid_image_ids[idx]
        img_info = coco.loadImgs(img_id)[0]
        file_name = img_info['file_name']
        
        # Pull already-transformed tensor from the dataset pipeline
        image_tensor, target = test_dataset.dataset[idx]
        img_tensor = image_tensor.to(DEVICE)
        
        # Reconstruct clean NumPy base array by reversing ImageNet normalization for plotting
        inv_normalize = torchvision.transforms.Normalize(
            mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
            std=[1/0.229, 1/0.224, 1/0.225]
        )
        vis_tensor = inv_normalize(image_tensor).cpu().permute(1, 2, 0).numpy()
        image_np = (np.clip(vis_tensor, 0, 1) * 255).astype(np.uint8).copy()
        
        # Generate predictions
        prediction = model([img_tensor])[0]
        
        scores = prediction['scores'].cpu().numpy()
        boxes = prediction['boxes'].cpu().numpy()
        masks = prediction['masks'].cpu().squeeze(1).cpu().numpy()
        
        # Filter predictions against score confidence thresholds
        keep_idx = scores >= SCORE_THRESHOLD
        scores = scores[keep_idx]
        boxes = boxes[keep_idx]
        masks = masks[keep_idx] > 0.5
        
        raw_predictions[img_id] = {"scores": scores, "boxes": boxes, "masks": masks}
        
        # Construct side-by-side verification figures
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # Panel 1: Clean RGB Asset
        axes[0].imshow(image_np)
        axes[0].set_title("Original RGB")
        axes[0].axis('off')
        
        # Panel 2: Predicted Boundary Configurations
        pred_overlay = image_np.copy()
        for m_idx, mask in enumerate(masks):
            color = np.random.randint(0, 255, size=3).tolist()
            for c in range(3):
                pred_overlay[:, :, c] = np.where(mask == 1, pred_overlay[:, :, c] * 0.5 + color[c] * 0.5, pred_overlay[:, :, c])
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(pred_overlay, contours, -1, (255, 255, 255), 2)
            if len(contours) > 0:
                M = cv2.moments(contours[0])
                if M["m00"] != 0:
                    cX = int(M["m10"] / M["m00"])
                    cY = int(M["m01"] / M["m00"])
                    cv2.putText(pred_overlay, f"{scores[m_idx]:.2f}", (cX, cY), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                    
        axes[1].imshow(pred_overlay)
        axes[1].set_title("Predicted Masks")
        axes[1].axis('off')
        
        # Panel 3: Ground Truth Visual Verification
        gt_overlay = image_np.copy()
        ann_ids = coco.getAnnIds(imgIds=img_id)
        anns = coco.loadAnns(ann_ids)
        for ann in anns:
            gt_mask = coco.annToMask(ann)
            color = np.random.randint(0, 255, size=3).tolist()
            for c in range(3):
                gt_overlay[:, :, c] = np.where(gt_mask == 1, gt_overlay[:, :, c] * 0.5 + color[c] * 0.5, gt_overlay[:, :, c])
                
        axes[2].imshow(gt_overlay)
        axes[2].set_title("Ground Truth")
        axes[2].axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, f"prediction_{file_name}"))
        plt.close()
        
    return raw_predictions

# ==============================================================================
# SECTION 6 — DEPTH OVERLAP REFINEMENT
# ==============================================================================
def refine_with_depth(raw_predictions, test_dataset, data_dir, output_dir):
    """
    Applies spatial proximity criteria from matching 16-bit depth captures
    to cleanly resolve overlapping target boundaries.
    """
    refined_dir = os.path.join(output_dir, "test_results_depth_refined")
    os.makedirs(refined_dir, exist_ok=True)
    
    depth_raw_path = os.path.join(data_dir, "depth_raw")
    coco = test_dataset.dataset.coco
    refined_predictions = {}
    
    for idx in test_dataset.indices:
        img_id = test_dataset.dataset.valid_image_ids[idx]
        img_info = coco.loadImgs(img_id)[0]
        file_name = img_info['file_name']
        
        # 1. FIXED DEPTH FILENAME ROUTING STRATEGY
        # Maps matching annotations (e.g., 'rgb_03.jpg' to 'depth_03.png' or 'depth_raw/03.png')
        depth_name = file_name.replace("rgb_", "depth_").replace(".jpg", ".png").replace(".jpeg", ".png")
        if not depth_name.startswith("depth_") and not os.path.exists(os.path.join(depth_raw_path, depth_name)):
            # Fallback check if your depth raw files do not use the prefix at all (e.g. '03.png')
            depth_name = file_name.replace("rgb_", "").replace(".jpg", ".png").replace(".jpeg", ".png")
            
        depth_path = os.path.join(depth_raw_path, depth_name)
        depth_map = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        
        if depth_map is None:
            print(f"[WARN] Depth map could not be opened/read from target path: {depth_path}")
        
        # 2. FIXED MATPLOTLIB DIMENSION ORDER AND UN-NORMALIZATION
        # Extracts image tensor, reverses ImageNet normalization, and permutes from (C, H, W) to (H, W, C)
        image_tensor, _ = test_dataset.dataset[idx]
        inv_normalize = torchvision.transforms.Normalize(
            mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
            std=[1/0.229, 1/0.224, 1/0.225]
        )
        vis_tensor = inv_normalize(image_tensor).cpu().permute(1, 2, 0).numpy()
        image_np = (np.clip(vis_tensor, 0, 1) * 255).astype(np.uint8).copy()
        
        # Fetch the baseline predictions
        pred = raw_predictions[img_id]
        masks = np.copy(pred['masks'])
        scores = pred['scores']
        boxes = pred['boxes']
        
        num_masks = len(masks)
        
        if num_masks > 1 and depth_map is not None:
            # Iteratively evaluate overlap regions among detected target instances
            for i in range(num_masks):
                for j in range(i + 1, num_masks):
                    overlap = np.logical_and(masks[i], masks[j])
                    
                    if overlap.sum() > 0:
                        # Extract non-zero distance measurements inside the overlap region
                        depth_overlap = depth_map[overlap]
                        valid_depths = depth_overlap[depth_overlap > 0]
                        
                        if len(valid_depths) > 0:
                            # Isolate individual item distance scores
                            mean_depth_i = depth_map[masks[i] & (depth_map > 0)].mean() if (masks[i] & (depth_map > 0)).sum() > 0 else float('inf')
                            mean_depth_j = depth_map[masks[j] & (depth_map > 0)].mean() if (masks[j] & (depth_map > 0)).sum() > 0 else float('inf')
                            
                            # Assign the overlap zone pixels to the target closer to the camera
                            if mean_depth_i < mean_depth_j:
                                masks[j][overlap] = 0
                            else:
                                masks[i][overlap] = 0

        # === ADD MASK REFINEMENT KERNEL OPERATION ===
        # Define an elliptical structuring element for smooth, rounded glove boundaries
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        for m_idx in range(num_masks):
            # Convert binary boolean mask array to 8-bit unsigned integer array for OpenCV processing
            binary_mask = masks[m_idx].astype(np.uint8)
            
            # Apply morphological OPENING to eliminate small isolated edge noise or protrusions
            refined_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
            
            # Apply morphological CLOSING to snap minor internal gaps/tears closed
            refined_mask = cv2.morphologyEx(refined_mask, cv2.MORPH_CLOSE, kernel)
            
            # Reassign back to the boolean tracker array
            masks[m_idx] = refined_mask > 0
                                
        refined_predictions[img_id] = {"scores": scores, "boxes": boxes, "masks": masks}
        
        # Render depth-refined visualization layouts
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # Panel 1: Clean RGB Asset (No longer crashes with shape errors)
        axes[0].imshow(image_np)
        axes[0].set_title("Original RGB")
        axes[0].axis('off')
        
        # Panel 2: Depth Refined Segmentation Layout
        refined_overlay = image_np.copy()
        for m_idx, mask in enumerate(masks):
            color = np.random.randint(0, 255, size=3).tolist()
            for c in range(3):
                refined_overlay[:, :, c] = np.where(mask == 1, refined_overlay[:, :, c] * 0.5 + color[c] * 0.5, refined_overlay[:, :, c])
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(refined_overlay, contours, -1, (255, 255, 255), 2)
            
        axes[1].imshow(refined_overlay)
        axes[1].set_title("Depth Refined Masks")
        axes[1].axis('off')
        
        # Panel 3: Contextual raw depth mapping panel
        if depth_map is not None:
            axes[2].imshow(depth_map, cmap='jet')
        else:
            # Fallback placeholder display if a depth capture is missing
            axes[2].text(0.5, 0.5, 'Depth Missing', ha='center', va='center', color='white')
            axes[2].imshow(np.zeros_like(image_np))
        axes[2].set_title("Raw Depth Profile Map")
        axes[2].axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(refined_dir, f"refined_{file_name}"))
        plt.close()
        
    return refined_predictions

# ==============================================================================
# SECTION 7 — TRUE COCO EVALUATION METRICS
# ==============================================================================
def calculate_manual_metrics(preds, test_dataset, iou_threshold=0.5):
    """Computes traditional Precision, Recall, and F1 index calculations."""
    coco = test_dataset.dataset.coco
    total_tp = 0
    total_fp = 0
    total_fn = 0
    
    for idx in test_dataset.indices:
        img_id = test_dataset.dataset.valid_image_ids[idx]
        ann_ids = coco.getAnnIds(imgIds=img_id)
        anns = coco.loadAnns(ann_ids)
        
        gt_masks = [coco.annToMask(ann) for ann in anns]
        pred_masks = preds[img_id]['masks']
        
        matched_preds = set()
        tp = 0
        
        for gt in gt_masks:
            match_found = False
            for p_idx, pred in enumerate(pred_masks):
                if p_idx in matched_preds:
                    continue
                inter = np.logical_and(gt, pred).sum()
                union = np.logical_or(gt, pred).sum()
                iou = inter / union if union > 0 else 0
                
                if iou >= iou_threshold:
                    tp += 1
                    matched_preds.add(p_idx)
                    match_found = True
                    break
                
        fp = len(pred_masks) - len(matched_preds)
        fn = len(gt_masks) - tp
        
        total_tp += tp
        total_fp += fp
        total_fn += fn
        
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return precision, recall, f1

def evaluate_test_set(raw_preds, refined_preds, test_dataset, output_dir):
    """
    Compiles authentic COCO segmentation metrics (AP@0.50, AP@0.75, mAP@0.50:0.95)
    using pycocotools alongside manual Precision/Recall indicators.
    """
    import pycocotools.mask as mask_utils
    print("[METRICS] Running pycocotools official COCO metric benchmarks...")
    
    coco_gt = test_dataset.dataset.coco
    summary_data = {}
    
    # Run independent evaluation passes for both the Raw and Depth Refined configurations
    for variant, predictions_dict in [("Raw_Model", raw_preds), ("Depth_Refined", refined_preds)]:
        coco_results = []
        
        for img_id, pred_data in predictions_dict.items():
            masks = pred_data['masks']
            scores = pred_data['scores']
            
            for idx in range(len(scores)):
                # Convert binary NumPy mask to Fortran-contiguous array required by pycocotools
                fortran_mask = np.asfortranarray(masks[idx].astype(np.uint8))
                rle = mask_utils.encode(fortran_mask)
                rle['counts'] = rle['counts'].decode('ascii')  # Clean byte string for JSON serialization
                
                coco_results.append({
                    "image_id": int(img_id),
                    "category_id": 1,  # Target 'glove' category id profile
                    "segmentation": rle,
                    "score": float(scores[idx])
                })
        
        # Handle edge case where no objects were predicted in the test split folder
        if len(coco_results) == 0:
            print(f"[WARN] No predictions logged for pipeline variant: {variant}. Setting indices to zero.")
            summary_data[variant] = {"AP_50": 0.0, "AP_75": 0.0, "mAP_50_95": 0.0}
            continue
            
        # Write temporary result JSON configurations to local workspace disk
        res_json_path = os.path.join(output_dir, f"temp_{variant}_results.json")
        with open(res_json_path, "w") as f:
            json.dump(coco_results, f)
            
        # Initialize official COCO evaluation objects targeting instance masks ('segm')
        coco_dt = coco_gt.loadRes(res_json_path)
        coco_eval = COCOeval(coco_gt, coco_dt, iouType='segm')
        
        # Restrict parameters to target images present inside your active test set allocation
        coco_eval.params.imgIds = list(predictions_dict.keys())
        
        # Execute official metric computations
        coco_eval.evaluate()
        coco_eval.accumulate()
        print(f"\n--- COCO Summary for {variant} ---")
        coco_eval.summarize()
        
        # Extract precise metrics out of the COCO evaluation summary array
        summary_data[variant] = {
            "mAP_50_95": round(coco_eval.stats[0], 3),
            "AP_50": round(coco_eval.stats[1], 3),
            "AP_75": round(coco_eval.stats[2], 3)
        }
        
        # Clean up temporary serialization artifacts
        if os.path.exists(res_json_path):
            os.remove(res_json_path)

    # Re-integrate manual baseline markers at a fixed IoU threshold (0.50)
    r_prec, r_rec, r_f1 = calculate_manual_metrics(raw_preds, test_dataset)
    d_prec, d_rec, d_f1 = calculate_manual_metrics(refined_preds, test_dataset)
    
    summary_data["Raw_Model"].update({"PREC": round(r_prec, 3), "REC": round(r_rec, 3), "F1": round(r_f1, 3)})
    summary_data["Depth_Refined"].update({"PREC": round(d_prec, 3), "REC": round(d_rec, 3), "F1": round(d_f1, 3)})
    
    # Display the updated Project Proposal performance comparison layout matrix
    print("\n" + "="*80)
    print(f"{'PIPELINE VARIANT':<20} | {'AP@0.50':<8} | {'AP@0.75':<8} | {'mAP[50:95]':<10} | {'PREC':<6} | {'REC':<6} | {'F1':<6}")
    print("="*80)
    for variant, metrics in summary_data.items():
        print(f"{variant:<20} | {metrics['AP_50']:<8} | {metrics['AP_75']:<8} | {metrics['mAP_50_95']:<10} | {metrics['PREC']:<6} | {metrics['REC']:<6} | {metrics['F1']:<6}")
    print("="*80)
    
    # Export permanent results summary json asset to tracking directory
    with open(os.path.join(output_dir, "evaluation_summary.json"), "w") as f:
        json.dump(summary_data, f, indent=4)
        
    return summary_data

# ==============================================================================
# SECTION 8 — MAIN ENTRY POINT
# ==============================================================================
if __name__ == '__main__':
    # Determine the directory where this script file resides to lock path contexts relative to it
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    DEFAULT_DATASET_PATH = os.path.join(SCRIPT_DIR, "dataset")

    parser = argparse.ArgumentParser(description="Industrial Glove Instance Segmentation Pipeline")
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATASET_PATH, help="Root directory path for structural asset storage")
    parser.add_argument("--output_dir", type=str, default="output_mask", help="Target path configuration for saving output files")
    args = parser.parse_args()
    
    # If a relative path is passed to output_dir, anchor it to the script directory context
    if not os.path.isabs(args.output_dir):
        args.output_dir = os.path.join(SCRIPT_DIR, args.output_dir)
        
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Initialize the base dataset
    full_dataset = GloveDataset(data_dir=args.data_dir)
    
    # Calculate dataset splits
    total_imgs = len(full_dataset)
    num_train = int(total_imgs * TRAIN_SPLIT)
    num_val = int(total_imgs * VAL_SPLIT)
    num_test = total_imgs - num_train - num_val
    
    train_set, val_set, test_set = random_split(full_dataset, [num_train, num_val, num_test])
    
    # Bind specialized transformation profiles to the datasets
    train_set.dataset.transforms = get_train_transforms
    val_set.dataset.transforms = get_val_test_transforms
    test_set.dataset.transforms = get_val_test_transforms
    
    # Initialize PyTorch DataLoaders
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, collate_fn=lambda x: tuple(zip(*x)))
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, collate_fn=lambda x: tuple(zip(*x)))
    
    # Build model configuration profiles
    model = get_model(num_classes=2) # Background (0) + Foreground Glove Class (1)
    model.to(DEVICE)
    
    # Configure optimization utilities
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    best_val_loss = float('inf')
    best_epoch = 0
    train_losses = []
    val_losses = []
    
    print("\n[START] Starting model training execution loop...")
    for epoch in range(1, NUM_EPOCHS + 1):
        avg_train_loss = train_one_epoch(model, optimizer, train_loader, DEVICE, epoch)
        avg_val_loss = evaluate(model, val_loader, DEVICE)
        
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        
        # Step optimization lr curves
        scheduler.step(avg_val_loss)
        
        print(f"Epoch {epoch} Summary -> Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        
        # Save model weights if validation loss improves
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_epoch = epoch
            checkpoint_path = os.path.join(args.output_dir, "best_maskrcnn_gloves.pth")
            torch.save(model.state_dict(), checkpoint_path)
            print(f"[SAVED] New optimal weight threshold secured at epoch {epoch}")
            
    print(f"\n[COMPLETE] Training sequence finished. Best validation loss achieved: {best_val_loss:.4f} at Epoch {best_epoch}.")
    
    # Generate and save loss tracking graphs
    plt.figure()
    plt.plot(range(1, NUM_EPOCHS + 1), train_losses, label='Train Loss')
    plt.plot(range(1, NUM_EPOCHS + 1), val_losses, label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss Value Score')
    plt.title('Mask R-CNN Localization Loss Performance Metric Curves')
    plt.legend()
    plt.savefig(os.path.join(args.output_dir, "loss_curve.png"))
    plt.close()
    
    # ==============================================================================
    # FINAL POST-TRAINING EVALUATION & REFINE MODULES
    # ==============================================================================
    checkpoint_path = os.path.join(args.output_dir, "best_maskrcnn_gloves.pth")
    
    if os.path.exists(checkpoint_path):
        print("\n[INFO] Loading best model checkpoint weights for evaluation testing...")
        model.load_state_dict(torch.load(checkpoint_path))
        
        # Run downstream processing modules exactly once
        raw_preds = run_inference(model, test_set, args.data_dir, args.output_dir)
        refined_preds = refine_with_depth(raw_preds, test_set, args.data_dir, args.output_dir)
        evaluate_test_set(raw_preds, refined_preds, test_set, args.output_dir)
        print("[SUCCESS] Full test set metrics compiled and visual graphs exported.")
    else:
        print("\n" + "!"*60)
        print("[ERROR] No valid model checkpoint file found to run evaluation.")
        print("[REASON] Every training epoch encountered 'nan' values, skipping generation.")