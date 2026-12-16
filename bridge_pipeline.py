import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
import torch
import torch.nn.functional as F
import timm
from PIL import Image
from rfdetr import RFDETRSegMedium
from torchvision import transforms

from main import VIT_ARCH

CLASSES = ["benign", "early", "pre", "pro"]
PROJECT_ROOT = Path(__file__).resolve().parent
RFDETR_WEIGHTS = PROJECT_ROOT / "models" / "rfdetr_best_ema.pth"
VIT_WEIGHTS = PROJECT_ROOT / "models" / "best_model_vit_phase2.pth"
OUTPUT_DIR = PROJECT_ROOT / "working-outputs"

# 1. Ensure global device variable is set
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_rfdetr(weights=RFDETR_WEIGHTS):
    model = RFDETRSegMedium(pretrain_weights=str(weights))
    # 2. Explicitly push the RF-DETR model to the GPU
    if hasattr(model, 'to'):
        model = model.to(DEVICE)
    return model


def load_vit(weights=VIT_WEIGHTS):
    """Load the ViT classification model, handling both raw state dicts and training checkpoints."""
    model = timm.create_model(VIT_ARCH, pretrained=False, num_classes=len(CLASSES))
    checkpoint = torch.load(str(weights), map_location=DEVICE)
    
    # Unpack model weights if saved as a full training checkpoint dictionary
    if isinstance(checkpoint, dict) and "model_state" in checkpoint:
        state_dict = checkpoint["model_state"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint
        
    model.load_state_dict(state_dict)
    # ViT is correctly being pushed to GPU here
    model.to(DEVICE)
    model.eval()
    return model


def build_vit_preprocess():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def classify_image(vit_model, preprocess, image):
    # Image tensor is correctly pushed to GPU here
    tensor = preprocess(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = vit_model(tensor)
        probabilities = F.softmax(logits, dim=1)[0].cpu().numpy()

    predicted_idx = int(np.argmax(probabilities))
    return {
        "predicted_class": CLASSES[predicted_idx],
        "confidence": round(float(probabilities[predicted_idx]), 4),
        "probabilities": {CLASSES[i]: round(float(probabilities[i]), 4) for i in range(len(CLASSES))},
    }


def extract_rfdetr_sv_morphology(detections, class_names):
    stats = []
    overlaps = []
    valid_indices = []

    if detections.mask is None or len(detections.mask) == 0:
        return stats, overlaps

    masks_binary = detections.mask
    num_masks = len(masks_binary)

    for idx in range(num_masks):
        cls_id = int(detections.class_id[idx])
        conf = float(detections.confidence[idx])
        cls_name = class_names[cls_id]

        mask_uint8 = (masks_binary[idx] * 255).astype(np.uint8)
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, closed=True)
        circularity = (4 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0.0

        stats.append({
            "cell_id": idx + 1,
            "class": cls_name.upper(),
            "confidence": round(conf, 4),
            "area_px": round(area, 2),
            "perimeter_px": round(perimeter, 2),
            "circularity": round(circularity, 4),
        })
        valid_indices.append(idx)

    for a in range(len(valid_indices)):
        i = valid_indices[a]
        for b in range(a + 1, len(valid_indices)):
            j = valid_indices[b]
            intersection = np.logical_and(masks_binary[i], masks_binary[j]).sum()
            if intersection > 0:
                union = np.logical_or(masks_binary[i], masks_binary[j]).sum()
                iou = intersection / union
                overlaps.append({
                    "cell_pair": (stats[a]["cell_id"], stats[b]["cell_id"]),
                    "classes": (stats[a]["class"], stats[b]["class"]),
                    "overlap_pixels": int(intersection),
                    "pairwise_iou": round(float(iou), 4),
                })

    return stats, overlaps


def render_segmentation(image_np, detections):
    labels = [
        f"{CLASSES[int(class_id)]} {confidence:.2f}"
        for class_id, confidence in zip(detections.class_id, detections.confidence)
    ]
    annotated = image_np.copy()
    if detections.mask is not None and len(detections.mask) > 0:
        annotated = sv.MaskAnnotator(opacity=0.5).annotate(scene=annotated, detections=detections)
    annotated = sv.BoxAnnotator().annotate(scene=annotated, detections=detections)
    annotated = sv.LabelAnnotator(text_position=sv.Position.TOP_CENTER).annotate(
        scene=annotated, detections=detections, labels=labels
    )
    return annotated


def process_image(image_path, rfdetr_model, vit_model, preprocess, threshold, segmented_output_path):
    image_path = Path(image_path)
    image_pil = Image.open(image_path).convert("RGB")
    image_np = np.array(image_pil)

    # 3. Ensure RF-DETR predictions handle the device seamlessly
    detections = rfdetr_model.predict(image_pil, threshold=threshold)
    stats, overlaps = extract_rfdetr_sv_morphology(detections, CLASSES)

    cells = []
    for stat in stats:
        idx = stat["cell_id"] - 1
        cells.append({
            "cell_id": stat["cell_id"],
            "bbox_xyxy": [int(v) for v in detections.xyxy[idx]],
            "rfdetr_segmentation": {
                "class": stat["class"],
                "confidence": stat["confidence"],
            },
            "morphometrics": {
                "area_px": stat["area_px"],
                "perimeter_px": stat["perimeter_px"],
                "circularity": stat["circularity"],
            },
        })

    annotated = render_segmentation(image_np, detections)
    segmented_output_path = Path(segmented_output_path)
    segmented_output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(annotated).save(segmented_output_path)

    vit_result = classify_image(vit_model, preprocess, image_pil)

    return {
        "image_path": str(image_path),
        "image_width": int(image_np.shape[1]),
        "image_height": int(image_np.shape[0]),
        "segmentation_model": RFDETR_WEIGHTS.name,
        "classification_model": VIT_WEIGHTS.name,
        "threshold": threshold,
        "rfdetr": {
            "total_cells": len(cells),
            "overlapping_pairs_count": len(overlaps),
            "segmented_image_path": str(segmented_output_path),
            "cells": cells,
            "overlaps": overlaps,
        },
        "vit": vit_result,
    }


def main():
    parser = argparse.ArgumentParser(description="Two-stage pipeline: RF-DETR morphology + original-image ViT classification")
    parser.add_argument("--image", required=True, help="Path to a raw blood smear image")
    parser.add_argument("--output", default=None, help="Path to output JSON (default: working-outputs/<stem>_pipeline.json)")
    parser.add_argument("--segmented-output", default=None, help="Path to segmentation overlay PNG (default: working-outputs/<stem>_segmented.png)")
    parser.add_argument("--threshold", type=float, default=0.25, help="RF-DETR confidence threshold")
    args = parser.parse_args()

    # 4. Print active hardware device for immediate confirmation
    print(f"--- ALL-ViT Pipeline Initializing on: {DEVICE.type.upper()} ---")

    print("Loading RF-DETR segmentation model...")
    rfdetr_model = load_rfdetr()
    print("Loading ViT classification model...")
    vit_model = load_vit()
    preprocess = build_vit_preprocess()

    stem = Path(args.image).stem
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = OUTPUT_DIR / f"{stem}_pipeline.json"

    if args.segmented_output:
        segmented_output_path = Path(args.segmented_output)
    else:
        segmented_output_path = OUTPUT_DIR / f"{stem}_segmented.png"

    result = process_image(
        args.image, rfdetr_model, vit_model, preprocess,
        args.threshold, segmented_output_path,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)

    print(f"RF-DETR: {result['rfdetr']['total_cells']} cells ({result['rfdetr']['overlapping_pairs_count']} overlapping pairs).")
    print(f"ViT (on original image): {result['vit']['predicted_class'].upper()} ({result['vit']['confidence']:.2%}).")
    print(f"JSON written to: {output_path}")
    print(f"Segmented overlay written to: {segmented_output_path}")


if __name__ == "__main__":
    main()