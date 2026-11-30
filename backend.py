import sys
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
import segmentation_models_pytorch as smp

from PIL import Image, ExifTags

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import predict as predictor
import analyze as metadata_analyzer


# Load configurations
with open(ROOT / "model_v2" / "config.json") as f:
    unet_config = json.load(f)

with open(ROOT / "random_forest_config.json") as f:
    rf_config = json.load(f)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RF_THRESHOLD = float(rf_config["threshold"])


# Load U-Net
unet = smp.Unet(
    encoder_name=unet_config["encoder"], encoder_weights=None, in_channels=3, classes=1
)

checkpoint = torch.load(ROOT / "model_v2" / "best.pt", map_location=DEVICE)

if "state_dict" in checkpoint:
    checkpoint = checkpoint["state_dict"]
elif "model_state_dict" in checkpoint:
    checkpoint = checkpoint["model_state_dict"]

unet.load_state_dict(checkpoint)
unet.to(DEVICE)
unet.eval()


# Load Random Forest
random_forest = joblib.load(ROOT / "random_forest_model.pkl")

feature_columns = pd.read_csv(ROOT / "random_forest_features.csv").iloc[:, 0].tolist()


# Extract metadata using the SAME rules as training
def extract_metadata(image_path):

    with Image.open(image_path) as img:
        exif = img.getexif()

        tags = {ExifTags.TAGS.get(tag, tag): value for tag, value in exif.items()}

        info = img.info

        software = tags.get("Software") or info.get("Software")

        camera_make = tags.get("Make")
        camera_model = tags.get("Model")

        date_time = tags.get("DateTime") or tags.get("DateTimeOriginal")

        gps = tags.get("GPSInfo")

        metadata_count = len(tags) + len(info)

        features = {
            "has_exif": int(len(tags) > 0),
            "has_software": int(bool(software)),
            "has_camera_make": int(bool(camera_make)),
            "has_camera_model": int(bool(camera_model)),
            "has_datetime": int(bool(date_time)),
            "has_gps": int(bool(gps)),
            "metadata_count": metadata_count,
            "metadata_missing": int(metadata_count == 0),
            "is_png": int(img.format == "PNG"),
            "is_jpeg": int(img.format == "JPEG"),
            "file_size_bytes": Path(image_path).stat().st_size,
            "image_width": img.width,
            "image_height": img.height,
        }

        findings = []

        if software:
            findings.append(f"Software information found: {software}")

        if not tags and not info.get("Software"):
            findings.append("No metadata found. This is a clue, not proof of editing.")

        if date_time:
            findings.append(f"Date/time information: {date_time}")

        if camera_make or camera_model:
            findings.append("Camera information is available.")

        if not findings:
            findings.append("No obvious metadata clues found.")

        return features, findings


# Extract the 12 visual features
def extract_visual_features(image, probabilities):

    width, height = image.size

    binary_mask = (probabilities > 0.5).astype(np.uint8)

    predicted_pixels = int(binary_mask.sum())
    total_pixels = width * height

    edited_area_percentage = (predicted_pixels / total_pixels) * 100

    _, _, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)

    region_areas = stats[1:, cv2.CC_STAT_AREA]

    region_count = len(region_areas)

    largest_region = int(region_areas.max()) if region_count > 0 else 0

    features = {
        "image_width": width,
        "image_height": height,
        "total_pixels": total_pixels,
        "predicted_pixels": predicted_pixels,
        "edited_area_percentage": edited_area_percentage,
        "mean_probability": float(np.mean(probabilities)),
        "max_probability": float(np.max(probabilities)),
        "std_probability": float(np.std(probabilities)),
        "region_count": region_count,
        "largest_region_pixels": largest_region,
        "regions_over_100_pixels": int(np.sum(region_areas > 100)),
        "regions_over_500_pixels": int(np.sum(region_areas > 500)),
    }

    return features, binary_mask


# Main document analysis function
def analyze_document(image_path):

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    image = Image.open(image_path).convert("RGB")

    # U-Net prediction
    probabilities = predictor.predict(unet, image, DEVICE)

    # Extract features
    visual, mask = extract_visual_features(image, probabilities)

    metadata, findings = extract_metadata(image_path)

    # Reproduce the exact column names from training merge
    combined = {}

    for key, value in visual.items():
        if key in ("image_width", "image_height"):
            combined[key + "_x"] = value
        else:
            combined[key] = value

    for key, value in metadata.items():
        if key in ("image_width", "image_height"):
            combined[key + "_y"] = value
        else:
            combined[key] = value

    # Check all expected Random Forest features exist
    missing = [col for col in feature_columns if col not in combined]

    if missing:
        raise ValueError(f"Missing Random Forest features: {missing}")

    feature_data = pd.DataFrame(
        [[combined[col] for col in feature_columns]], columns=feature_columns
    )

    # Final Random Forest prediction
    edited_probability = float(random_forest.predict_proba(feature_data)[0][1])

    is_edited = edited_probability >= RF_THRESHOLD

    classification = "Edited" if is_edited else "Original"

    # Highlight suspicious regions in red
    original = np.asarray(image).copy()
    highlighted = original.copy()

    highlighted[mask == 1] = (
        0.5 * highlighted[mask == 1] + 0.5 * np.array([255, 0, 0])
    ).astype(np.uint8)

    return {
        "classification": classification,
        "edited_probability": edited_probability,
        "confidence": max(edited_probability, 1 - edited_probability),
        "threshold": RF_THRESHOLD,
        "visual_features": visual,
        "metadata_features": metadata,
        "metadata_findings": findings,
        "suspicious_pixels": int(mask.sum()),
        "suspicious_area_percentage": visual["edited_area_percentage"],
        "probability_map": probabilities,
        "mask": Image.fromarray(mask * 255),
        "highlighted_image": Image.fromarray(highlighted),
    }


# Unified file analysis
def analyze_file(file_path):

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    ext = file_path.suffix.lower()

    image_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")

    if ext in image_extensions:
        metadata_result = metadata_analyzer.analyze_image(file_path)
        ai_result = analyze_document(file_path)

        return {
            "file_name": file_path.name,
            "file_type": "IMAGE",
            "metadata_analysis": metadata_result,
            "ai_analysis": ai_result,
        }

    elif ext == ".pdf":
        result = metadata_analyzer.analyze_pdf(file_path)

    elif ext == ".docx":
        result = metadata_analyzer.analyze_docx(file_path)

    elif ext == ".doc":
        result = metadata_analyzer.analyze_doc(file_path)

    else:
        raise ValueError(f"Unsupported file type: {ext}")

    return {
        "file_name": file_path.name,
        "file_type": ext[1:].upper(),
        "metadata_analysis": result,
    }


print("Backend loaded successfully.")
print("Device:", DEVICE)
print("Random Forest threshold:", RF_THRESHOLD)
print("Number of features:", len(feature_columns))
