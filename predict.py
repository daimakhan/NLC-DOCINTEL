
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import segmentation_models_pytorch as smp
from PIL import Image, ImageDraw

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def predict(model, image, device):
    width, height = image.size

    pad_w = (32 - width % 32) % 32
    pad_h = (32 - height % 32) % 32

    arr = np.asarray(
        image.convert("RGB"), dtype=np.float32
    ) / 255.0

    arr = np.pad(
        arr,
        ((0, pad_h), (0, pad_w), (0, 0)),
        constant_values=1.0
    )

    arr = (arr - MEAN) / STD

    x = torch.from_numpy(
        arr.transpose(2, 0, 1).copy()
    )[None].to(device)

    with torch.no_grad():
        with torch.amp.autocast(
            device_type=device.type,
            enabled=(device.type == "cuda")
        ):
            probabilities = torch.sigmoid(model(x))[0, 0, :height, :width]

    return probabilities.float().cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--model_dir", default="model_test")
    parser.add_argument("--output", default="prediction_results")

    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent
    model_dir = project_dir / args.model_dir
    output_dir = project_dir / args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = model_dir / "best.pt"
    config_path = model_dir / "config.json"

    if not checkpoint.exists():
        raise FileNotFoundError(f"Model not found: {checkpoint}")

    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    encoder = config.get("encoder", "resnet18")
    threshold = float(config.get("threshold", 0.5))
    min_area = int(config.get("min_area", 1))

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Loading model on:", device)

    model = smp.Unet(
        encoder,
        encoder_weights=None,
        in_channels=3,
        classes=1
    ).to(device)

    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state)
    model.eval()

    image_path = Path(args.image)

    if not image_path.exists():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    image = Image.open(image_path).convert("RGB")

    probability_map = predict(model, image, device)
    mask = probability_map > threshold

    edited_pixels = int(mask.sum())
    total_pixels = mask.size
    percentage = edited_pixels / max(1, total_pixels) * 100

    result = "POTENTIALLY EDITED" if edited_pixels >= min_area else "NO SIGNIFICANT EDITED AREA DETECTED"

    mask_image = Image.fromarray(
        (mask * 255).astype(np.uint8)
    )

    original = image.convert("RGBA")
    overlay = Image.new("RGBA", image.size, (255, 0, 0, 0))
    overlay_array = np.array(overlay)
    overlay_array[mask] = [255, 0, 0, 110]
    overlay = Image.fromarray(overlay_array)

    highlighted = Image.alpha_composite(original, overlay).convert("RGB")

    stem = image_path.stem

    mask_path = output_dir / f"{stem}_mask.png"
    overlay_path = output_dir / f"{stem}_highlighted.png"
    report_path = output_dir / f"{stem}_report.txt"

    mask_image.save(mask_path)
    highlighted.save(overlay_path)

    report = (
        f"Image: {image_path.name}\n"
        f"Result: {result}\n"
        f"Threshold: {threshold}\n"
        f"Minimum area: {min_area} pixels\n"
        f"Potentially edited pixels: {edited_pixels}\n"
        f"Total pixels: {total_pixels}\n"
        f"Potentially edited area: {percentage:.4f}%\n"
        f"Average model probability: {probability_map.mean():.6f}\n"
        "\nNote: This is an AI prediction, not proof of document manipulation.\n"
    )

    report_path.write_text(report, encoding="utf-8")

    print("\nPREDICTION COMPLETE")
    print(report)
    print("Highlighted image:", overlay_path)
    print("Mask image:", mask_path)
    print("Report:", report_path)


if __name__ == "__main__":
    main()
