"""
U-Net training script for edited-area segmentation in voucher/receipt images.

Run in Windows PowerShell:
py train.py --data "D:\Internship project\dataset" --out "D:\Internship project\model" --epochs 8 --encoder resnet18 --crop 256 --batch 4 --workers 0
"""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import segmentation_models_pytorch as smp


MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
AREAS = [1, 5, 10, 25, 50, 100, 200, 400, 800]


def find_root(path):
    hits = list(Path(path).rglob("labels.csv"))
    if not hits:
        raise SystemExit(f"labels.csv not found under {path}. Check --data.")
    return hits[0].parent


def load_rows(root):
    with open(root / "labels.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    required = {
        "file",
        "label",
        "split",
        "mask_file",
        "bbox_x0_y0_x1_y1",
        "edit_type",
        "source",
    }

    missing = required - set(rows[0].keys()) if rows else required

    if missing:
        raise SystemExit(f"labels.csv is missing columns: {', '.join(sorted(missing))}")

    return rows


def pick(lo, hi, size, crop):
    if size <= crop:
        return 0

    a = max(0, hi - crop)
    b = min(lo, size - crop)

    if a > b:
        a = b = max(0, min(size - crop, (lo + hi) // 2 - crop // 2))

    return random.randint(a, b)


class Crops(torch.utils.data.Dataset):
    def __init__(self, root, rows, crop):
        self.root = root
        self.rows = rows
        self.crop = crop

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):

        row = self.rows[i]

        with Image.open(self.root / row["file"]) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0

        height, width, _ = arr.shape

        mask = np.zeros((height, width), dtype=np.float32)
        box = None

        if row["label"].strip().lower() == "edited":
            with Image.open(self.root / row["mask_file"]) as im:
                mask = (np.asarray(im.convert("L")) > 127).astype(np.float32)

            coords = row["bbox_x0_y0_x1_y1"].split()

            if len(coords) == 4:
                box = tuple(int(v) for v in coords)

        crop = self.crop

        pad_h = max(0, crop - height)
        pad_w = max(0, crop - width)

        if pad_h or pad_w:
            arr = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), constant_values=1.0)

            mask = np.pad(mask, ((0, pad_h), (0, pad_w)))

        height2, width2 = mask.shape

        if box and random.random() < 0.8:
            x = pick(box[0], box[2], width2, crop)
            y = pick(box[1], box[3], height2, crop)
        else:
            x = random.randint(0, width2 - crop)
            y = random.randint(0, height2 - crop)

        arr = arr[y : y + crop, x : x + crop]
        mask = mask[y : y + crop, x : x + crop]

        arr = (arr - MEAN) / STD

        image_tensor = torch.from_numpy(arr.transpose(2, 0, 1).copy())

        mask_tensor = torch.from_numpy(mask[None].copy())

        return image_tensor, mask_tensor


def loss_fn(logits, target):

    bce = F.binary_cross_entropy_with_logits(logits, target)

    probabilities = torch.sigmoid(logits)

    dice = 1.0 - (2.0 * (probabilities * target).sum() + 1.0) / (
        probabilities.sum() + target.sum() + 1.0
    )

    return bce + dice


@torch.no_grad()
def predict(model, image, device):

    width, height = image.size

    pad_w = (32 - width % 32) % 32
    pad_h = (32 - height % 32) % 32

    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0

    arr = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), constant_values=1.0)

    arr = (arr - MEAN) / STD

    x = torch.from_numpy(arr.transpose(2, 0, 1).copy())[None].to(device)

    with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
        probabilities = torch.sigmoid(model(x))[0, 0, :height, :width]

    return probabilities.float().cpu().numpy()


def evaluate(model, root, rows, device, threshold=0.5):

    model.eval()
    results = []

    for row in rows:
        with Image.open(root / row["file"]) as im:
            image = im.convert("RGB")

        probability_map = predict(model, image, device)
        predicted_mask = probability_map > threshold

        area = int(predicted_mask.sum())

        is_edited = row["label"].strip().lower() == "edited"
        iou = None

        if is_edited:
            with Image.open(root / row["mask_file"]) as im:
                true_mask = np.asarray(im.convert("L")) > 127

            if true_mask.shape != predicted_mask.shape:
                raise ValueError(f"Mask size does not match image: {row['file']}")

            union = np.logical_or(predicted_mask, true_mask).sum()

            intersection = np.logical_and(predicted_mask, true_mask).sum()

            iou = float(intersection / max(1, union))

        results.append(
            {
                "edited": is_edited,
                "area": area,
                "iou": iou,
                "type": row.get("edit_type", "unknown"),
                "source": row.get("source", "unknown"),
            }
        )

    return results


def image_metrics(results, min_area):

    tp = sum(r["edited"] and r["area"] >= min_area for r in results)

    fn = sum(r["edited"] and r["area"] < min_area for r in results)

    fp = sum((not r["edited"]) and r["area"] >= min_area for r in results)

    tn = sum((not r["edited"]) and r["area"] < min_area for r in results)

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)

    f1 = 2 * precision * recall / max(1e-9, precision + recall)

    accuracy = (tp + tn) / max(1, len(results))

    return {
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
    }


def best_area(results):

    return max(AREAS, key=lambda area: image_metrics(results, area)["f1"])


def mean_iou(results):

    values = [r["iou"] for r in results if r["iou"] is not None]

    return float(np.mean(values)) if values else 0.0


def image_auc(results):

    from sklearn.metrics import roc_auc_score

    labels = [int(r["edited"]) for r in results]
    scores = [r["area"] for r in results]

    if len(set(labels)) < 2:
        return 0.5

    return float(roc_auc_score(labels, scores))


def report(results, min_area, title):

    metrics = image_metrics(results, min_area)

    lines = [
        f"=== {title} ===",
        f"Images: {len(results)}",
        f"Edited if predicted area is at least {min_area} pixels",
        f"Accuracy: {metrics['accuracy'] * 100:.1f}%",
        f"Precision: {metrics['precision'] * 100:.1f}%",
        f"Recall: {metrics['recall'] * 100:.1f}%",
        f"F1: {metrics['f1'] * 100:.1f}%",
        f"AUC: {image_auc(results):.3f}",
        f"Edited images detected: {metrics['tp']} of {metrics['tp'] + metrics['fn']}",
        f"Original images wrongly flagged: {metrics['fp']} of {metrics['fp'] + metrics['tn']}",
        f"Mean edited-region IoU: {mean_iou(results):.3f}",
    ]

    for key, label in (("source", "source"), ("type", "edit type")):
        lines.append(f"Edited images detected by {label}:")

        values = sorted({r[key] for r in results if r["edited"]})

        for value in values:
            group = [r for r in results if r["edited"] and r[key] == value]

            caught = sum(r["area"] >= min_area for r in group)

            lines.append(f"  {value}: {caught} of {len(group)}")

    originals = [r for r in results if not r["edited"]]

    for value in sorted({r["source"] for r in originals}):
        group = [r for r in originals if r["source"] == value]

        flagged = sum(r["area"] >= min_area for r in group)

        lines.append(f"Originals wrongly flagged, {value}: {flagged} of {len(group)}")

    return "\n".join(lines)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)

    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--crop", type=int, default=256)

    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--encoder", default="resnet18")
    parser.add_argument("--weights", default="imagenet")

    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    root = find_root(args.data)
    output = Path(args.out)

    output.mkdir(parents=True, exist_ok=True)

    rows = load_rows(root)

    splits = {
        name: [r for r in rows if r["split"].strip().lower() == name]
        for name in ("train", "val", "test")
    }

    if args.limit > 0:
        splits = {name: values[: args.limit] for name, values in splits.items()}

    print({name: len(values) for name, values in splits.items()}, "images per split")

    if not splits["train"] or not splits["val"] or not splits["test"]:
        raise SystemExit("One split is empty. Check the 'split' column in labels.csv.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Training on:", device)

    if device.type == "cpu":
        print("WARNING: No CUDA GPU detected. Training on CPU may be slow.")

    model = smp.Unet(
        args.encoder,
        encoder_weights=(None if args.weights.lower() == "none" else args.weights),
        in_channels=3,
        classes=1,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    loader = torch.utils.data.DataLoader(
        Crops(root, splits["train"], args.crop),
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        drop_last=(len(splits["train"]) > args.batch),
        pin_memory=(device.type == "cuda"),
    )

    best_auc = -1.0
    best_min_area = 25
    training_log = []

    for epoch in range(1, args.epochs + 1):
        model.train()

        start_time = time.time()
        total_loss = 0.0

        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type=device.type, enabled=(device.type == "cuda")
            ):
                loss = loss_fn(model(images), masks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()

        scheduler.step()

        validation_results = evaluate(model, root, splits["val"], device)

        min_area = best_area(validation_results)

        val_f1 = image_metrics(validation_results, min_area)["f1"]

        val_auc = image_auc(validation_results)

        average_loss = total_loss / max(1, len(loader))

        training_log.append(
            {
                "epoch": epoch,
                "loss": average_loss,
                "val_auc": val_auc,
                "val_f1": val_f1,
                "val_iou": mean_iou(validation_results),
            }
        )

        mark = ""

        # IMPORTANT: Best model is selected using AUC, not F1.
        if val_auc > best_auc:
            best_auc = val_auc
            best_min_area = min_area

            torch.save(model.state_dict(), output / "best.pt")

            mark = "  <-- best AUC; model saved"

        elapsed = time.time() - start_time

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"loss {average_loss:.4f} | "
            f"val AUC {val_auc:.3f} | "
            f"val F1 {val_f1 * 100:.1f}% | "
            f"val IoU {mean_iou(validation_results):.3f} | "
            f"{elapsed:.0f}s{mark}",
            flush=True,
        )

    if not (output / "best.pt").exists():
        raise SystemExit("Training did not save a model. Check the errors above.")

    model.load_state_dict(torch.load(output / "best.pt", map_location=device))

    validation_results = evaluate(model, root, splits["val"], device)

    test_results = evaluate(model, root, splits["test"], device)

    report_text = (
        report(validation_results, best_min_area, "VALIDATION RESULTS")
        + "\n\n"
        + report(test_results, best_min_area, "TEST RESULTS (held-out data)")
    )

    (output / "report.txt").write_text(report_text, encoding="utf-8")

    config = {
        "encoder": args.encoder,
        "threshold": 0.5,
        "min_area": best_min_area,
        "best_validation_auc": best_auc,
        "log": training_log,
    }

    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    print("\n" + report_text)

    print(f"\nSaved to {output}: best.pt, config.json, report.txt")


if __name__ == "__main__":
    main()
