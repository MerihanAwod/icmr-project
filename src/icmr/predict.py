from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from icmr.data import LabelEncoders, Vocabulary, default_image_transform
from icmr.model import ICMRModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with the I-CMR starter model.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--output-dir", default="artifacts/predictions")
    parser.add_argument("--max-question-length", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def load_model(checkpoint_path: str | Path, device: str) -> tuple[ICMRModel, Vocabulary, LabelEncoders]:
    payload = torch.load(checkpoint_path, map_location=device)
    vocabulary = Vocabulary.from_dict(payload["vocabulary"])
    label_encoders = LabelEncoders.from_dict(payload["labels"])
    config = payload["config"]

    model = ICMRModel(
        vocab_size=config["vocab_size"],
        num_crop_classes=config["num_crop_classes"],
        num_status_classes=config["num_status_classes"],
        num_cause_classes=config["num_cause_classes"],
        pretrained_backbone=False,
    ).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, vocabulary, label_encoders


@torch.no_grad()
def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model, vocabulary, label_encoders = load_model(args.checkpoint, args.device)
    checkpoint_payload = torch.load(args.checkpoint, map_location=args.device)
    config = checkpoint_payload["config"]
    image_size = int(config.get("image_size", 224))
    max_question_length = int(args.max_question_length or config.get("max_question_length", 32))
    transform = default_image_transform(image_size=image_size)

    image = Image.open(args.image).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(args.device)
    token_ids = torch.tensor(
        [vocabulary.encode(args.question, max_length=max_question_length)],
        dtype=torch.long,
        device=args.device,
    )

    outputs = model(image_tensor, token_ids)

    crop_idx = int(outputs.crop_logits.argmax(dim=1).item())
    status_idx = int(outputs.status_logits.argmax(dim=1).item())
    cause_idx = int(outputs.cause_logits.argmax(dim=1).item())

    crop_label = label_encoders.index_to_crop[crop_idx]
    status_label = label_encoders.index_to_status[status_idx]
    cause_label = label_encoders.index_to_cause[cause_idx]

    rationale = model.generate_rationale(crop_label, status_label, cause_label, args.question)
    heatmap_path = output_dir / f"{Path(args.image).stem}_heatmap.png"
    save_heatmap(image, outputs.attention_map[0].cpu(), heatmap_path)

    print(f"crop: {crop_label}")
    print(f"status: {status_label}")
    print(f"cause: {cause_label}")
    print(f"rationale: {rationale}")
    print(f"heatmap: {heatmap_path}")


def save_heatmap(image: Image.Image, attention_map: torch.Tensor, output_path: Path) -> None:
    normalized = attention_map - attention_map.min()
    normalized = normalized / (normalized.max().clamp(min=1e-6))
    heat = (normalized.numpy() * 255).astype(np.uint8)
    heatmap = Image.fromarray(heat).resize(image.size).convert("L")

    red_overlay = Image.new("RGBA", image.size, (255, 0, 0, 0))
    overlay_alpha = heatmap.point(lambda p: int(p * 0.45))
    red_overlay.putalpha(overlay_alpha)

    base = image.convert("RGBA")
    blended = Image.alpha_composite(base, red_overlay)
    blended.save(output_path)


if __name__ == "__main__":
    main()
