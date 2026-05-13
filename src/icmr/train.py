from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from icmr.data import CropHealthDataset, build_assets_from_csv
from icmr.model import ICMRModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the I-CMR starter model.")
    parser.add_argument("--train-csv", required=True, help="Path to training CSV manifest.")
    parser.add_argument("--val-csv", help="Path to validation CSV manifest.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--max-question-length", type=int, default=32)
    parser.add_argument("--checkpoint", default="artifacts/icmr_checkpoint.pt")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--pretrained-backbone", action="store_true")
    return parser.parse_args()


def train_one_epoch(model: ICMRModel, loader: DataLoader, optimizer: AdamW, device: str) -> float:
    model.train()
    criterion = nn.CrossEntropyLoss()
    running_loss = 0.0

    for batch in loader:
        images = batch["image"].to(device)
        question_ids = batch["question_ids"].to(device)
        crop_targets = batch["crop_label"].to(device)
        status_targets = batch["status_label"].to(device)
        cause_targets = batch["cause_label"].to(device)

        outputs = model(images, question_ids)
        loss = (
            criterion(outputs.crop_logits, crop_targets)
            + criterion(outputs.status_logits, status_targets)
            + criterion(outputs.cause_logits, cause_targets)
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    return running_loss / max(len(loader), 1)


@torch.no_grad()
def evaluate(model: ICMRModel, loader: DataLoader, device: str) -> dict[str, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = {"crop": 0, "status": 0, "cause": 0}
    total = 0

    for batch in loader:
        images = batch["image"].to(device)
        question_ids = batch["question_ids"].to(device)
        crop_targets = batch["crop_label"].to(device)
        status_targets = batch["status_label"].to(device)
        cause_targets = batch["cause_label"].to(device)

        outputs = model(images, question_ids)
        total_loss += (
            criterion(outputs.crop_logits, crop_targets)
            + criterion(outputs.status_logits, status_targets)
            + criterion(outputs.cause_logits, cause_targets)
        ).item()

        correct["crop"] += (outputs.crop_logits.argmax(dim=1) == crop_targets).sum().item()
        correct["status"] += (outputs.status_logits.argmax(dim=1) == status_targets).sum().item()
        correct["cause"] += (outputs.cause_logits.argmax(dim=1) == cause_targets).sum().item()
        total += images.size(0)

    return {
        "loss": total_loss / max(len(loader), 1),
        "crop_accuracy": correct["crop"] / max(total, 1),
        "status_accuracy": correct["status"] / max(total, 1),
        "cause_accuracy": correct["cause"] / max(total, 1),
    }


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    vocabulary, label_encoders = build_assets_from_csv(args.train_csv)

    train_dataset = CropHealthDataset(
        csv_path=args.train_csv,
        vocabulary=vocabulary,
        label_encoders=label_encoders,
        image_size=args.image_size,
        max_question_length=args.max_question_length,
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)

    val_loader = None
    if args.val_csv:
        val_dataset = CropHealthDataset(
            csv_path=args.val_csv,
            vocabulary=vocabulary,
            label_encoders=label_encoders,
            image_size=args.image_size,
            max_question_length=args.max_question_length,
        )
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = ICMRModel(
        vocab_size=len(vocabulary),
        num_crop_classes=len(label_encoders.crop_to_index),
        num_status_classes=len(label_encoders.status_to_index),
        num_cause_classes=len(label_encoders.cause_to_index),
        pretrained_backbone=args.pretrained_backbone,
    ).to(args.device)

    optimizer = AdamW(model.parameters(), lr=args.lr)
    history: list[dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, args.device)
        epoch_metrics: dict[str, float] = {"epoch": float(epoch), "train_loss": train_loss}

        if val_loader is not None:
            epoch_metrics.update(evaluate(model, val_loader, args.device))

        history.append(epoch_metrics)
        print(json.dumps(epoch_metrics))

    torch.save(
        {
            "model_state": model.state_dict(),
            "vocabulary": vocabulary.to_dict(),
            "labels": label_encoders.to_dict(),
            "config": {
                "vocab_size": len(vocabulary),
                "num_crop_classes": len(label_encoders.crop_to_index),
                "num_status_classes": len(label_encoders.status_to_index),
                "num_cause_classes": len(label_encoders.cause_to_index),
                "image_size": args.image_size,
                "max_question_length": args.max_question_length,
                "pretrained_backbone": args.pretrained_backbone,
            },
            "history": history,
        },
        checkpoint_path,
    )
    print(f"Saved checkpoint to {checkpoint_path}")


if __name__ == "__main__":
    main()
