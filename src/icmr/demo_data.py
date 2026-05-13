from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from PIL import Image, ImageDraw


EXAMPLES = [
    {
        "crop_label": "corn",
        "status_label": "healthy",
        "cause_label": "none",
        "question": "Is this crop healthy?",
    },
    {
        "crop_label": "corn",
        "status_label": "diseased",
        "cause_label": "northern_leaf_blight",
        "question": "What condition is visible on this crop?",
    },
    {
        "crop_label": "cotton",
        "status_label": "insect_damage",
        "cause_label": "bollworm",
        "question": "What explains the observed crop symptoms?",
    },
    {
        "crop_label": "rice",
        "status_label": "healthy",
        "cause_label": "none",
        "question": "Is this crop healthy?",
    },
    {
        "crop_label": "tomato",
        "status_label": "diseased",
        "cause_label": "leaf_spot",
        "question": "Which abnormality best matches the visible symptoms?",
    },
]

BASE_COLORS = {
    "corn": (90, 165, 70),
    "cotton": (80, 150, 90),
    "rice": (70, 160, 85),
    "tomato": (65, 145, 75),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a tiny synthetic demo dataset for the I-CMR starter.")
    parser.add_argument("--output-dir", default="data/demo")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--train-samples", type=int, default=24)
    parser.add_argument("--val-samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    output_dir = Path(args.output_dir)
    image_dir = output_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    train_rows = generate_split_rows(image_dir, args.train_samples, args.image_size, rng, split="train")
    val_rows = generate_split_rows(image_dir, args.val_samples, args.image_size, rng, split="val")

    write_manifest(output_dir / "train.csv", train_rows)
    write_manifest(output_dir / "val.csv", val_rows)

    print(f"Created demo dataset in {output_dir}")
    print(f"Train manifest: {output_dir / 'train.csv'}")
    print(f"Validation manifest: {output_dir / 'val.csv'}")


def generate_split_rows(
    image_dir: Path,
    count: int,
    image_size: int,
    rng: random.Random,
    split: str,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for index in range(count):
        example = EXAMPLES[index % len(EXAMPLES)]
        filename = f"{split}_{index:03d}_{example['crop_label']}_{example['status_label']}.png"
        image_path = image_dir / filename
        render_synthetic_crop(image_path, example, image_size, rng)
        rows.append(
            {
                "image_path": f"images/{filename}",
                "question": example["question"],
                "crop_label": example["crop_label"],
                "status_label": example["status_label"],
                "cause_label": example["cause_label"],
                "rationale": build_rationale(example),
            }
        )
    return rows


def render_synthetic_crop(image_path: Path, example: dict[str, str], image_size: int, rng: random.Random) -> None:
    background = (240, 245, 235)
    image = Image.new("RGB", (image_size, image_size), background)
    draw = ImageDraw.Draw(image)

    leaf_color = BASE_COLORS[example["crop_label"]]
    draw.rounded_rectangle(
        [(36, 22), (image_size - 36, image_size - 22)],
        radius=28,
        fill=leaf_color,
        outline=(35, 90, 35),
        width=3,
    )
    draw.line([(image_size // 2, 28), (image_size // 2, image_size - 28)], fill=(220, 245, 210), width=4)

    status = example["status_label"]
    if status == "diseased":
        for _ in range(7):
            x = rng.randint(52, image_size - 88)
            y = rng.randint(42, image_size - 74)
            w = rng.randint(24, 40)
            h = rng.randint(10, 18)
            draw.ellipse([(x, y), (x + w, y + h)], fill=(125, 78, 42), outline=(80, 40, 20))
            draw.ellipse([(x + 4, y + 2), (x + w - 4, y + h - 2)], outline=(230, 190, 120), width=1)
    elif status == "insect_damage":
        for _ in range(6):
            x = rng.randint(50, image_size - 50)
            y = rng.randint(44, image_size - 44)
            r = rng.randint(7, 13)
            draw.ellipse([(x - r, y - r), (x + r, y + r)], fill=background, outline=(90, 60, 35))
        draw.ellipse([(image_size - 82, 28), (image_size - 48, 58)], fill=(60, 50, 40), outline=(20, 20, 20))
    else:
        for offset in range(55, image_size - 55, 24):
            draw.line([(offset, 44), (offset, image_size - 44)], fill=(110, 185, 100), width=1)

    image.save(image_path)


def build_rationale(example: dict[str, str]) -> str:
    if example["status_label"] == "healthy":
        return f"The {example['crop_label']} sample appears healthy with no clear visual signs of damage."
    if example["status_label"] == "insect_damage":
        return f"Irregular holes and feeding marks suggest insect damage caused by {example['cause_label']}."
    return f"Visible lesions and discoloration are consistent with {example['cause_label']} on {example['crop_label']}."


def write_manifest(csv_path: Path, rows: list[dict[str, str]]) -> None:
    fieldnames = ["image_path", "question", "crop_label", "status_label", "cause_label", "rationale"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
