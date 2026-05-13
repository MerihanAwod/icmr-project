from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


SPECIAL_TOKENS = ["<pad>", "<unk>"]


@dataclass
class LabelEncoders:
    crop_to_index: dict[str, int]
    status_to_index: dict[str, int]
    cause_to_index: dict[str, int]

    @property
    def index_to_crop(self) -> dict[int, str]:
        return {v: k for k, v in self.crop_to_index.items()}

    @property
    def index_to_status(self) -> dict[int, str]:
        return {v: k for k, v in self.status_to_index.items()}

    @property
    def index_to_cause(self) -> dict[int, str]:
        return {v: k for k, v in self.cause_to_index.items()}

    def to_dict(self) -> dict[str, dict[str, int]]:
        return {
            "crop_to_index": self.crop_to_index,
            "status_to_index": self.status_to_index,
            "cause_to_index": self.cause_to_index,
        }

    @classmethod
    def from_dataframe(cls, frame: pd.DataFrame) -> "LabelEncoders":
        return cls(
            crop_to_index=_build_label_index(frame["crop_label"]),
            status_to_index=_build_label_index(frame["status_label"]),
            cause_to_index=_build_label_index(frame["cause_label"]),
        )

    @classmethod
    def from_dict(cls, data: dict[str, dict[str, int]]) -> "LabelEncoders":
        return cls(**data)


class Vocabulary:
    def __init__(self, token_to_index: dict[str, int]):
        self.token_to_index = token_to_index
        self.index_to_token = {v: k for k, v in token_to_index.items()}
        self.pad_index = token_to_index["<pad>"]
        self.unk_index = token_to_index["<unk>"]

    def encode(self, text: str, max_length: int) -> list[int]:
        tokens = _tokenize(text)
        ids = [self.token_to_index.get(token, self.unk_index) for token in tokens[:max_length]]
        if len(ids) < max_length:
            ids.extend([self.pad_index] * (max_length - len(ids)))
        return ids

    def to_dict(self) -> dict[str, int]:
        return self.token_to_index

    @classmethod
    def build(cls, texts: Iterable[str], min_frequency: int = 1) -> "Vocabulary":
        counts: dict[str, int] = {}
        for text in texts:
            for token in _tokenize(text):
                counts[token] = counts.get(token, 0) + 1

        token_to_index = {token: idx for idx, token in enumerate(SPECIAL_TOKENS)}
        for token in sorted(counts):
            if counts[token] >= min_frequency:
                token_to_index[token] = len(token_to_index)
        return cls(token_to_index)

    @classmethod
    def from_dict(cls, data: dict[str, int]) -> "Vocabulary":
        return cls(data)

    def __len__(self) -> int:
        return len(self.token_to_index)


class CropHealthDataset(Dataset):
    def __init__(
        self,
        csv_path: str | Path,
        vocabulary: Vocabulary,
        label_encoders: LabelEncoders,
        image_size: int = 224,
        max_question_length: int = 32,
        transform: Callable | None = None,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.frame = pd.read_csv(self.csv_path)
        self.vocabulary = vocabulary
        self.label_encoders = label_encoders
        self.max_question_length = max_question_length
        self.transform = transform or default_image_transform(image_size)
        self._validate_columns()

    def _validate_columns(self) -> None:
        required = {"image_path", "question", "crop_label", "status_label", "cause_label"}
        missing = required.difference(self.frame.columns)
        if missing:
            raise ValueError(f"Missing required CSV columns: {sorted(missing)}")

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        row = self.frame.iloc[index]
        image_path = Path(row["image_path"])
        if not image_path.is_absolute():
            image_path = (self.csv_path.parent / image_path).resolve()

        image = Image.open(image_path).convert("RGB")
        image_tensor = self.transform(image)

        question = str(row["question"])
        token_ids = self.vocabulary.encode(question, self.max_question_length)
        attention_mask = [1 if token != self.vocabulary.pad_index else 0 for token in token_ids]

        return {
            "image": image_tensor,
            "question_ids": torch.tensor(token_ids, dtype=torch.long),
            "question_mask": torch.tensor(attention_mask, dtype=torch.bool),
            "crop_label": torch.tensor(self.label_encoders.crop_to_index[str(row["crop_label"])], dtype=torch.long),
            "status_label": torch.tensor(self.label_encoders.status_to_index[str(row["status_label"])], dtype=torch.long),
            "cause_label": torch.tensor(self.label_encoders.cause_to_index[str(row["cause_label"])], dtype=torch.long),
            "question_text": question,
            "image_path": str(image_path),
        }


def default_image_transform(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def load_dataframe(csv_path: str | Path) -> pd.DataFrame:
    return pd.read_csv(csv_path)


def build_assets_from_csv(csv_path: str | Path) -> tuple[Vocabulary, LabelEncoders]:
    frame = load_dataframe(csv_path)
    vocabulary = Vocabulary.build(frame["question"].astype(str).tolist())
    label_encoders = LabelEncoders.from_dataframe(frame)
    return vocabulary, label_encoders


def save_metadata(metadata_path: str | Path, vocabulary: Vocabulary, label_encoders: LabelEncoders) -> None:
    payload = {
        "vocabulary": vocabulary.to_dict(),
        "labels": label_encoders.to_dict(),
    }
    Path(metadata_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_metadata(metadata_path: str | Path) -> tuple[Vocabulary, LabelEncoders]:
    payload = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    return Vocabulary.from_dict(payload["vocabulary"]), LabelEncoders.from_dict(payload["labels"])


def _build_label_index(values: Iterable[str]) -> dict[str, int]:
    unique_values = sorted({str(value) for value in values})
    return {value: idx for idx, value in enumerate(unique_values)}


def _tokenize(text: str) -> list[str]:
    normalized = "".join(ch.lower() if ch.isalnum() else " " for ch in text)
    return [token for token in normalized.split() if token]
