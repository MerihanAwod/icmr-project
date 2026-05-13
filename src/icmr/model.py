from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


@dataclass
class PredictionOutput:
    crop_logits: torch.Tensor
    status_logits: torch.Tensor
    cause_logits: torch.Tensor
    attention_map: torch.Tensor


class VisualEncoder(nn.Module):
    def __init__(self, hidden_dim: int = 256, pretrained: bool = True) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
        )
        self.projection = nn.Conv2d(512, hidden_dim, kernel_size=1)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feature_map = self.stem(images)
        projected = self.projection(feature_map)
        batch_size, hidden_dim, height, width = projected.shape
        visual_tokens = projected.flatten(2).transpose(1, 2)
        pooled = projected.mean(dim=(2, 3))
        attention_grid = projected.reshape(batch_size, hidden_dim, height, width)
        return visual_tokens, pooled, attention_grid


class TextEncoder(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int = 128, hidden_dim: int = 256) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.gru = nn.GRU(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.projection = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedded = self.embedding(token_ids)
        encoded, _ = self.gru(embedded)
        projected = self.projection(encoded)
        pooled = projected.mean(dim=1)
        return projected, pooled


class CrossModalReasoner(nn.Module):
    def __init__(self, hidden_dim: int = 256, num_heads: int = 4) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=num_heads, batch_first=True)
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
        )

    def forward(
        self,
        text_tokens: torch.Tensor,
        visual_tokens: torch.Tensor,
        visual_pooled: torch.Tensor,
        text_pooled: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attended_text, attn_weights = self.attention(query=text_tokens, key=visual_tokens, value=visual_tokens)
        attended_summary = attended_text.mean(dim=1)
        fused = self.fusion(torch.cat([attended_summary, visual_pooled, text_pooled], dim=-1))
        attention_map = attn_weights.mean(dim=1)
        return fused, attention_map


class ICMRModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_crop_classes: int,
        num_status_classes: int,
        num_cause_classes: int,
        hidden_dim: int = 256,
        pretrained_backbone: bool = True,
    ) -> None:
        super().__init__()
        self.visual_encoder = VisualEncoder(hidden_dim=hidden_dim, pretrained=pretrained_backbone)
        self.text_encoder = TextEncoder(vocab_size=vocab_size, hidden_dim=hidden_dim)
        self.reasoner = CrossModalReasoner(hidden_dim=hidden_dim)
        self.crop_head = nn.Linear(hidden_dim, num_crop_classes)
        self.status_head = nn.Linear(hidden_dim, num_status_classes)
        self.cause_head = nn.Linear(hidden_dim, num_cause_classes)

    def forward(self, images: torch.Tensor, token_ids: torch.Tensor) -> PredictionOutput:
        visual_tokens, visual_pooled, attention_grid = self.visual_encoder(images)
        text_tokens, text_pooled = self.text_encoder(token_ids)
        fused, attention_weights = self.reasoner(text_tokens, visual_tokens, visual_pooled, text_pooled)

        batch_size, _, height, width = attention_grid.shape
        attention_heatmap = attention_weights.mean(dim=1).reshape(batch_size, height, width)

        return PredictionOutput(
            crop_logits=self.crop_head(fused),
            status_logits=self.status_head(fused),
            cause_logits=self.cause_head(fused),
            attention_map=attention_heatmap,
        )

    @torch.no_grad()
    def generate_rationale(
        self,
        crop_label: str,
        status_label: str,
        cause_label: str,
        question: str,
    ) -> str:
        if status_label.lower() in {"healthy", "normal"}:
            return (
                f"The crop is predicted as {crop_label} and appears {status_label}. "
                f"The visual attention focuses on consistent leaf structure and the model finds no strong evidence of damage. "
                f"Question considered: {question}"
            )

        return (
            f"The crop is predicted as {crop_label} with status {status_label}. "
            f"The model links the attended visual regions to the likely cause: {cause_label}. "
            f"Question considered: {question}"
        )
