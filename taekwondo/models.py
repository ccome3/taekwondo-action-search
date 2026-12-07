"""Course MLP baseline and a small temporal convolutional classifier."""

from typing import Mapping

import torch
from torch import nn


LABELS = ("block", "kick", "punch", "background")


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value


class ActionMLP(nn.Module):
    def __init__(self, input_features=99, sequence_length=30, num_classes=4):
        super().__init__()
        self.input_features = _positive_int(input_features, "input_features")
        self.sequence_length = _positive_int(sequence_length, "sequence_length")
        _positive_int(num_classes, "num_classes")
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(sequence_length * input_features, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        if x.ndim != 3 or tuple(x.shape[1:]) != (self.sequence_length, self.input_features):
            raise ValueError(f"Expected [N,{self.sequence_length},{self.input_features}], got {tuple(x.shape)}.")
        return self.network(x)


class TemporalCNN(nn.Module):
    def __init__(self, input_features=99, sequence_length=30, num_classes=4):
        super().__init__()
        self.input_features = _positive_int(input_features, "input_features")
        self.sequence_length = _positive_int(sequence_length, "sequence_length")
        _positive_int(num_classes, "num_classes")
        self.features = nn.Sequential(
            nn.Conv1d(input_features, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        if x.ndim != 3 or tuple(x.shape[1:]) != (self.sequence_length, self.input_features):
            raise ValueError(f"Expected [N,{self.sequence_length},{self.input_features}], got {tuple(x.shape)}.")
        return self.classifier(self.features(x.transpose(1, 2)).squeeze(-1))


def build_model(model_config: Mapping):
    architecture = model_config.get("architecture", "mlp")
    config = {
        "input_features": model_config.get("input_features", 99),
        "sequence_length": model_config.get("sequence_length", 30),
        "num_classes": model_config.get("num_classes", len(LABELS)),
    }
    if architecture == "mlp":
        model = ActionMLP(**config)
    elif architecture == "temporal_cnn":
        model = TemporalCNN(**config)
    else:
        raise ValueError(f"Unknown architecture: {architecture}")
    model.model_config = {"architecture": architecture, **config}
    return model


def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
