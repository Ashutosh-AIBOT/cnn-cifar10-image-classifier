from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T

from path_utils import MODELS, DATA_PROCESSED


class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(128 * 4 * 4, 256), nn.Dropout(0.5), nn.Linear(256, 10))

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


_cache = {}
CLASS_FALLBACK = ["plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


def load_model():
    if _cache:
        return _cache["model"], _cache["class_names"]

    model = SimpleCNN()
    model.load_state_dict(torch.load(MODELS / "model.pkl", map_location="cpu"))
    model.eval()

    class_path = DATA_PROCESSED / "class_names.json"
    class_names = json.loads(class_path.read_text()) if class_path.exists() else CLASS_FALLBACK

    _cache["model"] = model
    _cache["class_names"] = class_names
    return model, class_names


def predict_image(pil_image):
    model, class_names = load_model()
    tf = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])
    x = tf(pil_image).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).squeeze(0).numpy()
    idx = int(np.argmax(probs))
    return class_names[idx], float(probs[idx]), probs.tolist(), class_names


def get_training_curves():
    path = DATA_PROCESSED / "training_history.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def get_metrics():
    path = DATA_PROCESSED / "metrics.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())
