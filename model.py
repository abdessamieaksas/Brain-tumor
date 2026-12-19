"""Inference matched to the ResNet50 checkpoint produced by the supplied notebook."""

from pathlib import Path
import threading

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models, transforms

IMAGE_SIZE = 224
PREPROCESS = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class Predictor:
    def __init__(self, checkpoint_path: str | Path):
        # A CPU model is easier to deploy and sufficient for one image at a time.
        self.device = torch.device("cpu")
        self.lock = threading.Lock()
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        if not isinstance(checkpoint, dict) or not {"classes", "state_dict"} <= checkpoint.keys():
            raise ValueError("Expected a checkpoint with 'classes' and 'state_dict'.")
        self.classes = checkpoint["classes"]
        if not isinstance(self.classes, (list, tuple)) or len(self.classes) < 2 or not all(isinstance(c, str) for c in self.classes):
            raise ValueError("Checkpoint has invalid class names.")
        model = models.resnet50(weights=None)
        model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, len(self.classes)))
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        self.model = model.eval().to(self.device)

    def predict(self, image: Image.Image, explain: bool = False):
        x = PREPROCESS(image.convert("RGB")).unsqueeze(0).to(self.device)
        with self.lock:
            if not explain:
                with torch.inference_mode():
                    logits = self.model(x)
                    probs = F.softmax(logits, dim=1)[0].cpu().tolist()
                return probs, None

            # Grad-CAM from the last ResNet layer, matching the notebook.
            activations = []
            gradients = []

            def capture(_module, _inputs, output):
                activations.append(output)
                output.register_hook(lambda grad: gradients.append(grad))

            handle = self.model.layer4[-1].register_forward_hook(capture)
            try:
                self.model.zero_grad(set_to_none=True)
                with torch.enable_grad():
                    logits = self.model(x)
                    probs = F.softmax(logits, dim=1)[0].detach().cpu().tolist()
                    predicted = int(logits.argmax(dim=1).item())
                    logits[0, predicted].backward()
                    weight = gradients[0].mean(dim=(2, 3), keepdim=True)
                    cam = F.relu((weight * activations[0]).sum(dim=1, keepdim=True))
                    cam = F.interpolate(cam, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)[0, 0]
                    cam -= cam.min()
                    cam = cam / cam.max().clamp(min=1e-8)
                    heatmap = cam.detach().cpu().numpy()
                return probs, heatmap
            finally:
                handle.remove()
                self.model.zero_grad(set_to_none=True)


def heatmap_overlay(image: Image.Image, heatmap: np.ndarray) -> Image.Image:
    """Render Grad-CAM over the same 224×224 resize used by inference."""
    base = np.asarray(image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE)), dtype=np.float32)
    intensity = np.clip(heatmap, 0, 1)
    # A simple yellow-to-red heat scale with low activation transparent.
    heat = np.zeros_like(base)
    heat[..., 0] = 255
    heat[..., 1] = 255 * (1 - intensity)
    alpha = (0.5 * intensity)[..., None]
    blended = base * (1 - alpha) + heat * alpha
    return Image.fromarray(np.uint8(np.clip(blended, 0, 255)))
