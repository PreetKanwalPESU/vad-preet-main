"""Grad-CAM for the ResNet50 visual-anomaly feature extractor.

There's no classifier head here (the pipeline uses ResNet50 purely as a feature
extractor, then measures anomaly as a distance from a rolling historical mean
embedding), so standard Grad-CAM's "gradient of the predicted class score" doesn't
apply directly. Instead we use the exact scalar the pipeline itself already computes
as its notion of "anomalous" -- the L2 distance between the current frame's embedding
and the mean of its recent history -- as the target to backpropagate. The resulting
class-activation map answers: "which spatial regions of the frame, if changed, would
change how anomalous this frame's embedding looks relative to its own recent past?"
This is exactly the quantity `BenchmarkScorer.visual_score` / `GeneralSceneAnalyzer.
compute_visual_anomaly_score` are built on, so the heatmap is faithful to what the
pipeline is actually reacting to, not a generic saliency proxy.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import cv2


class GradCAM:
    """Grad-CAM against the last conv block (layer4) of a torchvision ResNet50
    truncated to `nn.Sequential(*resnet50.children())[:-1]`, matching
    `vad.evaluate.BenchmarkScorer.feature_extractor`."""

    LAYER4_INDEX = 7  # feature_extractor = [conv1, bn1, relu, maxpool, layer1, layer2, layer3, layer4, avgpool]

    def __init__(self, feature_extractor: torch.nn.Sequential, preprocess, device: str):
        self.feature_extractor = feature_extractor
        self.preprocess = preprocess
        self.device = device
        self.target_layer = feature_extractor[self.LAYER4_INDEX]

        self._activations = None
        self._gradients = None
        self._fwd_handle = self.target_layer.register_forward_hook(self._save_activations)
        self._bwd_handle = self.target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, module, inp, output):
        self._activations = output

    def _save_gradients(self, module, grad_input, grad_output):
        self._gradients = grad_output[0]

    def close(self):
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def compute(self, frame: np.ndarray, history_mean_embedding: np.ndarray) -> np.ndarray:
        """Returns a (H, W) float array in [0, 1], same spatial size as `frame`,
        where higher = more responsible for this frame's embedding being far from
        `history_mean_embedding` (the rolling-history mean the pipeline compares against)."""
        was_training = self.feature_extractor.training
        self.feature_extractor.eval()

        tensor = self.preprocess(frame).unsqueeze(0).to(self.device)
        tensor.requires_grad_(True)

        conv_features = self.feature_extractor[: self.LAYER4_INDEX + 1](tensor)
        pooled = F.adaptive_avg_pool2d(conv_features, 1).flatten(1)  # (1, 2048)

        history_mean = torch.from_numpy(history_mean_embedding).float().to(self.device).unsqueeze(0)
        distance = torch.norm(pooled - history_mean, p=2)

        self.feature_extractor.zero_grad(set_to_none=True)
        distance.backward()

        gradients = self._gradients  # (1, C, h, w)
        activations = self._activations  # (1, C, h, w)
        weights = gradients.mean(dim=(2, 3), keepdim=True)  # global-average-pool of gradients per channel

        cam = F.relu((weights * activations).sum(dim=1)).squeeze(0)  # (h, w)
        cam = cam.detach().cpu().numpy()

        cam -= cam.min()
        if cam.max() > 1e-8:
            cam /= cam.max()

        cam_resized = cv2.resize(cam, (frame.shape[1], frame.shape[0]))

        if not was_training:
            self.feature_extractor.eval()
        return cam_resized


def overlay_heatmap(frame_bgr: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a [0,1] CAM heatmap onto a BGR frame using a jet colormap. Returns a BGR image."""
    heatmap = cv2.applyColorMap((cam * 255).astype("uint8"), cv2.COLORMAP_JET)
    return cv2.addWeighted(heatmap, alpha, frame_bgr, 1 - alpha, 0)


def capture_intermediate_activations(feature_extractor: torch.nn.Sequential, preprocess, frame: np.ndarray, device: str) -> dict[str, np.ndarray]:
    """Run one forward pass and capture the output activations of layer1..layer4
    (indices 4-7 of the truncated ResNet50 sequential), for the 'what does each layer
    see' feature-map figure. Returns {"layer1": (C,H,W) array, ...} (numpy, detached)."""
    layer_names = {4: "layer1", 5: "layer2", 6: "layer3", 7: "layer4"}
    activations: dict[str, np.ndarray] = {}
    handles = []

    def make_hook(name):
        def hook(module, inp, output):
            activations[name] = output.detach().cpu().numpy()[0]
        return hook

    for idx, name in layer_names.items():
        handles.append(feature_extractor[idx].register_forward_hook(make_hook(name)))

    try:
        with torch.no_grad():
            tensor = preprocess(frame).unsqueeze(0).to(device)
            feature_extractor.eval()
            feature_extractor(tensor)
    finally:
        for h in handles:
            h.remove()

    return activations
