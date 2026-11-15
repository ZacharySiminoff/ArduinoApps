"""The finger-counting network, shared by the board (main.py) and the laptop
trainer (training/train.py) so both use exactly the same layers and image prep.

Input: a 160x120 colour image (the camera frame shrunk to the saved-photo size).
Output: 6 scores, one per answer 0-5 fingers. Training uses cross-entropy
loss, so the scores turn into probabilities with softmax.

    3 x 120 x 160   colour image
    average 2x2      ->   3 x 60 x 80    (half size: ~4x less work, fingers still clear)
    conv 5x5 ->  32, batch norm, ReLU, max pool  ->  32 x 30 x 40
    conv 3x3 ->  48, batch norm, ReLU, max pool  ->  48 x 15 x 20
    conv 3x3 ->  64, batch norm, ReLU, max pool  ->  64 x  7 x 10
    conv 3x3 ->  96, batch norm, ReLU, max pool  ->  96 x  3 x  5
    conv 3x3 -> 128, batch norm, ReLU, max pool  -> 128 x  1 x  2
    average over the image -> 128 numbers, dropout, linear -> 6

Why this shape (tested on the real photos, holding out whole holds):
- The first version (3 conv layers into a 19,200-input linear layer) scored
  38% on unseen holds: its linear layer had a weight for every position, so it
  memorized where things were in the training photos instead of learning fingers.
- Each extra conv + pool layer lets the network see a bigger area. After five,
  each of the 128 features covers the whole hand, so they can describe
  "how many fingers" no matter where the hand is. Averaging them then feeds a
  small linear layer (774 weights) that can't memorize positions. 77%.
- Batch norm keeps each layer's outputs in a steady range so it trains quickly
  and reliably.
- Halving the image first made it both a little more accurate and the fastest
  version on the UNO Q (~36 ms per frame).
"""
import numpy as np
import torch
import torch.nn as nn

WIDTH, HEIGHT = 160, 120       # photos are saved and fed to the network at this size
CLASSES = 6                    # 0, 1, 2, 3, 4, 5 fingers


def conv_block(cin, cout, kernel=3):
    return [nn.Conv2d(cin, cout, kernel, padding=kernel // 2, bias=False),
            nn.BatchNorm2d(cout), nn.ReLU(), nn.MaxPool2d(2)]


class FingerNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.AvgPool2d(2),
            *conv_block(3, 32, kernel=5),
            *conv_block(32, 48),
            *conv_block(48, 64),
            *conv_block(64, 96),
            *conv_block(96, 128),
        )
        self.classify = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, CLASSES),
        )

    def forward(self, x):
        return self.classify(self.features(x))


def to_tensor(rgb: np.ndarray, mean, std) -> torch.Tensor:
    """HxWx3 uint8 RGB images (or a stack NxHxWx3) -> normalized float tensor Nx3xHxW."""
    x = torch.from_numpy(np.array(rgb, dtype=np.uint8)).float().div_(255)
    if x.ndim == 3:
        x = x.unsqueeze(0)
    x = x.permute(0, 3, 1, 2)
    mean = torch.tensor(mean).view(1, 3, 1, 1)
    std = torch.tensor(std).view(1, 3, 1, 1)
    return (x - mean) / std


# Grad-CAM can explain the answer at three depths. The numbers are positions in
# FingerNet.features of the ReLU after conv layers 3, 4 and 5; deeper = coarser
# grid but more "about fingers" and less about edges. "coarse" (the last conv
# layer, right before the network averages and decides) gives one clean, stable
# blob; "fine" follows edges and flickers, so it looks noisy live.
GRADCAM_LAYERS = {"fine": 11, "medium": 15, "coarse": 19}   # 15x20, 7x10, 3x5 grids


def grad_cam(model: FingerNet, x: torch.Tensor, layer: str = "coarse", target: int | None = None):
    """Grad-CAM: which parts of the image pushed the network toward an answer.

    1. Run the image forward, keeping the activations A (channels x h x w) at the chosen layer.
    2. Backpropagate the score of the answer we want explained (default: the top guess) to A.
    3. Each channel's weight = its average gradient: how much that feature map
       helped the answer.
    4. Heatmap = ReLU(sum of weight x feature map), scaled to 0-1. Bright = "this is
       why I said that".

    x: a 1x3xHxW tensor already normalized (see to_tensor). The model must be in eval().
    Returns (probabilities as numpy, heatmap as an h x w float32 numpy array, explained answer).
    """
    stop = GRADCAM_LAYERS[layer]
    with torch.enable_grad():
        h = x
        for i, module in enumerate(model.features):
            h = module(h)
            if i == stop:
                act = h
        logits = model.classify(h)
        probs = torch.softmax(logits, dim=1)[0]
        c = int(probs.argmax()) if target is None else int(target)
        (grads,) = torch.autograd.grad(logits[0, c], act)
    weights = grads[0].mean(dim=(1, 2))                          # one weight per channel
    cam = torch.relu((weights.view(-1, 1, 1) * act[0].detach()).sum(0))
    top = cam.max()
    cam = cam / top if top > 0 else cam
    return probs.detach().cpu().numpy(), cam.cpu().numpy().astype(np.float32), c


def save(path, model: FingerNet, mean, std, info: dict):
    torch.save({"state_dict": model.state_dict(), "mean": list(map(float, mean)),
                "std": list(map(float, std)), "info": info}, path)


class FingerCounter:
    """Loads a trained model file and predicts finger counts on the board."""

    def __init__(self, path):
        blob = torch.load(path, map_location="cpu", weights_only=True)
        self.model = FingerNet()
        self.model.load_state_dict(blob["state_dict"])
        self.model.eval()
        self.mean, self.std = blob["mean"], blob["std"]
        self.info = blob.get("info", {})

    @torch.no_grad()
    def predict(self, rgb_small: np.ndarray) -> np.ndarray:
        """160x120 RGB uint8 image -> 6 probabilities."""
        logits = self.model(to_tensor(rgb_small, self.mean, self.std))
        return torch.softmax(logits, dim=1)[0].numpy()

    def explain(self, rgb_small: np.ndarray, layer: str = "coarse", target: int | None = None):
        """Like predict(), plus a Grad-CAM heatmap. Returns (probs, heatmap, explained answer)."""
        return grad_cam(self.model, to_tensor(rgb_small, self.mean, self.std), layer, target)
