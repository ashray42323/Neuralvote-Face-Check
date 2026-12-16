"""A small neural network (ANN / MLP) written from scratch in NumPy that scores photo quality.

Question it answers: "if this face photo is used, how much of the person's face template survives?"
Output: 0..1, the predicted cosine similarity to a clean photo's embedding (1 = nothing lost).

Architecture   8 inputs -> 16 ReLU -> 8 ReLU -> 1 sigmoid   (289 weights and biases)
Training       He initialisation, mean squared error, hand-written backpropagation, Adam, L2, early stopping
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

FEATURES = ["log_sharpness", "brightness", "contrast", "log_face_size", "abs_yaw", "det_score", "noise", "clipped_share"]
LAYERS = (8, 16, 8, 1)
_NOISE_KERNEL = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64)


def quality_features(face, aligned: np.ndarray) -> np.ndarray:
    """The 8 input numbers, measured on the aligned 112x112 face and the detector output."""
    grey = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    # Noise level: this filter cancels flat areas and straight edges, so mostly noise remains (Immerkaer, 1996).
    noise = np.sqrt(np.pi / 2) / 6 * np.abs(cv2.filter2D(grey.astype(np.float64), -1, _NOISE_KERNEL)[1:-1, 1:-1]).mean()
    return np.array([
        np.log1p(cv2.Laplacian(grey, cv2.CV_64F).var()),
        grey.mean(),
        grey.std(),
        np.log(max(face.size, 1.0)),
        abs(face.yaw),
        face.score,
        noise,
        ((grey <= 5) | (grey >= 250)).mean(),       # pure black or pure white pixels hold no detail
    ], dtype=np.float64)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


class QualityNet:
    def __init__(self, seed: int = 0):
        rng = np.random.default_rng(seed)
        # He initialisation: variance 2/n_in keeps the signal size steady through ReLU layers.
        self.W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(LAYERS[:-1], LAYERS[1:])]
        self.b = [np.zeros(n) for n in LAYERS[1:]]
        self.mean, self.std = np.zeros(LAYERS[0]), np.ones(LAYERS[0])

    # ---------- forward pass ----------
    def _forward(self, X: np.ndarray):
        """X is already standardised. Returns the activations of every layer and the prediction."""
        a1 = np.maximum(0, X @ self.W[0] + self.b[0])
        a2 = np.maximum(0, a1 @ self.W[1] + self.b[1])
        p = sigmoid(a2 @ self.W[2] + self.b[2])
        return [X, a1, a2], p

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = (np.atleast_2d(X) - self.mean) / self.std
        return self._forward(X)[1].ravel()

    # ---------- loss and backpropagation ----------
    def loss(self, X: np.ndarray, y: np.ndarray, l2: float = 0.0) -> float:
        _, p = self._forward(X)
        return float(np.mean((p.ravel() - y) ** 2) + l2 * sum((W ** 2).sum() for W in self.W))

    def gradients(self, X: np.ndarray, y: np.ndarray, l2: float = 0.0):
        """Backpropagation: the chain rule applied from the output layer back to the input layer.

        delta = d(loss)/d(z), where z is a layer's value before its activation function.
        """
        (a0, a1, a2), p = self._forward(X)
        d3 = 2 * (p - y.reshape(-1, 1)) / len(y) * p * (1 - p)     # MSE slope x sigmoid slope
        d2 = (d3 @ self.W[2].T) * (a2 > 0)                         # ReLU slope is 1 if active, else 0
        d1 = (d2 @ self.W[1].T) * (a1 > 0)
        gW = [a.T @ d + 2 * l2 * W for a, d, W in zip((a0, a1, a2), (d1, d2, d3), self.W)]
        gb = [d.sum(axis=0) for d in (d1, d2, d3)]
        return gW, gb

    # ---------- training ----------
    def fit(self, X, y, X_val, y_val, lr=1e-3, l2=1e-4, batch=64, max_epochs=400, patience=30, seed=0) -> dict:
        """Mini-batch Adam. Stops when the validation loss has not improved for `patience` epochs."""
        rng = np.random.default_rng(seed)
        self.mean, self.std = X.mean(axis=0), X.std(axis=0) + 1e-8     # from training data only
        X, X_val = (X - self.mean) / self.std, (X_val - self.mean) / self.std
        params = self.W + self.b                                       # same arrays, updated in place
        m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
        b1, b2, step = 0.9, 0.999, 0
        best, best_epoch, best_params = np.inf, 0, [p.copy() for p in params]
        history = {"train": [], "val": []}
        for epoch in range(max_epochs):
            order = rng.permutation(len(X))
            for i in range(0, len(X), batch):
                idx = order[i:i + batch]
                gW, gb = self.gradients(X[idx], y[idx], l2)
                step += 1
                for k, g in enumerate(gW + gb):
                    m[k] = b1 * m[k] + (1 - b1) * g                    # running mean of the gradient
                    v[k] = b2 * v[k] + (1 - b2) * g * g                # running mean of its square
                    params[k] -= lr * (m[k] / (1 - b1 ** step)) / (np.sqrt(v[k] / (1 - b2 ** step)) + 1e-8)
            history["train"].append(self.loss(X, y))
            history["val"].append(self.loss(X_val, y_val))
            if history["val"][-1] < best - 1e-6:
                best, best_epoch, best_params = history["val"][-1], epoch, [p.copy() for p in params]
            elif epoch - best_epoch >= patience:
                break
        for p, saved in zip(params, best_params):
            p[...] = saved
        return {**history, "best_epoch": best_epoch, "best_val_mse": best}

    # ---------- save / load ----------
    def save(self, path: str | Path) -> None:
        arrays = {f"W{i}": W for i, W in enumerate(self.W)} | {f"b{i}": b for i, b in enumerate(self.b)}
        np.savez(path, mean=self.mean, std=self.std, features=np.array(FEATURES), **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "QualityNet":
        net = cls()
        with np.load(path, allow_pickle=False) as d:
            if list(d["features"]) != FEATURES:
                raise ValueError("quality model was trained with different input features")
            new = [d[f"W{i}"] for i in range(3)], [d[f"b{i}"] for i in range(3)], d["mean"], d["std"]
        if [w.shape for w in new[0]] != [w.shape for w in net.W] or not all(np.isfinite(w).all() for w in new[0] + new[1]):
            raise ValueError("quality model file is damaged")
        net.W, net.b, net.mean, net.std = new
        return net


def load_if_available(path: str | Path) -> QualityNet | None:
    """None when the file is missing or unreadable: the app then keeps its hand-set rules."""
    try:
        return QualityNet.load(path)
    except Exception:
        return None
