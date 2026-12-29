"""Fit a PCA basis once and retrain softmax for each feature budget."""
import json
from pathlib import Path

import numpy as np


def project(x):
    mean = x.mean(axis=0)
    _, s, vt = np.linalg.svd(x - mean, full_matrices=False)
    return mean, vt.T, np.cumsum(s**2) / (s @ s)


def softmax(z):
    exp = np.exp(z - z.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def fit(x, y, steps=500, rate=0.8):
    design = np.column_stack([np.ones(len(x)), x])
    targets = np.eye(10)[y]
    w = np.zeros((design.shape[1], 10))
    for _ in range(steps):
        residual = softmax(design @ w) - targets
        w -= rate * (design.T @ residual) / len(x)
    return w


def main():
    from sklearn.datasets import load_digits

    x, y = load_digits(return_X_y=True)
    x /= 16
    train, test = np.split(np.random.default_rng(42).permutation(len(y)), [1437])
    mean, basis, variance = project(x[train])
    features = (x - mean) @ basis
    models = []
    for k in (2, 8, 16, 32, 64):
        w = fit(features[train, :k], y[train])
        probs = softmax(features[test, :k] @ w[1:] + w[0])
        hits = int((probs.argmax(1) == y[test]).sum())
        print(k, hits, f"{hits/len(test):.1%}", f"{variance[k-1]:.1%}")
        models.append(dict(k=k, hits=hits, variance=variance[k-1], w=w.tolist()))
    examples = [int(test[y[test] == digit][0]) for digit in range(10)]
    payload = dict(mean=mean.tolist(), basis=basis.tolist(), models=models,
                   examples=x[examples].tolist(), count=len(test))
    root = Path(__file__).parent
    page = (root / "template.html").read_text(encoding="utf8")
    (root / "docs").mkdir(exist_ok=True)
    (root / "docs/index.html").write_text(
        page.replace("/*MODEL*/", json.dumps(payload, allow_nan=False)), encoding="utf8"
    )


if __name__ == "__main__":
    main()
