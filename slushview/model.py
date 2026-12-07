"""SlushView v0 proof model (numpy): conditional view predictor.

Honest scope: this is NOT the diffusion model in config.py. It is
the trainable scaffold that proves the data contract end-to-end on
CPU with no torch: front image + azimuth embedding -> target view,
a 2-layer MLP on downsampled pixels, trained by Adam on our own
procedural renders. The pool training (SLUSHVIEW.md) swaps this
core for the latent-diffusion UNet with cross-view attention;
runner contract, tile layout, manifest and controller stay identical.
"""
import numpy as np

PX = 32  # proof resolution (config VIEW_PX=256 for the real model)

def _down(img, px=PX):
    h, w, _ = img.shape
    return img.reshape(px, h//px, px, w//px, 3).mean((1, 3))

def _pose(azimuth_deg):
    a = np.deg2rad(azimuth_deg)
    return np.array([np.sin(a), np.cos(a), np.sin(2*a), np.cos(2*a)],
                    np.float32)

class SlushViewProof:
    def __init__(self, hidden=512, seed=0):
        rng = np.random.default_rng(seed)
        din = PX*PX*3 + 4
        dout = PX*PX*3
        self.W1 = rng.normal(0, np.sqrt(2/din), (din, hidden)).astype(np.float32)
        self.b1 = np.zeros(hidden, np.float32)
        self.W2 = rng.normal(0, np.sqrt(2/hidden), (hidden, dout)).astype(np.float32)
        self.b2 = np.full(dout, 0.9, np.float32)  # white-ish start
        self._adam = {k: [np.zeros_like(v), np.zeros_like(v)]
                      for k, v in self._params().items()}
        self._t = 0

    def _params(self):
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}

    def _forward(self, x):
        h = np.maximum(x @ self.W1 + self.b1, 0)
        y = 1/(1+np.exp(-(h @ self.W2 + self.b2)))
        return y, h

    def predict(self, front, azimuth_deg):
        x = np.concatenate([_down(front).ravel(), _pose(azimuth_deg)])[None]
        y, _ = self._forward(x.astype(np.float32))
        return y.reshape(PX, PX, 3)

    def train_batch(self, fronts, azimuths, targets, lr=2e-3):
        X = np.stack([np.concatenate([_down(f).ravel(), _pose(a)])
                      for f, a in zip(fronts, azimuths)]).astype(np.float32)
        Y = np.stack([_down(t).ravel() for t in targets]).astype(np.float32)
        y, h = self._forward(X)
        n = len(X)
        dy = (2*(y-Y)/y.shape[1]) * y*(1-y) / n
        grads = {"W2": h.T @ dy, "b2": dy.sum(0)}
        dh = (dy @ self.W2.T) * (h > 0)
        grads["W1"] = X.T @ dh; grads["b1"] = dh.sum(0)
        self._t += 1
        for k, p in self._params().items():
            m, v = self._adam[k]
            m[:] = 0.9*m + 0.1*grads[k]
            v[:] = 0.999*v + 0.001*grads[k]**2
            mh = m/(1-0.9**self._t); vh = v/(1-0.999**self._t)
            p -= lr * mh/(np.sqrt(vh)+1e-8)
        return float(np.mean((y-Y)**2))

    def save(self, path):
        np.savez_compressed(path, **self._params())

    @classmethod
    def load(cls, path):
        d = np.load(path)
        obj = cls.__new__(cls)
        obj.W1, obj.b1, obj.W2, obj.b2 = d["W1"], d["b1"], d["W2"], d["b2"]
        obj._adam = {k: [np.zeros_like(v), np.zeros_like(v)]
                     for k, v in obj._params().items()}
        obj._t = 0
        return obj

def psnr(a, b):
    mse = float(np.mean((np.asarray(a, np.float32) -
                         np.asarray(b, np.float32))**2))
    return float(-10*np.log10(max(mse, 1e-12)))
