"""A tiny LSTM written in numpy (one layer, many-to-one, mean squared error, Adam).
Why numpy: PyTorch is not installed in the project venv and the disk has about 2 GB free, so installing it was not an option.
At 8 hidden units and 10 time steps the math is small enough to write out and to check against numerical gradients."""
import numpy as np


def sig(z):
    return 1 / (1 + np.exp(-z))


class TinyLSTM:
    def __init__(self, n_in, hidden=8, seed=0):
        g = np.random.default_rng(seed)
        H = hidden
        self.H = H
        s = 1 / np.sqrt(H)
        self.p = {"Wx": g.uniform(-s, s, (n_in, 4 * H)), "Wh": g.uniform(-s, s, (H, 4 * H)), "b": np.zeros(4 * H),
                  "Wo": g.uniform(-s, s, (H, 1)), "bo": np.zeros(1)}
        self.p["b"][H:2 * H] = 1.0                       # forget gate starts open

    def forward(self, X, keep=False):
        N, T, _ = X.shape; H = self.H; p = self.p
        h = np.zeros((N, H)); c = np.zeros((N, H)); cache = []
        for t in range(T):
            z = X[:, t] @ p["Wx"] + h @ p["Wh"] + p["b"]
            i, f, g, o = sig(z[:, :H]), sig(z[:, H:2 * H]), np.tanh(z[:, 2 * H:3 * H]), sig(z[:, 3 * H:])
            c_new = f * c + i * g; tc = np.tanh(c_new); h_new = o * tc
            if keep:
                cache.append((X[:, t], h, c, i, f, g, o, tc))
            h, c = h_new, c_new
        out = (h @ p["Wo"] + p["bo"]).ravel()
        return (out, (cache, h)) if keep else out

    def loss_grad(self, X, y):
        out, (cache, h_last) = self.forward(X, keep=True)
        N = len(y); err = out - y
        loss = float((err ** 2).mean())
        d_out = (2 * err / N)[:, None]
        G = {k: np.zeros_like(v) for k, v in self.p.items()}
        G["Wo"] = h_last.T @ d_out; G["bo"] = d_out.sum(0)
        dh = d_out @ self.p["Wo"].T; dc = np.zeros_like(dh)
        for x_t, h_prev, c_prev, i, f, g, o, tc in reversed(cache):
            dc = dc + dh * o * (1 - tc ** 2)
            dz = np.concatenate([dc * g * i * (1 - i), dc * c_prev * f * (1 - f), dc * i * (1 - g ** 2), dh * tc * o * (1 - o)], axis=1)
            G["Wx"] += x_t.T @ dz; G["Wh"] += h_prev.T @ dz; G["b"] += dz.sum(0)
            dh = dz @ self.p["Wh"].T; dc = dc * f
        return loss, G

    def fit(self, X, y, Xv, yv, epochs=40, lr=0.01, batch=64, seed=0, patience=8):
        """Adam with early stopping on a validation block. Returns the per-epoch (train loss, validation loss)."""
        g = np.random.default_rng(seed)
        m = {k: np.zeros_like(v) for k, v in self.p.items()}; v2 = {k: np.zeros_like(v) for k, v in self.p.items()}
        best, best_p, bad, step, hist = np.inf, None, 0, 0, []
        for ep in range(epochs):
            idx = g.permutation(len(y)); tl = []
            for s in range(0, len(y), batch):
                b = idx[s:s + batch]
                l, G = self.loss_grad(X[b], y[b]); tl.append(l); step += 1
                for k in self.p:
                    gr = np.clip(G[k], -1, 1)
                    m[k] = .9 * m[k] + .1 * gr; v2[k] = .999 * v2[k] + .001 * gr ** 2
                    self.p[k] -= lr * (m[k] / (1 - .9 ** step)) / (np.sqrt(v2[k] / (1 - .999 ** step)) + 1e-8)
            vl = float(((self.forward(Xv) - yv) ** 2).mean()); hist.append((float(np.mean(tl)), vl))
            if vl < best - 1e-6:
                best, bad, best_p = vl, 0, {k: a.copy() for k, a in self.p.items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        if best_p is not None:
            self.p = best_p
        return hist

    def predict(self, X):
        return self.forward(X)


def windows(Z, idx_pos, T):
    """Z: (n_days, F) scaled feature table. For each position p return the T rows ending at p (inclusive)."""
    return np.stack([Z[p - T + 1:p + 1] for p in idx_pos])
