"""A small CNN on log-mel spectrograms. torch is optional: if it is missing the notebook says so and skips this part."""
import time
import numpy as np
try:
    import torch, torch.nn as nn
    HAVE_TORCH = True
except Exception:
    HAVE_TORCH = False


def make_net(n_classes):
    def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
    return nn.Sequential(blk(1, 16), blk(16, 32), blk(32, 64), nn.AdaptiveAvgPool2d((4, 1)), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, n_classes))


def train_cnn(LMtr, ytr, LMva, yva, classes, epochs=20, seconds=600, seed=42, threads=2, bs=32, log=print):
    """Train on (N, mels, frames) log-mels. Stops early when the time budget is spent. Returns (val scores, history, params)."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed); torch.set_num_threads(threads)
    mu, sd = float(LMtr.astype(np.float32).mean()), float(LMtr.astype(np.float32).std() + 1e-6)
    prep = lambda A: torch.from_numpy(((A.astype(np.float32) - mu) / sd))[:, None]
    Xtr, Xva = prep(LMtr), prep(LMva)
    cmap = {c: i for i, c in enumerate(classes)}
    ytr_t = torch.tensor([cmap[c] for c in ytr]); yva_t = torch.tensor([cmap[c] for c in yva])
    net = make_net(len(classes)); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * ((len(Xtr) + bs - 1) // bs))
    hist = []; t0 = time.time(); lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
    for ep in range(epochs):
        net.train(); perm = rng.permutation(len(Xtr)); tl = 0.0
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]; xb = Xtr[b].clone()
            for j in range(len(b)):                                  # augmentation: random time roll, one frequency mask
                xb[j] = torch.roll(xb[j], int(rng.integers(0, xb.shape[-1])), dims=-1)
                f0 = int(rng.integers(0, xb.shape[-2] - 8)); xb[j, :, f0:f0 + int(rng.integers(0, 8))] = 0
            opt.zero_grad(); loss = lossf(net(xb), ytr_t[b]); loss.backward(); opt.step(); sched.step(); tl += loss.item() * len(b)
        net.eval()
        with torch.no_grad(): sv = torch.cat([net(Xva[i:i + 128]) for i in range(0, len(Xva), 128)])
        acc = float((sv.argmax(1) == yva_t).float().mean())
        hist.append(dict(epoch=ep + 1, train_loss=tl / len(perm), val_acc=acc, seconds=time.time() - t0))
        log(f"  epoch {ep+1}/{epochs} loss {tl/len(perm):.3f} val acc {acc:.3f} ({time.time()-t0:.0f}s)")
        if time.time() - t0 > seconds: log(f"  time budget {seconds}s spent, stopping after epoch {ep+1}"); break
    return sv.numpy(), hist, sum(p.numel() for p in net.parameters())
