"""Learned rally reader: model + training (2026-11-23).

Why a small bidirectional GRU: the input is a sparse, irregular sequence (ball rays on a 30 Hz grid with gaps); the
events we want (hit, bounce, net, dead ball) are local patterns in time that need context both ways (a bounce is
known from the samples after it, a hit from the change of direction), and the point outcome depends on the ORDER of
events (which shot was the last live one). A GBM over fixed windows would need the hand-made event features that
failed before; a transformer would need far more real data than we have. ~120 k parameters, trains on the CPU.

    python rr_model.py train OUT.pt --sets sim_1 svown tracknet tenniset greg_3207 ... [--epochs 6] [--hold 3274]
    python rr_model.py predict MODEL.pt greg_3274           -> prints / returns p(near won) per record
"""
import argparse
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

ROOT = Path(__file__).resolve().parents[1]
RR = ROOT / "work" / "rr"
NIN = 26
NEV = 5


class Reader(nn.Module):
    def __init__(self, h=64):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(NIN + 2, h), nn.GELU(), nn.Linear(h, h), nn.GELU())
        self.gru = nn.GRU(h, h, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.ev = nn.Linear(2 * h, NEV)
        self.live = nn.Linear(2 * h, 1)
        self.bxy = nn.Linear(2 * h, 2)
        self.att = nn.Linear(2 * h + NEV + 1, 1)
        self.pt = nn.Sequential(nn.Linear(2 * (2 * h) + 2 * NEV, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, 3))

    def forward(self, X, M):
        T = X.shape[1]
        pos = torch.linspace(-1, 1, T, device=X.device)[None, :, None].expand(X.shape[0], T, 1)
        rev = (M.float().flip(1).cumsum(1).flip(1) / 30.0).clamp(max=10)[..., None] / 10   # seconds to the window end
        H, _ = self.gru(self.inp(torch.cat([X, pos, rev], -1)))
        ev, lv = self.ev(H), self.live(H)[..., 0]
        a = self.att(torch.cat([H, ev.softmax(-1), lv.sigmoid()[..., None]], -1))[..., 0]
        a = a.masked_fill(~M, -1e4).softmax(1)
        pooled = (a[..., None] * H).sum(1)
        w = lv.sigmoid() * M
        lastlive = (w[..., None] * H).sum(1) / (w.sum(1, keepdim=True) + 1e-3)
        evs = (ev.softmax(-1) * M[..., None]).sum(1) / (M.sum(1, keepdim=True) + 1)
        evl = (ev.softmax(-1) * w[..., None]).sum(1) / (w.sum(1, keepdim=True) + 1)
        return ev, lv, self.bxy(H), self.pt(torch.cat([pooled, lastlive, evs, evl], -1))


def load_sets(names):
    R = []
    for n in names:
        rr = [r for r in pickle.loads((RR / f"{n}.pkl").read_bytes()) if r is not None and len(r["X"]) >= 8]
        R += rr
    return R


def batch(recs, dev):
    T = max(len(r["X"]) for r in recs)
    B = len(recs)
    X = np.zeros((B, T, NIN), np.float32); M = np.zeros((B, T), bool)
    ev = np.zeros((B, T), np.int64); evm = np.zeros((B, NEV), bool); bxy = np.full((B, T, 2), np.nan, np.float32)
    lv = np.zeros((B, T), np.float32); lvm = np.zeros((B, T), bool); y = np.full((B, 3), np.nan, np.float32)
    for i, r in enumerate(recs):
        n = len(r["X"]); o = T - n                      # right-align: the window end is the same bin for all
        X[i, o:] = r["X"]; M[i, o:] = True
        ev[i, o:] = r["ev"]; evm[i] = r["ev_mask"]; bxy[i, o:] = r["bxy"]; lv[i, o:] = r["live"]
        lvm[i, o + int(r.get("live_from", 0)):] = r["live_mask"]     # bins before live_from: live not labelled
        y[i] = r["y"]
    t = lambda a: torch.from_numpy(a).to(dev)            # noqa: E731
    return t(X), t(M), t(ev), t(evm), t(bxy), t(lv), t(lvm), t(y)


def losses(out, X, M, ev, evm, bxy, lv, lvm, y, w_ev=1.0, w_pt=1.0):
    evl, lvl, bxl, ptl = out
    L = {}
    # event CE with 'unlabelled' classes folded into the target set of non-event bins; +-1 bin tolerance
    if evm.any():
        lp = evl.log_softmax(-1)
        evt = ev.clone()
        for s in (-1, 1):
            sh = torch.roll(ev, s, 1)
            evt = torch.where((evt == 0) & (sh > 0), sh, evt)
        allowed = Fn.one_hot(evt, NEV).bool()
        none = evt == 0
        unl = (~evm)[:, None, :].expand_as(allowed).clone()
        unl[..., 0] = True
        allowed = torch.where(none[..., None], unl, allowed)
        ll = torch.logsumexp(lp.masked_fill(~allowed, -1e4), -1)
        has = evm[:, 1:].any(1)[:, None] & M
        wt = torch.where(evt > 0, 6.0, 1.0) * has
        L["ev"] = -(ll * wt).sum() / (wt.sum() + 1)
    if lvm.any():
        m = lvm & M
        L["live"] = (Fn.binary_cross_entropy_with_logits(lvl, lv, reduction="none") * m).sum() / (m.sum() + 1)
    fb = torch.isfinite(bxy[..., 0]) & M
    if fb.any():
        L["bxy"] = 0.3 * Fn.smooth_l1_loss(bxl[fb], bxy[fb])
    fy = torch.isfinite(y)
    if fy.any():
        L["pt"] = w_pt * Fn.binary_cross_entropy_with_logits(ptl[fy], torch.nan_to_num(y)[fy])
    return L


def train(out, sets, epochs=6, weights=None, bs=48, lr=2e-3, dev="cpu", seed=0, init=None, log=True):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    R = load_sets(sets)
    src = np.array([r["src"] for r in R])
    weights = weights or {}
    w = np.array([weights.get(s, 1.0) for s in src], float)
    w /= w.sum()
    model = Reader().to(dev)
    if init:
        model.load_state_dict(torch.load(init, map_location=dev, weights_only=True))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n_steps = epochs * max(1, len(R) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=n_steps)
    t0 = time.time(); agg = {}
    for step in range(n_steps):
        idx = rng.choice(len(R), bs, p=w)
        b = batch([R[i] for i in idx], dev)
        L = losses(model(b[0], b[1]), *b)
        loss = sum(L.values())
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        for k, v in L.items():
            agg[k] = agg.get(k, 0) * 0.98 + 0.02 * float(v)
        if log and step % 200 == 0:
            print(f"step {step}/{n_steps} " + " ".join(f"{k} {v:.3f}" for k, v in agg.items()) + f" ({time.time() - t0:.0f}s)",
                  flush=True)
    torch.save(model.state_dict(), out)
    return model


@torch.no_grad()
def predict(model, R, dev="cpu", bs=64):
    model.eval()
    P, EV, LV = [], [], []
    for i in range(0, len(R), bs):
        rs = R[i:i + bs]
        b = batch(rs, dev)
        ev, lv, bx, pt = model(b[0], b[1])
        P.append(pt.sigmoid().cpu().numpy())
        T = b[0].shape[1]
        for j, r in enumerate(rs):
            n = len(r["X"])
            EV.append(ev[j, T - n:].softmax(-1).cpu().numpy()); LV.append(lv[j, T - n:].sigmoid().cpu().numpy())
    model.train()
    return np.concatenate(P), EV, LV


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("out"); ap.add_argument("--sets", nargs="+")
    ap.add_argument("--epochs", type=float, default=6); ap.add_argument("--w", nargs="*", default=[])
    a = ap.parse_args()
    if a.cmd == "train":
        W = {k: float(v) for k, v in (x.split("=") for x in a.w)}
        torch.set_num_threads(8)
        train(a.out, a.sets, int(a.epochs), W)
