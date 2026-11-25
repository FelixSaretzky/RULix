"""
From unit trajectories to remaining useful life: model readout at every step
and first-passage simulation of the health SDE.
"""
import numpy as np
import torch

from .windows import STATS_WARMUP, pack_windows

# grid over the health X' in [0, 1] on which the operator curves are read
GRID = np.linspace(0.0, 1.0, 65, dtype=np.float64).astype(np.float32)
# the model predicts the standardised log of the operators: log(v + LOG_EPS)
DYN_LOG_MEAN, DYN_LOG_STD, LOG_EPS = -5.0, 2.0, 1e-6


def _decode_ops(sde_mu):
    ops = sde_mu * DYN_LOG_STD + DYN_LOG_MEAN
    return (ops.exp() - LOG_EPS).clamp(min=0.0)


def run_model(model, xs, device, batch_size=64):
    """Model outputs at every model step of every unit in ``xs`` (list of
    (L, F) float32 arrays): p0 = P(healthy), mu and sd of the health X' given
    degraded, and the drift and diffusion curves mu_op, sg_op on GRID.

    For steps ``STATS_WARMUP - 1 .. min(L, context_length) - 1`` the causal
    normalisation and causal encoder states are shared across all query steps,
    so the xLSTM encoder runs once per unit instead of once per step.
    """
    mc = model.cfg
    W, C = mc.context_length, mc.in_channels
    grid = torch.from_numpy(GRID).to(device)
    res = {k: [] for k in ("p0", "mu", "sd", "mu_op", "sg_op")}

    def _append(p0, mu, sd, ops):
        for k, v in zip(res, (p0, mu, sd, ops[..., 0], ops[..., 1])):
            res[k].append(v.float().cpu().numpy())

    def _run_batch(seqs, window):
        b = {k: v.to(device) for k, v in pack_windows(seqs, window, C).items()}
        out = model(b["x"], b["mean"], b["std"], b["mask"], grid)
        idx = b["last_idx"][:, None]
        q = lambda t: t.gather(1, idx).squeeze(1)
        _append(torch.sigmoid(q(out["health_logit0"])),
                q(out["health_mu"]),
                q(out["health_log_std"]).exp(),
                _decode_ops(out["sde_mu"]))

    with torch.no_grad():
        for u in xs:
            L = len(u)
            n_short = min(L, STATS_WARMUP - 1)
            # warm-up prefix (k < STATS_WARMUP - 1): window length varies per step
            if n_short > 0:
                _run_batch([u[:k + 1] for k in range(n_short)], n_short)

            # causal prefix (STATS_WARMUP - 1 <= k < min(L, W)): single encoder pass
            n_pref = min(L, W)
            if n_pref > n_short:
                b = {k: v.to(device) for k, v in pack_windows([u[:n_pref]], n_pref, C).items()}
                h = model.encode(b["x"], b["mean"], b["std"])        # (1, n_pref, D)
                hh = model.health_head(h[0, n_short:])               # (M, 3)
                p0 = torch.sigmoid(hh[:, 2])
                mu = hh[:, 0]
                sd = hh[:, 1].clamp(-5.0, 0.0).exp()
                ks = range(n_short, n_pref)
                pos = torch.arange(n_pref, device=device)[None]
                ops_parts = []
                for a in range(0, len(ks), batch_size):
                    part = ks[a:a + batch_size]
                    t_end = part[-1] + 1
                    hb = h[:, :t_end].expand(len(part), -1, -1)
                    kt = torch.tensor(list(part), device=device)[:, None]
                    mk = pos[:, :t_end] <= kt
                    ops_parts.append(_decode_ops(model.dyn_head(hb, mk, grid)))
                _append(p0, mu, sd, torch.cat(ops_parts, dim=0))

            # sliding tail (k >= W): window start shifts, run standard batches
            if L > W:
                for a in range(W, L, batch_size):
                    seqs = [u[k - W + 1:k + 1] for k in range(a, min(a + batch_size, L))]
                    _run_batch(seqs, W)

    return {k: np.concatenate(v) for k, v in res.items()}


def simulate_rul(r, n_paths, horizon, rng, thr=1.0):
    """First-passage times (windows, n_paths) of X' through thr: Euler-Maruyama
    with one step per model step, reflecting at 0, started from the
    zero-inflated health posterior. Paths that have not failed after `horizon`
    steps get `horizon`."""
    p0, mu, sd, mo, so = r["p0"], r["mu"], r["sd"], r["mu_op"], r["sg_op"]
    Nw, G = mo.shape
    healthy = rng.random((Nw, n_paths)) < p0[:, None]
    x = mu[:, None] + sd[:, None] * rng.standard_normal((Nw, n_paths))
    x = np.where(healthy, 0.0, np.clip(x, 0.0, None))
    t_hit = np.full((Nw, n_paths), float(horizon))
    done = x >= thr
    t_hit[done] = 0.0
    rows = np.arange(Nw)[:, None]
    gm = G - 1
    for t in range(1, horizon + 1):
        if done.all():
            break
        u = np.clip(x, 0.0, 1.0) * gm
        i0 = np.minimum(u.astype(np.int64), gm - 1)
        fr = u - i0
        m = mo[rows, i0] * (1 - fr) + mo[rows, i0 + 1] * fr
        s = so[rows, i0] * (1 - fr) + so[rows, i0 + 1] * fr
        x = np.maximum(x + m + s * rng.standard_normal(x.shape), 0.0)
        new = (~done) & (x >= thr)
        t_hit[new] = t
        done |= new
    return t_hit
