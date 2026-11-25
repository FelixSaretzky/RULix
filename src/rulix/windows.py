"""
Windows and causal per-channel input normalisation.

Each model input is a left-aligned, right-padded window of ``window`` steps:
real steps occupy ``0..n_real-1`` (``mask`` True) and trailing pads are zero.
With a causal encoder the trailing pads never reach a real step's hidden state.

Process channels fill the first ``F`` slots of the ``channels``-slot frame
(unused slots stay zero) and are z-scored per window with causal expanding
statistics. The last ``N_LOAD`` slots carry a constant operating load of 1.0.
"""
import torch

STD_FLOOR = 1e-4
N_LOAD = 2              # load channels, always the last slots
STATS_WARMUP = 8
_LOAD_LOG_STD = float(torch.tensor(STD_FLOOR, dtype=torch.float32).log())


def _expanding_stats(x, m):
    """Causal mean and std, (B, T, C): at step t over the real steps 0..t.

    Real steps must be left-aligned (0..n_real-1). Steps before the end of
    the warm-up take the statistics of steps 0..STATS_WARMUP-1, so a two-point
    std does not blow up the earliest inputs. The sums run in float64 around
    the warm-up mean, which keeps var = E[x^2] - E[x]^2 free of cancellation
    for sensors with a large offset.
    """
    C = x.shape[2]
    x64, m64 = x.double(), m.double()
    n_real = m64[..., 0].sum(1).long().clamp(min=1)                  # (B,)
    k = n_real.clamp(max=STATS_WARMUP)                               # (B,)
    pos = torch.arange(x.shape[1], device=x.device)[None]            # (1, T)
    first = m64 * (pos < k[:, None]).double()[..., None]
    ref = (x64 * first).sum(1, keepdim=True) \
        / first.sum(1, keepdim=True).clamp(min=1)
    xc = (x64 - ref) * m64
    n = m64.cumsum(1).clamp(min=1)
    mean_c = xc.cumsum(1) / n
    var = ((xc ** 2).cumsum(1) / n - mean_c ** 2).clamp(min=0)
    src = torch.minimum(torch.maximum(pos, (k - 1)[:, None]), (n_real - 1)[:, None])
    idx = src[..., None].expand(-1, -1, C)
    mean = (mean_c.gather(1, idx) + ref).float()
    std = var.gather(1, idx).sqrt().float()
    return mean, std


def pack_windows(seqs, window, channels):
    """Build one normalised model batch from a list of (n_real, F) float32
    arrays with ``1 <= n_real <= window``."""
    B, F = len(seqs), seqs[0].shape[1]
    n_slots = channels - N_LOAD
    raw = torch.zeros(B, window, F)
    mask = torch.zeros(B, window, dtype=torch.bool)
    last_idx = torch.empty(B, dtype=torch.long)
    for j, seq in enumerate(seqs):
        n = len(seq)
        raw[j, :n] = torch.from_numpy(seq)
        mask[j, :n] = True
        last_idx[j] = n - 1

    m = mask.unsqueeze(-1).float()                                   # (B, T, 1)
    p_mean, p_std = _expanding_stats(raw, m)
    p_sd = p_std.clamp(min=STD_FLOOR)

    x = torch.zeros(B, window, channels)
    mean = torch.zeros_like(x)
    lstd = torch.zeros_like(x)
    x[..., :F] = (raw - p_mean) / p_sd * m
    mean[..., :F] = p_mean * m
    lstd[..., :F] = p_sd.log() * m
    # constant load of 1.0 on real steps: normalised value 1, mean 1, log std log(STD_FLOOR)
    x[..., n_slots:] = m
    mean[..., n_slots:] = m
    lstd[..., n_slots:] = _LOAD_LOG_STD * m
    return dict(x=x, mask=mask, mean=mean, std=lstd, last_idx=last_idx)
