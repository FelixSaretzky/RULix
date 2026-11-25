"""
The RULix estimator: calibration to a target system (fit) and RUL prediction
(predict). See the package docstring for the user view.

fit() trains nothing. From the run-to-failure train units it reads
  * the channel scaling: mean and std over the first `base_steps` steps of
    every unit (the healthy start), and one global factor that sets the
    median excursion at failure to the model's failure level 1,
  * the time per model step: the median positive decrease of the RUL labels,
  * the lives of the train units in model steps, for the healthy phase,
  * the simulation horizon: SIM_HORIZON_MULT times the longest train unit.

predict() runs the model on the window ending at every `every`-th step and
simulates the health SDE to first passage (rulix.simulate.simulate_rul):
median and q10/q90 over `paths` paths. Between two model steps the RUL counts
down with the elapsed time, so every raw step gets a value from the last
model step at or before it (causal).

A path that the model reads as healthy (X' = 0) needs a waiting time: the
model's operators describe the ramp from the onset of degradation to the
failure only, the time until the onset is not part of the model. Such a path
gets a draw from the residual lives of the train units at the unit's age
(life - age over the train units that lived longer). Where no train unit
lived that long, it keeps its simulated first passage from the degraded part
of the posterior.
"""
import numpy as np
import torch
from huggingface_hub import hf_hub_download

from .model import load_checkpoint
from .simulate import run_model, simulate_rul
from .windows import N_LOAD

# released weights on the Hugging Face Hub, pinned to a revision
REPO, CKPT = "FSaretzky/rulix", "rulix.pt"
REVISION = "1da2bd42ef5f617c1699bc6a1da99b0ecb31a882"

# the simulation runs at most this many times the longest train unit, so a
# test unit may live that much longer than any train unit before its paths
# are cut off
SIM_HORIZON_MULT = 5


def _default_device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _as_units(X, name):
    units = [np.asarray(x, np.float32) for x in X]
    if not units:
        raise ValueError(f"{name} must contain at least one unit")
    F = None
    for i, x in enumerate(units):
        if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
            raise ValueError(f"{name}[{i}] must be a non-empty 2D array (T, F), got shape {x.shape}")
        if not np.isfinite(x).all():
            raise ValueError(f"{name}[{i}] contains NaN or infinite values")
        if F is None:
            F = x.shape[1]
        elif x.shape[1] != F:
            raise ValueError(f"{name}[{i}] has {x.shape[1]} channels, expected {F}")
    return units


class RULix:
    """Zero-shot remaining useful life.

        model = RULix().fit(X_train, rul_train)
        pred = model.predict(X_test)

    ckpt        local checkpoint file. None: the released weights from the
                Hugging Face Hub (downloaded once, then cached)
    every       one model step = `every` time steps (thins long recordings)
    base_steps  number of initial steps per train unit taken as healthy
    paths       simulated paths per query step
    seed        seed of the simulation
    device      PyTorch device ("cuda", "mps", "cpu"). None selects an
                available GPU and falls back to CPU

    The defaults are the configuration of the paper.
    """

    def __init__(self, ckpt=None, every=1, base_steps=20, paths=256, seed=0, device=None):
        if every < 1 or base_steps < 1 or paths < 1:
            raise ValueError("every, base_steps and paths must be positive integers")
        self.ckpt = ckpt or hf_hub_download(REPO, CKPT, revision=REVISION)
        self.every, self.base_steps, self.paths, self.seed = every, base_steps, paths, seed
        self.device = device or _default_device()

    def fit(self, X, rul):
        """X: list of (T, F) arrays, rul: list of (T,) arrays, one per train
        unit. The units must run to failure: the last step is the failure."""
        xs_raw = _as_units(X, "X")
        ruls = [np.asarray(r, np.float32) for r in rul]
        if len(ruls) != len(xs_raw):
            raise ValueError(f"X has {len(xs_raw)} units, rul has {len(ruls)}")
        for i, (x, r) in enumerate(zip(xs_raw, ruls)):
            if r.ndim != 1 or len(r) != len(x):
                raise ValueError(f"rul[{i}] must have shape ({len(x)},), got {r.shape}")
            if not np.isfinite(r).all():
                raise ValueError(f"rul[{i}] contains NaN or infinite values")

        e, b = self.every, self.base_steps
        # per unit: its model steps and the model step of its failure
        units = [(x[::e], (len(x) - 1) // e) for x in xs_raw]
        early = np.concatenate([z[:b] for z, _ in units])
        self.mean, std = early.mean(0), early.std(0)
        self.std = np.where(std > 1e-8, std, 1.0)
        exc = [np.linalg.norm((z[max(f - 4, 0):f + 1].mean(0) - z[:b].mean(0)) / self.std)
               for z, f in units]
        med_exc = float(np.median(exc))
        if not np.isfinite(med_exc) or med_exc <= 0.0:
            raise ValueError("Train units show no sensor excursion between start and failure")
        self.g = 1.0 / med_exc
        # RUL units per model step: median of all positive label decreases
        # (robust to capped labels), times `every`
        drops = np.concatenate([d[d > 0] for r in ruls for d in [-np.diff(r)]])
        self.rul_per_step = e * float(np.median(drops)) if len(drops) else e
        # train lengths only, no test labels
        self.sim_horizon = int(np.ceil(float(SIM_HORIZON_MULT) * max(len(x) for x in xs_raw) / e))
        # the train units' lives in model steps (failure step plus what its label
        # still counts), for the healthy phase
        self.lives = np.array([f + float(r[min(f * e, len(r) - 1)]) / self.rul_per_step
                               for (_, f), r in zip(units, ruls)])
        self._model = load_checkpoint(self.ckpt).to(self.device).eval()
        self._n_features = xs_raw[0].shape[1]
        if self._n_features + N_LOAD > self._model.cfg.in_channels:
            raise ValueError(f"{self._n_features} channels + {N_LOAD} load slots exceed the model's "
                             f"{self._model.cfg.in_channels} input channels")
        return self

    def _first_passage(self, r, ages):
        """First-passage times (windows, paths) in model steps for the model outputs r of
        windows ending at the model steps `ages`."""
        rng = np.random.default_rng(self.seed)
        # the degraded part of the posterior on every path, then the healthy paths
        # (P(healthy) of them, as simulate_rul draws them) from the fleet
        th = simulate_rul({**r, "p0": np.zeros_like(r["p0"])}, self.paths, self.sim_horizon, rng)
        mix = np.random.default_rng([self.seed, 1])
        healthy = mix.random(th.shape) < r["p0"][:, None]
        for w, age in enumerate(ages):
            left = self.lives[self.lives > age] - age
            if len(left) and healthy[w].any():
                th[w, healthy[w]] = mix.choice(left, int(healthy[w].sum()))
        return th

    def predict(self, X):
        """Per unit a dict {"rul": median, "q10", "q90"} with one (T,) array each:
        the quantiles of the simulated first-passage times at every step, in the
        units of the RUL labels."""
        if not hasattr(self, "_model"):
            raise RuntimeError("Call fit() before predict()")
        X = _as_units(X, "X")
        if X[0].shape[1] != self._n_features:
            raise ValueError(f"X has {X[0].shape[1]} channels, expected {self._n_features} from fit()")
        e = self.every
        # the inputs in the model's units, thinned to model steps
        xs = [((x[::e] - self.mean) / self.std * self.g).astype(np.float32) for x in X]
        r = run_model(self._model, xs, self.device)
        ages = np.concatenate([np.arange(len(x)) for x in xs])
        th = self._first_passage(r, ages) * self.rul_per_step
        q = np.quantile(th, [0.5, 0.1, 0.9], axis=1)               # (3, draws in unit order)
        out, a = [], 0
        for x in X:
            # between two model steps the RUL counts down with the elapsed time
            t = np.arange(len(x))
            k = t // e
            elapsed = (t - k * e) * self.rul_per_step / e
            out.append(dict(zip(("rul", "q10", "q90"), np.maximum(q[:, a + k] - elapsed, 0.0))))
            a += k[-1] + 1
        return out
