"""Synthetic run-to-failure example bundled with the package."""
from importlib.resources import files

import numpy as np


def load_example():
    """Return (X_train, rul_train, X_test, rul_test) for the quickstart example.

    27 synthetic run-to-failure units from the pretraining prior (8 sensors,
    constant load): 23 units for calibration and 4 test units.
    """
    with files(__package__).joinpath("data", "prior_units.csv").open("r", encoding="utf-8") as f:
        a = np.loadtxt(f, delimiter=",", skiprows=1)
    units = [a[a[:, 0] == u] for u in np.unique(a[:, 0])]
    X = [u[:, 2:-1] for u in units]          # columns: unit, t, s1..s8, rul
    rul = [u[:, -1] for u in units]
    return X[:-4], rul[:-4], X[-4:], rul[-4:]
