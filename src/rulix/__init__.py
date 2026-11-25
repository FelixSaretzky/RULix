"""
RULix: zero-shot remaining useful life (RUL) from a synthetically pretrained
xLSTM model.

    from rulix import RULix, load_example
    X_train, rul_train, X_test, rul_test = load_example()
    model = RULix().fit(X_train, rul_train)
    pred = model.predict(X_test)

X_train and X_test are lists with one array (T, F) per unit: T time steps,
F <= 30 sensor channels, no NaN. rul_train holds each train unit's RUL at
every step (T,). The train units must run to failure: their last step is
taken as the failure. fit() trains nothing. It only calibrates: it scales the
channels so that the train units start at 0 and fail at the model's failure
level 1, reads the RUL units per time step from the labels and keeps the
lives of the train units for the healthy phase. predict() returns, per test
unit, the median RUL and the 10 % and 90 % quantiles at every step.

The model's operating-load inputs stay constant: units under varying load are
outside what this version handles. Long recordings can be thinned with `every`
(one model step = `every` time steps). Inference uses an available PyTorch GPU
(CUDA or Apple Silicon MPS) and falls back to CPU, or pass `device` explicitly.
The weights are fetched from the Hugging Face Hub on first use (cached
afterwards), or pass a local checkpoint as `ckpt`.
"""
from .adapter import RULix
from .example import load_example

__version__ = "0.1.0"
__all__ = ["RULix", "load_example"]
