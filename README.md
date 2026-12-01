<p align="center">
  <img src="docs/rulix_cauldron.gif" width="220"
       alt="A druid's cauldron over a small fire. Instead of steam, health-index curves rise from it and fall to their failure points.">
</p>

<h1 align="center">RULix</h1>

<p align="center">
  <b>A Synthetically Pretrained Foundation Model for Remaining Useful Life Prediction</b>
</p>

<p align="center">
  <i>Like Obelix, RULix fell into the cauldron as a baby: pretrained once on
  synthetic run-to-failure data, it never needs another sip of fine-tuning.</i>
</p>

---

<p align="justify">
RULix predicts the remaining useful life (RUL) of a machine from its sensor
history without being trained on that machine. It is pretrained only on
synthetic run-to-failure data and calibrated with a few run-to-failure units of
the target system.
</p>

## How it works

<p align="center">
  <img src="docs/overview.png" width="100%"
       alt="Overview of RULix: synthetic prior, pretraining, inference on a target unit and simulation of the RUL">
</p>

<p align="justify">
<b>1. Prediction.</b> A 13M-parameter model with an xLSTM encoder reads the
sensor history. The health head estimates the current health state, the
operator head the drift and diffusion of the degradation process.
</p>

<p align="justify">
<b>2. Simulation.</b> 256 paths integrate this SDE with Euler-Maruyama from the
current health state to the failure level. Their first-passage times give the
median RUL and an 80&nbsp;% interval.
</p>

<p align="justify">
<b>Calibration.</b> <code>fit()</code> trains nothing. From a few units recorded
until failure, it takes the sensor scaling, the failure level, the time per
model step and the lifetimes for the healthy phase.
</p>

## Install

```bash
# requires Python >= 3.11
pip install "git+https://github.com/FelixSaretzky/RULix"

# or, in a uv project:
uv add "rulix @ git+https://github.com/FelixSaretzky/RULix"
```

## Quickstart

```python
from rulix import RULix, load_example

X_train, rul_train, X_test, rul_test = load_example()

model = RULix().fit(X_train, rul_train)   # one (T, F) array and its RUL (T,) per unit, recorded until failure
pred = model.predict(X_test)              # per unit: "rul" (median), "q10", "q90" at every step

for y, p in zip(rul_test, pred):
    print(f"life {len(y):3d} steps: MAE {100 * abs(p['rul'] - y).mean() / len(y):4.1f} % of life")
```

<p align="justify">
Each unit is one array of shape <code>(T, F)</code> with at most 30 channels
and no NaN. The weights (<a href="https://huggingface.co/FSaretzky/rulix">rulix.pt</a>,
52 MB) are downloaded on first use. Inference automatically uses a GPU if
available in PyTorch (CUDA or Apple Silicon MPS) and falls back to CPU
otherwise (override with <code>RULix(device="cpu")</code>). The defaults are
the configuration of the paper.
</p>

<p align="center">
  <img src="docs/quickstart.png" alt="Predicted and true RUL of four synthetic test units" width="100%">
</p>

<p align="justify">
<code>load_example()</code> returns 23 synthetic units from the pretraining
prior for calibration and 4 test units, which were picked by hand for
illustration. Results on nine real run-to-failure benchmarks are in the paper.
This version assumes a constant operating load.
</p>

## Citation

```bibtex
@misc{saretzky2026rulix,
      title={RULix: A Synthetically Pretrained Foundation Model for Remaining Useful Life Prediction},
      author={Felix Saretzky and Andreas Pauly and Thomas Engel and Jakob Rehof},
      year={2026},
      eprint={2611.36076},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2611.36076},
}
```

## License

Code and weights are released under the [Apache License 2.0](LICENSE).
