# Learning What and Where: A Spiking Cortical Column Model for Object Recognition Across Saccades

**Paper:** forthcoming | **DOI:** forthcoming | [Repository](https://github.com/a2l5t8/CNRL-Cortical-Column)

A spiking cortical column that learns visual features and their spatial associations from sequences of image fixations. The model uses [CoNeX](https://github.com/cnrl/CoNeX) and [PymoNNtorch](https://github.com/cnrl/PymoNNtorch). Experiments cover MNIST and the Faces_easy/Motorbikes classes of Caltech-101.

## Model

The default configuration consists of nine neuron groups and twelve synapse groups.

| Neuron group | Function |
| --- | --- |
| Retina | Poisson-encoded sensory spikes |
| L4 | Convolutional IF features learned through competitive STDP |
| L23 | Sparse pooled features with reciprocal apical STDP |
| Motor | Training fixation input |
| AnchorCue | Training class input |
| L56 | Class-specific reference frames and learned recurrent context |
| Coincidence | Feature-location coincidence at the decision input |
| InhibitoryRelay | Balanced feedforward inhibition of decision neurons |
| Decision | Cumulative spiking evidence and reward-modulated STDP |

The L4-to-L2/3 synapse pools spikes and computes its input current. Motor and class signals converge directly on L5/6 through dendritic coincidence, and reciprocal apical connections bind locations and visual features. A recurrent L5/6 synapse learns the sequence of fixation sites using timing-dependent plasticity.

Training activates the motor and true-class cues during binding. L2/3 and L5/6 generate their own spikes. All plastic connections are enabled throughout end-to-end training. At inference, both external cues are disabled and the column uses the visual input, proximal background pulse and learned recurrent context. Set sequence gain to zero to assess feature-only inference.

The decision neurons accumulate IF spikes across fixations. A stochastic terminal spike provides the postsynaptic term of the R-STDP eligibility trace during training. Reward minus its running baseline supplies the dopamine signal. During recognition the decision follows the largest spike count. The all-active control uses the same architecture and learning rules, activates every location bank at the decision input, and divides its gain by the number of banks.

## Simulation flow

All nine neuron groups remain enabled in a single PymoNNtorch network. The `ImageTrial` network behavior in `behaviors/network.py` schedules each fixation sequentially. Retina generates Poisson spikes inside its own behavior, the L4-to-L2/3 synapse pools that fixation's spikes, reciprocal L2/3-L5/6 plasticity binds the current sensory observation, and the decision synapses read the most recent feature and location spikes directly. There is no full-scan feature or spike replay buffer.

| Phase | Activity |
| --- | --- |
| Sensory | Retina, convolution, L4 STDP and local pooling |
| Binding (training) | True class and motor cue drive natural reciprocal spikes and STDP |
| Settling and priming | Cue propagation or cue-free recurrent location inference |
| Capture | Feature/location spikes and recurrent trace update |
| Decision | Coincidence, inhibition and accumulation of decision spikes |
| Choose and feedback | Terminal decision spike and scalar dopamine/R-STDP update |

The sensory and decision windows use the verified folded IF implementation: a single framework iteration represents the corresponding complete spike window. Reciprocal binding and location dynamics advance one iteration at a time. This retains the efficient prior convolutional and decision equations while all communication and plasticity occur inside framework iterations.

The column's training and prediction methods invoke `net.simulate_iterations()` exactly once per mini-batch. For direct framework use:

```python
model.net.initialize(info=False, warnings=False)
steps = model.trial.start(images, labels, training=True)
model.net.simulate_iterations(steps)
predictions = model.trial.predictions
```

The same `ImageTrial` behavior runs cue-free inference with `training=False`. Use `model.predict(images, trace=True)` to retrieve genuine cumulative decision spike counts at each fixation.

## Installation

Python 3.11 or newer is required. The verified runtime was PyTorch 2.9.1 with CUDA 12.6, CoNeX 0.1.5, PymoNNtorch 0.1.4 and an RTX 4060 Laptop GPU.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install --no-deps ./wheels/cnrl_conex-0.1.5-py3-none-any.whl
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
```

**Linux**

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install --no-deps ./wheels/cnrl_conex-0.1.5-py3-none-any.whl
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

For CPU-only execution, install PyTorch from the CPU wheel index and use `--device cpu`. Run experiments from the repository root using the virtual-environment Python.

```bash
python -m unittest discover -s tests -v
```

## Datasets

Torchvision downloads the datasets if absent. Use `--data PATH` to specify an existing directory containing `mnist/` and `caltech/`. MNIST sweeps use disjoint 6,000/1,000-image subsets; `--full` selects the official 60,000/10,000 train/test split. Full Caltech uses all 435 Faces_easy and 798 Motorbikes images with a 993/240 train/validation split. Localization evaluates uncropped Faces photographs matching the validation source indices.

## Training

```bash
python -m experiments.train --dataset mnist --train-limit 6000 --val-limit 1000 --epochs 10 --batch-size 64 --output results/mnist
python -m experiments.train --dataset caltech --full --epochs 10 --batch-size 48 --output results/caltech
python -m experiments.train --dataset mnist --train-limit 6000 --val-limit 1000 --epochs 10 --batch-size 64 --without-location --output results/mnist_no_location
```

Adjust `--grid`, `--kernel`, `--maps`, `--pool`, `--winners`, and the two learning rates using the CLI. The three plasticity stages are enabled by default; `--stages l4`, `--stages bindings`, and `--stages decision` select layerwise learning. To train with inferred sites, use `--train-inferred`. Train saves the checkpoint, validation metrics and real kernel snapshots each epoch. Add `--verify` to evaluate the diagnostic cued condition before cue-free validation, reproducing the RNG order used in the verification runs.

Python API:

```python
from cortical_column import Column
from cortical_column.datasets import dataset_config, load_data

train, validation = load_data("mnist", 6000, 1000, root="data")
model = Column(dataset_config("mnist", kernel=19, device="cuda"))
model.net.initialize(info=False, warnings=False)
model.train(*train, epochs=10, batch_size=64, validation_data=validation)
predictions = model.predict(validation[0], batch_size=64, seed=42)
model.save("mnist.pt")
restored = Column.load("mnist.pt", device="cuda")
```

## Experiments

| Experiment | Entry point |
| --- | --- |
| Grid/kernel sweep | `python -m experiments.sweep` |
| Sweep matrices and CSV | `python -m experiments.plot_sweep` |
| Repeated recognition | `python -m experiments.recognition` |
| Feature convergence | `python -m experiments.feature_convergence` |
| Feature-location priming | `python -m experiments.priming` |
| Decision accumulation | `python -m experiments.decision_accumulation` |
| Face localization | `python -m experiments.localization` |
| Recurrent context ablation | `python -m experiments.sequence_ablation` |

```bash
python -u -m experiments.sweep --shards 4 --shard 1 --grids 1 3 5 7 9 --kernels 7 11 15 19 23 --epochs 10 --seeds 42 --output results/sweep
python -m experiments.plot_sweep --results results/sweep --output results/sweep_figures
python -m experiments.recognition --train --datasets caltech mnist --seeds 42 43 44 45 46 --epochs 10 --results results/repeated --output results/recognition.csv
```

Shard 1 receives approximately half the sweep configurations; shards 2-4 share the remainder. Oversized kernels are excluded. Results are saved atomically after completed configurations. Use `--dry-run` to inspect assignment and `--save-checkpoints` to retain trained weights.

```bash
python -m experiments.feature_convergence --snapshots results/mnist/kernels.pt --features 25 --output results/features
python -m experiments.priming --checkpoint results/mnist/model.pt --dataset mnist --output results/priming
python -m experiments.decision_accumulation --with-location results/mnist/model.pt --without-location results/mnist_no_location/model.pt --dataset mnist --subset --output results/decisions
python -m experiments.localization --checkpoint results/caltech/model.pt --output results/localization
```

Priming records apical currents and real spikes with both external cues and recurrent context disabled. Decision accumulation uses actual cumulative decision spikes and includes an optional input-evoked count above the tonic baseline. Localization scores candidate windows using the face-minus-motorbike decision spike margin.

## Repository layout

```text
src/cortical_column/
    model.py
    simulation.py
    layers/                 # L4, L23, L56, DecisionLayer
    behaviors/              # neurons.py, synapse.py, network.py
    data/pipeline.py
    datasets.py
    baseline.py
experiments/
tests/
wheels/
requirements.txt
pyproject.toml
```

## Citation and license

*Learning What and Where: A Spiking Cortical Column Model for Object Recognition Across Saccades*. Author list, publication URL and DOI will be added upon publication. The repository license is to be confirmed by the authors. The bundled CoNeX wheel retains its original MIT license.
