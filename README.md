# Learning What and Where: A Spiking Cortical Column Model for Object Recognition Across Saccades

**Paper:** forthcoming · **DOI:** forthcoming · [Project repository](https://github.com/a2l5t8/CNRL-Cortical-Column)

A spiking cortical-column model that learns visual features and their spatial associations from sequences of image fixations. The model uses [CoNeX](https://github.com/cnrl/CoNeX) and [PymoNNtorch](https://github.com/cnrl/PymoNNtorch) to assemble its populations, synapses, and local plasticity rules. Experiments cover MNIST and the Faces_easy/Motorbikes classes of Caltech-101.

## Model

| Population | Function | Plasticity |
| --- | --- | --- |
| L4 | Convolutional IF feature extraction from retinal spikes, followed by spatial pooling | Competitive, soft-bounded convolutional STDP |
| L2/3 | Sparse pooled features with local and global competition | Reciprocal apical STDP with L5/6 |
| L5/6 | Class-specific reference frames and spatial context | Reciprocal apical STDP and causal recurrent timing plasticity |
| Decision | Excitatory feature–location coincidence relays, balancing inhibition and cumulative spiking evidence | Dopamine-modulated STDP |

Each fixation is represented by a 35 × 35 crop for the default 3 × 3 scan. Preprocessing applies grayscale resizing and a difference-of-Gaussians filter. A device-aware implementation of CoNeX SimplePoisson converts the normalized intensity into independent spike events with unit probability scale.

During training, a motor cue selects a fixation site and a class cue selects the appropriate reference frame. L2/3 and L5/6 spike according to their membrane dynamics; reciprocal synaptic traces learn from the resulting spike timings. The default configuration enables all plastic pathways in every training batch. No gradient optimizer or supervised decision current is used by the spiking model.

At inference, both external cues are disabled. The column uses learned feature–location associations, a uniform proximal pulse and, in the validated sequence-context configuration, recurrent L5/6 input learned from consecutive location spikes. The trial-onset state provides the first recurrent prediction; subsequent predictions use the preceding L5/6 activity. This internal scan context is specific to the learned fixation sequence. It is an extension of the feature-only reference-frame inference described in the manuscript draft.

The decision neurons integrate IF input and accumulate actual spikes. At training time, competition samples a terminal spike using a rate proportional to the exponential of cumulative spike evidence. The presynaptic trace and the difference between the terminal spike and its expected probability form the eligibility term. A scalar reward minus its running baseline supplies dopamine. Their product updates the decision synapse. At inference, the largest spike count determines the prediction. The earlier centered, window-based reward-STDP and terminal-voltage variants remain selectable for comparison.

The without-location control retains the populations, trainable connections and plasticity of the with-location network. Every position bank is active at its readout, with its gain divided by the number of fixation sites.

The default accelerated L4 behavior integrates the complete train of discrete retinal spikes in one linear convolution and computes the resulting IF release counts. Each batch generates fresh input spike trains and updates the kernels. The optional time-step implementation uses native CoNeX convolution, spiking, pooling and trace behaviors. Both execute through the framework's simulation loop.

## Installation

Use Python 3.11 or newer in a fresh virtual environment. The verified runtime was PyTorch 2.9.1 with CUDA 12.6, CoNeX 0.1.5, PymoNNtorch 0.1.4 and an NVIDIA RTX 4060 Laptop GPU.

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

For CPU-only execution, install the PyTorch CPU wheels using `--index-url https://download.pytorch.org/whl/cpu` and pass `--device cpu` to an experiment. The bundled CoNeX wheel contains the same Python source as the validated installation, including its original MIT license.

Verify imports and the device:

```bash
python -c "import torch; from conex import Neocortex, PreSpikeCatcher; from cortical_column import Column; print(torch.__version__, torch.cuda.is_available())"
python -m unittest discover -s tests -v
```

On Windows use the virtual-environment Python for these commands, or activate that environment first. Run the following experiments from the repository root.

## Data

Datasets are downloaded by torchvision when absent. Existing datasets can be supplied with `--data PATH`, pointing to the parent directory containing `mnist/` and `caltech/`.

- MNIST grid–kernel experiments use a disjoint 6,000-image training subset and 1,000-image validation subset of the official training set by default. Use `--full` for the official 60,000/10,000 train/test protocol.
- Full Caltech experiments use all 435 Faces_easy and 798 Motorbikes images, split into 993 training and 240 evaluation images. The quick subset uses up to 200 per class with a training/validation split.
- Face localization uses the uncropped Faces images and Caltech bounding-box annotations. Its default evaluation includes the validation photographs only, matching the Faces_easy source indices.

Datasets and generated checkpoints are excluded from source control.

## Training and inference

Train a fresh model, retaining a checkpoint and actual L4 kernel snapshots after each epoch:

```bash
python -m experiments.train --dataset mnist --train-limit 6000 --val-limit 1000 --epochs 10 --grid 3 --kernel 19 --batch-size 64 --output results/mnist
python -m experiments.train --dataset caltech --full --epochs 10 --grid 3 --kernel 19 --batch-size 48 --output results/caltech
```

Train a corresponding all-active location control:

```bash
python -m experiments.train --dataset mnist --train-limit 6000 --val-limit 1000 --epochs 10 --batch-size 64 --without-location --output results/mnist_no_location
```

Change `--maps`, `--kernel`, `--grid`, `--pool` or `--winners` to study architectural capacity. To disable the sequential recurrent input and test feature-only cue-free inference, use `--sequence-gain 0`; add `--train-inferred` to train the readout from inferred sites. For layer-wise learning, pass `--stages l4`, `--stages bindings`, or any combination. All three are enabled by default. The paired-pulse and retinal baselines can be selected with `--binding clamped` or `--encoder retinal`. The time-step L4 implementation is available with `--native-steps`.

Programmatic use:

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

Each layer accepts the same network instance and builds PymoNNtorch NeuronGroups and SynapseGroups. The central column schedules physiological phases through `net.simulate_iterations()`. Checkpoints store tensors, configuration and RNG state.

## Paper experiments

| Experiment | Entry point |
| --- | --- |
| Fixation grid and kernel size sweep | `python -m experiments.sweep` |
| Sweep matrices and CSV | `python -m experiments.plot_sweep` |
| Repeated recognition runs and statistics | `python -m experiments.recognition` |
| Learned feature maps and convergence | `python -m experiments.feature_convergence` |
| Cue-free feature–location priming | `python -m experiments.priming` |
| Spike-count evidence and disambiguation | `python -m experiments.decision_accumulation` |
| Face localization using candidate windows | `python -m experiments.localization` |

### Grid–kernel sweep

```bash
python -u -m experiments.sweep --shards 4 --shard 1 --grids 1 3 5 7 9 --kernels 7 11 15 19 23 --epochs 10 --seeds 42 --output results/sweep
python -m experiments.plot_sweep --results results/sweep --output results/sweep_figures
```

Use shard 1 on the server and shards 2–4 on the other systems. The planner assigns about half the configurations to shard 1. It skips kernels larger than their glimpse. Results are saved atomically after each completed configuration; rerunning the same command skips completed runs. Add `--dry-run` to inspect assignment, or `--save-checkpoints` to preserve trained weights.

### Repeated full-data recognition

```bash
python -m experiments.recognition --train --datasets caltech mnist --seeds 42 43 44 45 46 --epochs 10 --results results/repeated --output results/recognition.csv
```

This trains each location condition independently and aggregates the final accuracies using sample standard deviation.

### Checkpoint-based analyses

```bash
python -m experiments.feature_convergence --snapshots results/mnist/kernels.pt --features 25 --output results/features
python -m experiments.priming --checkpoint results/mnist/model.pt --dataset mnist --output results/priming
python -m experiments.decision_accumulation --with-location results/mnist/model.pt --without-location results/mnist_no_location/model.pt --dataset mnist --subset --output results/decisions
python -m experiments.localization --checkpoint results/caltech/model.pt --output results/localization
```

Use `--help` for the options of each experiment. Priming records real apical currents and spikes with motor, class and sequence context disabled. The optional graded subthreshold pulse assay is selected with `--pulses 16 --probe 0.49`. Its spike selectivity was weak in the verification runs; current selectivity and the no-probe controls are reported independently. Decision accumulation records measured cumulative spike counts and the nonnegative input-evoked count above the tonic-only baseline. Use `--input-evoked` to plot the latter. Localization scores image windows by the face-minus-motorbike decision spike margin and evaluates the selected windows with IoU.

## Validation

Reduced-data checks using the recurrent spike-count configuration (one training seed, 3 × 3 fixations and 19 × 19 kernels):

| Dataset | Training / validation | Epochs | With location | Without location |
| --- | ---: | ---: | ---: | ---: |
| Caltech-101 | 993 / 240 | 6 | 100.00% | 96.67% |
| MNIST | 6,000 / 1,000 | 7 | 94.10% | 63.40% |

MNIST reached 94.60% at epoch six. A matched retinal-randomness evaluation of the final checkpoint gave 94.50% with the learned sequence and 62.50% when that recurrent current was silenced. Caltech gave 100.00% and 93.75% respectively. These are frozen-checkpoint sequence ablations, distinct from the separately trained without-location controls.

The reduced-data verification logs and the diagnostic variants are included in [results/verification](results/verification). They document comparisons of natural binding, retinal versus Poisson input, the recurrent sequence extension and alternative decision rules. They are single-seed implementation checks. Both control accuracies differ from the earlier manuscript table. The historical accuracy values and complete grid–kernel sweep require independent reproduction with this release configuration.

The validated recurrent spike-count variant is the default. A feature-only inference protocol is also provided, since the current manuscript draft describes location priming from features without the additional recurrent sequence context. The manuscript must reflect the recurrent input and terminal competition if the validated default is reported.

## Repository layout

```text
src/cortical_column/
    model.py
    simulation.py
    layers/
        L4.py
        L23.py
        L56.py
        DecisionLayer.py
    behaviors/
        neurons.py
        synapse.py
        network.py
    data/
    datasets.py
    baseline.py
experiments/
tests/
wheels/
requirements.txt
pyproject.toml
```

## Citation and license

**Manuscript:** *Learning What and Where: A Spiking Cortical Column Model for Object Recognition Across Saccades*. Author list, bibliographic metadata, paper URL and DOI will be added upon publication. The repository license is to be confirmed by the authors before public distribution. The bundled framework dependency retains its original license.
