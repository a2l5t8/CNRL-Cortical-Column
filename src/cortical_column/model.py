"""One shared CoNeX graph with canonical training and prediction APIs."""

from dataclasses import asdict, dataclass

import torch
from conex import Neocortex, PreSpikeCatcher, SynapseInit, WeightInitializer
from pymonntorch import SynapseGroup

from .behaviors.network import ImageTrial, RewardPulse
from .behaviors.synapse import (
    DenseDendriticInput,
    PairSTDP,
    PooledBurstInput,
    PoolSpikes,
    SequenceContext,
    SequenceSTDP,
)
from .layers.DecisionLayer import DecisionLayer
from .layers.L4 import L4, fixation_geometry
from .layers.L23 import L23
from .layers.L56 import L56

SIMULATION_PROTOCOL = "live-fixations-v1"


@dataclass
class Config:
    classes: int = 2
    maps: int = 25
    kernel_size: int = 19
    pool: int = 5
    winners: int = 12
    sensory_steps: int = 32
    decision_steps: int = 256
    learning_rate: float = 0.025
    decision_gain: float | None = None
    seed: int = 42
    device: str = "cuda"
    grid: int = 3
    l4_learning_rate: float = 0.015
    race_temperature: float = 0.01
    winners_per_site: int | None = None
    location_control: str = "correct"
    binding_steps: int = 5
    background: float = 0.4
    train_inferred: bool = False
    sequence_gain: float = 0.5


class Column:
    """Train and predict with a shared CoNeX/PymoNNtorch network.

    ``train`` performs learning and returns per-epoch metrics. ``predict``
    returns CPU class indices without modifying learned state. Both methods
    initialize the network automatically if it has not been initialized yet.
    """

    def __init__(self, config=None):
        self.config = config or Config()
        c = self.config
        if c.location_control not in {"correct", "all-active"}:
            raise ValueError("Unknown readout location control")
        if c.binding_steps < 1 or c.sequence_gain < 0 or c.race_temperature <= 0:
            raise ValueError("Binding duration and recurrence gain must be valid")
        if min(c.classes, c.maps, c.sensory_steps, c.decision_steps) < 1:
            raise ValueError("Population sizes and simulation windows must be positive")
        if not 1 <= c.winners <= c.maps * c.pool**2:
            raise ValueError("Winner count must fit the pooled feature population")
        if c.winners_per_site is not None and not 1 <= c.winners_per_site <= c.maps:
            raise ValueError(
                "Per-site winner limit must fit the number of feature maps"
            )
        patch_size, self.centers = fixation_geometry(c.grid)
        if not 1 <= c.kernel_size <= patch_size or c.pool < 1:
            raise ValueError(
                "Kernel must fit the glimpse and pooling side must be positive"
            )

        self.net = Neocortex(device=c.device, behavior={10: RewardPulse()})
        self.net.batch_size = 1
        self.net.infer_location = False
        self.net.sequence_gain = c.sequence_gain
        self.net.learn_sequence = False
        kernels = torch.rand(
            c.maps,
            1,
            c.kernel_size,
            c.kernel_size,
            generator=torch.Generator().manual_seed(c.seed),
        )
        self.l4 = L4(self.net, kernels, c, patch_size)
        self.l23 = L23(
            self.net,
            c.maps * c.pool**2,
            c.winners,
            sites=c.pool**2,
            winners_per_site=c.winners_per_site,
        )
        self.l56 = L56(
            self.net,
            c.classes,
            c.grid,
            background=c.background,
        )
        self._connect_context()
        gain = c.decision_gain
        if c.location_control == "all-active":
            # Total balanced current is averaged over the simultaneously active banks.
            gain = (0.9 / c.winners if gain is None else gain) / len(self.centers)
        self.decision = DecisionLayer(
            self.net,
            self.l23,
            self.l56,
            c.classes,
            c.winners,
            lr=c.learning_rate,
            gain=gain,
            seed=c.seed,
            grid=c.grid,
            all_active=c.location_control == "all-active",
            race_temperature=c.race_temperature,
        )
        if c.sequence_gain:
            self.sequence = SynapseGroup(
                net=self.net,
                src=self.l56.neurons,
                dst=self.l56.neurons,
                tag="Proximal",
                behavior={
                    2: SynapseInit(),
                    3: WeightInitializer(
                        weights=torch.zeros(
                            self.l56.neurons.size,
                            self.l56.neurons.size,
                            device=self.net.device,
                        )
                    ),
                    180: SequenceContext(),
                    500: SequenceSTDP(),
                },
            )
        self.stages = {"l4", "bindings", "decision"}
        self.history = []
        self._shuffle_generator = torch.Generator().manual_seed(c.seed + 10000)
        self.trial = ImageTrial(self)
        self.net.add_behavior(5, self.trial, initialize=False)

    def _connect_context(self):
        self.l4.feedforward = SynapseGroup(
            net=self.net,
            src=self.l4.neurons,
            dst=self.l23.neurons,
            tag="Proximal",
            behavior={
                2: SynapseInit(),
                180: PooledBurstInput(),
                280: PoolSpikes(pool=self.config.pool),
            },
        )
        for source, layer, scale in (
            (self.l56.neurons, self.l23, self.config.winners),
            (self.l23.neurons, self.l56, 1),
        ):
            layer.apical = SynapseGroup(
                net=self.net,
                src=source,
                dst=layer.neurons,
                tag="Apical",
                behavior={
                    2: SynapseInit(),
                    3: WeightInitializer(
                        weights=torch.zeros(
                            source.size, layer.neurons.size, device=self.net.device
                        )
                    ),
                    180: DenseDendriticInput(),
                    420: PreSpikeCatcher(),
                    500: PairSTDP(scale=scale),
                },
            )

    def initialize(self):
        """Initialize once; explicit ``net.initialize()`` is also supported."""
        if not hasattr(self.l4.conv, "raw_weights"):
            self.net.initialize(info=False, warnings=False)
        return self

    def plasticity(self, stages=("l4", "bindings", "decision")):
        """Select the pathways that learn during subsequent training calls."""
        stages = set(stages)
        if stages - {"l4", "bindings", "decision"}:
            raise ValueError("Unknown plasticity stage")
        self.stages = stages
        return self

    @staticmethod
    def _images(images):
        if images.ndim == 2:
            images = images.unsqueeze(0)
        if images.ndim != 3 or tuple(images.shape[1:]) != (80, 80):
            raise ValueError("Expected rate images with shape (N, 80, 80)")
        return images

    def _labels(self, labels, count):
        labels = torch.as_tensor(labels, dtype=torch.long).cpu()
        if labels.ndim != 1 or len(labels) != count:
            raise ValueError("Provide one class index per image")
        if ((labels < 0) | (labels >= self.config.classes)).any():
            raise ValueError("Class index is outside the configured class range")
        return labels

    @torch.no_grad()
    def train(
        self,
        images,
        labels,
        *,
        epochs=1,
        batch_size=32,
        shuffle=True,
        seed=None,
        validation_data=None,
        validation_batch_size=None,
        diagnostic_cue=False,
        callback=None,
    ):
        """Learn from rate images and return this call's epoch metrics.

        Labels supply the training-only frame cue and external scalar reward.
        Optional ``callback(column, metrics)`` runs after each completed epoch.
        The selected plasticity stages remain enabled for every training batch.
        """
        images = self._images(images)
        labels = self._labels(labels, len(images))
        if not len(images) or epochs < 1 or batch_size < 1:
            raise ValueError(
                "Training requires images, positive epochs and positive batch size"
            )
        if validation_batch_size is None:
            validation_batch_size = batch_size
        if validation_batch_size < 1:
            raise ValueError("Validation batch size must be positive")
        if validation_data is not None:
            validation_images = self._images(validation_data[0])
            validation_labels = self._labels(validation_data[1], len(validation_images))
            if not len(validation_images):
                raise ValueError("Validation data must not be empty")
        if seed is not None:
            self._shuffle_generator.manual_seed(seed)
        self.initialize()
        results = []
        for _ in range(epochs):
            order = (
                torch.randperm(len(images), generator=self._shuffle_generator)
                if shuffle
                else torch.arange(len(images))
            )
            correct = 0
            for indices in order.split(batch_size):
                predictions = self._run_trial(
                    images[indices], labels[indices], training=True
                )
                correct += int((predictions.cpu() == labels[indices]).sum())
            metrics = {
                "epoch": len(self.history) + 1,
                "training_accuracy": correct / len(images),
            }
            if validation_data is not None:
                if diagnostic_cue:
                    cued = self.predict(
                        validation_images, batch_size=validation_batch_size, cue=True
                    )
                    metrics["cued_accuracy"] = int(
                        (cued == validation_labels).sum()
                    ) / len(validation_labels)
                predictions = self.predict(
                    validation_images, batch_size=validation_batch_size
                )
                metrics["validation_accuracy"] = int(
                    (predictions == validation_labels).sum()
                ) / len(validation_labels)
            self.history.append(metrics)
            results.append(dict(metrics))
            if callback is not None:
                callback(self, dict(metrics))
        return results

    @torch.no_grad()
    def predict(self, images, *, batch_size=128, seed=None, cue=False, trace=False):
        """Return cue-free predictions, or the real cumulative spike counts per fixation."""
        images = self._images(images)
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        self.initialize()
        # Validation can use a separate, reproducible retinal realization.
        generator = self.l4.encoder_generator
        if seed is not None:
            state = generator.get_state()
            generator.manual_seed(seed)
        try:
            predictions = [
                self._run_trial(batch, cue=cue, trace=trace).cpu()
                for batch in images.split(batch_size)
                if len(batch)
            ]
        finally:
            if seed is not None:
                generator.set_state(state)
        if predictions:
            return torch.cat(predictions)
        return (
            torch.empty((0, len(self.centers), self.config.classes))
            if trace
            else torch.empty(0, dtype=torch.long)
        )

    def _run_trial(self, images, labels=None, training=False, cue=False, trace=False):
        steps = self.trial.start(
            images, labels, training=training, cue=cue, trace=trace
        )
        self.net.simulate_iterations(steps, measure_block_time=False)
        return (
            torch.stack(self.trial.spike_counts, dim=1)
            if trace
            else self.trial.predictions
        )

    def state_dict(self):
        """Serialize learned state without pickling framework objects."""
        self.initialize()
        return {
            "format": "framework-column-v1",
            "simulation_protocol": SIMULATION_PROTOCOL,
            "config": asdict(self.config),
            "kernels": self.l4.kernels,
            "wins": self.l4.conv.wins.cpu(),
            "context": {
                "raw_forward": self.l23.apical.raw.cpu(),
                "raw_reverse": self.l56.apical.raw.cpu(),
                "forward": self.l23.apical.weights.cpu(),
                "reverse": self.l56.apical.weights.cpu(),
            },
            "decision": self.decision.state_dict(),
            "sequence": {
                "transition": self.sequence.weights.cpu(),
                "onset": self.sequence.onset.cpu(),
            }
            if hasattr(self, "sequence")
            else None,
            "history": self.history,
            "plasticity": sorted(self.stages),
            "encoder_generator": self.l4.encoder_generator.get_state(),
            "shuffle_generator": self._shuffle_generator.get_state(),
        }

    def save(self, path):
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path, device="cuda"):
        """Restore new checkpoints and the existing framework-column-v1 files."""
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("format") != "framework-column-v1":
            raise ValueError("Not a framework column checkpoint")
        options = dict(state["config"], device=device)
        if not options.pop("reference_frames", True) or options.pop(
            "direct_readout", False
        ):
            raise ValueError(
                "This release requires the location-coincidence architecture"
            )
        # Load verified checkpoints from the previous release. The other
        # experimental implementations remain in that archive.
        for key, expected in {
            "encoder": "poisson",
            "binding_mode": "natural",
            "windowed_l4": True,
            "burst_race": True,
            "stochastic_decision": False,
            "context_settle_steps": 0,
        }.items():
            if options.pop(key, expected) != expected:
                raise ValueError(f"Checkpoint uses archived {key} configuration")
        options.pop("noise", None)
        options.pop("cue_free", None)
        model = cls(Config(**options))
        model.initialize()
        model.l4.conv.raw_weights.copy_(state["kernels"].to(device))
        model.l4.stdp.scale(model.l4.conv)
        model.l4.conv.wins.copy_(state["wins"].to(device))
        for synapse, raw_key, weight_key in (
            (model.l23.apical, "raw_forward", "forward"),
            (model.l56.apical, "raw_reverse", "reverse"),
        ):
            synapse.raw = state["context"][raw_key].to(device).clone()
            synapse.weights = state["context"][weight_key].to(device).clone()
        if state.get("sequence") is not None:
            model.sequence.weights.copy_(state["sequence"]["transition"].to(device))
            model.sequence.onset.copy_(state["sequence"]["onset"].to(device))
        model.decision.w = state["decision"]["w"].to(device).clone()
        model.net.baseline = state["decision"]["reward_baseline"]
        if torch.device(state["config"]["device"]).type == torch.device(device).type:
            model.decision.generator.set_state(state["decision"]["generator"].cpu())
        model.history = state.get("history", [])
        model.plasticity(state.get("plasticity", ("l4", "bindings", "decision")))
        if (
            "encoder_generator" in state
            and torch.device(state["config"]["device"]).type
            == torch.device(device).type
        ):
            model.l4.encoder_generator.set_state(state["encoder_generator"])
        if "shuffle_generator" in state:
            model._shuffle_generator.set_state(state["shuffle_generator"])
        return model
