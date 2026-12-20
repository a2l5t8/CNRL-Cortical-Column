"""Trial timing and reward, executed inside the PymoNNtorch network."""

import torch
from pymonntorch import Behavior

from ..layers.L4 import extract_patches
from ..simulation import set_batch


class RewardPulse(Behavior):
    def initialize(self, network):
        if not hasattr(network, "baseline"):
            network.baseline = 0.0

    def forward(self, network):
        if network.phase == "feedback":
            network.dopamine = network.reward - network.baseline
            network.baseline += 0.01 * (float(network.reward.mean()) - network.baseline)


class ImageTrial(Behavior):
    """Schedule each fixation in one continuous simulation of the shared network.

    Every yielded step is one PymoNNtorch iteration. Sensory and decision
    windows use their exact folded IF dynamics; binding uses individual steps.
    Visual and location spikes pass through the actual synapses as they occur.
    """

    def __init__(self, column):
        super().__init__()
        self.column = column
        self.schedule = iter(())

    def start(self, images, labels=None, *, training=False, cue=False, trace=False):
        """Load a rate-image batch and return the number of simulation iterations."""
        c = self.column
        net = c.net
        patches = extract_patches(
            images.to(net.device, torch.float32), c.centers, c.l4.patch_size
        )
        if training and labels is None:
            raise ValueError("Training requires class labels")
        learn_bindings = training and "bindings" in c.stages
        net.learn_l4 = training and "l4" in c.stages
        net.learn_sequence = learn_bindings
        learn_decision = training and "decision" in c.stages
        self._reset(len(patches), learn_decision)
        cue = (training and not c.config.train_inferred) or (not training and cue)
        self.spike_counts = []
        self.predictions = None
        self.schedule = self._scan(
            patches.clamp(0, 1), labels, learn_bindings, cue, trace
        )
        binding = c.config.binding_steps + 3 if learn_bindings else 0
        priming = 0 if cue else 3
        recovery = 3 if cue else 2
        # Sensory, optional binding, cue settling, priming, capture, decision, recovery.
        steps_per_fixation = 1 + binding + 3 + priming + 1 + 1 + recovery
        return patches.shape[1] * steps_per_fixation + 2 + int(learn_decision)

    def _reset(self, batch, learning=False):
        net = self.column.net
        net.phase = "idle"
        net.infer_location = False
        set_batch(net, batch)
        self.column.decision.reset(batch, learning)

    def forward(self, network):
        next(self.schedule, None)

    def _scan(self, patches, labels, learn_bindings, cue, trace):
        c, net = self.column, self.column.net
        batch = len(patches)
        slots = torch.eye(patches.shape[1], dtype=torch.bool, device=net.device)
        class_cue = (
            torch.nn.functional.one_hot(labels.to(net.device), c.config.classes).bool()
            if learn_bindings
            else None
        )
        all_classes = (
            torch.ones(batch, c.config.classes, dtype=torch.bool, device=net.device)
            if cue
            else None
        )
        c.l56.motor.external = c.l56.cue.external = None

        for slot, patch in enumerate(patches.unbind(1)):
            # Retina -> L4 -> pooled L2/3 current.
            net.phase = "sensory"
            net.patch = patch
            yield

            motor = slots[slot].expand(batch, -1)
            if learn_bindings:
                # The two training cues select a frame and a site; local STDP
                # associates actual L2/3 and L5/6 spikes at that fixation.
                net.infer_location = False
                for synapse in (c.l23.apical, c.l56.apical):
                    synapse.local_pre.zero_()
                    synapse.local_post.zero_()
                c.l56.motor.external, c.l56.cue.external = motor, class_cue
                net.phase = "binding"
                for _ in range(c.config.binding_steps):
                    yield
                c.l56.motor.external = c.l56.cue.external = None
                net.phase = "settle"
                for _ in range(3):
                    yield

            # Recognize the current fixation. During inference its site is
            # inferred by sensory priming and the learned recurrent input.
            net.infer_location = not cue
            c.l56.motor.external = motor if cue else None
            c.l56.cue.external = all_classes
            net.phase = "settle"
            for _ in range(3):
                yield
            net.phase = "context"
            if not cue:
                for _ in range(3):
                    yield
            net.phase = "capture"
            yield

            # The next iteration directly receives the L2/3 and L5/6 spikes
            # from that capture step and accumulates decision spikes.
            net.phase = "decision"
            net.window = c.config.decision_steps
            yield
            if trace:
                self.spike_counts.append(c.decision.counts.clone())

            # Clear external cues before the next fixation, preserving only
            # the learned recurrent trace and the cumulative decision state.
            c.l56.motor.external = c.l56.cue.external = None
            net.phase = "settle"
            for _ in range(3 if cue else 2):
                yield

        net.infer_location = False
        net.phase = "choose"
        yield
        self.predictions = c.decision.neurons.spikes.long().argmax(1)
        if net.learning:
            net.reward = (self.predictions == labels.to(net.device)).float()
            net.phase = "feedback"
            yield
        net.phase = "idle"
        net.learning = False
        net.patch = None
        yield

    def start_probe(self, patches, *, probe=0.4, steps=12, dark=False):
        """Isolated sensory fixation for the cue-free priming assay."""
        net = self.column.net
        self._reset(len(patches))
        net.learn_l4 = net.learn_sequence = False
        self.schedule = self._probe(patches.clamp(0, 1), probe, steps, dark)
        return steps + 2

    def _probe(self, patches, probe, steps, dark):
        c, net = self.column, self.column.net
        net.phase = "sensory"
        net.patch = torch.zeros_like(patches) if dark else patches
        yield
        target = c.l56.neurons
        counts = torch.zeros(
            len(patches), c.config.classes, c.l56.frame_size, device=net.device
        )
        currents = torch.zeros_like(counts)
        net.phase = "probe"
        for step in range(steps):
            target.uniform_probe = probe if step == steps - 1 else 0.0
            yield
            counts += target.spikes.reshape_as(counts)
            currents += target.I_apical.reshape_as(counts)
        self.probe_spikes, self.probe_current = counts.cpu(), (currents / steps).cpu()
        target.uniform_probe = 0.0
        net.phase = "idle"
        net.learning = False
        net.patch = None
        yield
