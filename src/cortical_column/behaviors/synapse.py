"""Synaptic transmission and local STDP/R-STDP learning rules."""

import math

import torch
import torch.nn.functional as F
from conex.behaviors.synapses import BaseDendriticInput, BaseLearning
from pymonntorch import Behavior


class DenseDendriticInput(BaseDendriticInput):
    """Fully connected dendrite: I = s @ W in each trial, W of shape (src, dst)."""

    def initialize(self, synapse):
        super().initialize(synapse)
        self.extra_delay = self.parameter("extra_delay", False)
        if self.extra_delay:
            synapse.previous_current = synapse.I.clone()

    def calculate_input(self, synapse):
        spikes = synapse.pre_spike.reshape(synapse.network.batch_size, -1)
        current = (spikes.to(synapse.weights.dtype) @ synapse.weights).flatten()
        if self.extra_delay:
            # One additional axonal step preserves the class-cue timing.
            current, synapse.previous_current = synapse.previous_current, current
        return current


class Conv2dWTASTDP(BaseLearning):
    """Competitive, soft-bounded STDP over each retinal spike window."""

    def initialize(self, synapse):
        self.steps = self.parameter("steps", None, required=True)
        self.lr = self.parameter("lr", 0.05)
        if not hasattr(synapse, "wins"):
            synapse.raw_weights = synapse.weights.clone()
            synapse.wins = synapse.weights.new_zeros(synapse.weights.shape[0])
            self.scale(synapse)

    @staticmethod
    def scale(synapse):
        raw = synapse.raw_weights
        synapse.weights = raw / raw.sum((1, 2, 3), keepdim=True).clamp(min=1e-6)

    def forward(self, synapse):
        if synapse.network.phase != "sensory" or not synapse.network.learn_l4:
            return
        n_features, b = synapse.weights.shape[0], synapse.network.batch_size
        pre = synapse.src.spike_counts.view(synapse.src_shape) / self.steps
        usage = synapse.wins / synapse.wins.sum().clamp(min=1.0)
        score = (
            F.conv2d(pre, synapse.weights).view(b, n_features, -1)
            - 0.05 * usage[None, :, None]
        )
        winners = F.one_hot(score.argmax(1), n_features).permute(0, 2, 1).to(pre.dtype)
        winners = winners * synapse.dst.spikes.view(b, n_features, -1)
        counts = winners.sum((0, 2))
        patches = F.unfold(pre, synapse.weights.shape[-2:])
        p = torch.einsum("bfp,bkp->fk", winners, patches) / counts[:, None].clamp(
            min=1.0
        )
        w = synapse.raw_weights.view(n_features, -1)
        dw = self.lr * (p * (1 - w) - 0.1 * (1 - p) * w)
        active = counts > 0
        w[active] = (w[active] + dw[active]).clamp(0.0, 1.0)
        self.scale(synapse)
        synapse.wins += counts


class PairSTDP(Behavior):
    def initialize(self, synapse):
        self.scale = self.parameter("scale", 1.0)
        if not hasattr(synapse, "raw"):
            synapse.raw = torch.zeros_like(synapse.weights)
        b = synapse.network.batch_size
        synapse.local_pre = synapse.weights.new_zeros(b, synapse.weights.shape[0])
        synapse.local_post = synapse.weights.new_zeros(b, synapse.weights.shape[1])

    def forward(self, synapse):
        if synapse.network.phase != "binding":
            return
        b = synapse.network.batch_size
        pre = synapse.src.spikes.reshape(b, -1).float()
        post = synapse.dst.spikes.reshape(b, -1).float()
        synapse.local_pre *= math.exp(-0.5)
        synapse.local_post *= math.exp(-0.5)
        synapse.raw.add_(
            0.001 * (synapse.local_pre.T @ post - 0.1 * pre.T @ synapse.local_post)
        ).clamp_(min=0)
        synapse.local_pre += pre
        synapse.local_post += post
        synapse.weights = (
            self.scale * synapse.raw / synapse.raw.sum(1, keepdim=True).clamp(min=1e-12)
        ).clamp(0, 1)


class BroadcastSynapse(Behavior):
    """Fixed projections into coincidence cells, using the current trial's spikes."""

    def initialize(self, synapse):
        self.indices = self.parameter("indices", required=True)
        self.locations = self.parameter("locations", None)
        self.classes = self.parameter("classes", None)
        self.frame_size = self.parameter("frame_size", None)
        self.all_active = self.parameter("all_active", False)

    def forward(self, synapse):
        net = synapse.network
        if net.phase != "decision":
            return
        # At this priority the source still holds its spikes from the previous tick.
        spikes = synapse.src.spikes.reshape(net.batch_size, -1)
        if self.locations is not None:
            # Converge homologous locations across the class-specific frames.
            spikes = spikes.reshape(len(spikes), self.classes, self.frame_size)[
                :, :, self.locations
            ].any(1)
            if self.all_active:
                spikes = torch.ones_like(spikes)
        synapse.I = spikes[:, self.indices].float()


class DenseCurrent(Behavior):
    def initialize(self, synapse):
        self.sign = self.parameter("sign", 1.0)

    def forward(self, synapse):
        if synapse.network.phase == "decision":
            synapse.I = self.sign * (synapse.src.spikes.float() @ synapse.weights)


class RewardSTDP(Behavior):
    """Local presynaptic trace, terminal spike residual and scalar dopamine."""

    def forward(self, synapse):
        net = synapse.network
        if not net.learning:
            return
        if net.phase == "decision":
            synapse.pre_trace.add_(synapse.src.spikes).mul_(0.999)
        elif net.phase == "choose":
            residual = synapse.dst.spikes.float() - synapse.dst.expected_spike
            synapse.eligibility = synapse.pre_trace[:, :, None] * residual[:, None, :]
        elif net.phase == "feedback":
            synapse.eligibility *= 0.999
            synapse.weights.add_(
                net.lr
                * torch.einsum("bic,b->ic", synapse.eligibility, net.dopamine)
                / len(net.dopamine)
            ).clamp_(0, 1)
            synapse.eligibility = None


class PooledBurstInput(BaseDendriticInput):
    """Transmit the current sensory window to L2/3 during visual processing."""

    def calculate_input(self, synapse):
        if synapse.network.phase in ("binding", "context", "capture", "probe"):
            return synapse.pooled.flatten()
        return synapse.I.new_zeros(synapse.dst.size)


class PoolSpikes(Behavior):
    """Pool the complete L4 release window and scale it into L2/3 drive."""

    def initialize(self, synapse):
        self.pool = self.parameter("pool", required=True)

    def forward(self, synapse):
        if synapse.network.phase != "sensory":
            return
        counts = synapse.src.spike_counts.reshape(synapse.src_shape).float()
        synapse.pooled = (
            25 * F.adaptive_avg_pool2d(counts, (self.pool, self.pool))
        ).round()


class WindowConvolution(Behavior):
    """Integrate all presynaptic spike currents in one linear convolution."""

    def forward(self, synapse):
        if synapse.network.phase != "sensory":
            return
        pre = synapse.src.spike_counts.view(synapse.src_shape)
        synapse.I = F.conv2d(pre, synapse.weights).flatten()


class SequenceContext(BaseDendriticInput):
    """Learn next-fixation excitation from consecutive L56 spike populations.

    A trial-onset input supplies a separate generic start trace. During
    recognition only the previous captured L56 spikes and this onset signal
    contribute to recurrent proximal current. No fixation address is supplied.
    """

    def initialize(self, synapse):
        super().initialize(synapse)
        n = synapse.weights.shape[0]
        if not hasattr(synapse, "onset"):
            synapse.onset = synapse.weights.new_zeros(n)
        synapse.previous = synapse.weights.new_zeros(synapse.network.batch_size, n)
        synapse.started = False

    def calculate_input(self, synapse):
        net = synapse.network
        if net.infer_location:
            if synapse.started:
                prediction = synapse.previous @ synapse.weights
            else:
                prediction = synapse.onset.expand(net.batch_size, -1)
            prediction = prediction / prediction.amax(1, keepdim=True).clamp_min(1e-12)
            return (net.sequence_gain * prediction).flatten()
        return synapse.weights.new_zeros(synapse.dst.size)


class SequenceSTDP(Behavior):
    """Pair previous population activity with the current postsynaptic spikes."""

    def forward(self, synapse):
        net = synapse.network
        if net.phase != "capture":
            return
        current = synapse.dst.spikes.reshape(net.batch_size, -1).float()
        if getattr(net, "learn_sequence", False):
            if synapse.started:
                synapse.weights.add_(
                    0.001
                    * (
                        synapse.previous.T @ current
                        - 0.1 * current.T @ synapse.previous
                    )
                ).clamp_(min=0)
            else:
                synapse.onset.add_(0.001 * current.sum(0))
        synapse.previous = current.clone()
        synapse.started = True
