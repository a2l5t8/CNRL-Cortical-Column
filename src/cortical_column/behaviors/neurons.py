"""Neuron dynamics, competition and externally supplied input spikes."""

import torch
from conex.behaviors.neurons import LIF
from pymonntorch import Behavior


class IF(LIF):
    """Non-leaky integrate-and-fire neuron with reset by subtraction.

    tau * dv/dt = R * I; when v >= threshold the neuron spikes and
    v <- v - (threshold - v_reset). CoNeX provides leaky neurons only; without
    leak and with reset by subtraction, a constant input I emits exactly
    floor(T * R * I / (tau * (threshold - v_reset))) spikes in T steps, so spike
    counts carry the integrated input without loss.

    Note: Fire behavior should be added for the neuron to spike.
    """

    def __init__(
        self, *args, R=1.0, threshold=1.0, tau=1.0, v_reset=0.0, v_rest=0.0, **kwargs
    ):
        super().__init__(R, threshold, tau, v_reset, v_rest, *args, **kwargs)

    def _Fu(self, neurons):
        return 0.0

    def Fire(self, neurons):
        neurons.spikes = neurons.v >= neurons.threshold
        neurons.v[neurons.spikes] -= neurons.threshold - neurons.v_reset


def local_winner_mask(voltages, sites, limit):
    """Select competing feature channels within each pooled retinal site."""
    spatial = voltages.reshape(len(voltages), -1, sites)
    indices = spatial.topk(limit, dim=1, sorted=False).indices
    return (
        torch.zeros_like(spatial, dtype=torch.bool)
        .scatter_(1, indices, True)
        .flatten(1)
    )


class LocalFeatureInhibition(Behavior):
    """Limit spikes within each spatial pool before global competition."""

    def initialize(self, neurons):
        self.sites = self.parameter("sites", required=True)
        self.limit = self.parameter("limit", required=True)

    def forward(self, neurons):
        voltage = neurons.v.reshape(neurons.network.batch_size, -1)
        allowed = local_winner_mask(voltage, self.sites, self.limit).flatten()
        neurons.v.masked_fill_(
            (neurons.v >= neurons.threshold) & ~allowed, neurons.v_reset
        )


class ExternalSpikes(Behavior):
    def initialize(self, neurons):
        neurons.external = None
        neurons.spikes = neurons.vector(dtype=torch.bool)

    def forward(self, neurons):
        neurons.spikes = (
            neurons.vector("zeros", dtype=torch.bool)
            if neurons.external is None
            else neurons.external.flatten().bool()
        )


class BindingClamp(Behavior):
    def forward(self, neurons):
        if neurons.network.binding and neurons.network.clamped_binding:
            neurons.spikes = neurons.binding_spikes.flatten().bool()


class SensorimotorCoincidence(Behavior):
    def initialize(self, neurons):
        neurons.spikes = neurons.vector(dtype=torch.bool)

    def forward(self, neurons):
        neurons.v = sum(s.I for s in neurons.afferent_synapses["Proximal"])
        neurons.spikes = neurons.v >= 1.5


class InputSpikes(Behavior):
    def forward(self, neurons):
        if neurons.network.phase == "sense":
            neurons.spikes = neurons.external.clone()


class Coincidence(Behavior):
    def initialize(self, neurons):
        self.threshold = self.parameter("threshold", 1.5)

    def forward(self, neurons):
        if neurons.network.phase == "sense":
            neurons.v = sum(s.I for s in neurons.afferent_synapses["Proximal"])
            neurons.spikes = neurons.v >= self.threshold


class BurstIF(Behavior):
    def initialize(self, neurons):
        self.stochastic = self.parameter("stochastic", False)

    def forward(self, neurons):
        net = neurons.network
        if net.phase != "sense":
            return
        neurons.current = 0.5 + net.gain * sum(
            s.I for s in neurons.afferent_synapses["Proximal"]
        )
        if net.learning and self.stochastic:
            # Local escape probability. Centered R-STDP uses this same expected rate.
            probability = neurons.current.clamp(0, 1)
            draws = torch.rand(
                (net.window, *probability.shape),
                device=net.device,
                generator=neurons.generator,
            )
            neurons.spike_window = (draws < probability).to(probability.dtype)
        else:
            self._integrate(neurons, net)
        neurons.counts += neurons.spike_window.sum(0)
        neurons.spikes = neurons.spike_window[-1].bool()
        neurons.ticks += net.window

    @staticmethod
    def _integrate(neurons, net):
        current = (neurons.current + neurons.bias_noise).clamp(0, 1)
        time = torch.arange(1, net.window + 1, device=net.device).view(-1, 1, 1)
        voltage = neurons.v[None] + time * current[None]
        crossings = voltage.floor()
        neurons.spike_window = crossings - torch.cat(
            (torch.zeros_like(crossings[:1]), crossings[:-1])
        )
        neurons.v = voltage[-1] - crossings[-1]


class EscapeRace(Behavior):
    """Integrate fixation currents, then emit the first escape spike."""

    def initialize(self, neurons):
        self.temperature = self.parameter("temperature", 0.1)

    def forward(self, neurons):
        net = neurons.network
        if net.phase == "sense":
            current = sum(s.I for s in neurons.afferent_synapses["Proximal"])
            neurons.v += net.gain * current
            return
        if net.phase != "choose":
            return
        voltage = neurons.v / self.temperature
        rate = (voltage - voltage.amax(dim=1, keepdim=True)).exp()
        neurons.expected_spike = rate / rate.sum(dim=1, keepdim=True)
        threshold = torch.ones_like(rate)
        if net.learning:
            threshold.exponential_(generator=neurons.generator)
        latency = threshold / rate.clamp_min(torch.finfo(rate.dtype).tiny)
        winner = latency.argmin(dim=1, keepdim=True)
        neurons.spikes = torch.zeros_like(rate, dtype=torch.bool).scatter_(
            1, winner, True
        )
        neurons.counts += neurons.spikes


class SpikeCountRace(EscapeRace):
    """Integrate IF spike counts and select one terminal stochastic spike.

    Lateral competition uses the cumulative count as its evidence. At
    evaluation the neuron with the largest count emits the terminal spike.
    """

    def forward(self, neurons):
        net = neurons.network
        if net.phase == "sense":
            neurons.current = (
                0.5 + net.gain * sum(s.I for s in neurons.afferent_synapses["Proximal"])
            ).clamp(0, 1)
            total = neurons.v + net.window * neurons.current
            spikes = total.floor()
            neurons.counts += spikes
            neurons.spikes = spikes > (total - neurons.current).floor()
            neurons.v = total - spikes
            return
        if net.phase != "choose":
            return
        evidence = neurons.counts / (net.window * self.temperature)
        rate = (evidence - evidence.amax(1, keepdim=True)).exp()
        neurons.expected_spike = rate / rate.sum(1, keepdim=True)
        latency = torch.ones_like(rate)
        if net.learning:
            latency.exponential_(generator=neurons.generator)
        winner = (latency / rate.clamp_min(torch.finfo(rate.dtype).tiny)).argmin(
            1, keepdim=True
        )
        neurons.spikes = torch.zeros_like(rate, dtype=torch.bool).scatter_(
            1, winner, True
        )


class PoolTrace(Behavior):
    def initialize(self, neurons):
        batch = neurons.network.batch_size
        if getattr(neurons.network, "reset_pool_trace", True) or not hasattr(
            neurons, "held_current"
        ):
            neurons.held_current = torch.zeros(
                batch,
                getattr(neurons.network, "fixations", 9),
                neurons.size // batch,
                device=neurons.device,
            )

    def forward(self, neurons):
        net = neurons.network
        if getattr(net, "capture_pool", False):
            neurons.held_current[:, net.slot] = neurons.v.reshape(net.batch_size, -1)


class SpikeTrace(Behavior):
    def initialize(self, neurons):
        batch = neurons.network.batch_size
        neurons.held_spikes = torch.zeros(
            batch,
            getattr(neurons.network, "fixations", 9),
            neurons.size // batch,
            device=neurons.device,
            dtype=torch.bool,
        )

    def forward(self, neurons):
        net = neurons.network
        if getattr(net, "capture_context", False):
            neurons.held_spikes[:, net.slot] = neurons.spikes.reshape(
                net.batch_size, -1
            )


class BackgroundProximal(Behavior):
    """Provide a subthreshold proximal current during cue-free recognition."""

    def initialize(self, neurons):
        self.current = self.parameter("current", 0.4)

    def forward(self, neurons):
        if neurons.network.infer_location and getattr(
            neurons.network, "capture_context", False
        ):
            neurons.I += self.current
        neurons.I += getattr(neurons, "uniform_probe", 0.0)


class SensoryWindow(Behavior):
    """A window of independently sampled retinal spikes or regular IF spikes."""

    def forward(self, neurons):
        neurons.spike_window = neurons.network.x
        neurons.spike_counts = neurons.spike_window.sum(0).float()
        neurons.spikes = neurons.spike_window[-1]


class ConvolutionWindowIF(Behavior):
    """Exact window integration for the feedforward, non-leaky L4 circuit.

    Input firing is integrated during sensing. During release, each neuron
    emits one spike per step until its stored potential is below threshold.
    The integer count represents this complete spike train.
    """

    def initialize(self, neurons):
        self.steps = self.parameter("steps", required=True)
        self.threshold = self.parameter("threshold", 1.0)

    def forward(self, neurons):
        voltage = sum(s.I for s in neurons.afferent_synapses["Proximal"])
        neurons.spike_counts = (voltage / self.threshold).floor().clamp(0, self.steps)
        neurons.spikes = neurons.spike_counts > 0
        neurons.v = voltage - neurons.spike_counts * self.threshold


class PoolWindow(Behavior):
    def forward(self, neurons):
        neurons.v = sum(s.I for s in neurons.afferent_synapses["Proximal"])


class LocationCompetition(Behavior):
    """Inhibit competing fixation sites while preserving class hypotheses."""

    def initialize(self, neurons):
        self.classes = self.parameter("classes", required=True)

    def forward(self, neurons):
        if not neurons.network.infer_location:
            return
        v = neurons.v.reshape(neurons.network.batch_size, self.classes, -1)
        allowed = v.amax(1).argmax(1, keepdim=True)
        mask = torch.zeros_like(v[:, 0], dtype=torch.bool).scatter_(1, allowed, True)
        v.masked_fill_(~mask[:, None], neurons.v_reset)
