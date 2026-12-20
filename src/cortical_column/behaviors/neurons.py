"""Neuron dynamics, competition and externally supplied input spikes."""

import torch
from pymonntorch import Behavior


class LocalFeatureInhibition(Behavior):
    """Limit spikes within each spatial pool before global competition."""

    def initialize(self, neurons):
        self.sites = self.parameter("sites", required=True)
        self.limit = self.parameter("limit", required=True)

    def forward(self, neurons):
        voltage = neurons.v.reshape(neurons.network.batch_size, -1)
        spatial = voltage.reshape(len(voltage), -1, self.sites)
        indices = spatial.topk(self.limit, dim=1, sorted=False).indices
        allowed = (
            torch.zeros_like(spatial, dtype=torch.bool)
            .scatter_(1, indices, True)
            .flatten()
        )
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


class SensorimotorDendrite(Behavior):
    """A location receives proximal cue current only when both inputs coincide."""

    def forward(self, neurons):
        cue_current = sum(s.I for s in neurons.afferent_synapses["Sensorimotor"])
        neurons.I_proximal += (cue_current >= 1.5).to(neurons.I_proximal.dtype)


class Coincidence(Behavior):
    def initialize(self, neurons):
        self.threshold = self.parameter("threshold", 1.5)

    def forward(self, neurons):
        if neurons.network.phase == "decision":
            neurons.v = sum(s.I for s in neurons.afferent_synapses["Proximal"])
            neurons.spikes = neurons.v >= self.threshold


class SpikeCountRace(Behavior):
    """Integrate IF spike counts and select one terminal stochastic spike.

    Lateral competition uses the cumulative count as its evidence. At
    evaluation the neuron with the largest count emits the terminal spike.
    """

    def initialize(self, neurons):
        self.temperature = self.parameter("temperature", required=True)

    def forward(self, neurons):
        net = neurons.network
        if net.phase == "decision":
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


class BackgroundProximal(Behavior):
    """Provide a subthreshold proximal current during cue-free recognition."""

    def initialize(self, neurons):
        self.current = self.parameter("current", 0.4)
        neurons.uniform_probe = 0.0

    def forward(self, neurons):
        if neurons.network.infer_location and neurons.network.phase == "capture":
            neurons.I += self.current
        neurons.I += getattr(neurons, "uniform_probe", 0.0)


class SensoryWindow(Behavior):
    """A window of independently sampled Poisson retinal spikes."""

    def forward(self, neurons):
        if neurons.network.phase != "sensory":
            return
        neurons.spike_window = neurons.encoder(neurons.network.patch.flatten(1))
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
        if neurons.network.phase != "sensory":
            return
        voltage = sum(s.I for s in neurons.afferent_synapses["Proximal"])
        neurons.spike_counts = (voltage / self.threshold).floor().clamp(0, self.steps)
        neurons.spikes = neurons.spike_counts > 0
        neurons.v = voltage - neurons.spike_counts * self.threshold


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
