"""Decision relays, explicit inhibition and spike-count readout."""

import torch
from conex import SynapseInit
from pymonntorch import NeuronGroup, SynapseGroup

from ..behaviors.neurons import Coincidence, SpikeCountRace
from ..behaviors.synapse import BroadcastSynapse, DenseCurrent, RewardSTDP


class DecisionLayer:
    """Framework graph; wrappers only supply stimuli and schedule simulation."""

    def __init__(
        self,
        net,
        l23,
        l56,
        classes,
        k,
        *,
        lr=0.003,
        gain=None,
        seed=42,
        grid=3,
        all_active=False,
        race_temperature=0.01,
    ):
        device = net.device
        features = l23.neurons.size
        self.C, self.Q = classes, grid**2
        self.device = device
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.net = net
        net.phase = "idle"
        net.lr, net.gain = lr, 0.9 / k if gain is None else gain
        net.learning = False
        self.relay = NeuronGroup(
            net=net,
            size=self.Q * features,
            tag="Coincidence",
            behavior={160: Coincidence(threshold=1.5)},
        )
        indices = torch.arange(self.Q * features, device=device)
        inputs = [
            (l23.neurons, BroadcastSynapse(indices=indices % features)),
            (
                l56.neurons,
                BroadcastSynapse(
                    indices=indices // features,
                    locations=l56.object_locations,
                    classes=classes,
                    frame_size=l56.frame_size,
                    all_active=all_active,
                ),
            ),
        ]
        for source, transmission in inputs:
            SynapseGroup(
                net=net,
                src=source,
                dst=self.relay,
                tag="Proximal",
                behavior={2: SynapseInit(), 140: transmission},
            )
        self.interneurons = NeuronGroup(
            net=net,
            size=self.Q * features,
            tag="InhibitoryRelay",
            behavior={175: Coincidence(threshold=0.5)},
        )
        SynapseGroup(
            net=net,
            src=self.relay,
            dst=self.interneurons,
            tag="Proximal",
            behavior={2: SynapseInit(), 170: BroadcastSynapse(indices=indices)},
        )
        self.neurons = NeuronGroup(
            net=net,
            size=classes,
            tag="Decision",
            behavior={260: SpikeCountRace(temperature=race_temperature)},
        )
        self.synapse = SynapseGroup(
            net=net,
            src=self.relay,
            dst=self.neurons,
            tag="Proximal",
            behavior={
                2: SynapseInit(),
                180: DenseCurrent(),
                500: RewardSTDP(),
            },
        )
        self.synapse.weights = (
            0.5
            + torch.rand(
                self.Q * features, classes, device=device, generator=self.generator
            )
            * 0.001
        )
        self.inhibition = SynapseGroup(
            net=net,
            src=self.interneurons,
            dst=self.neurons,
            tag="Proximal",
            behavior={2: SynapseInit(), 180: DenseCurrent(sign=-1.0)},
        )
        self.inhibition.weights = torch.full_like(self.synapse.weights, 0.5)
        self.neurons.generator = self.generator

    @property
    def w(self):
        return self.synapse.weights

    @w.setter
    def w(self, value):
        self.synapse.weights = value

    @property
    def counts(self):
        return self.neurons.counts

    def reset(self, batch, learning=True):
        self.net.learning = learning
        self.neurons.v = self.w.new_zeros(batch, self.C)
        self.neurons.counts = torch.zeros_like(self.neurons.v)
        if learning:
            # Preserve the verified seed stream from the original training protocol.
            torch.randn(batch, self.C, device=self.device, generator=self.generator)
            self.synapse.pre_trace = self.w.new_zeros(batch, self.w.shape[0])
        self.synapse.eligibility = None

    def state_dict(self):
        return dict(
            w=self.w.cpu(),
            reward_baseline=self.net.baseline,
            generator=self.generator.get_state(),
        )
