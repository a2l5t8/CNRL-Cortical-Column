"""L5/6 reference frames and their fixed sensorimotor input circuit."""

import torch
from conex import (
    LIF,
    Fire,
    NeuronAxon,
    PreSpikeCatcher,
    SimpleDendriteComputation,
    SimpleDendriteStructure,
    SynapseInit,
    WeightInitializer,
    prioritize_behaviors,
)
from pymonntorch import NeuronGroup, SynapseGroup

from ..behaviors.neurons import (
    BackgroundProximal,
    ExternalSpikes,
    LocationCompetition,
    SensorimotorDendrite,
)
from ..behaviors.synapse import DenseDendriticInput


class L56:
    def __init__(self, net, classes, grid=3, background=0.4):
        side = grid + 2
        self.frame_size = side**2 + 1
        self.object_locations = [
            (row + 1) * side + col + 1 for row in range(grid) for col in range(grid)
        ]
        self.net = net
        self.classes = classes
        device = net.device

        self.motor = NeuronGroup(
            net=net,
            size=grid**2,
            tag="Motor",
            behavior={340: ExternalSpikes(), 380: NeuronAxon()},
        )
        self.cue = NeuronGroup(
            net=net,
            size=classes,
            tag="AnchorCue",
            behavior={340: ExternalSpikes(), 380: NeuronAxon()},
        )
        behaviors = prioritize_behaviors(
            [
                SimpleDendriteStructure(Apical_max_delay=1, apical_min_delay=0),
                SimpleDendriteComputation(apical_provocativeness=0.9),
                LIF(R=1, tau=1, threshold=0.5, v_reset=0, v_rest=0),
                Fire(),
                NeuronAxon(),
            ]
        )
        behaviors.update(
            {
                230: SensorimotorDendrite(),
                241: BackgroundProximal(current=background),
                300: LocationCompetition(classes=classes),
            }
        )
        self.neurons = NeuronGroup(
            net=net,
            size=classes * self.frame_size,
            tag="L56",
            behavior=behaviors,
        )
        class_weights = torch.zeros(classes, classes * self.frame_size, device=device)
        motor_weights = torch.zeros(grid**2, classes * self.frame_size, device=device)
        for frame in range(classes):
            for slot, location in enumerate(self.object_locations):
                target = frame * self.frame_size + location
                class_weights[frame, target] = 1
                motor_weights[slot, target] = 1
        self._connect(self.cue, class_weights, extra_delay=True)
        self._connect(self.motor, motor_weights)

    def _connect(self, source, weights, *, extra_delay=False):
        SynapseGroup(
            net=self.net,
            src=source,
            dst=self.neurons,
            tag="Sensorimotor",
            behavior={
                2: SynapseInit(),
                3: WeightInitializer(weights=weights),
                180: DenseDendriticInput(extra_delay=extra_delay),
                420: PreSpikeCatcher(),
            },
        )
