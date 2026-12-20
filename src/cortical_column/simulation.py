"""Seeding and batched simulation of CoNeX networks."""

import torch
from conex import SynapseInit, WeightInitializer
from conex.behaviors.neurons import KWTA
from pymonntorch import NeuronDimension

_STRUCTURAL = (SynapseInit, WeightInitializer, NeuronDimension)


def set_batch(net, b: int) -> None:
    """Hold ``b`` independent trials in every population and reset their state.

    Population tensors are flattened trial-major (b * size), so CoNeX's
    element-wise, convolutional and pooling behaviors run unchanged. Every
    behavior is re-initialised except the structural ones (synapse
    initialisers, NeuronDimension); learning behaviors keep their weights.
    """
    net.batch_size = b
    groups = net.NeuronGroups
    synapses = net.SynapseGroups
    for ng in groups:
        ng.unit_size = getattr(ng, "unit_size", ng.size)
        ng.size = b * ng.unit_size
    for sg in synapses:
        sg.unit_shapes = getattr(sg, "unit_shapes", (sg.src_shape, sg.dst_shape))
        sg.src_shape, sg.dst_shape = ((b, *s) for s in sg.unit_shapes)
        sg.src_delay = torch.zeros(sg.src.size, dtype=torch.long, device=net.device)
        sg.dst_delay = torch.zeros(sg.dst.size, dtype=torch.long, device=net.device)
    for obj in [*groups, *synapses]:
        for key in sorted(obj.behavior):
            behavior = obj.behavior[key]
            if not isinstance(behavior, _STRUCTURAL):
                behavior.initialize(obj)
            if isinstance(behavior, KWTA):
                behavior.shape = (b, -1)
