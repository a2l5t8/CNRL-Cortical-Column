"""L2/3 feature neurons with proximal drive and apical priming."""

from conex import (
    KWTA,
    LIF,
    Fire,
    NeuronAxon,
    SimpleDendriteComputation,
    SimpleDendriteStructure,
    prioritize_behaviors,
)
from conex.nn.priority import ALL_PRIORITIES
from pymonntorch import NeuronGroup

from ..behaviors.neurons import BindingClamp, LocalFeatureInhibition, SpikeTrace


class L23:
    def __init__(self, net, features, winners, *, sites=1, winners_per_site=None):
        self.net = net
        behaviors = prioritize_behaviors(
            [
                SimpleDendriteStructure(Apical_max_delay=1, apical_min_delay=0),
                SimpleDendriteComputation(apical_provocativeness=0.5),
                LIF(R=1, tau=1, threshold=12.5, v_reset=0, v_rest=0),
                KWTA(k=winners, dimension=1),
                Fire(),
                NeuronAxon(),
            ]
        )
        if winners_per_site is not None:
            behaviors[ALL_PRIORITIES["KWTA"] - 1] = LocalFeatureInhibition(
                sites=sites, limit=winners_per_site
            )
        behaviors.update({350: BindingClamp(), 360: SpikeTrace()})
        self.neurons = NeuronGroup(
            net=net, size=features, tag="L23", behavior=behaviors
        )
        self.objects = [self.neurons]
