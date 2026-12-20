"""Retinal encoding, L4 convolution and pooled spike-window simulation."""

from collections.abc import Sequence

import torch
from conex import SynapseInit, WeightInitializer
from conex.helpers.transforms.encoders import SimplePoisson
from pymonntorch import NeuronDimension, NeuronGroup, SynapseGroup

from ..behaviors.neurons import ConvolutionWindowIF, SensoryWindow
from ..behaviors.synapse import Conv2dWTASTDP, WindowConvolution


def fixation_geometry(grid: int):
    """Return crop width and row-major fixation centers on an 80-pixel image."""
    if not 1 <= grid <= 80:
        raise ValueError("Grid side must be between 1 and 80")
    side = min(80, round(105 / grid))
    axis = [round(80 * (i + 1) / (grid + 1)) for i in range(grid)]
    axis = [min(max(center, side // 2), 80 - side + side // 2) for center in axis]
    return side, [(row, col) for row in axis for col in axis]


def extract_patches(
    images: torch.Tensor, centers: Sequence[tuple[int, int]], size: int
) -> torch.Tensor:
    """(b, n_fixations, size, size) foveal patches centred on ``centers``."""
    images = images.reshape(len(images), *images.shape[-2:])
    half = size // 2
    return torch.stack(
        [
            images[:, r - half : r - half + size, c - half : c - half + size]
            for r, c in centers
        ],
        1,
    )


class DevicePoisson(SimplePoisson):
    """CoNeX SimplePoisson with a device-local, reproducible random generator."""

    def __init__(self, steps, generator):
        super().__init__(time_window=steps, ratio=1.0)
        self.generator = generator

    def __call__(self, rates):
        draws = torch.rand(
            (self.time_window, *rates.shape),
            device=rates.device,
            generator=self.generator,
        )
        return draws < rates * self.ratio


class L4:
    def __init__(self, net, kernels, config, patch_size):
        self.net = net
        self.patch_size = patch_size
        size, maps = patch_size, kernels.shape[0]
        conv_size = size - kernels.shape[-1] + 1
        self.encoder_generator = torch.Generator(device=net.device).manual_seed(
            config.seed + 11
        )
        self.poisson = DevicePoisson(config.sensory_steps, self.encoder_generator)
        self.retina = NeuronGroup(
            net=net,
            size=NeuronDimension(depth=1, height=size, width=size),
            tag="Retina",
            behavior={100: SensoryWindow()},
        )
        self.retina.encoder = self.poisson
        self.neurons = NeuronGroup(
            net=net,
            size=NeuronDimension(depth=maps, height=conv_size, width=conv_size),
            tag="L4",
            behavior={
                240: ConvolutionWindowIF(steps=config.sensory_steps, threshold=1.0)
            },
        )
        self.stdp = Conv2dWTASTDP(
            steps=config.sensory_steps, lr=config.l4_learning_rate
        )
        self.conv = SynapseGroup(
            net=net,
            src=self.retina,
            dst=self.neurons,
            tag="Proximal",
            behavior={
                2: SynapseInit(),
                3: WeightInitializer(weights=kernels.to(net.device)),
                180: WindowConvolution(),
                500: self.stdp,
            },
        )

    @property
    def kernels(self):
        return self.conv.raw_weights.detach().cpu().clone()
