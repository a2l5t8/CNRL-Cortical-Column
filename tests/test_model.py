"""Regression checks for the simulation, bindings and cue-free evaluation."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from cortical_column import Column, Config


class ColumnTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.images = torch.rand(4, 80, 80, generator=torch.Generator().manual_seed(7))
        self.labels = torch.tensor([0, 1, 0, 1])

    def config(self, **overrides):
        options = dict(
            device="cpu",
            maps=4,
            kernel_size=19,
            winners=4,
            sensory_steps=16,
            decision_steps=32,
            context_settle_steps=0,
            race_temperature=0.01,
            burst_race=True,
            sequence_gain=0.5,
        )
        options.update(overrides)
        return Config(**options)

    def test_natural_binding_and_inference(self):
        model = Column(self.config()).initialize()
        initial = model.l4.kernels
        model.train(self.images, self.labels, batch_size=4)
        self.assertGreater(float(model.l56.apical.raw.sum()), 0)
        self.assertGreater(float(model.l23.apical.raw.sum()), 0)
        self.assertFalse(hasattr(model.l23.neurons, "binding_spikes"))
        self.assertFalse(hasattr(model.l56.neurons, "binding_spikes"))
        self.assertFalse(torch.equal(initial, model.l4.kernels))
        self.assertGreater(float(model.sequence.weights.sum()), 0)
        weights = model.decision.w.clone()
        prediction = model.predict(self.images, batch_size=4, seed=10)
        self.assertIsNone(model.l56.cue.external)
        self.assertFalse(model.l56.motor.external.any())
        self.assertTrue(torch.equal(weights, model.decision.w))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            model.save(path)
            restored = Column.load(path, device="cpu")
            self.assertTrue(
                torch.equal(
                    prediction, restored.predict(self.images, batch_size=4, seed=10)
                )
            )

    def test_folded_l4_matches_native(self):
        fast = Column(self.config(windowed_l4=True)).initialize()
        native = Column(self.config(windowed_l4=False)).initialize()
        first = fast.l4.drive(self.images, fast.centers, learn=True)
        second = native.l4.drive(self.images, native.centers, learn=True)
        # Reordering floating-point additions may move a threshold crossing
        # by a single spike, which is diluted by average pooling.
        self.assertLess(float((first - second).abs().mean()), 0.01)
        self.assertLess(float((fast.l4.kernels - native.l4.kernels).abs().max()), 0.001)

    def test_all_active_control_learns(self):
        model = Column(self.config(location_control="all-active")).initialize()
        initial = model.decision.w.clone()
        model.train(self.images, self.labels, batch_size=4)
        self.assertFalse(torch.equal(initial, model.decision.w))
        self.assertGreater(float(model.l56.apical.raw.sum()), 0)
        self.assertGreater(float(model.l23.apical.raw.sum()), 0)


if __name__ == "__main__":
    unittest.main()
