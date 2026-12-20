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
            race_temperature=0.01,
            sequence_gain=0.5,
        )
        options.update(overrides)
        return Config(**options)

    def test_nine_populations_and_direct_connections(self):
        expected = {
            "Retina",
            "L4",
            "L23",
            "Motor",
            "AnchorCue",
            "L56",
            "Coincidence",
            "InhibitoryRelay",
            "Decision",
        }
        for control in ("correct", "all-active"):
            model = Column(self.config(location_control=control)).initialize()
            self.assertEqual(len(model.net.NeuronGroups), 9)
            self.assertEqual({group.tag for group in model.net.NeuronGroups}, expected)
            connections = {(sg.src.tag, sg.dst.tag) for sg in model.net.SynapseGroups}
            for pair in (
                ("L4", "L23"),
                ("Motor", "L56"),
                ("AnchorCue", "L56"),
                ("L23", "L56"),
                ("L56", "L23"),
                ("L23", "Coincidence"),
                ("L56", "Coincidence"),
            ):
                self.assertIn(pair, connections)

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
        self.assertIsNone(model.l56.motor.external)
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

    def test_window_pool_matches_spike_counts(self):
        import torch.nn.functional as F

        model = Column(self.config()).initialize()
        patch = self.images[:, None, :35, :35]
        rng = model.l4.encoder_generator.get_state()
        counts = (
            model.l4.poisson(patch[:, 0].flatten(1))
            .sum(0)
            .float()
            .reshape(-1, 1, 35, 35)
        )
        model.l4.encoder_generator.set_state(rng)
        voltage = F.conv2d(counts, model.l4.conv.weights)
        expected = F.adaptive_avg_pool2d(
            voltage.floor().clamp(0, model.config.sensory_steps), model.config.pool
        )
        steps = model.trial.start_probe(patch[:, 0])
        model.net.simulate_iterations(steps, measure_block_time=False)
        self.assertTrue(
            torch.equal(model.l4.feedforward.pooled, (25 * expected).round())
        )

    def test_one_simulation_per_batch_and_live_synapses(self):
        from unittest.mock import patch

        model = Column(self.config()).initialize()
        from pymonntorch import Behavior

        class PhaseRecorder(Behavior):
            def forward(self, network):
                self.phases.append(network.phase)

        recorder = PhaseRecorder()
        recorder.phases = []
        model.net.add_behavior(999, recorder, initialize=False)
        with patch.object(
            model.net, "simulate_iterations", wraps=model.net.simulate_iterations
        ) as run:
            model.train(self.images, self.labels, batch_size=4)
            self.assertEqual(run.call_count, 1)
        self.assertEqual(
            [phase for phase in recorder.phases if phase in ("sensory", "decision")],
            ["sensory", "decision"] * 9,
        )
        self.assertEqual(recorder.phases.count("feedback"), 1)
        self.assertFalse(hasattr(model.l23.neurons, "held_spikes"))
        self.assertFalse(hasattr(model.l56.neurons, "held_spikes"))
        self.assertTrue(
            all(
                b.behavior_enabled
                for group in model.net.NeuronGroups
                for b in group.behavior.values()
            )
        )
        with patch.object(
            model.net, "simulate_iterations", wraps=model.net.simulate_iterations
        ) as run:
            counts = model.predict(self.images, batch_size=4, seed=10, trace=True)
            self.assertEqual(run.call_count, 1)
        self.assertEqual(counts.shape, (4, 9, 2))
        self.assertTrue((counts.diff(dim=1) >= 0).all())

    def test_layerwise_plasticity(self):
        for stage in ("l4", "bindings", "decision"):
            model = Column(self.config()).initialize().plasticity((stage,))
            before = (
                model.l4.kernels,
                model.l23.apical.raw.clone(),
                model.decision.w.clone(),
            )
            model.train(self.images, self.labels, batch_size=4)
            after = (model.l4.kernels, model.l23.apical.raw, model.decision.w)
            for name, old, new in zip(("l4", "bindings", "decision"), before, after):
                if name != stage:
                    self.assertTrue(torch.equal(old, new))
                else:
                    self.assertFalse(torch.equal(old, new))

    def test_all_active_control_learns(self):
        model = Column(self.config(location_control="all-active")).initialize()
        initial = model.decision.w.clone()
        model.train(self.images, self.labels, batch_size=4)
        self.assertFalse(torch.equal(initial, model.decision.w))
        self.assertGreater(float(model.l56.apical.raw.sum()), 0)
        self.assertGreater(float(model.l23.apical.raw.sum()), 0)


if __name__ == "__main__":
    unittest.main()
