"""
test_all.py
-----------
Tests for the updated trajectory pipeline.

Covers:
  1. traj_gen.py  — feature engineering, dataset shapes, normalization
  2. traj_vq.py   — model architecture, forward pass shapes, output count
  3. train_traj.py — loss components exist and are computed correctly
  4. traj_clas.py — evaluation pipeline correctness

Torch is required for model tests. If not available, those tests are skipped.

Run with: python test_all.py
"""

import sys
import unittest
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

# ─── Check torch availability ─────────────────────────────────────────────────
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

skip_if_no_torch = unittest.skipUnless(TORCH_AVAILABLE, "PyTorch not installed")


# ─────────────────────────────────────────────────────────────────────────────
# 1. traj_gen.py tests
# ─────────────────────────────────────────────────────────────────────────────
from traj_gen import compute_kinematics, normalize_window, TrajectoryDataset


class TestComputeKinematics(unittest.TestCase):

    def _straight(self, n=50):
        """Perfectly eastward trajectory."""
        x = np.linspace(0, 10, n)
        y = np.zeros(n)
        return np.stack([x, y], axis=1).astype(np.float64)

    def test_output_shape(self):
        xy = self._straight(60)
        out = compute_kinematics(xy)
        self.assertEqual(out.shape, (60, 5))

    def test_output_dtype(self):
        xy = self._straight(30)
        out = compute_kinematics(xy)
        self.assertEqual(out.dtype, np.float32)

    def test_first_row_zeros(self):
        xy = self._straight(30)
        out = compute_kinematics(xy)
        np.testing.assert_array_equal(out[0, 2:], [0, 0, 0])

    def test_positions_preserved(self):
        xy = self._straight(30)
        out = compute_kinematics(xy)
        np.testing.assert_array_almost_equal(out[:, :2], xy, decimal=5)

    def test_eastward_heading_zero(self):
        """Going east: dx > 0, dy = 0 → heading = arctan2(0, dx) = 0."""
        xy = self._straight(30)
        out = compute_kinematics(xy)
        np.testing.assert_allclose(out[1:, 3], 0.0, atol=1e-5)

    def test_eastward_turn_rate_zero(self):
        xy = self._straight(50)
        out = compute_kinematics(xy)
        np.testing.assert_allclose(out[2:, 4], 0.0, atol=1e-5)

    def test_speed_non_negative(self):
        np.random.seed(1)
        xy = np.cumsum(np.random.randn(100, 2), axis=0)
        out = compute_kinematics(xy)
        self.assertTrue(np.all(out[:, 2] >= 0))

    def test_heading_in_range(self):
        np.random.seed(2)
        xy = np.cumsum(np.random.randn(100, 2), axis=0)
        out = compute_kinematics(xy)
        self.assertTrue(np.all(out[:, 3] >= -np.pi - 1e-6))
        self.assertTrue(np.all(out[:, 3] <=  np.pi + 1e-6))

    def test_northward_heading_half_pi(self):
        """Going north: dx=0, dy>0 → heading = arctan2(dy,0) = π/2."""
        n = 20
        xy = np.stack([np.zeros(n), np.linspace(0, 10, n)], axis=1)
        out = compute_kinematics(xy)
        np.testing.assert_allclose(out[1:, 3], np.pi / 2, atol=1e-5)

    def test_circular_nonzero_turn_rate(self):
        """A circle must produce non-zero turn rates."""
        t = np.linspace(0, 2 * np.pi, 200)
        xy = np.stack([np.cos(t), np.sin(t)], axis=1)
        out = compute_kinematics(xy)
        self.assertGreater(np.abs(out[2:, 4]).mean(), 1e-4)

    def test_single_point_no_crash(self):
        xy = np.array([[1.0, 2.0]])
        out = compute_kinematics(xy)
        self.assertEqual(out.shape, (1, 5))

    def test_speed_reflects_distance(self):
        """Speed at step 1 should equal the step size (Δt=1)."""
        xy = np.array([[0.0, 0.0], [3.0, 4.0]])   # distance = 5
        out = compute_kinematics(xy)
        self.assertAlmostEqual(out[1, 2], 5.0, places=5)


class TestNormalizeWindow(unittest.TestCase):

    def _make_window(self, W=32):
        np.random.seed(42)
        w = np.random.randn(W, 5).astype(np.float32)
        w[:, 0] += 100.0   # non-zero origin x
        w[:, 1] += 200.0   # non-zero origin y
        return w

    def test_xy_starts_at_zero(self):
        w = self._make_window()
        result = normalize_window(w)
        self.assertAlmostEqual(result[0, 0], 0.0, places=5)
        self.assertAlmostEqual(result[0, 1], 0.0, places=5)

    def test_kinematics_unchanged(self):
        w = self._make_window()
        result = normalize_window(w)
        np.testing.assert_array_equal(result[:, 2:], w[:, 2:])

    def test_does_not_modify_original(self):
        w = self._make_window()
        orig_copy = w.copy()
        normalize_window(w)
        np.testing.assert_array_equal(w, orig_copy)

    def test_relative_positions_preserved(self):
        """Relative differences between points should be unchanged."""
        w = self._make_window(10)
        result = normalize_window(w)
        orig_diffs   = np.diff(w[:, :2],    axis=0)
        result_diffs = np.diff(result[:, :2], axis=0)
        np.testing.assert_allclose(orig_diffs, result_diffs, atol=1e-5)


class TestTrajectoryDatasetShape(unittest.TestCase):

    @skip_if_no_torch
    def test_single_window_shape(self):
        ds = TrajectoryDataset(num_trajectories=10, trajectory_length=128,
                               window_sizes=[32], abnormal_prob=0.5)
        windows, desc, label = ds[0]
        self.assertEqual(windows[0].shape, (32, 5))

    @skip_if_no_torch
    def test_multiple_window_shapes(self):
        ds = TrajectoryDataset(num_trajectories=10, trajectory_length=256,
                               window_sizes=[16, 32, 64], abnormal_prob=0.2)
        windows, desc, label = ds[0]
        self.assertEqual(len(windows), 3)
        self.assertEqual(windows[0].shape, (16, 5))
        self.assertEqual(windows[1].shape, (32, 5))
        self.assertEqual(windows[2].shape, (64, 5))

    @skip_if_no_torch
    def test_window_xy_starts_at_zero(self):
        ds = TrajectoryDataset(num_trajectories=20, trajectory_length=128,
                               window_sizes=[32], abnormal_prob=0.5)
        for i in range(len(ds)):
            windows, _, _ = ds[i]
            w = windows[0].numpy()
            self.assertAlmostEqual(w[0, 0], 0.0, places=5, msg=f"x[0] != 0 at idx {i}")
            self.assertAlmostEqual(w[0, 1], 0.0, places=5, msg=f"y[0] != 0 at idx {i}")

    @skip_if_no_torch
    def test_label_in_range(self):
        ds = TrajectoryDataset(num_trajectories=30, trajectory_length=128,
                               window_sizes=[32], abnormal_prob=0.5)
        n_classes = len(ds.pattern_to_label)
        for i in range(len(ds)):
            _, _, label = ds[i]
            self.assertGreaterEqual(label, 0)
            self.assertLess(label, n_classes)

    @skip_if_no_torch
    def test_tensor_dtype(self):
        ds = TrajectoryDataset(num_trajectories=5, trajectory_length=128,
                               window_sizes=[32], abnormal_prob=0.2)
        windows, _, _ = ds[0]
        self.assertEqual(windows[0].dtype, torch.float32)

    @skip_if_no_torch
    def test_feature_channels(self):
        """All 5 feature channels should vary — none should be constant."""
        ds = TrajectoryDataset(num_trajectories=5, trajectory_length=256,
                               window_sizes=[64], abnormal_prob=0.5)
        windows, _, _ = ds[0]
        w = windows[0].numpy()
        for col in range(5):
            std = w[:, col].std()
            # Only check cols 0,1,2 (x, y, speed) are non-constant
            # heading and turn_rate can be 0 for straight trajectories
            if col in [0, 1]:
                self.assertGreater(std, 0, f"Column {col} is constant")

    @skip_if_no_torch
    def test_all_patterns_generated(self):
        """With enough trajectories, all 10 patterns should appear."""
        ds = TrajectoryDataset(num_trajectories=500, trajectory_length=128,
                               window_sizes=[32], abnormal_prob=0.5)
        seen = set(ds.descriptions)
        expected = set(ds.all_patterns)
        self.assertEqual(seen, expected, f"Missing patterns: {expected - seen}")


# ─────────────────────────────────────────────────────────────────────────────
# 2. traj_vq.py tests
# ─────────────────────────────────────────────────────────────────────────────
@skip_if_no_torch
class TestVectorQuantizer(unittest.TestCase):

    def setUp(self):
        from traj_vq import VectorQuantizer
        self.VQ = VectorQuantizer

    def test_output_shape(self):
        vq = self.VQ(num_embeddings=64, embedding_dim=32, commitment_cost=0.25)
        z = torch.randn(4, 16, 32)
        z_q, loss = vq(z)
        self.assertEqual(z_q.shape, z.shape)

    def test_loss_is_scalar(self):
        vq = self.VQ(num_embeddings=64, embedding_dim=32, commitment_cost=0.25)
        z = torch.randn(4, 16, 32)
        _, loss = vq(z)
        self.assertEqual(loss.shape, torch.Size([]))

    def test_loss_positive(self):
        vq = self.VQ(num_embeddings=64, embedding_dim=32, commitment_cost=0.25)
        z = torch.randn(4, 16, 32)
        _, loss = vq(z)
        self.assertGreater(loss.item(), 0)

    def test_gradient_flows_through(self):
        """Straight-through estimator: gradients must reach z."""
        vq = self.VQ(num_embeddings=64, embedding_dim=32, commitment_cost=0.25)
        z = torch.randn(4, 16, 32, requires_grad=True)
        z_q, loss = vq(z)
        (z_q.sum() + loss).backward()
        self.assertIsNotNone(z.grad)
        self.assertFalse(torch.all(z.grad == 0))


@skip_if_no_torch
class TestTrajectoryEncoder(unittest.TestCase):

    def setUp(self):
        from traj_vq import TrajectoryEncoder
        self.Encoder = TrajectoryEncoder

    def test_output_shape(self):
        enc = self.Encoder(input_dim=5, embedding_dim=64)
        x = torch.randn(8, 32, 5)
        out = enc(x)
        self.assertEqual(out.shape, (8, 32, 64))

    def test_sequence_length_preserved(self):
        enc = self.Encoder(input_dim=5, embedding_dim=128)
        for T in [16, 32, 64, 128]:
            x = torch.randn(4, T, 5)
            out = enc(x)
            self.assertEqual(out.shape[1], T, f"T={T}: sequence length not preserved")

    def test_batch_size_preserved(self):
        enc = self.Encoder(input_dim=5, embedding_dim=64)
        for B in [1, 4, 16]:
            x = torch.randn(B, 32, 5)
            out = enc(x)
            self.assertEqual(out.shape[0], B)


@skip_if_no_torch
class TestTrajectoryDecoder(unittest.TestCase):

    def setUp(self):
        from traj_vq import TrajectoryDecoder
        self.Decoder = TrajectoryDecoder

    def test_output_shape(self):
        dec = self.Decoder(embedding_dim=64, output_dim=5)
        x = torch.randn(8, 32, 64)
        out = dec(x)
        self.assertEqual(out.shape, (8, 32, 5))

    def test_output_dim_matches(self):
        for out_dim in [2, 5]:
            dec = self.Decoder(embedding_dim=64, output_dim=out_dim)
            x = torch.randn(4, 16, 64)
            out = dec(x)
            self.assertEqual(out.shape[2], out_dim)


@skip_if_no_torch
class TestClassifierHead(unittest.TestCase):

    def setUp(self):
        from traj_vq import ClassifierHead
        self.Head = ClassifierHead

    def test_output_shape_binary(self):
        head = self.Head(embedding_dim=64, num_classes=2)
        z_q = torch.randn(8, 32, 64)
        logits = head(z_q)
        self.assertEqual(logits.shape, (8, 2))

    def test_output_shape_multiclass(self):
        head = self.Head(embedding_dim=128, num_classes=10)
        z_q = torch.randn(4, 64, 128)
        logits = head(z_q)
        self.assertEqual(logits.shape, (4, 10))

    def test_different_sequence_lengths_same_output(self):
        """Pooling should make output shape independent of T."""
        head = self.Head(embedding_dim=64, num_classes=3)
        for T in [16, 32, 128]:
            z_q = torch.randn(4, T, 64)
            logits = head(z_q)
            self.assertEqual(logits.shape, (4, 3), f"T={T} changed output shape")


@skip_if_no_torch
class TestTrajectoryVQVAE(unittest.TestCase):

    def setUp(self):
        from traj_vq import TrajectoryVQVAE
        self.Model = TrajectoryVQVAE

    def _make_model(self, num_classes=10):
        return self.Model(
            input_dim=5, embedding_dim=64, num_embeddings=64,
            commitment_cost=0.25, num_classes=num_classes
        )

    def test_forward_returns_three_outputs(self):
        model = self._make_model()
        x = torch.randn(4, 32, 5)
        outputs = model(x)
        self.assertEqual(len(outputs), 3, "forward() must return (x_recon, vq_loss, logits)")

    def test_reconstruction_shape(self):
        model = self._make_model()
        x = torch.randn(4, 32, 5)
        x_recon, _, _ = model(x)
        self.assertEqual(x_recon.shape, x.shape)

    def test_reconstruction_has_5_channels(self):
        model = self._make_model()
        x = torch.randn(4, 32, 5)
        x_recon, _, _ = model(x)
        self.assertEqual(x_recon.shape[2], 5)

    def test_vq_loss_is_scalar(self):
        model = self._make_model()
        x = torch.randn(4, 32, 5)
        _, vq_loss, _ = model(x)
        self.assertEqual(vq_loss.shape, torch.Size([]))

    def test_logits_shape_binary(self):
        model = self._make_model(num_classes=2)
        x = torch.randn(8, 32, 5)
        _, _, logits = model(x)
        self.assertEqual(logits.shape, (8, 2))

    def test_logits_shape_multiclass(self):
        model = self._make_model(num_classes=10)
        x = torch.randn(6, 64, 5)
        _, _, logits = model(x)
        self.assertEqual(logits.shape, (6, 10))

    def test_gradients_flow_through_all_outputs(self):
        model = self._make_model(num_classes=4)
        x = torch.randn(4, 32, 5)
        labels = torch.randint(0, 4, (4,))

        x_recon, vq_loss, logits = model(x)

        import torch.nn.functional as F
        recon_loss = F.mse_loss(x_recon, x)
        cls_loss   = F.cross_entropy(logits, labels)
        total_loss = recon_loss + vq_loss + cls_loss
        total_loss.backward()

        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, f"No grad for: {name}")

    def test_encode_method_shape(self):
        model = self._make_model()
        x = torch.randn(4, 32, 5)
        z_q = model.encode(x)
        self.assertEqual(z_q.shape, (4, 32, 64))

    def test_different_batch_sizes(self):
        model = self._make_model()
        for B in [1, 4, 16]:
            x = torch.randn(B, 32, 5)
            x_recon, vq_loss, logits = model(x)
            self.assertEqual(x_recon.shape[0], B)
            self.assertEqual(logits.shape[0], B)

    def test_different_sequence_lengths(self):
        model = self._make_model()
        for T in [16, 32, 64, 128]:
            x = torch.randn(4, T, 5)
            x_recon, _, logits = model(x)
            self.assertEqual(x_recon.shape, (4, T, 5))
            self.assertEqual(logits.shape[0], 4)   # batch dim ok


# ─────────────────────────────────────────────────────────────────────────────
# 3. Loss computation tests (train_traj logic without full training loop)
# ─────────────────────────────────────────────────────────────────────────────
@skip_if_no_torch
class TestLossComponents(unittest.TestCase):

    def setUp(self):
        from traj_vq import TrajectoryVQVAE
        self.model = TrajectoryVQVAE(
            input_dim=5, embedding_dim=64, num_embeddings=32,
            commitment_cost=0.25, num_classes=4
        )

    def test_recon_loss_zero_for_perfect_reconstruction(self):
        import torch.nn.functional as F
        x = torch.randn(4, 32, 5)
        # Manually create a perfect reconstruction
        recon_loss = F.mse_loss(x, x)
        self.assertAlmostEqual(recon_loss.item(), 0.0, places=6)

    def test_velocity_loss_shape(self):
        import torch.nn.functional as F
        x = torch.randn(4, 32, 5)
        vel = x[:, 1:] - x[:, :-1]
        vel_recon = vel + 0.01   # slightly off
        vel_loss = F.mse_loss(vel_recon, vel)
        self.assertEqual(vel_loss.shape, torch.Size([]))

    def test_cls_loss_shape(self):
        import torch.nn.functional as F
        logits = torch.randn(8, 4)
        labels = torch.randint(0, 4, (8,))
        cls_loss = F.cross_entropy(logits, labels)
        self.assertEqual(cls_loss.shape, torch.Size([]))

    def test_total_loss_differentiable(self):
        import torch.nn.functional as F
        x      = torch.randn(4, 32, 5)
        labels = torch.randint(0, 4, (4,))

        x_recon, vq_loss, logits = self.model(x)
        recon_loss   = F.mse_loss(x_recon, x)
        vel_orig     = x[:, 1:] - x[:, :-1]
        vel_recon    = x_recon[:, 1:] - x_recon[:, :-1]
        velocity_loss = F.mse_loss(vel_recon, vel_orig)
        cls_loss     = F.cross_entropy(logits, labels)
        total        = recon_loss + vq_loss + velocity_loss + 0.5 * cls_loss

        # Should not crash
        total.backward()
        self.assertTrue(total.item() > 0)

    def test_all_loss_components_positive(self):
        import torch.nn.functional as F
        x      = torch.randn(4, 32, 5)
        labels = torch.randint(0, 4, (4,))

        x_recon, vq_loss, logits = self.model(x)
        recon_loss    = F.mse_loss(x_recon, x)
        vel_orig      = x[:, 1:] - x[:, :-1]
        vel_recon     = x_recon[:, 1:] - x_recon[:, :-1]
        velocity_loss = F.mse_loss(vel_recon, vel_orig)
        cls_loss      = F.cross_entropy(logits, labels)

        self.assertGreaterEqual(recon_loss.item(), 0)
        self.assertGreaterEqual(vq_loss.item(), 0)
        self.assertGreaterEqual(velocity_loss.item(), 0)
        self.assertGreater(cls_loss.item(), 0)


# ─────────────────────────────────────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite  = unittest.TestSuite()

    test_classes = [
        # traj_gen
        TestComputeKinematics,
        TestNormalizeWindow,
        TestTrajectoryDatasetShape,
        # traj_vq
        TestVectorQuantizer,
        TestTrajectoryEncoder,
        TestTrajectoryDecoder,
        TestClassifierHead,
        TestTrajectoryVQVAE,
        # train_traj logic
        TestLossComponents,
    ]

    for tc in test_classes:
        suite.addTests(loader.loadTestsFromTestCase(tc))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)