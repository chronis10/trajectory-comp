"""
test_download_data.py
---------------------
Tests for download_data.py.
Uses a mock CSV that exactly mirrors the real dataset column names:
  id, t, longitude, latitude, x, y, signed_turn, bearing, time_gap,
  distance_gap, euc_speed, distancetoshore, label

Run with: python test_download_data.py
"""

import sys
import pickle
import tempfile
import unittest
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from download_data import (
    normalise_columns,
    validate_columns,
    load_and_clean,
    split_by_trajectory,
    build_features,
    resample_trajectory,
    find_csv_files,
    process_all,
)


# ─────────────────────────────────────────────────────────────
# Helper: make a realistic mock CSV matching the real dataset
# ─────────────────────────────────────────────────────────────
def make_real_format_csv(path: Path, n_trajs=3, n_rows_each=60,
                         labels=None, start_id=1):
    """
    Write a CSV with the exact same columns as 128_fishing_trajs.csv:
      id, t, longitude, latitude, x, y, signed_turn, bearing,
      time_gap, distance_gap, euc_speed, distancetoshore, label
    """
    if labels is None:
        labels = [i % 2 for i in range(n_trajs)]

    rows = []
    for traj_idx in range(n_trajs):
        traj_id = start_id + traj_idx
        lats = 37.0 + np.cumsum(np.random.randn(n_rows_each) * 0.001)
        lons = 24.0 + np.cumsum(np.random.randn(n_rows_each) * 0.001)
        # bearing in degrees (0-360)
        bearing = np.random.uniform(0, 360, n_rows_each)
        # signed_turn in degrees
        signed_turn = np.random.uniform(-5, 5, n_rows_each)
        # euc_speed in m/s
        euc_speed = np.abs(np.random.randn(n_rows_each)) * 2 + 1
        for i in range(n_rows_each):
            rows.append({
                "id":              traj_id,
                "t":               i * 60,          # seconds
                "longitude":       lons[i],
                "latitude":        lats[i],
                "x":               lons[i] * 111000,
                "y":               lats[i] * 111000,
                "signed_turn":     signed_turn[i],
                "bearing":         bearing[i],
                "time_gap":        60,
                "distance_gap":    euc_speed[i] * 60,
                "euc_speed":       euc_speed[i],
                "distancetoshore": np.random.uniform(100, 5000),
                "label":           labels[traj_idx],
            })

    pd.DataFrame(rows).to_csv(path, index=False)


# ─────────────────────────────────────────────────────────────
# 1. normalise_columns
# ─────────────────────────────────────────────────────────────
class TestNormaliseColumns(unittest.TestCase):

    def test_latitude_remapped_to_lat(self):
        df = pd.DataFrame({"latitude": [1.0], "longitude": [2.0], "label": [0]})
        result = normalise_columns(df)
        self.assertIn("lat", result.columns)
        self.assertIn("lon", result.columns)

    def test_bearing_remapped_to_heading_deg(self):
        df = pd.DataFrame({"bearing": [90.0]})
        result = normalise_columns(df)
        self.assertIn("heading_deg", result.columns)

    def test_signed_turn_remapped_to_turn_rate_deg(self):
        df = pd.DataFrame({"signed_turn": [1.5]})
        result = normalise_columns(df)
        self.assertIn("turn_rate_deg", result.columns)

    def test_euc_speed_remapped_to_speed(self):
        df = pd.DataFrame({"euc_speed": [2.5]})
        result = normalise_columns(df)
        self.assertIn("speed", result.columns)

    def test_values_not_changed(self):
        df = pd.DataFrame({"latitude": [42.0], "longitude": [24.0], "label": [1]})
        result = normalise_columns(df)
        self.assertAlmostEqual(result["lat"].iloc[0], 42.0)

    def test_strips_whitespace(self):
        df = pd.DataFrame({" latitude ": [1.0], " longitude ": [2.0]})
        result = normalise_columns(df)
        self.assertIn("lat", result.columns)


# ─────────────────────────────────────────────────────────────
# 2. validate_columns
# ─────────────────────────────────────────────────────────────
class TestValidateColumns(unittest.TestCase):

    def test_passes_with_all_required(self):
        df = pd.DataFrame({"lat": [1], "lon": [2], "label": [0]})
        validate_columns(df, "test.csv")  # should not raise

    def test_raises_missing_lat(self):
        df = pd.DataFrame({"lon": [2], "label": [0]})
        with self.assertRaises(ValueError):
            validate_columns(df, "test.csv")

    def test_raises_missing_label(self):
        df = pd.DataFrame({"lat": [1], "lon": [2]})
        with self.assertRaises(ValueError):
            validate_columns(df, "test.csv")


# ─────────────────────────────────────────────────────────────
# 3. load_and_clean — real column names
# ─────────────────────────────────────────────────────────────
class TestLoadAndClean(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def _make(self, n_trajs=2, n_rows=40, labels=None):
        path = Path(self.tmpdir) / "trajs.csv"
        make_real_format_csv(path, n_trajs=n_trajs, n_rows_each=n_rows,
                             labels=labels)
        return path

    def test_returns_dataframe(self):
        path = self._make()
        df = load_and_clean(path)
        self.assertIsInstance(df, pd.DataFrame)

    def test_lat_lon_present(self):
        path = self._make()
        df = load_and_clean(path)
        self.assertIn("lat", df.columns)
        self.assertIn("lon", df.columns)

    def test_label_is_integer(self):
        path = self._make(labels=[0, 1])
        df = load_and_clean(path)
        self.assertTrue(df["label"].dtype in [int, np.int32, np.int64])

    def test_label_values_binary(self):
        path = self._make(labels=[0, 1])
        df = load_and_clean(path)
        self.assertTrue(set(df["label"].unique()).issubset({0, 1}))

    def test_precomputed_cols_present(self):
        path = self._make()
        df = load_and_clean(path)
        self.assertIn("speed",       df.columns)
        self.assertIn("heading_deg", df.columns)
        self.assertIn("turn_rate_deg", df.columns)

    def test_no_nan_in_lat_lon(self):
        path = self._make()
        df = load_and_clean(path)
        self.assertFalse(df["lat"].isna().any())
        self.assertFalse(df["lon"].isna().any())


# ─────────────────────────────────────────────────────────────
# 4. split_by_trajectory
# ─────────────────────────────────────────────────────────────
class TestSplitByTrajectory(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()

    def _load(self, n_trajs=4, n_rows=30):
        path = Path(self.tmpdir) / "t.csv"
        make_real_format_csv(path, n_trajs=n_trajs, n_rows_each=n_rows)
        return load_and_clean(path)

    def test_correct_number_of_groups(self):
        df = self._load(n_trajs=4)
        groups = split_by_trajectory(df)
        self.assertEqual(len(groups), 4)

    def test_each_group_has_one_id(self):
        df = self._load(n_trajs=5)
        groups = split_by_trajectory(df)
        for g in groups:
            self.assertEqual(g["id"].nunique(), 1)

    def test_rows_preserved(self):
        df = self._load(n_trajs=3, n_rows=40)
        groups = split_by_trajectory(df)
        total = sum(len(g) for g in groups)
        self.assertEqual(total, len(df))

    def test_no_id_col_returns_single_group(self):
        df = pd.DataFrame({"lat": [1.0, 2.0], "lon": [1.0, 2.0],
                           "label": [0, 0], "t": [0, 1]})
        groups = split_by_trajectory(df)
        self.assertEqual(len(groups), 1)


# ─────────────────────────────────────────────────────────────
# 5. build_features — real column names
# ─────────────────────────────────────────────────────────────
class TestBuildFeatures(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        path = Path(self.tmpdir) / "t.csv"
        make_real_format_csv(path, n_trajs=1, n_rows_each=80)
        df = load_and_clean(path)
        groups = split_by_trajectory(df)
        self.traj_df = groups[0]

    def test_output_shape(self):
        feat = build_features(self.traj_df)
        self.assertEqual(feat.shape, (len(self.traj_df), 5))

    def test_output_dtype(self):
        feat = build_features(self.traj_df)
        self.assertEqual(feat.dtype, np.float32)

    def test_lat_lon_in_col_0_1(self):
        feat = build_features(self.traj_df)
        np.testing.assert_array_almost_equal(
            feat[:, 0], self.traj_df["lat"].values, decimal=4
        )
        np.testing.assert_array_almost_equal(
            feat[:, 1], self.traj_df["lon"].values, decimal=4
        )

    def test_speed_non_negative(self):
        feat = build_features(self.traj_df)
        self.assertTrue(np.all(feat[:, 2] >= 0), "Speed should be non-negative")

    def test_heading_in_range(self):
        feat = build_features(self.traj_df)
        self.assertTrue(np.all(feat[:, 3] >= -np.pi - 1e-5))
        self.assertTrue(np.all(feat[:, 3] <=  np.pi + 1e-5))

    def test_no_nans(self):
        feat = build_features(self.traj_df)
        self.assertFalse(np.any(np.isnan(feat)))

    def test_uses_precomputed_speed(self):
        """euc_speed column should be used directly."""
        feat = build_features(self.traj_df)
        # euc_speed is in col 2; check it matches original (within float32 precision)
        expected = self.traj_df["speed"].fillna(0).values.astype(np.float32)
        np.testing.assert_array_almost_equal(feat[:, 2], expected, decimal=3)

    def test_bearing_converted_to_radians(self):
        """bearing is in degrees 0-360; output heading must be in [-pi, pi]."""
        feat = build_features(self.traj_df)
        # A degree value of e.g. 180 becomes pi -> still in range
        self.assertTrue(np.all(feat[:, 3] >= -np.pi - 1e-5))
        self.assertTrue(np.all(feat[:, 3] <=  np.pi + 1e-5))

    def test_signed_turn_converted_to_radians(self):
        """signed_turn in small degrees should map to small radians."""
        feat = build_features(self.traj_df)
        # Original signed_turn is uniform(-5, 5) degrees
        # In radians that's uniform(-0.087, 0.087)
        max_turn = np.abs(feat[:, 4]).max()
        self.assertLess(max_turn, np.deg2rad(10),
                        "turn_rate should be in radians (small values)")


# ─────────────────────────────────────────────────────────────
# 6. resample_trajectory
# ─────────────────────────────────────────────────────────────
class TestResampleTrajectory(unittest.TestCase):

    def _make(self, T=80):
        lats = np.linspace(37.0, 37.5, T).astype(np.float32)
        lons = np.linspace(24.0, 24.5, T).astype(np.float32)
        speed = np.ones(T, dtype=np.float32)
        heading = np.linspace(-np.pi, np.pi, T).astype(np.float32)
        turn_rate = np.zeros(T, dtype=np.float32)
        return np.stack([lats, lons, speed, heading, turn_rate], axis=1)

    def test_upsample_shape(self):
        f = self._make(80)
        r = resample_trajectory(f, 512)
        self.assertEqual(r.shape, (512, 5))

    def test_downsample_shape(self):
        f = self._make(1000)
        r = resample_trajectory(f, 64)
        self.assertEqual(r.shape, (64, 5))

    def test_identity_same_length(self):
        f = self._make(512)
        r = resample_trajectory(f, 512)
        np.testing.assert_array_equal(r, f)

    def test_heading_in_range_after_resample(self):
        f = self._make(80)
        r = resample_trajectory(f, 256)
        self.assertTrue(np.all(r[:, 3] >= -np.pi - 1e-5))
        self.assertTrue(np.all(r[:, 3] <=  np.pi + 1e-5))

    def test_no_nans(self):
        f = self._make(50)
        r = resample_trajectory(f, 200)
        self.assertFalse(np.any(np.isnan(r)))

    def test_endpoints_preserved(self):
        f = self._make(80)
        r = resample_trajectory(f, 200)
        np.testing.assert_allclose(r[0, :2],  f[0, :2],  atol=1e-4)
        np.testing.assert_allclose(r[-1, :2], f[-1, :2], atol=1e-4)

    def test_dtype_float32(self):
        f = self._make(80)
        r = resample_trajectory(f, 200)
        self.assertEqual(r.dtype, np.float32)


# ─────────────────────────────────────────────────────────────
# 7. find_csv_files
# ─────────────────────────────────────────────────────────────
class TestFindCsvFiles(unittest.TestCase):

    def test_finds_csvs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir)
            (p / "a.csv").write_text("lat,lon\n1,2\n")
            (p / "b.csv").write_text("lat,lon\n3,4\n")
            result = find_csv_files(p)
            names = [f.name for f in result]
            self.assertIn("a.csv", names)
            self.assertIn("b.csv", names)

    def test_raises_when_empty(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir)
            with self.assertRaises(FileNotFoundError):
                find_csv_files(p)

    def test_recurses(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir)
            sub = p / "sub"
            sub.mkdir()
            (sub / "nested.csv").write_text("lat,lon\n1,2\n")
            result = find_csv_files(p)
            self.assertTrue(any(f.name == "nested.csv" for f in result))


# ─────────────────────────────────────────────────────────────
# 8. process_all — integration with real column format
# ─────────────────────────────────────────────────────────────
class TestProcessAll(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.raw_dir  = Path(self.tmpdir) / "raw"
        self.proc_dir = Path(self.tmpdir) / "processed"
        self.raw_dir.mkdir()

    def _add_csv(self, name="trajs.csv", n_trajs=3, n_rows=80, labels=None):
        make_real_format_csv(
            self.raw_dir / name,
            n_trajs=n_trajs, n_rows_each=n_rows, labels=labels
        )

    def test_creates_pickle(self):
        self._add_csv()
        process_all(self.raw_dir, self.proc_dir, target_length=64)
        self.assertTrue((self.proc_dir / "trajectories.pkl").exists())

    def test_correct_number_of_records(self):
        self._add_csv(n_trajs=5)
        records = process_all(self.raw_dir, self.proc_dir, target_length=64)
        self.assertEqual(len(records), 5)

    def test_record_keys(self):
        self._add_csv(n_trajs=1)
        records = process_all(self.raw_dir, self.proc_dir, target_length=64)
        for key in ["features", "label", "traj_id", "source", "n_points"]:
            self.assertIn(key, records[0])

    def test_features_shape(self):
        self._add_csv(n_trajs=2, n_rows=100)
        records = process_all(self.raw_dir, self.proc_dir, target_length=64)
        for r in records:
            self.assertEqual(r["features"].shape, (64, 5))

    def test_labels_binary(self):
        self._add_csv(n_trajs=4, labels=[0, 1, 0, 1])
        records = process_all(self.raw_dir, self.proc_dir, target_length=64)
        for r in records:
            self.assertIn(r["label"], {0, 1})

    def test_no_nans_in_features(self):
        self._add_csv(n_trajs=3, n_rows=80)
        records = process_all(self.raw_dir, self.proc_dir, target_length=64)
        for r in records:
            self.assertFalse(np.any(np.isnan(r["features"])),
                             f"NaN found in traj {r['traj_id']}")

    def test_pickle_is_loadable(self):
        self._add_csv()
        process_all(self.raw_dir, self.proc_dir, target_length=64)
        with open(self.proc_dir / "trajectories.pkl", "rb") as f:
            data = pickle.load(f)
        self.assertIsInstance(data, list)

    def test_skips_short_trajectories(self):
        # 5 points per traj is too short
        self._add_csv("short.csv", n_trajs=2, n_rows=5)
        self._add_csv("long.csv",  n_trajs=3, n_rows=80)
        records = process_all(self.raw_dir, self.proc_dir, target_length=64)
        self.assertEqual(len(records), 3)

    def test_128_real_like_trajectories(self):
        """Simulate the full 128-traj dataset to confirm it processes correctly."""
        make_real_format_csv(
            self.raw_dir / "128_fishing_trajs.csv",
            n_trajs=128, n_rows_each=200,
            labels=[i % 2 for i in range(128)]
        )
        records = process_all(self.raw_dir, self.proc_dir, target_length=512)
        self.assertEqual(len(records), 128)
        label_0 = sum(1 for r in records if r["label"] == 0)
        label_1 = sum(1 for r in records if r["label"] == 1)
        self.assertEqual(label_0, 64)
        self.assertEqual(label_1, 64)
        for r in records:
            self.assertEqual(r["features"].shape, (512, 5))
            self.assertFalse(np.any(np.isnan(r["features"])))


# ─────────────────────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite  = unittest.TestSuite()

    test_classes = [
        TestNormaliseColumns,
        TestValidateColumns,
        TestLoadAndClean,
        TestSplitByTrajectory,
        TestBuildFeatures,
        TestResampleTrajectory,
        TestFindCsvFiles,
        TestProcessAll,
    ]

    for tc in test_classes:
        suite.addTests(loader.loadTestsFromTestCase(tc))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)