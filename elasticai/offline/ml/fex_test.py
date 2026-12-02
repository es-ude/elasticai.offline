import os
import tempfile
import unittest
from dataclasses import replace

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from umap import UMAP

from .fex import (
    DefaultSettingsFeature,
    FeatureExtraction,
    FeatureTargets,
    SettingsFeature,
    SettingsTSNE,
    SettingsUMAP,
)


class FeatExtractionTest(unittest.TestCase):
    def setUp(self):
        self.settings = replace(DefaultSettingsFeature, num_features=3, method="pca_full")
        self.dut = FeatureExtraction(settings=self.settings)

        # Create dummy data: 20 samples, 50 features
        # 20 samples because UMAP uses n_neighbors=15 by default
        rng = np.random.default_rng(42)
        self.dummy_frames = rng.random((20, 50))

    def _build(self, **changes) -> FeatureExtraction:
        """Build a FeatureExtraction with modified default settings."""
        return FeatureExtraction(settings=replace(DefaultSettingsFeature, **changes))

    def _build_tsne(self, num_features: int = 3, **tsne_params) -> FeatureExtraction:
        """Build a t-SNE FeatureExtraction; perplexity must be smaller than the 20 dummy samples."""
        tsne_params.setdefault("perplexity", 5.0)
        return self._build(num_features=num_features, method="tsne", params=SettingsTSNE(**tsne_params))

    # --- settings
    def test_settings_default(self):
        self.assertEqual(DefaultSettingsFeature.num_features, 3)
        self.assertIs(DefaultSettingsFeature.method, FeatureTargets.PcaFull)
        self.assertEqual(DefaultSettingsFeature.random_state, 42)

    def test_settings_params_must_match_method(self):
        for method, params in [
            ("umap", SettingsTSNE()),
            ("tsne", SettingsUMAP()),
            ("pca_full", SettingsUMAP()),
            ("ica", SettingsTSNE()),
            ("pdac_min", SettingsUMAP()),
        ]:
            with self.subTest(method=method):
                with self.assertRaisesRegex(ValueError, "requires params of type"):
                    SettingsFeature(num_features=3, method=method, random_state=42, params=params)  # ty: ignore[invalid-argument-type]

    def test_settings_params_matching_method(self):
        SettingsFeature(
            num_features=3, method="umap", random_state=42, params=SettingsUMAP(n_neighbors=5)
        )
        SettingsFeature(
            num_features=3, method="tsne", random_state=42, params=SettingsTSNE(perplexity=5.0)
        )

    def test_settings_params_defaults(self):
        self.assertEqual(SettingsUMAP(), SettingsUMAP(n_neighbors=15, min_dist=0.1, n_jobs=1))
        self.assertEqual(
            SettingsTSNE(),
            SettingsTSNE(perplexity=30.0, learning_rate="auto", init="pca", method="auto", n_jobs=1),
        )

    def test_settings_string_is_converted_to_enum(self):
        settings = SettingsFeature(num_features=3, method="umap", random_state=42)  # ty: ignore[invalid-argument-type]
        self.assertIs(settings.method, FeatureTargets.Umap)

    def test_settings_string_is_case_insensitive(self):
        for text in ["UMAP", "Umap", "umap"]:
            with self.subTest(text=text):
                settings = SettingsFeature(num_features=3, method=text, random_state=42)  # ty: ignore[invalid-argument-type]
                self.assertIs(settings.method, FeatureTargets.Umap)
        settings = SettingsFeature(num_features=3, method="PCA_Full", random_state=42)  # ty: ignore[invalid-argument-type]
        self.assertIs(settings.method, FeatureTargets.PcaFull)

    def test_enum_value_is_stored_as_fe_method(self):
        self.assertIs(FeatureTargets("pca_arpack"), FeatureTargets.PcaArpack)
        dut = self._build(method=FeatureTargets.PcaArpack)
        dut.fit(self.dummy_frames)
        self.assertEqual(dut.fe_method, "pca_arpack")

    def test_settings_unknown_method(self):
        with self.assertRaisesRegex(ValueError, "Unknown feature extraction method"):
            SettingsFeature(num_features=3, method="unknown", random_state=42)  # ty: ignore[invalid-argument-type]

    # --- PDAC (stateless)
    def test_pdac_min(self):
        dut = self._build(method="pdac_min")
        out = dut.fit_transform(np.array([[2, 4, 1, 3, 5]]))
        np.testing.assert_array_equal(out, np.array([[4, 6, 5, 1]]))
        self.assertFalse(dut.is_state_available)

    def test_pdac_max(self):
        dut = self._build(method="pdac_max")
        out = dut.fit_transform(np.array([[2, 4, 1, 3, 5]]))
        np.testing.assert_array_equal(out, np.array([[10, 0, 5, 1]]))

    def test_pdac_transform_without_fit(self):
        dut = self._build(method="pdac_min")
        out = dut.transform(np.array([[2, 4, 1, 3, 5]]))
        np.testing.assert_array_equal(out, np.array([[4, 6, 5, 1]]))

    def test_pdac_fit_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "stateless"):
            self._build(method="pdac_min").fit(self.dummy_frames)

    # --- unified calculation: output shape and stored method name
    def test_fit_transform_shape_all_methods(self):
        # t-SNE needs perplexity < n_samples, the default of 30 is too large for 20 samples
        params = {FeatureTargets.Tsne: SettingsTSNE(perplexity=5.0)}
        for method in FeatureTargets:
            if method.value.startswith("pdac"):
                continue  # stateless, see PDAC tests
            with self.subTest(method=method):
                dut = self._build(method=method, params=params.get(method))
                out = dut.fit_transform(self.dummy_frames)
                self.assertEqual(out.shape, (20, 3))
                self.assertTrue(dut.is_state_available)
                self.assertEqual(dut.fe_method, method.value)

    def test_fit_then_transform(self):
        dut = self._build(num_features=2, method="pca_arpack")
        dut.fit(self.dummy_frames)
        self.assertEqual(dut.fe_method, "pca_arpack")
        self.assertEqual(dut.transform(self.dummy_frames).shape, (20, 2))

    # --- method-specific parameters and random state
    def test_umap_defaults_without_params(self):
        model = self._build(method="umap")._create_umap()
        self.assertEqual((model.n_neighbors, model.min_dist, model.n_jobs), (15, 0.1, 1))

    def test_umap_params_from_settings(self):
        dut = self._build(method="umap", params=SettingsUMAP(n_neighbors=7, min_dist=0.3, n_jobs=2))
        model = dut._create_umap()
        self.assertEqual((model.n_neighbors, model.min_dist, model.n_jobs), (7, 0.3, 2))

    def test_tsne_defaults_without_params(self):
        model = self._build(method="tsne")._create_tsne()
        self.assertEqual(
            (model.perplexity, model.learning_rate, model.init, model.n_jobs), (30.0, "auto", "pca", 1)
        )

    def test_tsne_params_from_settings(self):
        model = self._build_tsne(
            perplexity=7.0, learning_rate=100.0, init="random", n_jobs=2
        )._create_tsne()
        self.assertEqual(
            (model.perplexity, model.learning_rate, model.init, model.n_jobs), (7.0, 100.0, "random", 2)
        )

    def test_random_state_from_settings(self):
        out0 = self._build(method="ica", random_state=1).fit_transform(self.dummy_frames)
        out1 = self._build(method="ica", random_state=1).fit_transform(self.dummy_frames)
        np.testing.assert_allclose(out0, out1)

    # --- t-SNE
    def test_tsne_fit_state(self):
        """Test that fit() stores a fitted t-SNE model."""
        dut = self._build_tsne()
        dut.fit(self.dummy_frames)

        self.assertTrue(dut.is_state_available)
        self.assertEqual(dut.fe_method, "tsne")
        self.assertIsInstance(dut._model, TSNE)
        self.assertTrue(hasattr(dut._model, "embedding_"))
        self.assertEqual(dut._model.embedding_.shape, (20, 3))

    def test_tsne_auto_uses_barnes_hut_for_three_dimensions(self):
        dut = self._build_tsne(num_features=3, method="auto")
        dut.fit(self.dummy_frames)
        self.assertEqual(dut._model.method, "barnes_hut")

    def test_tsne_auto_uses_exact_for_four_dimensions(self):
        dut = self._build_tsne(num_features=4, method="auto")
        out_tsne = dut.fit_transform(self.dummy_frames)

        self.assertEqual(out_tsne.shape, (20, 4))
        self.assertEqual(dut._model.method, "exact")
        self.assertEqual(dut.fe_method, "tsne")

    def test_tsne_rejects_barnes_hut_for_four_dimensions(self):
        dut = self._build_tsne(num_features=4, method="barnes_hut")
        with self.assertRaisesRegex(ValueError, "does not support n_components=4"):
            dut.fit(self.dummy_frames)

    def test_tsne_transform_is_not_supported(self):
        dut = self._build_tsne()
        dut.fit(self.dummy_frames)

        with self.assertRaisesRegex(TypeError, r"does not provide a transform\(\.\.\.\) method"):
            dut.transform(self.dummy_frames)

    # --- state handling
    def test_transform_without_model(self):
        with self.assertRaisesRegex(RuntimeError, "No fitted model available"):
            self.dut.transform(self.dummy_frames)

    def test_export_and_load_state(self):
        """Test saving/loading a model via joblib and reusing it through transform."""
        out_original = self.dut.fit_transform(self.dummy_frames)

        with tempfile.TemporaryDirectory() as tmpdirname:
            save_path = os.path.join(tmpdirname, "test_model")

            self.dut.export_state(save_path)
            self.assertTrue(os.path.exists(save_path + ".joblib"))

            loaded_model = joblib.load(save_path + ".joblib")

            new_dut = FeatureExtraction(settings=self.settings)
            new_dut.load_state(loaded_model, fe_method_name="pca_full")

            out_loaded = new_dut.transform(self.dummy_frames)

            np.testing.assert_array_almost_equal(out_original, out_loaded)

    def test_export_and_load_tsne_state(self):
        """Test saving and loading a fitted t-SNE model via joblib."""
        dut = self._build_tsne()
        out_original = dut.fit_transform(self.dummy_frames)

        with tempfile.TemporaryDirectory() as tmpdirname:
            save_path = os.path.join(tmpdirname, "test_tsne_model")

            dut.export_state(save_path)
            self.assertTrue(os.path.exists(save_path + ".joblib"))

            loaded_model = joblib.load(save_path + ".joblib")

            new_dut = self._build_tsne()
            new_dut.load_state(loaded_model, fe_method_name="tsne")

            self.assertTrue(new_dut.is_state_available)
            self.assertEqual(new_dut.fe_method, "tsne")
            self.assertIsInstance(new_dut._model, TSNE)

            np.testing.assert_array_almost_equal(out_original, new_dut._model.embedding_)

    def test_export_state_without_model(self):
        with tempfile.TemporaryDirectory() as tmpdirname:
            save_path = os.path.join(tmpdirname, "fail_model")

            with self.assertRaisesRegex(RuntimeError, "No fitted model available"):
                self.dut.export_state(save_path)

    def test_load_state_rejects_wrong_type(self):
        with self.assertRaisesRegex(
            TypeError, "state_to_load must be a fitted PCA, UMAP, or FastICA model"
        ):
            self.dut.load_state("not_a_model", fe_method_name="pca_full")

    def test_load_state_rejects_unfitted_pca(self):
        unfitted_pca = PCA(n_components=3, svd_solver="full")

        with self.assertRaisesRegex(ValueError, "PCA state_to_load is not fitted"):
            self.dut.load_state(unfitted_pca, fe_method_name="pca_full")

    def test_load_state_rejects_unfitted_tsne(self):
        unfitted_tsne = TSNE(n_components=3, perplexity=5.0, random_state=42)

        with self.assertRaisesRegex(ValueError, "TSNE state_to_load is not fitted"):
            self.dut.load_state(unfitted_tsne, fe_method_name="tsne")

    def test_erase_state(self):
        self.dut.fit(self.dummy_frames)

        self.assertTrue(self.dut.is_state_available)
        self.assertEqual(self.dut.fe_method, "pca_full")

        self.dut.erase_state()

        self.assertFalse(self.dut.is_state_available)
        self.assertIsNone(self.dut.fe_method)

    def test_erase_tsne_state(self):
        dut = self._build_tsne()
        dut.fit(self.dummy_frames)

        self.assertTrue(dut.is_state_available)
        self.assertEqual(dut.fe_method, "tsne")

        dut.erase_state()

        self.assertFalse(dut.is_state_available)
        self.assertIsNone(dut.fe_method)

    def test_refit_with_same_method(self):
        """Fitting again with the same method replaces the stored model."""
        self.dut.fit(self.dummy_frames)
        first = self.dut._model
        self.dut.fit(self.dummy_frames)
        self.assertIsNot(self.dut._model, first)

    def test_load_state_conflict_with_existing_model(self):
        self.dut.fit(self.dummy_frames)
        loaded_umap = UMAP().fit(self.dummy_frames)

        with self.assertRaises(RuntimeError):
            self.dut.load_state(loaded_umap, fe_method_name="umap")

    def test_load_tsne_state_conflict_with_existing_model(self):
        self.dut.fit(self.dummy_frames)
        loaded_tsne = TSNE(n_components=3, perplexity=5.0, random_state=42).fit(self.dummy_frames)

        with self.assertRaises(RuntimeError):
            self.dut.load_state(loaded_tsne, fe_method_name="tsne")

    def test_fit_conflicts_with_loaded_state_of_other_method(self):
        """A loaded model of another method blocks fit() until erase_state() is called."""
        self.dut.load_state(UMAP(n_neighbors=5).fit(self.dummy_frames), fe_method_name="umap")
        self.assertEqual(self.dut.fe_method, "umap")

        with self.assertRaises(RuntimeError):
            self.dut.fit(self.dummy_frames)

        self.dut.erase_state()
        self.dut.fit(self.dummy_frames)
        self.assertEqual(self.dut.fe_method, "pca_full")


if __name__ == "__main__":
    unittest.main()
