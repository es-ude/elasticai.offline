from pathlib import Path

import numpy as np
import pytest
import yaml

from .elbow_method import (
    ElbowRunner,
    plot_all_clusterings,
    plot_mean_waveforms,
    plot_per_method,
    plot_per_metric,
    plot_purity_vs_nf,
    plot_summary,
    plot_trustworthiness_vs_nf,
)


def _generate_test_frames(
    sampling_rate: float = 20_000.0,
    window_sec: float = 0.003,
    duration_sec: float = 2.0,
    num_spikes: int = 50,
    spike_amplitude_range: tuple[float, float] = (0.8, 1.5),
    spike_width: float = 0.0004,
    noise_std: float = 0.02,
    random_seed: int = 123,
) -> np.ndarray:
    """Generate synthetic spike waveform windows for ElbowRunner tests."""
    rng = np.random.default_rng(random_seed)
    n_samples = int(duration_sec * sampling_rate)
    window_samples = int(window_sec * sampling_rate)
    half_window = window_samples // 2

    margin = half_window + int(0.002 * sampling_rate)
    centers = rng.integers(margin, n_samples - margin, size=num_spikes)
    amplitudes = rng.uniform(*spike_amplitude_range, size=num_spikes)

    signal = rng.normal(0.0, noise_std, size=n_samples)
    sigma_samples = max(1, int(spike_width * sampling_rate))
    spike_grid = np.arange(-3 * sigma_samples, 3 * sigma_samples + 1)

    frames = []
    for center, amp in zip(centers, amplitudes):
        spike = amp * np.exp(-(spike_grid**2) / (2 * sigma_samples**2))
        s_start = center - 3 * sigma_samples
        s_end = s_start + len(spike)
        if s_start < 0 or s_end > n_samples:
            continue
        signal[s_start:s_end] += spike
        frames.append(signal[center - half_window : center - half_window + window_samples].copy())

    return np.asarray(frames, dtype=np.float32)


@pytest.fixture()
def config_file(tmp_path: Path) -> Path:
    test_config = {
        "general": {
            "k_range": [4, 16],
            "num_features_list": [2, 3],
        },
        "pipeline": {
            "calculate_metrics": True,
            "save_results": False,
            "print_stats": False,
            "plot_graphs": False,
        },
        "feature_extraction": {
            "pca_full": {"active": True, "params": {}},
            "umap": {"active": True, "params": {"n_neighbors": 10}},
            "ica": {"active": False, "params": {}},
            "pdac_min": {"active": True, "params": {}},
        },
        "clustering": {
            "kMeans": {"active": True, "params": {}},
            "GMM": {"active": True, "params": {}},
            "DBSCAN": {"active": False, "params": {}},
        },
    }
    cfg_path = tmp_path / "elbow_test_config.yaml"
    cfg_path.write_text(yaml.safe_dump(test_config), encoding="utf-8")
    return cfg_path


@pytest.fixture()
def frames() -> np.ndarray:
    return _generate_test_frames()


def test_compute_embeddings(frames: np.ndarray, config_file: Path) -> None:
    runner = ElbowRunner(frames=frames, config_path=config_file)
    runner.compute_embeddings()

    assert "pca_full" in runner.embeddings
    assert 2 in runner.embeddings["pca_full"]
    assert 3 in runner.embeddings["pca_full"]
    assert "umap" in runner.embeddings
    assert 2 in runner.embeddings["umap"]
    assert 3 in runner.embeddings["umap"]
    assert "pdac_min" in runner.embeddings
    assert None in runner.embeddings["pdac_min"]
    assert "ica" not in runner.embeddings

    num_frames = frames.shape[0]
    assert runner.embeddings["pdac_min"][None].shape == (num_frames, 4)
    assert runner.embeddings["pca_full"][2].shape == (num_frames, 2)


def test_run_completes_and_counts_results(frames: np.ndarray, config_file: Path) -> None:
    runner = ElbowRunner(frames=frames, config_path=config_file)
    results_dict = runner.run()

    # 5 embeddings (pca_full: 2, umap: 2, pdac_min: 1) * 13 k values (4..16) * 2 cluster methods = 130
    assert len(runner.results) == 130
    assert len(results_dict["results"]) == 130


def test_cluster_validity_metrics_present(frames: np.ndarray, config_file: Path) -> None:
    runner = ElbowRunner(frames=frames, config_path=config_file)
    runner.run()

    for res in runner.results:
        metrics = res["metrics"]
        assert "silhouette" in metrics
        assert "dunn" in metrics
        assert "calinski_harabasz" in metrics
        assert np.isfinite(metrics["silhouette"])
        assert np.isfinite(metrics["dunn"])
        assert np.isfinite(metrics["calinski_harabasz"])


def test_labels_length(frames: np.ndarray, config_file: Path) -> None:
    runner = ElbowRunner(frames=frames, config_path=config_file)
    runner.run()

    num_frames = frames.shape[0]
    for res in runner.results:
        assert len(res["labels"]) == num_frames


def test_legacy_pca_custom_and_plotting_smoke(frames: np.ndarray, tmp_path: Path) -> None:
    cfg = {
        "general": {"k_range": [3, 4], "num_features_list": [2, 3]},
        "pipeline": {"calculate_metrics": True, "neighbor_list": [5]},
        "feature_extraction": {
            "pca_custom": {"active": True, "params": {"svd_solver_mode": "full", "random_state": 42}},
            "pdac_max": {"active": True, "params": {}},
        },
        "clustering": {
            "kMeans": {"active": True, "params": {"random_state": 42}},
            "HDBSCAN": {"active": True, "params": {}},
        },
    }
    cfg_path = tmp_path / "legacy_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    runner = ElbowRunner(frames=frames, config_path=cfg_path, save_dir=tmp_path, experiment_name="smoke")
    results_dict = runner.run()
    saved_npy = runner.save_all(results_dict)
    assert saved_npy.exists()

    plot_per_method(results_dict, save_dir=tmp_path, save=True, show=False)
    plot_per_metric(results_dict, save_dir=tmp_path, save=True, show=False)
    plot_summary(results_dict, save_dir=tmp_path, save=True, show=False)
    plot_trustworthiness_vs_nf(results_dict, save_dir=tmp_path, save=True, show=False)
    plot_purity_vs_nf(results_dict, save_dir=tmp_path, save=True, show=False)
    plot_mean_waveforms(results_dict, save_dir=tmp_path, save=True, show=False)
    saved_spaces = plot_all_clusterings(results_dict, save_dir=tmp_path / "spaces", save=True, show=False)
    assert len(saved_spaces) == len(results_dict["results"])