from collections import defaultdict
from dataclasses import fields
from datetime import datetime
from itertools import combinations
from logging import Logger, getLogger
from math import ceil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from matplotlib import pyplot as plt
from tqdm import tqdm

from elasticai.offline.metric.cluster_index import (
    calculate_dunn_index,
    calculate_harabasz,
    calculate_neighborhood_purity,
    calculate_silhouette,
    calculate_silhouette_preservation_error,
    calculate_trustworthiness,
)
from elasticai.offline.ml.cluster import Clustering, SettingsCluster
from elasticai.offline.ml.fex import (
    FeatureExtraction,
    FeatureTargets,
    SettingsFeature,
    SettingsTSNE,
    SettingsUMAP,
)

logger: Logger = getLogger(__name__)

DENSITY_CLUSTER_METHODS = {"DBSCAN", "HDBSCAN"}
STATELESS_FEX_METHODS = {"pdac_min", "pdac_max"}
PCA_FEX_ALIASES = {
    "pca_full",
    "pca_custom",
    "pca_covariance_eigh",
    "pca_arpack",
    "pca_randomized",
}

_PCA_SOLVER_MAP: dict[str, FeatureTargets] = {
    "full": FeatureTargets.PcaFull,
    "covariance_eigh": FeatureTargets.PcaCovarianceEigh,
    "arpack": FeatureTargets.PcaArpack,
    "randomized": FeatureTargets.PcaRandomized,
}

_FEX_REGISTRY: dict[str, tuple[FeatureTargets, dict[str, Any]]] = {
    "pdac_min": (FeatureTargets.PdacMin, {}),
    "pdac_max": (FeatureTargets.PdacMax, {}),
    "pca_full": (FeatureTargets.PcaFull, {}),
    "pca_covariance_eigh": (FeatureTargets.PcaCovarianceEigh, {}),
    "pca_arpack": (FeatureTargets.PcaArpack, {}),
    "pca_randomized": (FeatureTargets.PcaRandomized, {"random_state": None}),
    "pca_custom": (FeatureTargets.PcaRandomized, {"random_state": None}),
    "ica": (FeatureTargets.Ica, {"random_state": 42}),
    "umap": (
        FeatureTargets.Umap,
        {
            "n_neighbors": 15,
            "min_dist": 0.1,
            "n_jobs": 1,
            "random_state": 42,
        },
    ),
    "tsne": (
        FeatureTargets.Tsne,
        {
            "perplexity": 30.0,
            "learning_rate": "auto",
            "init": "pca",
            "method": "auto",
            "n_jobs": 1,
            "random_state": 42,
        },
    ),
}


class ElbowRunner:
    """Grid runner evaluating feature extraction and clustering configurations."""

    def __init__(
        self,
        frames: np.ndarray,
        config_path: str | Path,
        save_dir: str | Path | None = None,
        experiment_name: str = "",
    ) -> None:
        self._logger: Logger = getLogger(__name__)
        self.frames = np.asarray(frames)
        config_path = Path(config_path)
        with config_path.open("r", encoding="utf-8") as f:
            self._logger.debug("Reading YAML config from %s ...", config_path)
            self.config: dict[str, Any] = yaml.safe_load(f) or {}

        self.save_dir: Path | None = Path(save_dir) if save_dir is not None else None
        self.experiment_name = experiment_name
        self.embeddings: dict[str, dict[int | None, np.ndarray]] = {}
        self.results: list[dict[str, Any]] = []

    def methods_available(self, do_lower: bool = False) -> list[str]:
        """Return list of registered feature extraction method names."""
        return [key.lower() if do_lower else key for key in _FEX_REGISTRY]

    def _check_for_available_method(self, method: str) -> None:
        """Ensure the requested feature extraction method is registered."""
        if method.lower() not in self.methods_available(do_lower=True):
            raise TypeError(f"Unknown feature extraction method '{method}' – not defined in registry.")

    @staticmethod
    def _build_feature_settings(
        method: str,
        num_features: int,
        params: dict[str, Any],
    ) -> SettingsFeature:
        """Translate registry method and user YAML parameters into SettingsFeature."""
        key = method.lower()
        target, default_params = _FEX_REGISTRY[key]
        merged = {**default_params, **params}

        # Support legacy pca_custom configs that specify svd_solver_mode
        if key == "pca_custom" and "svd_solver_mode" in merged:
            solver = str(merged.pop("svd_solver_mode")).lower()
            if solver not in _PCA_SOLVER_MAP:
                raise ValueError(
                    f"Unsupported svd_solver_mode '{solver}'. Choose from {list(_PCA_SOLVER_MAP)}."
                )
            target = _PCA_SOLVER_MAP[solver]

        random_state = merged.pop("random_state", None)

        method_params: SettingsUMAP | SettingsTSNE | None = None
        if target == FeatureTargets.Umap:
            valid_keys = {f.name for f in fields(SettingsUMAP)}
            method_params = SettingsUMAP(**{k: v for k, v in merged.items() if k in valid_keys})
        elif target == FeatureTargets.Tsne:
            valid_keys = {f.name for f in fields(SettingsTSNE)}
            method_params = SettingsTSNE(**{k: v for k, v in merged.items() if k in valid_keys})

        return SettingsFeature(
            num_features=num_features,
            method=target,
            random_state=random_state,
            params=method_params,
        )

    @staticmethod
    def _build_cluster_settings(
        cluster_method: str,
        k: int,
        params: dict[str, Any],
    ) -> SettingsCluster:
        """Construct SettingsCluster while safely forwarding non-field attributes like random_state."""
        valid_keys = {f.name for f in fields(SettingsCluster)} - {"type", "no_cluster"}
        filtered = {key: val for key, val in params.items() if key in valid_keys}
        settings = SettingsCluster(type=cluster_method, no_cluster=k, **filtered)
        if "random_state" in params:
            settings.random_state = params["random_state"]
        return settings

    def _get_neighbor_counts(self) -> list[int]:
        general = self.config.get("general", {})
        pipeline_cfg = self.config.get("pipeline", {})
        neighbors = pipeline_cfg.get("neighbor_list", general.get("neighbor_list", [5, 10, 15]))
        return sorted({int(n) for n in neighbors if int(n) >= 1})

    def _calculate_embedding_metrics(self, embedding: np.ndarray) -> dict[str, float]:
        """Compute clustering-independent embedding preservation metrics."""
        metrics: dict[str, float] = {}
        n_samples = len(self.frames)
        orig_2d = self.frames.reshape(n_samples, -1)

        for n_neighbors in self._get_neighbor_counts():
            if n_neighbors < n_samples / 2:
                score = calculate_trustworthiness(
                    frames_original_space=orig_2d,
                    frames_embedding_space=embedding,
                    n_neighbors=n_neighbors,
                )
                metrics[f"trustworthiness_{n_neighbors}_neighbors"] = float(score)
        return metrics

    def _calculate_clustering_metrics(
        self,
        embedding: np.ndarray,
        labels: np.ndarray,
        model: Any,
        cluster_method: str,
    ) -> dict[str, float]:
        """Compute internal cluster validity indices and model-specific criteria."""
        unique_labels = np.unique(labels)
        non_noise_labels = unique_labels[unique_labels != -1]
        n_clusters_found = int(len(non_noise_labels))
        noise_ratio = float(np.mean(labels == -1))

        metrics: dict[str, float] = {
            "n_clusters_found": float(n_clusters_found),
            "noise_ratio": noise_ratio,
        }

        n_samples = len(embedding)
        orig_2d = self.frames.reshape(n_samples, -1)

        for n_neighbors in self._get_neighbor_counts():
            if n_neighbors < n_samples:
                purity = calculate_neighborhood_purity(
                    frames=embedding,
                    labels=labels,
                    n_neighbors=n_neighbors,
                )
                metrics[f"neighborhood_purity_{n_neighbors}_neighbors"] = float(purity)

        # Internal indices require at least 2 distinct clusters and fewer than n_samples
        if 2 <= len(unique_labels) < n_samples:
            metrics["silhouette"] = float(calculate_silhouette(embedding, labels))
            metrics["dunn"] = float(calculate_dunn_index(embedding, labels))
            metrics["calinski_harabasz"] = float(calculate_harabasz(embedding, labels))
            metrics["silhouette_preservation_error"] = float(
                calculate_silhouette_preservation_error(
                    frames_original_space=orig_2d,
                    frames_embedding_space=embedding,
                    labels=labels,
                )
            )
        else:
            metrics["silhouette"] = np.nan
            metrics["dunn"] = np.nan
            metrics["calinski_harabasz"] = np.nan
            metrics["silhouette_preservation_error"] = np.nan

        if model is not None:
            if hasattr(model, "inertia_"):
                metrics["inertia"] = float(model.inertia_)
            if hasattr(model, "bic") and hasattr(model, "aic"):
                metrics["bic"] = float(model.bic(embedding))
                metrics["aic"] = float(model.aic(embedding))

        return metrics

    def compute_embeddings(self) -> dict[str, dict[int | None, np.ndarray]]:
        """Compute embeddings for all active feature extraction methods in the config."""
        general = self.config.get("general", {})
        num_features_list = general.get("num_features_list", [3])
        fex_config = self.config.get("feature_extraction", {})

        for method, cfg in tqdm(fex_config.items(), desc="compute embeddings"):
            if not cfg.get("active", False):
                continue

            self._check_for_available_method(method)
            user_params = cfg.get("params", {})

            if method.lower() in STATELESS_FEX_METHODS:
                self._logger.debug("Computing %s ...", method)
                settings = self._build_feature_settings(method, num_features=4, params=user_params)
                fe = FeatureExtraction(settings=settings)
                emb = fe.fit_transform(self.frames)
                self.embeddings[method] = {None: emb}
                continue

            for nf in num_features_list:
                self._logger.debug("Computing %s with %d features ...", method, nf)
                settings = self._build_feature_settings(method, num_features=nf, params=user_params)
                fe = FeatureExtraction(settings=settings)
                emb = fe.fit_transform(self.frames)
                self.embeddings.setdefault(method, {})[nf] = emb

        return self.embeddings

    def run(self) -> dict[str, Any]:
        """Run feature extraction, clustering grid search, metric evaluation, and optional outputs."""
        self.compute_embeddings()

        general = self.config.get("general", {})
        pipeline_config = self.config.get("pipeline", {})
        cluster_config = self.config.get("clustering", {})

        k_min, k_max = general.get("k_range", [2, 16])
        calculate_metrics = pipeline_config.get("calculate_metrics", False)
        save_results = pipeline_config.get("save_results", False)
        print_stats = pipeline_config.get("print_stats", False)
        plot_graphs = pipeline_config.get("plot_graphs", False)

        self.results = []

        for method, nf_dict in tqdm(self.embeddings.items(), desc="Feature methods"):
            for nf, emb in tqdm(nf_dict.items(), desc=method, leave=False):
                emb_array = np.asarray(emb, dtype=np.float32)
                embedding_metrics = (
                    self._calculate_embedding_metrics(emb_array) if calculate_metrics else {}
                )

                for cl_method, cl_cfg in cluster_config.items():
                    if not cl_cfg.get("active", False):
                        continue

                    k_values = (
                        [k_min] if cl_method in DENSITY_CLUSTER_METHODS else range(k_min, k_max + 1)
                    )
                    params = cl_cfg.get("params", {})

                    for k in tqdm(k_values, desc=cl_method, leave=False):
                        settings = self._build_cluster_settings(cl_method, k=k, params=params)
                        clusterer = Clustering(settings)

                        try:
                            labels = np.asarray(clusterer.init(emb_array), dtype=np.int32)
                        except Exception as error:
                            self._logger.warning(
                                "Clustering failed at %s, nf=%s, k=%s, cl=%s: %s",
                                method,
                                nf,
                                k,
                                cl_method,
                                error,
                            )
                            continue

                        metrics: dict[str, float] = {}
                        if calculate_metrics:
                            model = clusterer.get_cluster_model()
                            metrics.update(embedding_metrics)
                            metrics.update(
                                self._calculate_clustering_metrics(
                                    embedding=emb_array,
                                    labels=labels,
                                    model=model,
                                    cluster_method=cl_method,
                                )
                            )

                        self.results.append(
                            {
                                "fex_method": method,
                                "num_features": nf,
                                "k": k,
                                "cluster_method": cl_method,
                                "labels": labels,
                                "metrics": metrics,
                            }
                        )

        results_dict: dict[str, Any] = {
            "original_frames": self.frames,
            "embeddings": self.embeddings,
            "results": self.results,
        }

        if save_results:
            if self.save_dir is None:
                self._logger.warning("save_results=True but save_dir is None; skipping disk export.")
            else:
                self.save_all(results_dict)

        if print_stats:
            print_summary(self.results)

        if plot_graphs:
            should_save = self.save_dir is not None
            if not should_save:
                self._logger.warning("plot_graphs=True but save_dir is None; plots will not be saved.")
            plot_per_metric(results_dict, save_dir=self.save_dir, save=should_save, show=False)
            plot_per_method(results_dict, save_dir=self.save_dir, save=should_save, show=False)
            plot_summary(results_dict, save_dir=self.save_dir, save=should_save, show=False)

        return results_dict

    def save_all(self, results_dict: dict[str, Any], save_dir: str | Path | None = None) -> Path:
        """Persist results dictionary to a timestamped .npy archive."""
        target_dir = Path(save_dir) if save_dir is not None else self.save_dir
        if target_dir is None:
            raise ValueError("save_dir must be provided either in ElbowRunner or save_all().")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self.experiment_name}_{timestamp}.npy" if self.experiment_name else f"{timestamp}.npy"
        target_dir.mkdir(parents=True, exist_ok=True)
        save_path = target_dir / filename
        np.save(save_path, results_dict, allow_pickle=True)
        return save_path


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def _extract_results(data: dict[str, Any] | list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Accepts dict (from save_all) or list; returns list of results."""
    if isinstance(data, dict):
        if "results" not in data:
            raise KeyError("Dictionary must contain a 'results' key.")
        return data["results"]
    if isinstance(data, list):
        return data
    raise TypeError("Input must be dict (from save_all) or list of results.")


def _normalize_fex_method(name: str) -> str:
    """Collapse PCA solver variants into a single 'pca' label for comparative plots."""
    if name.lower() in PCA_FEX_ALIASES:
        return "pca"
    return name


def _results_to_dataframe(results: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert result records into a normalized, deduplicated DataFrame."""
    rows = []
    for res in results:
        row: dict[str, Any] = {
            "fex_method": _normalize_fex_method(res["fex_method"]),
            "num_features": "pdac" if res["num_features"] is None else str(res["num_features"]),
            "k": res["k"],
            "cluster_method": res["cluster_method"],
        }
        row.update(res.get("metrics", {}))
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.drop_duplicates(subset=["fex_method", "num_features", "k", "cluster_method"])


def _get_common_metrics(results_list: list[dict[str, Any]]) -> list[str]:
    """Return metric names that are not method-specific."""
    all_keys: set[str] = set()
    for res in results_list:
        all_keys.update(res.get("metrics", {}).keys())
    exclude = {"inertia", "bic", "aic", "n_clusters_found", "noise_ratio"}
    return sorted(k for k in all_keys if k not in exclude)


def _add_shared_legend(fig: plt.Figure, axes: Any = None) -> None:
    """Collect unique handles from subplots and place a single legend to the right."""
    handles, labels = [], []
    seen: set[str] = set()
    target_axes = fig.axes if axes is None else np.ravel(axes)
    for ax in target_axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in seen:
                seen.add(l)
                handles.append(h)
                labels.append(l)
    if handles:
        fig.legend(handles, labels, loc="center left", bbox_to_anchor=(0.86, 0.5), fontsize=8)


def _place_best_header(ax: plt.Axes, top_line: str, best_str: str, best_color: Any) -> None:
    """Set axes title and place a colored marker with summary text underneath."""
    ax.set_title(top_line, fontsize=10, pad=22)
    ax.scatter(
        [0.02],
        [1.025],
        s=55,
        color=best_color,
        transform=ax.transAxes,
        clip_on=False,
        zorder=20,
        edgecolors="black",
        linewidths=0.5,
    )
    ax.text(
        0.055,
        1.025,
        best_str,
        transform=ax.transAxes,
        fontsize=8,
        va="center",
        ha="left",
        clip_on=False,
    )


def _finalize_figure(
    fig: plt.Figure,
    save_dir: str | Path | None,
    filename: str,
    save: bool,
    show: bool,
    dpi: int = 150,
) -> None:
    """Save and/or display figure according to flags."""
    if save and save_dir is not None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        save_path = out_dir / filename
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        logger.info("Saved %s", save_path)
    if show:
        plt.show()
    else:
        plt.close(fig)


# ----------------------------------------------------------------------
# Plotting & Reporting
# ----------------------------------------------------------------------
def plot_per_method(
    data: dict[str, Any] | list[dict[str, Any]],
    save_dir: str | Path | None = Path("."),
    save: bool = True,
    show: bool = True,
) -> None:
    """Plot common metrics over k per feature extraction method."""
    results = _extract_results(data)
    metrics = _get_common_metrics(results)
    if not metrics:
        logger.warning("No common metrics found.")
        return

    df = _results_to_dataframe(results)
    for fex in df["fex_method"].unique():
        sub_df = df[df["fex_method"] == fex]
        n_metrics = len(metrics)
        n_cols = min(3, n_metrics)
        n_rows = ceil(n_metrics / n_cols)

        fig, axes = plt.subplots(
            n_rows, n_cols, figsize=(6.5 * n_cols, 4 * n_rows), squeeze=False, sharex=False, sharey=False
        )
        fig.suptitle(f"Metrics vs k – {fex}", fontsize=16)

        for idx, metric in enumerate(metrics):
            ax = axes[idx // n_cols, idx % n_cols]
            valid_sub = sub_df.dropna(subset=[metric])
            if valid_sub.empty:
                ax.set_visible(False)
                continue

            k_df = valid_sub[~valid_sub["cluster_method"].isin(DENSITY_CLUSTER_METHODS)]
            d_df = valid_sub[valid_sub["cluster_method"].isin(DENSITY_CLUSTER_METHODS)]
            color_map: dict[tuple[str, str], Any] = {}

            for (cl, nf), group in k_df.groupby(["cluster_method", "num_features"]):
                group_sorted = group.sort_values("k")
                (line,) = ax.plot(
                    group_sorted["k"],
                    group_sorted[metric],
                    marker="o",
                    markersize=4,
                    linewidth=2,
                    label=f"{cl}, n={nf}",
                )
                color_map[(cl, nf)] = line.get_color()

            for (cl, nf), group in d_df.groupby(["cluster_method", "num_features"]):
                row = group.iloc[0]
                n_found = row.get("n_clusters_found", np.nan)
                val = row[metric]
                if pd.isna(n_found) or pd.isna(val):
                    continue
                coll = ax.scatter(
                    n_found,
                    val,
                    s=40,
                    marker="o",
                    edgecolors="black",
                    linewidths=0.5,
                    zorder=5,
                    label=f"{cl}, n={nf}",
                )
                color_map[(cl, nf)] = coll.get_facecolor()[0]

            best_sub = valid_sub.loc[valid_sub[metric].idxmax()]
            best_val = best_sub[metric]
            best_cl = best_sub["cluster_method"]
            best_nf = best_sub["num_features"]
            best_color = color_map.get((best_cl, best_nf), "red")

            if pd.notna(best_val):
                ax.axhline(best_val, color="red", linestyle="--", linewidth=1.5, zorder=9, label="Best")

            best_k_repr = (
                f"{best_sub.get('n_clusters_found', '?')} (found)"
                if best_cl in DENSITY_CLUSTER_METHODS
                else best_sub["k"]
            )
            best_str = f"Best: {fex}, {best_cl}, nf={best_nf}, k={best_k_repr}, val={best_val:.3f}"
            _place_best_header(ax, top_line=metric, best_str=best_str, best_color=best_color)

            ax.set_xlabel("k (dots = n_clusters_found for density methods)")
            ax.set_ylabel(metric)
            ax.grid(True, linestyle="--", alpha=0.6)
            ax.margins(y=0.08)

        for idx in range(n_metrics, n_rows * n_cols):
            axes[idx // n_cols, idx % n_cols].set_visible(False)

        fig.tight_layout(rect=[0, 0, 0.85, 0.97])
        _add_shared_legend(fig)
        _finalize_figure(fig, save_dir, f"per_method_{fex}.png", save=save, show=show)


def plot_per_metric(
    data: dict[str, Any] | list[dict[str, Any]],
    save_dir: str | Path | None = Path("."),
    save: bool = True,
    show: bool = True,
) -> None:
    """Plot a grid (feature extraction x clustering method) for each common metric."""
    results = _extract_results(data)
    metrics = _get_common_metrics(results)
    if not metrics:
        logger.warning("No common metrics found.")
        return

    df = _results_to_dataframe(results)
    for metric in metrics:
        sub_df = df.dropna(subset=[metric])
        if sub_df.empty:
            logger.warning("No valid data for %s", metric)
            continue

        fex_methods = sub_df["fex_method"].unique()
        cluster_methods = sub_df["cluster_method"].unique()
        n_rows = len(fex_methods)
        n_cols = len(cluster_methods)

        fig, axes = plt.subplots(
            n_rows, n_cols, figsize=(6.5 * n_cols, 4 * n_rows), squeeze=False, sharex=False, sharey=False
        )
        fig.suptitle(f"Elbow Plots – {metric}", fontsize=16)

        for i, fex in enumerate(fex_methods):
            for j, cl in enumerate(cluster_methods):
                ax = axes[i, j]
                subset = sub_df[(sub_df["fex_method"] == fex) & (sub_df["cluster_method"] == cl)]
                if subset.empty:
                    ax.set_visible(False)
                    continue

                is_density = cl in DENSITY_CLUSTER_METHODS
                color_map: dict[tuple[str, str], Any] = {}

                if is_density:
                    for nf, group in subset.groupby("num_features"):
                        row = group.iloc[0]
                        n_found = row.get("n_clusters_found", np.nan)
                        val = row[metric]
                        if pd.isna(n_found) or pd.isna(val):
                            continue
                        coll = ax.scatter(
                            n_found,
                            val,
                            s=40,
                            marker="o",
                            edgecolors="black",
                            linewidths=0.5,
                            zorder=5,
                            label=f"n={nf}",
                        )
                        color_map[(cl, nf)] = coll.get_facecolor()[0]
                else:
                    for nf, group in subset.groupby("num_features"):
                        group_sorted = group.sort_values("k")
                        (line,) = ax.plot(
                            group_sorted["k"],
                            group_sorted[metric],
                            marker="o",
                            markersize=4,
                            label=f"n={nf}",
                            linewidth=2,
                        )
                        color_map[(cl, nf)] = line.get_color()

                best_sub = subset.loc[subset[metric].idxmax()]
                best_val = best_sub[metric]
                best_nf = best_sub["num_features"]
                best_color = color_map.get((cl, best_nf), "red")

                if pd.notna(best_val):
                    ax.axhline(
                        best_val, color="red", linestyle="--", linewidth=1.5, zorder=9, label="Best"
                    )

                best_k_repr = (
                    f"{best_sub.get('n_clusters_found', '?')} (found)"
                    if is_density
                    else best_sub["k"]
                )
                best_str = f"Best: {fex}, {cl}, nf={best_nf}, k={best_k_repr}, val={best_val:.3f}"
                _place_best_header(ax, top_line=f"{fex} | {cl}", best_str=best_str, best_color=best_color)

                ax.set_xlabel("k (dots = n_clusters_found for density methods)")
                ax.set_ylabel(metric)
                ax.grid(True, linestyle="--", alpha=0.6)
                ax.margins(y=0.08)

        fig.tight_layout(rect=[0, 0, 0.85, 0.97])
        _add_shared_legend(fig)
        _finalize_figure(fig, save_dir, f"per_metric_{metric}.png", save=save, show=show)


def plot_summary(
    data: dict[str, Any] | list[dict[str, Any]],
    save_dir: str | Path | None = Path("."),
    save: bool = True,
    show: bool = True,
) -> None:
    """Plot bar charts of the best metric value and optimal k per method combination."""
    results = _extract_results(data)
    metrics = _get_common_metrics(results)
    if not metrics:
        logger.warning("No common metrics found.")
        return

    df = _results_to_dataframe(results)
    for metric in metrics:
        sub_df = df.dropna(subset=[metric])
        if sub_df.empty:
            logger.warning("No valid data for %s", metric)
            continue

        best_rows = []
        for (fex, cl, nf), group in sub_df.groupby(["fex_method", "cluster_method", "num_features"]):
            best_row = group.loc[group[metric].idxmax()]
            best_k = (
                int(best_row["n_clusters_found"])
                if cl in DENSITY_CLUSTER_METHODS and pd.notna(best_row.get("n_clusters_found"))
                else int(best_row["k"])
            )
            best_rows.append(
                {
                    "fex_method": fex,
                    "cluster_method": cl,
                    "num_features": nf,
                    "best_k": best_k,
                    "best_value": best_row[metric],
                }
            )
        summary = pd.DataFrame(best_rows)
        fex_order = list(summary["fex_method"].unique())
        cl_order = list(summary["cluster_method"].unique())
        nf_order = list(summary["num_features"].unique())
        k_lookup = {
            (row["fex_method"], row["cluster_method"], row["num_features"]): str(row["best_k"])
            for _, row in summary.iterrows()
        }

        g = sns.catplot(
            data=summary,
            x="fex_method",
            y="best_value",
            hue="cluster_method",
            col="num_features",
            order=fex_order,
            hue_order=cl_order,
            col_order=nf_order,
            kind="bar",
            height=5,
            aspect=1.2,
            palette="Set2",
            dodge=True,
            legend_out=True,
        )

        # Match each facet (nf) and hue container (cluster_method) to its exact best_k label
        for col_idx, nf_val in enumerate(nf_order):
            ax = g.axes[0, col_idx]
            for cl_idx, container in enumerate(ax.containers):
                cl_val = cl_order[cl_idx]
                bar_labels = [
                    k_lookup.get((fex_val, cl_val, nf_val), "")
                    for fex_val in fex_order[: len(container)]
                ]
                ax.bar_label(container, labels=bar_labels, label_type="edge", fontsize=8, rotation=45)

        g.set_axis_labels("Feature Extraction Method", f"Best {metric}")
        g.set_titles(col_template="n_features = {col_name}")
        g.figure.suptitle(f"Best {metric} and Optimal k per Method", y=1.05)
        g.figure.tight_layout()
        _finalize_figure(g.figure, save_dir, f"summary_{metric}.png", save=save, show=show)


def print_summary(results: list[dict[str, Any]]) -> None:
    """Print tabular summary of all clustering runs to stdout."""
    print("\n" + "=" * 80)
    print("Summary of Analysis")
    print("=" * 80)
    for res in results:
        fex = res["fex_method"]
        nf = res["num_features"]
        k = res["k"]
        cl = res["cluster_method"]
        metrics = res.get("metrics", {})
        metrics_str = ", ".join(f"{m}: {v:.4f}" for m, v in metrics.items())
        print(f"{fex:10} | nf={str(nf):4} | k={k:2} | {cl:8} | {metrics_str}")


def _format_metric_value(value: Any) -> str:
    if value is None:
        return "None"
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(value):
        return str(value)
    if value == 0:
        return "0"
    if abs(value) >= 10_000 or abs(value) < 0.001:
        return f"{value:.3e}"
    return f"{value:.4f}"


def _select_projections(num_dimensions: int, max_high_dimensional_plots: int = 5) -> list[tuple[int, ...]]:
    if num_dimensions < 2:
        raise ValueError("At least two embedding dimensions are required for plotting.")
    if num_dimensions == 2:
        return [(0, 1)]
    if num_dimensions == 3:
        return [(0, 1, 2)]
    if num_dimensions == 4:
        return [tuple(i for i in range(4) if i != omitted) for omitted in range(4)]

    candidates = list(combinations(range(num_dimensions), 3))
    count = min(max_high_dimensional_plots, len(candidates))
    indices = np.linspace(0, len(candidates) - 1, count, dtype=int)
    return [candidates[i] for i in dict.fromkeys(indices)]


def _get_embedding(results_dict: dict[str, Any], result: dict[str, Any]) -> np.ndarray:
    embeddings = results_dict.get("embeddings")
    if embeddings is None:
        raise KeyError(
            "The results dictionary contains no 'embeddings'. Re-run ElbowRunner with "
            "the updated save_all() method or add runner.embeddings before saving."
        )

    method = result["fex_method"]
    num_features = result["num_features"]
    method_embeddings = embeddings[method]

    if num_features in method_embeddings:
        return np.asarray(method_embeddings[num_features])

    string_key = "None" if num_features is None else str(num_features)
    if string_key in method_embeddings:
        return np.asarray(method_embeddings[string_key])

    raise KeyError(f"No embedding found for method={method!r}, num_features={num_features!r}.")


def plot_all_clusterings(
    results_dict: dict[str, Any],
    save_dir: str | Path | None = None,
    save: bool = True,
    show: bool = False,
    dpi: int = 180,
    point_size: int = 10,
    alpha: float = 0.75,
    max_high_dimensional_plots: int = 5,
) -> list[Path]:
    """Plot every clustering result in its feature-extraction embedding space."""
    if not isinstance(results_dict, dict):
        raise TypeError("results_dict must be a dictionary.")
    if "results" not in results_dict:
        raise KeyError("results_dict must contain a 'results' key.")

    results = results_dict["results"]
    if not results:
        logger.warning("No clustering results found.")
        return []

    output_dir = Path(save_dir) if save_dir is not None else Path("cluster_spaces")
    if save:
        output_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: list[Path] = []
    for experiment_index, result in enumerate(results, start=1):
        embedding = _get_embedding(results_dict, result)
        labels = np.asarray(result["labels"])

        if embedding.ndim != 2:
            raise ValueError(f"Embedding must be 2D, got shape {embedding.shape}.")
        if len(embedding) != len(labels):
            raise ValueError(f"Embedding and labels differ in length: {len(embedding)} != {len(labels)}.")

        num_dimensions = embedding.shape[1]
        projections = _select_projections(
            num_dimensions,
            max_high_dimensional_plots=max_high_dimensional_plots,
        )
        num_plots = len(projections)
        num_cols = min(2, num_plots)
        num_rows = ceil(num_plots / num_cols)

        fig = plt.figure(
            figsize=(8.2 * num_cols + 3.4, 6.4 * num_rows),
            constrained_layout=True,
        )
        grid = fig.add_gridspec(num_rows, num_cols + 1, width_ratios=[1] * num_cols + [0.52])

        unique_labels = np.unique(labels)
        colors = plt.colormaps["tab20"].resampled(max(len(unique_labels), 2))
        color_map = {
            label: ("#7f7f7f" if label == -1 else colors(i)) for i, label in enumerate(unique_labels)
        }

        method = result["fex_method"]
        cluster_method = result["cluster_method"]
        requested_k = result["k"]
        actual_clusters = len(unique_labels[unique_labels != -1])
        feature_text = num_dimensions if result["num_features"] is None else result["num_features"]

        for plot_index, dimensions in enumerate(projections):
            row, col = divmod(plot_index, num_cols)
            is_3d = len(dimensions) == 3
            ax = fig.add_subplot(grid[row, col], projection="3d" if is_3d else None)

            for label in unique_labels:
                mask = labels == label
                display_label = "Noise" if label == -1 else f"Cluster {label}"
                values = embedding[mask][:, dimensions]
                scatter_kwargs = {
                    "s": point_size,
                    "alpha": alpha,
                    "color": color_map[label],
                    "label": display_label,
                    "edgecolors": "none",
                }
                if is_3d:
                    ax.scatter(values[:, 0], values[:, 1], values[:, 2], **scatter_kwargs)
                else:
                    ax.scatter(values[:, 0], values[:, 1], **scatter_kwargs)

            axis_prefix = method.upper().replace("_", " ")
            ax.set_xlabel(f"{axis_prefix} {dimensions[0] + 1}")
            ax.set_ylabel(f"{axis_prefix} {dimensions[1] + 1}")
            if is_3d:
                ax.set_zlabel(f"{axis_prefix} {dimensions[2] + 1}")
                omitted = sorted(set(range(num_dimensions)) - set(dimensions))
                omitted_text = ", ".join(str(i + 1) for i in omitted)
                ax.set_title(
                    f"Dimensions {', '.join(str(i + 1) for i in dimensions)} | omitted: {omitted_text}"
                )
            else:
                ax.set_title(f"Dimensions {dimensions[0] + 1} and {dimensions[1] + 1}")

            ax.grid(True, alpha=0.35)
            if plot_index == 0:
                ax.legend(loc="upper right", fontsize=8, markerscale=1.5)

        for empty_index in range(num_plots, num_rows * num_cols):
            row, col = divmod(empty_index, num_cols)
            empty_ax = fig.add_subplot(grid[row, col])
            empty_ax.axis("off")

        info_ax = fig.add_subplot(grid[:, -1])
        info_ax.axis("off")
        metrics = result.get("metrics", {})
        metric_lines = [
            f"{name.replace('_', ' ')}: {_format_metric_value(value)}" for name, value in metrics.items()
        ]
        info_text = "\n".join(
            [
                "Experiment",
                f"Feature extraction: {method}",
                f"Clustering: {cluster_method}",
                f"Features: {feature_text}",
                f"Requested clusters: {requested_k}",
                f"Found clusters: {actual_clusters}",
                f"Data points: {len(embedding)}",
                "",
                "Metrics",
                *metric_lines,
            ]
        )
        info_ax.text(
            0.02,
            0.98,
            info_text,
            va="top",
            ha="left",
            fontsize=9,
            family="monospace",
            linespacing=1.35,
            bbox={"boxstyle": "round,pad=0.7", "facecolor": "white", "edgecolor": "0.75"},
        )

        fig.suptitle(
            f"{method.upper().replace('_', ' ')} - {cluster_method} Cluster Space | "
            f"{feature_text} features | k={requested_k}",
            fontsize=16,
        )

        safe_method = str(method).replace("/", "-").replace("\\", "-")
        safe_cluster = str(cluster_method).replace("/", "-").replace("\\", "-")
        filename = (
            f"{experiment_index:04d}_{safe_method}_{feature_text}features_"
            f"{safe_cluster}_k{requested_k}.png"
        )
        save_path = output_dir / filename
        if save:
            fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
            saved_paths.append(save_path)
        if show:
            plt.show()
        else:
            plt.close(fig)

    return saved_paths


def _extract_nf(value: str) -> float:
    """Map num_features string to a numeric x-value ('pdac' -> 4)."""
    if value == "pdac":
        return 4.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def plot_trustworthiness_vs_nf(
    data: dict[str, Any] | list[dict[str, Any]],
    save_dir: str | Path | None = Path("."),
    save: bool = True,
    show: bool = True,
) -> None:
    """Plot trustworthiness vs num_features, one line per feature-extraction method."""
    results = _extract_results(data)
    neighbor_counts = sorted(
        {
            int(name.split("_")[1])
            for res in results
            for name in res.get("metrics", {})
            if name.startswith("trustworthiness_") and name.endswith("_neighbors")
        }
    )
    if not neighbor_counts:
        logger.warning("No trustworthiness metrics found.")
        return

    for n_neighbors in neighbor_counts:
        metric = f"trustworthiness_{n_neighbors}_neighbors"
        rows = []
        for res in results:
            if metric not in res.get("metrics", {}):
                continue
            nf_str = "pdac" if res["num_features"] is None else str(res["num_features"])
            rows.append(
                {
                    "fex_method": _normalize_fex_method(res["fex_method"]),
                    "nf_num": _extract_nf(nf_str),
                    "value": res["metrics"][metric],
                }
            )
        df = pd.DataFrame(rows).dropna(subset=["nf_num", "value"])
        df = df.drop_duplicates(subset=["fex_method", "nf_num"])
        if df.empty:
            continue

        fig, ax = plt.subplots(figsize=(7, 5))
        for fex, group in df.groupby("fex_method"):
            g = group.sort_values("nf_num")
            ax.plot(g["nf_num"], g["value"], marker="o", markersize=6, linewidth=2, label=fex)

        ax.set_title(f"Trustworthiness vs num_features – {n_neighbors} neighbours", fontsize=12)
        ax.set_xlabel("num_features")
        ax.set_ylabel(metric)
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.margins(y=0.08)
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9)
        fig.tight_layout()
        _finalize_figure(fig, save_dir, f"trustworthiness_{n_neighbors}_vs_nf.png", save=save, show=show)


def plot_purity_vs_nf(
    data: dict[str, Any] | list[dict[str, Any]],
    save_dir: str | Path | None = Path("."),
    save: bool = True,
    show: bool = True,
) -> None:
    """Plot neighborhood purity vs num_features, one figure per clustering method."""
    results = _extract_results(data)
    neighbor_counts = sorted(
        {
            int(name.split("_")[2])
            for res in results
            for name in res.get("metrics", {})
            if name.startswith("neighborhood_purity_") and name.endswith("_neighbors")
        }
    )
    if not neighbor_counts:
        logger.warning("No neighborhood purity metrics found.")
        return

    clustering_methods = sorted({res["cluster_method"] for res in results})
    for cl_method in clustering_methods:
        is_density = cl_method in DENSITY_CLUSTER_METHODS
        rows = []
        for res in results:
            if res["cluster_method"] != cl_method:
                continue
            nf_str = "pdac" if res["num_features"] is None else str(res["num_features"])
            nf_num = _extract_nf(nf_str)
            for n_neighbors in neighbor_counts:
                metric = f"neighborhood_purity_{n_neighbors}_neighbors"
                if metric not in res.get("metrics", {}):
                    continue
                rows.append(
                    {
                        "fex_method": _normalize_fex_method(res["fex_method"]),
                        "k": res["k"],
                        "n_neighbors": n_neighbors,
                        "nf_num": nf_num,
                        "value": res["metrics"][metric],
                    }
                )
        df = pd.DataFrame(rows).dropna(subset=["nf_num", "value"])
        df = df.drop_duplicates(subset=["fex_method", "k", "n_neighbors", "nf_num"])
        if df.empty:
            continue

        n_panels = len(neighbor_counts)
        fig, axes = plt.subplots(n_panels, 1, figsize=(8, 3.2 * n_panels), squeeze=False, sharex=True)
        fig.suptitle(f"Neighborhood purity vs num_features – {cl_method}", fontsize=13)

        for i, n_neighbors in enumerate(neighbor_counts):
            ax = axes[i, 0]
            sub = df[df["n_neighbors"] == n_neighbors]

            if is_density:
                for fex, group in sub.groupby("fex_method"):
                    g = group.sort_values("nf_num")
                    ax.plot(g["nf_num"], g["value"], marker="o", markersize=5, linewidth=2, label=fex)
            else:
                for (fex, k), group in sub.groupby(["fex_method", "k"]):
                    g = group.sort_values("nf_num")
                    ax.plot(
                        g["nf_num"],
                        g["value"],
                        marker="o",
                        markersize=4,
                        linewidth=1.6,
                        label=f"{fex}, k={k}",
                    )

            ax.set_title(f"{n_neighbors} neighbours", fontsize=10)
            ax.set_ylabel("purity")
            ax.grid(True, linestyle="--", alpha=0.6)
            ax.margins(y=0.08)

        axes[-1, 0].set_xlabel("num_features")
        _add_shared_legend(fig, axes=axes[:, 0])
        fig.tight_layout(rect=[0, 0, 0.85, 1])
        _finalize_figure(fig, save_dir, f"purity_vs_nf_{cl_method}.png", save=save, show=show)


def plot_mean_waveforms(
    data: dict[str, Any] | list[dict[str, Any]],
    save_dir: str | Path | None = Path("."),
    save: bool = True,
    show: bool = True,
) -> None:
    """Plot mean +/- std waveforms per cluster for every clustering result."""
    if isinstance(data, dict):
        results = _extract_results(data)
        frames = data.get("original_frames")
    else:
        results = _extract_results(data)
        frames = None

    if not results:
        logger.warning("No results found.")
        return
    if frames is None:
        logger.warning("No 'original_frames' available for plotting mean waveforms.")
        return

    frames_arr = np.asarray(frames)
    by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for res in results:
        by_cluster[res["cluster_method"]].append(res)

    for cl_method, cl_results in by_cluster.items():
        n_plots = len(cl_results)
        if n_plots == 0:
            continue

        n_cols = min(3, n_plots)
        n_rows = ceil(n_plots / n_cols)
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(5.5 * n_cols, 3.6 * n_rows),
            squeeze=False,
            sharex=False,
            sharey=False,
        )
        fig.suptitle(f"Mean waveforms per cluster – {cl_method}", fontsize=15)

        for idx, res in enumerate(cl_results):
            ax = axes[idx // n_cols, idx % n_cols]
            labels = np.asarray(res["labels"])
            if len(labels) != len(frames_arr):
                ax.set_visible(False)
                continue

            unique_labels = np.unique(labels)
            colors = plt.colormaps["tab20"].resampled(max(len(unique_labels), 2))

            for i, label in enumerate(unique_labels):
                mask = labels == label
                if not np.any(mask):
                    continue

                cluster_frames = frames_arr[mask]
                mean_wf = cluster_frames.mean(axis=0)
                std_wf = cluster_frames.std(axis=0)
                x = np.arange(mean_wf.shape[0])

                if label == -1:
                    ax.plot(
                        x,
                        mean_wf,
                        color="grey",
                        linestyle="--",
                        linewidth=1.2,
                        label=f"Noise (n={int(mask.sum())})",
                    )
                    ax.fill_between(x, mean_wf - std_wf, mean_wf + std_wf, color="grey", alpha=0.15)
                else:
                    color = colors(i)
                    ax.plot(
                        x,
                        mean_wf,
                        color=color,
                        linewidth=1.8,
                        label=f"Cluster {label} (n={int(mask.sum())})",
                    )
                    ax.fill_between(x, mean_wf - std_wf, mean_wf + std_wf, color=color, alpha=0.2)

            nf = res["num_features"]
            nf_str = "pdac" if nf is None else nf
            ax.set_title(f"{res['fex_method']}, nf={nf_str}, k={res['k']}", fontsize=10)
            ax.set_xlabel("Sample")
            ax.set_ylabel("Amplitude")
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.legend(fontsize=7, loc="best")

        for idx in range(n_plots, n_rows * n_cols):
            axes[idx // n_cols, idx % n_cols].set_visible(False)

        fig.tight_layout(rect=[0, 0, 1, 0.96])
        _finalize_figure(fig, save_dir, f"mean_waveforms_{cl_method}.png", save=save, show=show)