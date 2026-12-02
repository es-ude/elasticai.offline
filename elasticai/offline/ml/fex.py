from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from functools import partial
from typing import Literal

import joblib
import numpy as np
from sklearn.decomposition import PCA, FastICA
from sklearn.manifold import TSNE
from umap import UMAP


class FeatureTargets(Enum):
    """Available methods for feature extraction.

    The values are the names stored in FeatureExtraction.fe_method.
    """

    PcaFull = "pca_full"
    PcaCovarianceEigh = "pca_covariance_eigh"
    PcaArpack = "pca_arpack"
    PcaRandomized = "pca_randomized"
    Ica = "ica"
    Umap = "umap"
    Tsne = "tsne"
    PdacMin = "pdac_min"
    PdacMax = "pdac_max"


@dataclass(frozen=True)
class SettingsUMAP:
    """Method-specific parameters of UMAP.

    Attributes:
        n_neighbors:    Size of the local neighborhood.
        min_dist:       Minimum distance between points in the embedding.
        n_jobs:         Number of parallel jobs. Note: UMAP runs single-threaded whenever a random_state is set.
    """

    n_neighbors: int = 15
    min_dist: float = 0.1
    n_jobs: int = 1


@dataclass(frozen=True)
class SettingsTSNE:
    """Method-specific parameters of t-SNE.

    Attributes:
        perplexity:     Perplexity (must be smaller than the number of samples).
        learning_rate:  Learning rate or 'auto'.
        init:           Initialization of the embedding ['pca', 'random'].
        method:         Gradient calculation ['barnes_hut', 'exact', 'auto']. 'auto' uses barnes_hut for
                        fewer than four output features and exact otherwise.
        n_jobs:         Number of parallel jobs (used for the neighbor search).
    """

    perplexity: float = 30.0
    learning_rate: float | Literal["auto"] = "auto"
    init: str = "pca"
    method: Literal["barnes_hut", "exact", "auto"] = "auto"
    n_jobs: int = 1


@dataclass(frozen=True)
class SettingsFeature:
    """Configuration for feature extraction.

    Attributes:
        num_features:   Number of output features / embedding dimensions.
        method:         FeatureTargets used by fit() / fit_transform() / transform(). A string with the value
                        of the member (e.g. "umap", case-insensitive) is converted. The PDAC methods are stateless and are
                        calculated directly.
        random_state:   Seed of the estimator. PCA uses it only with the solver 'randomized'.
        params:         Method-specific parameters: SettingsUMAP for 'umap', SettingsTSNE for 'tsne'. If None,
                        the default values of the method are used. All other methods have no further
                        parameters and require None.
    """

    num_features: int
    method: FeatureTargets
    random_state: int | None = None
    params: SettingsUMAP | SettingsTSNE | None = None

    def __post_init__(self) -> None:
        try:
            method = self.method.lower() if isinstance(self.method, str) else self.method
            object.__setattr__(self, "method", FeatureTargets(method))
        except ValueError:
            valid = [m.value for m in FeatureTargets]
            raise ValueError(
                f"Unknown feature extraction method '{self.method}'. Choose from {valid}."
            ) from None

        expected = {FeatureTargets.Umap: SettingsUMAP, FeatureTargets.Tsne: SettingsTSNE}.get(self.method)
        if self.params is not None and (expected is None or not isinstance(self.params, expected)):
            raise ValueError(
                f"Method '{self.method.value}' requires params of type "
                f"{expected.__name__ if expected else 'None'}, got {type(self.params).__name__}."
            )


DefaultSettingsFeature = SettingsFeature(
    num_features=3, method=FeatureTargets.PcaFull, random_state=42, params=None
)


class FeatureExtraction:
    """Feature extraction methods for signal frames."""

    def __init__(self, settings: SettingsFeature) -> None:
        self._settings = settings
        self._model: PCA | FastICA | UMAP | TSNE | None = None
        self.fe_method = None

        # method selection (settings.method) -> class-internal implementation
        self._model_builders: dict[FeatureTargets, Callable[..., PCA | FastICA | UMAP | TSNE]] = {
            FeatureTargets.PcaFull: partial(self._create_pca, "full"),
            FeatureTargets.PcaCovarianceEigh: partial(self._create_pca, "covariance_eigh"),
            FeatureTargets.PcaArpack: partial(self._create_pca, "arpack"),
            FeatureTargets.PcaRandomized: partial(self._create_pca, "randomized"),
            FeatureTargets.Ica: self._create_ica,
            FeatureTargets.Umap: self._create_umap,
            FeatureTargets.Tsne: self._create_tsne,
        }
        self._stateless_methods: dict[FeatureTargets, Callable[[np.ndarray], np.ndarray]] = {
            FeatureTargets.PdacMin: self._pdac_min,
            FeatureTargets.PdacMax: self._pdac_max,
        }

    # ------------------------------------------------------------------
    # create estimators
    # ------------------------------------------------------------------
    def _create_pca(self, svd_solver: str) -> PCA:
        return PCA(
            n_components=self._settings.num_features,
            svd_solver=svd_solver,
            random_state=self._settings.random_state if svd_solver == "randomized" else None,
        )

    def _create_umap(self) -> UMAP:
        params = self._settings.params if self._settings.params is not None else SettingsUMAP()
        assert isinstance(params, SettingsUMAP)
        return UMAP(
            n_components=self._settings.num_features,
            n_neighbors=params.n_neighbors,
            min_dist=params.min_dist,
            random_state=self._settings.random_state,
            n_jobs=params.n_jobs,
        )

    def _create_ica(self) -> FastICA:
        return FastICA(n_components=self._settings.num_features, random_state=self._settings.random_state)

    def _create_tsne(self) -> TSNE:
        params = self._settings.params if self._settings.params is not None else SettingsTSNE()
        assert isinstance(params, SettingsTSNE)
        n_components = self._settings.num_features
        method = params.method

        # bsrnes_hut for performance with fall back for higher-dimensional embeddings
        if method == "auto":
            resolved_method = "barnes_hut" if n_components < 4 else "exact"
        else:
            resolved_method = method

        if resolved_method == "barnes_hut" and n_components >= 4:
            raise ValueError(
                f"t-SNE method 'barnes_hut' does not support n_components={n_components} "
                "(must be < 4). Use method='exact' or method='auto' instead."
            )

        return TSNE(
            n_components=n_components,
            perplexity=params.perplexity,
            learning_rate=params.learning_rate,
            init=params.init,
            random_state=self._settings.random_state,
            method=resolved_method,
            n_jobs=params.n_jobs,
        )

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    @property
    def is_state_available(self) -> bool:
        return self._model is not None

    def _ensure_method_matches(self, expected_method: str) -> None:
        """Ensure that an already loaded/stored model matches the requested method."""
        if self._model is not None and self.fe_method != expected_method:
            raise RuntimeError(
                f"State conflict: expected '{expected_method}' but found '{self.fe_method}'. "
                "Please call erase_state() before using a different method."
            )

    def transform(self, frame_in: np.ndarray) -> np.ndarray:
        """Transform input data using the currently stored fitted model.

        Args:
            frame_in: Input array of shape (n_samples, n_features).

        Returns:
            Transformed data.

        Raises:
            RuntimeError: If no fitted model is available.
            TypeError: If the stored model does not provide a transform method.
        """
        if self._settings.method in self._stateless_methods:
            return self._stateless_methods[self._settings.method](frame_in)

        if self._model is None:
            raise RuntimeError("No fitted model available. Call fit() first or load a fitted state.")

        if not hasattr(self._model, "transform"):
            raise TypeError("The stored model does not provide a transform(...) method.")

        return self._model.transform(frame_in)  # ty: ignore[call-non-callable]

    def load_state(self, state_to_load, fe_method_name: str):
        """Load a fitted model into the class. If a different model has been fitted before, erase_state()
        needs to be called first.

        Args:
            state_to_load: A fitted model object providing transform(...).
            fe_method_name: Name of the feature extraction method the model belongs to.

        Raises:
            TypeError: If the model does not provide transform(...).
            ValueError: If the model is not fitted.
        """

        if not isinstance(state_to_load, (PCA, UMAP, FastICA, TSNE)):
            raise TypeError("state_to_load must be a fitted PCA, UMAP, or FastICA model.")

        self._ensure_method_matches(fe_method_name)

        if isinstance(state_to_load, PCA) and not hasattr(state_to_load, "components_"):
            raise ValueError("PCA state_to_load is not fitted (missing components_).")

        if isinstance(state_to_load, UMAP) and not hasattr(state_to_load, "embedding_"):
            raise ValueError("UMAP state_to_load is not fitted (missing embedding_).")

        if isinstance(state_to_load, FastICA) and not hasattr(state_to_load, "components_"):
            raise ValueError("FastICA state_to_load is not fitted (missing components_).")

        if isinstance(state_to_load, TSNE) and not hasattr(state_to_load, "embedding_"):
            raise ValueError("TSNE state_to_load is not fitted (missing embedding_).")

        self._model = state_to_load
        self.fe_method = fe_method_name

    def export_state(self, path2save: str):
        """Export the currently stored fitted model to a .joblib file.

        Args:
            path2save: Output path. If it does not already end with '.joblib',
                       the extension is added automatically.

        Raises:
            RuntimeError: If no fitted model is available.
        """
        if self._model is None:
            raise RuntimeError("No fitted model available. Call fit() first or load a fitted state.")

        if not path2save.endswith(".joblib"):
            path2save += ".joblib"

        joblib.dump(self._model, path2save)

    def erase_state(self):
        """Clear the currently stored model state."""
        self._model = None
        self.fe_method = None

    # ------------------------------------------------------------------
    # PDAC (stateless, class internal)
    # ------------------------------------------------------------------
    def _pdac_min(self, frame_in: np.ndarray) -> np.ndarray:
        """Compute PDAC features using the minimum value of each frame.

        Args:
            frame_in: Input array of shape (n_frames, frame_length).

        Returns:
            Array with features [a0, a1, ymax, ymin], where:
            - a0: sum(frame[:idx_valley] - ymin)
            - a1: sum(frame[idx_valley:] - ymin)
            - ymax: maximum frame value
            - ymin: minimum frame value
        """
        pdac_out = []
        for frame in frame_in:
            ymin = np.min(frame)
            idx_valley = np.argmin(frame)
            ymax = np.max(frame)
            a0 = np.sum(frame[:idx_valley] - ymin)
            a1 = np.sum(frame[idx_valley:] - ymin)
            pdac_out.append([a0, a1, ymax, ymin])
        return np.array(pdac_out)

    def _pdac_max(self, frame_in: np.ndarray) -> np.ndarray:
        """Compute PDAC features using the maximum value of each frame.

        Args:
            frame_in: Input array of shape (n_frames, frame_length).

        Returns:
            Array with features [a0, a1, ymax, ymin], where:
            - a0: sum(ymax - frame[:idx_peak])
            - a1: sum(ymax - frame[idx_peak:])
            - ymax: maximum frame value
            - ymin: minimum frame value
        """
        pdac_out = []
        for frame in frame_in:
            ymin = np.min(frame)
            ymax = np.max(frame)
            idx_peak = np.argmax(frame)
            a0 = np.sum(ymax - frame[:idx_peak])
            a1 = np.sum(ymax - frame[idx_peak:])
            pdac_out.append([a0, a1, ymax, ymin])
        return np.array(pdac_out)

    # ------------------------------------------------------------------
    # unified calculation (method selected by settings.method)
    # ------------------------------------------------------------------
    def fit(self, frame_in: np.ndarray) -> None:
        """Fit the model selected by settings.method (parameters from settings) and store it internally.

        Args:
            frame_in:   Input array of shape (n_samples, n_features).

        Raises:
            ValueError: If the selected method is stateless (pdac_*).
            RuntimeError: If a model of a different method is already stored.
        """
        method = self._settings.method
        if method in self._stateless_methods:
            raise ValueError(
                f"Method '{method.value}' is stateless and has nothing to fit. Use fit_transform()."
            )

        self._ensure_method_matches(method.value)
        self._model = self._model_builders[method]()
        self._model.fit(frame_in)
        self.fe_method = method.value

    def fit_transform(self, frame_in: np.ndarray) -> np.ndarray:
        """Calculate the features with the method selected by settings.method.

        Trainable methods are fitted and the model is stored internally, stateless methods (pdac_*) are
        calculated directly.
        """
        method = self._settings.method
        if method in self._stateless_methods:
            return self._stateless_methods[method](frame_in)

        self._ensure_method_matches(method.value)
        self._model = self._model_builders[method]()
        self.fe_method = method.value
        return self._model.fit_transform(frame_in)
