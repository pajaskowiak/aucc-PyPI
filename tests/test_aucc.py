import numpy as np
import pytest
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris, make_blobs
from sklearn.metrics import roc_auc_score

import aucc as aucc_pkg
from aucc import aucc


def _reference(X, labels, metric="euclidean"):
    """Brute-force AUCC straight from the definition."""
    labels = np.asarray(labels)
    n = len(labels)
    y, s = [], []
    for i in range(n):
        for j in range(i + 1, n):
            y.append(int(labels[i] == labels[j]))
            s.append(-pdist(X[[i, j]], metric=metric)[0])
    return roc_auc_score(y, s)


def test_version():
    assert isinstance(aucc_pkg.__version__, str)


@pytest.mark.parametrize("metric", ["euclidean", "cityblock", "cosine", "correlation"])
def test_matches_bruteforce_definition(metric):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 4))
    labels = rng.integers(0, 4, size=40)
    assert aucc(X, labels, metric=metric) == pytest.approx(_reference(X, labels, metric))


def test_iris_kmeans_is_high():
    X, _ = load_iris(return_X_y=True)
    labels = KMeans(n_clusters=3, random_state=1, n_init="auto").fit_predict(X)
    score = aucc(X, labels)
    assert 0.85 < score <= 1.0


def test_iris_matches_reference_implementation():
    # Values produced by the original aucc.py (repository release v1.0).
    X, y = load_iris(return_X_y=True)
    assert aucc(X, y) == pytest.approx(0.9397050702947846, abs=1e-12)
    assert aucc(X, y, metric="cityblock") == pytest.approx(0.940131120181406, abs=1e-12)


def test_all_points_identical_gives_half():
    X = np.ones((6, 2))
    assert aucc(X, [0, 0, 0, 1, 1, 1]) == pytest.approx(0.5)


def test_perfect_separation_scores_one():
    X, y = make_blobs(n_samples=60, centers=[[0, 0], [100, 100], [-100, 100]],
                      cluster_std=0.5, random_state=0)
    assert aucc(X, y) == pytest.approx(1.0)


def test_random_labels_near_half():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 3))
    labels = rng.integers(0, 3, size=300)
    assert abs(aucc(X, labels) - 0.5) < 0.05


def test_label_values_do_not_matter():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(30, 2))
    labels = rng.integers(0, 3, size=30)
    names = np.array(["a", "b", "c"])[labels]
    assert aucc(X, labels) == pytest.approx(aucc(X, names))
    assert aucc(X, labels) == pytest.approx(aucc(X, labels + 10))


def test_callable_metric():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(20, 3))
    labels = rng.integers(0, 2, size=20)
    l1 = lambda u, v: np.abs(u - v).sum()  # noqa: E731
    assert aucc(X, labels, metric=l1) == pytest.approx(aucc(X, labels, metric="cityblock"))


def test_returns_python_float():
    X, y = make_blobs(n_samples=20, centers=2, random_state=0)
    assert type(aucc(X, y)) is float


@pytest.mark.parametrize("labels", [np.zeros(10), np.arange(10)])
def test_invalid_number_of_labels(labels):
    X = np.random.default_rng(0).normal(size=(10, 2))
    with pytest.raises(ValueError, match="Number of labels"):
        aucc(X, labels)


def test_shape_mismatch():
    with pytest.raises(ValueError):
        aucc(np.zeros((5, 2)), [0, 1, 0])
