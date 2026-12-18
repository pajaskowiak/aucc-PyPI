"""Area Under the (ROC) Curve for Clustering (AUCC)."""

import numpy as np
from scipy.spatial.distance import pdist
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import check_X_y


def aucc(X, labels, metric="euclidean"):
    """Compute AUCC (Area Under the (ROC) Curve for Clustering).

    Every pair of points is treated as a binary instance: the "true" class says
    whether both points share a cluster in ``labels``, and the score is how
    close the two points are in ``X``. AUCC is the ROC AUC of that problem.
    The maximum score is 1.0; the higher the score, the better the partition.
    A random partition scores about 0.5.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        A list of ``n_features``-dimensional data points. Each row corresponds
        to a single data point.

    labels : array-like of shape (n_samples,)
        Predicted cluster labels for each sample.

    metric : str or callable, default="euclidean"
        Distance between data points. Any metric accepted by
        :func:`scipy.spatial.distance.pdist`.

    Returns
    -------
    score : float
        The resulting AUCC score.

    Notes
    -----
    All ``n_samples * (n_samples - 1) / 2`` pairwise distances are held in
    memory, so time and memory grow quadratically with ``n_samples``.

    References
    ----------
    .. [1] Pablo A. Jaskowiak, Ivan G. Costa, and Ricardo J. G. B. Campello.
       2022. The area under the ROC curve as a measure of clustering quality.
       Data Min. Knowl. Discov. 36, 3 (May 2022), 1219-1245.
       https://doi.org/10.1007/s10618-022-00829-0

    Examples
    --------
    >>> from sklearn.datasets import load_iris
    >>> from sklearn.cluster import KMeans
    >>> from aucc import aucc
    >>> X, _ = load_iris(return_X_y=True)
    >>> labels = KMeans(n_clusters=3, random_state=1, n_init="auto").fit_predict(X)
    >>> round(aucc(X, labels), 4)  # doctest: +SKIP
    0.9...
    """
    X, labels = check_X_y(X, labels)
    labels = LabelEncoder().fit_transform(labels)
    n_samples = X.shape[0]
    n_labels = int(labels.max()) + 1

    if not 1 < n_labels < n_samples:
        raise ValueError(
            "Number of labels is %d. Valid values are 2 to n_samples - 1 "
            "(inclusive)" % n_labels
        )

    # 1 for pairs of points in the same cluster, 0 otherwise (condensed order).
    same_cluster = (pdist(labels.reshape(-1, 1), metric="hamming") == 0).astype(int)

    # Closer pairs should score higher: similarity = 1 - min-max scaled distance.
    # The scaling is kept (rather than just negating distances) so results match
    # the reference implementation exactly, including how near-equal distances
    # that differ only by floating-point noise end up tied.
    distances = pdist(X, metric=metric)
    d_min, d_range = np.min(distances), np.ptp(distances)
    if d_range > 0:
        distances = (distances - d_min) / d_range
    else:  # all pairs equidistant: every score ties, AUCC = 0.5
        distances = np.zeros_like(distances)
    similarities = 1 - distances

    return float(roc_auc_score(same_cluster, similarities))
