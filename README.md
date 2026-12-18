# Area Under the (ROC) Curve for Clustering

Python implementation of the Area Under the (ROC) Curve for Clustering (AUCC).

For the R implementation, see [Cluster Confusion](https://github.com/pajaskowiak/clusterConfusion).

## Installation

```bash
pip install aucc
```

## Usage

```python
from sklearn import datasets
from sklearn.cluster import KMeans
from aucc import aucc

X, y = datasets.load_iris(return_X_y=True)
labels = KMeans(n_clusters=3, random_state=1, n_init="auto").fit_predict(X)

print(aucc(X, labels, metric="euclidean"))
```

`metric` accepts any distance supported by `scipy.spatial.distance.pdist`
(e.g. `"euclidean"`, `"cityblock"`, `"cosine"`, `"correlation"`) or a callable.
The maximum score is 1.0; higher is better.

AUCC uses every pair of points, so memory and time grow quadratically with the
number of samples.

<!-- CITE -->
## How to Cite

Please, if you use our method cite our paper:

[1] *Jaskowiak, P.A., Costa, I.G. & Campello, R.J.G.B. The area under the ROC curve as a measure of clustering quality. Data Mining and Knowledge Discovery 36, 1219–1245 (2022).* Available at: https://doi.org/10.1007/s10618-022-00829-0

If you also use our implementation, consider citing our git repository as well.
