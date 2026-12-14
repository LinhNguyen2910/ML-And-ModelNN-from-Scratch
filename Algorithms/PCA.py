import numpy as np

class PCA:
    def __init__(self, n_components=None):
        self.n_components = n_components
        self.mean_ = None
        self.components_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        n_samples, n_features = X.shape
        max_comp = min(n_samples, n_features)
        n_comp = max_comp if self.n_components is None else min(self.n_components, max_comp)

        self.mean_ = X.mean(axis=0)
        X_centered = X - self.mean_

        _, s, vt = np.linalg.svd(X_centered, full_matrices=False)
        var = (s ** 2) / (n_samples - 1)
        total_var = var.sum()

        self.components_ = vt[:n_comp]
        self.explained_variance_ = var[:n_comp]
        self.explained_variance_ratio_ = (
            var[:n_comp] / total_var if total_var > 0 else np.zeros(n_comp)
        )
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, Z):
        Z = np.asarray(Z, dtype=np.float64)
        return Z @ self.components_ + self.mean_


def main():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(80, 2))
    w = np.array([[2.0, 1.0], [-1.0, 2.0], [1.5, -0.5], [0.5, 1.5]])
    X = z @ w.T + np.array([5.0, -2.0, 1.0, 0.0])

    pca_2d = PCA(n_components=2)
    Z_2d = pca_2d.fit_transform(X)
    assert Z_2d.shape == (80, 2)
    assert pca_2d.explained_variance_ratio_.sum() > 0.999999

    pca_3d = PCA(n_components=3).fit(X)
    eye = pca_3d.components_ @ pca_3d.components_.T
    np.testing.assert_allclose(eye, np.eye(3), atol=1e-10)

    pca_full = PCA().fit(X)
    Z_full = pca_full.transform(X)
    X_rec = pca_full.inverse_transform(Z_full)
    np.testing.assert_allclose(X_rec, X, atol=1e-10)

    print("Tất cả kiểm thử PCA đều vượt qua!")

if __name__ == "__main__":
    main()
        