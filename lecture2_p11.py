import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

C = np.array([[3.0, 1.5], [1.5, 1.0]])
X = rng.multivariate_normal([2, -1], C, size=500)
N = X.shape[0]
mean = X.mean(axis=0)
X_centered = X - mean
S = (X_centered.T @ X_centered) / N
values, vectors = np.linalg.eigh(S)
order = np.argsort(values)[::-1]
values = values[order]
vectors = vectors[:, order]
signs = np.sign(vectors[np.argmax(np.abs(vectors), axis=0), np.arange(vectors.shape[1])])
vectors = vectors * signs

U, singular_values, Vt = np.linalg.svd(X_centered, full_matrices=False)
right_vectors = Vt.T
assert np.allclose(values, singular_values ** 2 / N)
assert np.allclose(np.abs(np.sum(vectors * right_vectors, axis=0)), np.ones(2))

true_eigenvalues, true_vectors = np.linalg.eigh(C)
true_order = np.argsort(true_eigenvalues)[::-1]
true_vectors = true_vectors[:, true_order]

explained_variance = values[0] / values.sum()
print('P11 — PRINCIPAL COMPONENT ANALYSIS')
print('Mean (estimated):', mean)
print('Sample covariance (1/N):\n', S)
print('PCA eigenvalues:', values)
print('SVD sigma_i^2/N:', singular_values ** 2 / N)
print('PC eigenvector agreement between eigen- and SVD-methods (absolute dot):',
      np.abs(np.sum(vectors * right_vectors, axis=0)))
print('Agreement with population covariance eigenvectors (absolute dot):',
      np.abs(np.sum(vectors * true_vectors, axis=0)))
print(f'Explained variance by PC1: {explained_variance:.6%}')

fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(X_centered[:, 0], X_centered[:, 1], s=9, alpha=0.32)
for i in range(2):
    direction = vectors[:, i] * np.sqrt(values[i])
    ax.arrow(0, 0, direction[0], direction[1], width=0.025,
             head_width=0.15, length_includes_head=True)
    ax.text(direction[0], direction[1], f'PC{i+1}')
ax.set(xlabel='Centered x1', ylabel='Centered x2', title='P11: Centered data and principal directions')
ax.set_aspect('equal', adjustable='datalim')
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig('p11_principal_directions.png', dpi=150)
plt.close(fig)

q1 = vectors[:, 0]
scores = X_centered @ q1
X_projected = np.outer(scores, q1)
error = np.mean(np.sum((X_centered - X_projected) ** 2, axis=1))
assert np.allclose(error, values[1], atol=1e-10)
print(f'Average squared reconstruction error: {error:.9f}')
print(f'Second eigenvalue lambda2:           {values[1]:.9f} (PASS)')

fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(X_centered[:, 0], X_centered[:, 1], s=10, alpha=0.20, label='Centered data')
ax.scatter(X_projected[:, 0], X_projected[:, 1], s=8, alpha=0.50, label='Projection onto PC1')
ax.set(xlabel='Centered x1', ylabel='Centered x2', title='P11: 1D PCA reconstruction')
ax.set_aspect('equal', adjustable='datalim')
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig('p11_projection.png', dpi=150)
plt.close(fig)

X10 = rng.normal(size=(500, 2)) @ rng.normal(size=(2, 10))
X10 = X10 + 0.05 * rng.normal(size=(500, 10))
X10 = X10 - X10.mean(axis=0)
S10 = X10.T @ X10 / len(X10)
eigenvalues10 = np.linalg.eigvalsh(S10)[::-1]
print('10D covariance eigenvalues (descending):', eigenvalues10)
print(f'Variance explained by first 2 PCs in 10D: {eigenvalues10[:2].sum()/eigenvalues10.sum():.6%}')

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.semilogy(np.arange(1, 11), eigenvalues10, 'o-')
ax.set(xlabel='Principal component', ylabel='Covariance eigenvalue (log scale)',
       title='P11: Eigenvalues of nearly 2D data in R^10')
ax.set_xticks(np.arange(1, 11))
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig('p11_10d_eigenvalues.png', dpi=150)
plt.close(fig)
