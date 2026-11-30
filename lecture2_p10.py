from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

folder = Path(__file__).resolve().parent
photo_path = folder / 'photo.jpg'
if not photo_path.is_file():
    raise FileNotFoundError(f'Place photo.jpg next to this script: {photo_path}')

photo = plt.imread(photo_path)
if photo.ndim == 3:
    rgb = photo[:, :, :3].astype(float)
    A = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
elif photo.ndim == 2:
    A = photo.astype(float)
else:
    raise ValueError(f'Unsupported photo shape: {photo.shape}')

m, n = A.shape
U, s, Vt = np.linalg.svd(A, full_matrices=False)

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.semilogy(np.arange(1, len(s) + 1), s, '.', markersize=3)
ax.set(xlabel='Singular value index', ylabel='Singular value (log scale)',
       title='P10: Singular values of photo.jpg')
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(folder / 'p10_singular_values.png', dpi=150)
plt.close(fig)

ks = [1, 5, 20, 50]
fig, axes = plt.subplots(1, len(ks) + 1, figsize=(15, 3.8))
axes[0].imshow(A, cmap='gray', aspect='auto')
axes[0].set_title('Original')
axes[0].axis('off')

print('P10 — SVD IMAGE COMPRESSION')
print(f'Image size: {m} x {n}; total stored values: {m*n}')
print('k | Frobenius error | predicted error | storage ratio | check')
for ax, k in zip(axes[1:], ks):
    A_k = (U[:, :k] * s[:k]) @ Vt[:k, :]
    error = np.linalg.norm(A - A_k, ord='fro')
    predicted = np.sqrt(np.sum(s[k:] ** 2))
    storage_ratio = k * (m + n + 1) / (m * n)
    assert np.allclose(error, predicted, rtol=1e-8, atol=1e-8)
    print(f'{k:2d} | {error:15.8f} | {predicted:15.8f} | {storage_ratio:13.4%} | PASS')
    ax.imshow(A_k, cmap='gray', aspect='auto')
    ax.set_title(f'Rank {k}')
    ax.axis('off')

fig.tight_layout()
fig.savefig(folder / 'p10_reconstructions.png', dpi=150)
plt.close(fig)

spectral_norm = np.linalg.norm(A, ord=2)
frobenius_sq = np.linalg.norm(A, ord='fro') ** 2
assert np.allclose(spectral_norm, s[0])
assert np.allclose(frobenius_sq, np.sum(s ** 2))
print(f'||A||_2 = {spectral_norm:.8f}, sigma_1 = {s[0]:.8f} (PASS)')
print(f'||A||_F^2 = {frobenius_sq:.8f}, sum(sigma_i^2) = {np.sum(s ** 2):.8f} (PASS)')
