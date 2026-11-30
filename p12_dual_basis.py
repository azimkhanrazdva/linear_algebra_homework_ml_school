import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)


def dual_basis(P):
    return np.linalg.inv(P).T


def lagrange_interpolate(x_nodes, y_values, x_eval):
    x_nodes = np.asarray(x_nodes, dtype=float)
    y_values = np.asarray(y_values, dtype=float)
    x_eval = np.asarray(x_eval, dtype=float)
    result = np.zeros_like(x_eval, dtype=float)
    for j in range(len(x_nodes)):
        Lj = np.ones_like(x_eval, dtype=float)
        for k in range(len(x_nodes)):
            if k == j:
                continue
            Lj *= (x_eval - x_nodes[k]) / (x_nodes[j] - x_nodes[k])
        result += y_values[j] * Lj
    return result


def lagrange_basis(x_nodes, j, x_eval):
    x_nodes = np.asarray(x_nodes, dtype=float)
    x_eval = np.asarray(x_eval, dtype=float)
    Lj = np.ones_like(x_eval, dtype=float)
    for k in range(len(x_nodes)):
        if k == j:
            continue
        Lj *= (x_eval - x_nodes[k]) / (x_nodes[j] - x_nodes[k])
    return Lj


P = np.array([[1, 0, 0],
              [1, 1, 0],
              [1, 1, 1]], dtype=float)
Q = dual_basis(P)
assert np.allclose(Q.T @ P, np.eye(3))
print("dual_basis check: Q.T @ P = I (PASS)")

n = 5
B = rng.normal(size=(n, n))
while abs(np.linalg.det(B)) < 1e-6:
    B = rng.normal(size=(n, n))
R = dual_basis(B)
x = rng.normal(size=n)
x_reconstructed = sum((R[:, i] @ x) * B[:, i] for i in range(n))
assert np.allclose(x, x_reconstructed, atol=1e-12)
print("x = sum(r_i . x) * b_i check 5x5 (PASS)")

x3 = np.array([-1.0, 0.0, 1.0])
y3 = x3 ** 2
y3_interp = lagrange_interpolate(x3, y3, x3)
assert np.allclose(y3_interp, y3, atol=1e-12)
print("Lagrange interpolates exactly at nodes (PASS)")

x5 = np.linspace(-2.0, 2.0, 5)
y5 = x5 ** 3
x_check = np.linspace(-2.0, 2.0, 50)
y5_interp = lagrange_interpolate(x5, y5, x_check)
assert np.allclose(y5_interp, x_check ** 3, atol=1e-10)
print("Lagrange exact for degree-3 poly on 5 nodes (PASS)")

x_basis_nodes = np.array([-1.0, 0.0, 1.0])
x_fine_basis = np.linspace(-1.5, 1.5, 300)
fig, ax = plt.subplots(figsize=(8, 4))
labels = ['L0 (node -1)', 'L1 (node 0)', 'L2 (node 1)']
for j in range(3):
    Lj = lagrange_basis(x_basis_nodes, j, x_fine_basis)
    ax.plot(x_fine_basis, Lj, lw=1.8, label=labels[j])
ax.axhline(0, color='k', lw=0.5)
ax.axhline(1, color='k', lw=0.5, ls='--')
ax.scatter(x_basis_nodes, np.ones(3), zorder=5, s=50)
ax.set(xlabel='x', ylabel='L_j(x)', title='P12: Lagrange basis polynomials for nodes {-1, 0, 1}')
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig('p12_lagrange_basis.png', dpi=150)
plt.close(fig)
print("p12_lagrange_basis.png saved")

x9 = np.linspace(-1, 1, 9)
y9 = np.sin(3 * x9)
x_fine = np.linspace(-1, 1, 500)
y_true = np.sin(3 * x_fine)
y_interp = lagrange_interpolate(x9, y9, x_fine)
max_err = np.max(np.abs(y_interp - y_true))
print(f"sin(3t) interpolation at 9 nodes, max error: {max_err:.6e}")

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(x_fine, y_true, 'k-', lw=1.5, label='sin(3t)')
ax.plot(x_fine, y_interp, 'b--', lw=1.5, label='Lagrange (n=9)')
ax.plot(x9, y9, 'ro', ms=5)
ax.set(xlabel='t', title='P12: Lagrange interpolation of sin(3t), 9 nodes on [-1,1]')
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig('p12_sin3t.png', dpi=150)
plt.close(fig)
print("p12_sin3t.png saved")

x21 = np.linspace(-5, 5, 21)
y21 = 1.0 / (1.0 + x21 ** 2)
x_runge = np.linspace(-5, 5, 1000)
y_runge_true = 1.0 / (1.0 + x_runge ** 2)
y_runge_interp = lagrange_interpolate(x21, y21, x_runge)
max_runge_err = np.max(np.abs(y_runge_interp - y_runge_true))
print(f"Runge 1/(1+t^2) at 21 nodes on [-5,5], max error: {max_runge_err:.6e}")

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(x_runge, y_runge_true, 'k-', lw=1.5, label='1/(1+t^2)')
ax.plot(x_runge, y_runge_interp, 'b--', lw=1.5, label="Lagrange n=21")
ax.plot(x21, y21, 'ro', ms=4)
ax.set_ylim(-2, 2)
ax.set(xlabel='t', title="P12: Runge's phenomenon, 1/(1+t^2), 21 nodes on [-5,5]")
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig('p12_runge.png', dpi=150)
plt.close(fig)
print("p12_runge.png saved")

print("P12 OK")
