import numpy as np
import time

rng = np.random.default_rng(0)


def lu(A, tol=1e-14):
    A = np.array(A, dtype=float)
    n = A.shape[0]
    assert A.shape == (n, n)

    L = np.eye(n)
    U = A.copy()

    for k in range(n - 1):
        if abs(U[k, k]) < tol:
            raise ValueError(f"Zero pivot at position ({k},{k})")
        for i in range(k + 1, n):
            factor = U[i, k] / U[k, k]
            L[i, k] = factor
            U[i, k:] -= factor * U[k, k:]

    return L, U


def solve_lu(L, U, b):
    b = np.array(b, dtype=float)
    n = len(b)

    y = np.zeros(n)
    for i in range(n):
        y[i] = b[i] - L[i, :i] @ y[:i]

    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - U[i, i+1:] @ x[i+1:]) / U[i, i]

    return x


def sherman_morrison_update(A_inv, u, v):
    A_inv = np.array(A_inv, dtype=float)
    u = np.array(u, dtype=float).reshape(-1, 1)
    v = np.array(v, dtype=float).reshape(1, -1)

    Au = A_inv @ u
    vA = v @ A_inv
    denom = 1.0 + (v @ Au).item()

    if abs(denom) < 1e-14:
        raise ValueError("Sherman-Morrison denominator is zero")

    return A_inv - (Au @ vA) / denom


A = np.array([[2.0, 1.0, 1.0],
              [4.0, 3.0, 3.0],
              [8.0, 7.0, 9.0]])
L, U = lu(A)
assert np.allclose(L @ U, A)
assert np.allclose(np.tril(L), L) and np.allclose(np.diag(L), 1)
assert np.allclose(np.triu(U), U)
print("lu basic check (PASS)")

A_sing = np.array([[1e-17, 1.0], [1.0, 1.0]])
try:
    lu(A_sing)
    print("lu near-singular: raised no error (pivot accepted)")
except ValueError as e:
    print(f"lu near-singular: raised ValueError as expected: {e}")

A_ok = np.array([[3.0, 1.0, -1.0],
                 [6.0, 4.0,  1.0],
                 [3.0, 7.0,  5.0]])
b = np.array([1.0, 2.0, 3.0])
L2, U2 = lu(A_ok)
x = solve_lu(L2, U2, b)
assert np.allclose(A_ok @ x, b, atol=1e-10)
assert np.allclose(x, np.linalg.solve(A_ok, b), atol=1e-10)
print("solve_lu check (PASS)")

A_sm = rng.normal(size=(4, 4)) + 5 * np.eye(4)
u_sm = rng.normal(size=4)
v_sm = rng.normal(size=4)
A_inv = np.linalg.inv(A_sm)
B = A_sm + np.outer(u_sm, v_sm)
B_inv_sm = sherman_morrison_update(A_inv, u_sm, v_sm)
assert np.allclose(B_inv_sm, np.linalg.inv(B), atol=1e-10)
print("sherman_morrison small check (PASS)")

m, n_cols = 200, 50
A_big = rng.normal(size=(m, m))
A_big += m * np.eye(m)
A_big_inv = np.linalg.inv(A_big)

n_updates = 100
U_mat = rng.normal(size=(m, n_updates))
V_mat = rng.normal(size=(m, n_updates))

t0 = time.perf_counter()
A_inv_sm = A_big_inv.copy()
for i in range(n_updates):
    A_inv_sm = sherman_morrison_update(A_inv_sm, U_mat[:, i], V_mat[:, i])
t_sm = time.perf_counter() - t0

A_updated = A_big.copy()
for i in range(n_updates):
    A_updated += np.outer(U_mat[:, i], V_mat[:, i])

t1 = time.perf_counter()
A_ref_inv = np.linalg.inv(A_updated)
t_direct = time.perf_counter() - t1

max_err = np.max(np.abs(A_inv_sm - A_ref_inv))
print(f"200x200 + 100 rank-1 updates: SM={t_sm:.4f}s, direct={t_direct:.4f}s, max_err={max_err:.2e}")
assert max_err < 1e-6, f"SM inaccurate: max_err={max_err}"
print("sherman_morrison large check (PASS)")

print("P16 OK")
