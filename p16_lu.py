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
b_sing = np.array([1.0, 2.0])
try:
    lu(A_sing)
    print("lu near-singular: no error (small pivot accepted)")
except ValueError as e:
    print(f"lu without pivoting: fails on [[1e-17,1],[1,1]] — {e}")

A_swapped = A_sing[[1, 0], :]
b_swapped = b_sing[[1, 0]]
L_sw, U_sw = lu(A_swapped)
x_sw = solve_lu(L_sw, U_sw, b_swapped)
x_ref = np.linalg.solve(A_sing, b_sing)
assert np.allclose(x_sw, x_ref, atol=1e-10), f"row-swap solution mismatch: {x_sw} vs {x_ref}"
print(f"after row swap: solution = {np.round(x_sw, 6)}, matches np.linalg.solve (PASS)")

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
A_inv_sm = np.linalg.inv(A_sm)
B_sm = A_sm + np.outer(u_sm, v_sm)
B_inv_sm = sherman_morrison_update(A_inv_sm, u_sm, v_sm)
assert np.allclose(B_inv_sm, np.linalg.inv(B_sm), atol=1e-10)
print("sherman_morrison basic check (PASS)")

n_initial = 200
p = 50
n_new_rows = 100

X = rng.normal(size=(n_initial, p))
new_rows = rng.normal(size=(n_new_rows, p))

XtX = X.T @ X
XtX_inv = np.linalg.inv(XtX)

t0 = time.perf_counter()
XtX_inv_sm = XtX_inv.copy()
X_current = X.copy()
for i in range(n_new_rows):
    x_new = new_rows[i]
    XtX_inv_sm = sherman_morrison_update(XtX_inv_sm, x_new, x_new)
    X_current = np.vstack([X_current, x_new])
t_sm = time.perf_counter() - t0

t1 = time.perf_counter()
X_rebuild = X.copy()
XtX_inv_direct = None
for i in range(n_new_rows):
    X_rebuild = np.vstack([X_rebuild, new_rows[i]])
    XtX_inv_direct = np.linalg.inv(X_rebuild.T @ X_rebuild)
t_direct = time.perf_counter() - t1

max_err = np.max(np.abs(XtX_inv_sm - XtX_inv_direct))
print(f"Sherman-Morrison (100 row updates to 200x50): SM={t_sm:.4f}s, direct={t_direct:.4f}s, max_err={max_err:.2e}")
assert max_err < 1e-6, f"SM inaccurate: max_err={max_err}"
print("sherman_morrison XTX update check (PASS)")

print("P16 OK")
