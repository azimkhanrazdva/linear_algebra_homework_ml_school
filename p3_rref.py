import numpy as np

rng = np.random.default_rng(0)


def rref(A, tol=1e-10):
    R = np.array(A, dtype=float)
    m, n = R.shape
    pivot_row = 0
    pivots = []

    for col in range(n):
        sub = np.abs(R[pivot_row:, col])
        best = np.argmax(sub) + pivot_row

        if abs(R[best, col]) < tol:
            continue

        R[[pivot_row, best]] = R[[best, pivot_row]]
        R[pivot_row] = R[pivot_row] / R[pivot_row, col]

        for row in range(m):
            if row != pivot_row and abs(R[row, col]) > tol:
                R[row] -= R[row, col] * R[pivot_row]

        pivots.append(col)
        pivot_row += 1
        if pivot_row == m:
            break

    R[np.abs(R) < tol] = 0.0
    return R, pivots


def rank(A):
    _, pivots = rref(A)
    return len(pivots)


def null_space_basis(A, tol=1e-10):
    m, n = A.shape
    R, pivots = rref(A, tol)
    pivot_set = set(pivots)
    free_cols = [j for j in range(n) if j not in pivot_set]

    basis = []
    for fc in free_cols:
        vec = np.zeros(n)
        vec[fc] = 1.0
        for i, pc in enumerate(pivots):
            if pc < n:
                vec[pc] = -R[i, fc]
        basis.append(vec)

    if basis:
        return np.column_stack(basis)
    else:
        return np.zeros((n, 0))


def col_space_basis(A):
    _, pivots = rref(A)
    return A[:, pivots]


if __name__ == "__main__":
    A1 = np.array([[1, 2, -1], [3, -1, 4]], dtype=float)
    R1, p1 = rref(A1)
    assert np.allclose(R1, [[1, 0, 1], [0, 1, -1]]), f"got\n{R1}"
    assert p1 == [0, 1]
    print("test 1 passed: [[1,2,-1],[3,-1,4]]")

    F = np.array([[1, 2, 1, 2], [2, 4, 3, 5], [3, 6, 4, 7]], dtype=float)
    RF, pF = rref(F)
    F_expected = np.array([[1, 2, 0, 1], [0, 0, 1, 1], [0, 0, 0, 0]], dtype=float)
    assert np.allclose(RF, F_expected), f"got\n{RF}"
    assert pF == [0, 2]
    print("test 2 passed: rank-deficient F exact RREF")

    for _ in range(20):
        A = rng.normal(size=(5, 7))
        N = null_space_basis(A)
        for j in range(N.shape[1]):
            assert np.linalg.norm(A @ N[:, j]) < 1e-9
        assert rank(A) + N.shape[1] == 7
        assert rank(A) == np.linalg.matrix_rank(A)
    print("test 3 passed: 20 random 5x7 matrices")

    B = rng.normal(size=(6, 4)) @ rng.normal(size=(4, 8))
    assert rank(B) == 4
    assert null_space_basis(B).shape[1] == 4
    print("test 4 passed: 6x8 rank-4 matrix")

    A = np.array([[1, 2, 0, -1],
                  [2, 4, 1,  0],
                  [0, 0, 1,  2]], dtype=float)
    R, piv = rref(A)
    print("RREF:\n", R)
    print("pivots:", piv, "rank:", rank(A))
    print("null:\n", null_space_basis(A))
    print("col:\n", col_space_basis(A))
    print("P3 OK")
