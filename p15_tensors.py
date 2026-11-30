import numpy as np

rng = np.random.default_rng(0)


def rank_one(u, v, w):
    return np.einsum("i,j,k->ijk", u, v, w)


def dot_product(u, v):
    return np.einsum("i,i->", u, v)


def matrix_vector(A, v):
    return np.einsum("ij,j->i", A, v)


def matrix_matrix(A, B):
    return np.einsum("ij,jk->ik", A, B)


def outer_product(u, v):
    return np.einsum("i,j->ij", u, v)


def trace(A):
    return np.einsum("ii->", A)


def frobenius_inner(A, B):
    return np.einsum("ij,ij->", A, B)


def transpose(A):
    return np.einsum("ij->ji", A)


def batch_matmul(A, B):
    return np.einsum("bij,bjk->bik", A, B)


def kron_via_einsum(A, B):
    m, n = A.shape
    p, q = B.shape
    T = np.einsum("ij,kl->ikjl", A, B)
    return T.reshape(m * p, n * q)


T = np.arange(24).reshape(2, 3, 4)
assert T[1, 2, 3] == 23
assert T[0, 1, 2] == 6
print("T indexing check: T[1,2,3]=23, T[0,1,2]=6 (PASS)")

T0 = T.reshape(2, 12)
T1 = T.transpose(1, 0, 2).reshape(3, 8)
T2 = T.reshape(24)
assert T0.shape == (2, 12) and T1.shape == (3, 8) and T2.shape == (24,)
_, s0, _ = np.linalg.svd(T0, full_matrices=False)
_, s1, _ = np.linalg.svd(T1, full_matrices=False)
rank0 = np.sum(s0 > 1e-10)
rank1 = np.sum(s1 > 1e-10)
print(f"Unfolding ranks: mode-0 (2x12) rank={rank0}, mode-1 (3x8) rank={rank1}")

u = rng.normal(size=3)
v = rng.normal(size=4)
w = rng.normal(size=5)
Tr = rank_one(u, v, w)
assert Tr.shape == (3, 4, 5)
i, j, k = 1, 2, 3
assert np.isclose(Tr[i, j, k], u[i] * v[j] * w[k])
print("rank_one slice check: T[i,j,k] = u[i]*v[j]*w[k] (PASS)")

A = rng.normal(size=(3, 4))
B_m = rng.normal(size=(5, 4))
X = rng.normal(size=(4, 4))
lhs = (A @ X @ B_m.T).reshape(-1)
rhs = np.kron(A, B_m) @ X.reshape(-1)
assert np.allclose(lhs, rhs, atol=1e-10), f"kron identity failed"
print("(A@X@B.T).reshape(-1) == kron(A,B)@X.reshape(-1) (PASS)")

batch_A = rng.normal(size=(10, 3, 4))
batch_B = rng.normal(size=(10, 4, 2))
result = batch_matmul(batch_A, batch_B)
traces_diag = np.einsum("bii->b", result[:, :2, :2])
traces_manual = np.array([np.trace(result[b, :2, :2]) for b in range(10)])
assert np.allclose(traces_diag, traces_manual)
print("batch traces via einsum (PASS)")

u2 = np.array([1.0, 2.0])
v2 = np.array([3.0, 4.0, 5.0])
w2 = np.array([6.0, 7.0])
T2r = rank_one(u2, v2, w2)
assert T2r.shape == (2, 3, 2)
assert np.isclose(T2r[1, 2, 0], u2[1] * v2[2] * w2[0])
print("test_rank_one (PASS)")

u3 = np.array([1.0, 2.0, 3.0])
v3 = np.array([4.0, 5.0, 6.0])
A3 = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
B3 = np.array([[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]])
assert np.isclose(dot_product(u3, v3), np.dot(u3, v3))
assert np.allclose(matrix_vector(A3, np.array([1.0, 2.0])), A3 @ np.array([1.0, 2.0]))
assert np.allclose(matrix_matrix(A3, B3), A3 @ B3)
assert np.allclose(outer_product(u3[:2], v3[:2]), np.outer(u3[:2], v3[:2]))
assert np.isclose(trace(np.eye(5)), 5.0)
assert np.allclose(transpose(A3), A3.T)
print("test_einsum_ops (PASS)")

Ak = np.array([[1.0, 2.0], [3.0, 4.0]])
Bk = np.array([[0.0, 5.0], [6.0, 7.0]])
assert np.allclose(kron_via_einsum(Ak, Bk), np.kron(Ak, Bk))
print("test_kron (PASS)")

Ab = rng.normal(size=(100, 4, 4))
Bb = rng.normal(size=(100, 4, 4))
result_b = batch_matmul(Ab, Bb)
expected_b = np.stack([Ab[i] @ Bb[i] for i in range(100)])
assert np.allclose(result_b, expected_b)
print("test_batch_matmul 100x4x4 (PASS)")

print("P15 OK")
