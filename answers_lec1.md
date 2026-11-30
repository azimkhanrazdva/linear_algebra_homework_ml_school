HW1 - Linear Algebra

These are short explanations for the programming exercises from Lecture 1. The implementations currently submitted are `p3_rref.py`, `p12_dual_basis.py`, `p15_tensors.py`, and `p16_lu.py`

P3. Row Reduction
I used row operations to calculate the reduced row echelon form (RREF), the pivot columns, and bases for the null space and column space.

The pivot columns tell us the rank of the matrix. Each non-pivot column corresponds to a free variable, so the number of null-space basis vectors is the number of columns minus the rank:

$$
\operatorname{rank}(A)+\operatorname{nullity}(A)=n.
$$

For the column space, I take the pivot columns from the original matrix, not from its RREF. Row operations preserve the linear relations between columns but can change the column space itself

The submitted code includes tests for a full-rank matrix, a rank-deficient matrix, null-space vectors, column-space vectors, the identity matrix, and the zero matrix. The lecture also asks for tests on 20 random matrices and a constructed rank-four matrix; those specific experiments are not in the current file.

P12. Dual Bases and Interpolation

Why does the inverse Vandermonde matrix give the Lagrange polynomials?

The Vandermonde matrix takes the coefficient vector of a polynomial and returns its values at the interpolation nodes:

$$
Vc = \begin{pmatrix}p(t_0) \\ \vdots \\ p(t_d)\end{pmatrix}.
$$

The Lagrange polynomial $L_j$ equals 1 at node $t_j$ and 0 at every other node. Therefore, its coefficient vector $c_j$ satisfies

$$
Vc_j=e_j,\qquad c_j=V^{-1}e_j.
$$

This is why the coefficient vectors of the Lagrange polynomials are exactly the columns of $V^{-1}$.

For the nodes $-1$, $0$, and $1$, the polynomials are

$$
L_0(t)=\frac{t(t-1)}{2},\qquad
L_1(t)=1-t^2,\qquad
L_2(t)=\frac{t(t+1)}{2}.
$$

What goes wrong near the ends of the interval?

With a high-degree polynomial and equally spaced interpolation points, the approximation can oscillate a lot near the ends of the interval. This is Runge's phenomenon. Adding more equally spaced points does not necessarily make the approximation better everywhere

My code compares Lagrange and Vandermonde interpolation and saves a plot named `runge_phenomenon.png`. The plot uses a Runge-type function on $[-1,1]$ with 5, 10, and 15 nodes. It illustrates the same problem, although these settings differ from the exact 21-node example requested in the lecture

P15. Tensors with NumPy

What r the ranks of the two unfoldings?

For

```python
T = np.arange(24).reshape(2, 3, 4)
```

the two unfoldings in the assignment have these ranks:

| Unfolding | Shape | Rank |
| --- | --- | --- |
| `T.reshape(2, 12)` | $2\times12$ | 2 |
| `T.transpose(1, 0, 2).reshape(3, 8)` | $3\times8$ | 2 |

Although their shapes are different, both have only two linearly independent rows or columns. The submitted script prints the first unfolding but does not explicitly compute both ranks

Why avoid constructing a large Kronecker product?

If $A$ and $B$ are both $100\times100$, then $A\otimes B$ is a $10{,}000\times10{,}000$ matrix, containing

$$
10{,}000^2=100{,}000{,}000
$$

numbers. In `float64`, that is about 800 MB of data just for this matrix.

It is much cheaper to calculate $AXB^T$ directly, because the intermediate matrices are much smaller. We can use the identity

$$
\operatorname{vec}_{\mathrm{row}}(AXB^T)
=(A\otimes B)\operatorname{vec}_{\mathrm{row}}(X)
$$

without actually storing the Kronecker product. The submitted code implements several `np.einsum` operations and checks a small Kronecker-product example, but it does not yet include the full large-matrix comparison from the lecture.

Rank-one tensors

For $T=u\otimes v\otimes w$, each slice with fixed $k$ is

$$
T[:,:,k]=w_k\,uv^T.
$$

So all these slices are scalar multiples of the same outer-product matrix. This is what makes the tensor rank one.

P16. LU Decomposition and Rank-One Updates

Why is a tiny pivot a problem?

The lecture gives the system

$$
A=\begin{pmatrix}10^{-17}&1\\1&1\end{pmatrix},
\qquad b=\begin{pmatrix}1\\2\end{pmatrix}.
$$

Its exact solution is very close to $(1,1)^T$. LU elimination without row swaps would start by dividing by $10^{-17}$, which creates very large intermediate values and makes round-off errors much more serious.

In my current implementation, `lu` checks pivots against a tolerance of $10^{-14}$. This means it raises a `ValueError` for this matrix instead of returning an inaccurate solution. Swapping the two rows first would provide a much safer pivot, but pivoting is not implemented in this version

Sherman–Morrison update

When the matrix changes by a rank-one term $uv^T$, its inverse can be updated using

$$
(A+uv^T)^{-1}
=A^{-1}-\frac{A^{-1}uv^TA^{-1}}{1+v^TA^{-1}u},
$$

provided the denominator is not zero This avoids computing a completely new inverse each time.

My code checks a small rank-one update against NumPy's direct inverse. The lecture also asks for timing 100 updates of a $200\times50$ data matrix; that larger timing experiment is not included in the current script, so I have not claimed a measured speedup.

Submission note: The lecture also marks P6 — Visualizing Linear Transformations as homework. It is not among the PRs currently uploaded to the repository, so I have not included invented P6 results her
