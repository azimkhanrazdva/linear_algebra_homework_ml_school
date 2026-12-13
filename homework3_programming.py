from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(0)
W = np.array([[1.0, 2.0], [-1.0, 1.0]])
B = np.array([-3.0, 0.0])


def numerical_jacobian(F, x, h=1e-6):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size == 0:
        raise ValueError('x must be a nonempty 1d array')
    if not np.isfinite(x).all() or not np.isfinite(h) or h <= 0:
        raise ValueError('x and h must be finite, h > 0')
    y = np.atleast_1d(np.asarray(F(x), dtype=float))
    if y.ndim != 1:
        raise ValueError('F must return a 1d array')
    J = np.empty((y.size, x.size), dtype=float)
    for j in range(x.size):
        e = np.zeros_like(x)
        e[j] = h
        J[:, j] = (np.atleast_1d(F(x + e)) - np.atleast_1d(F(x - e))) / (2 * h)
    return J


def sigmoid(z):
    return np.exp(-np.logaddexp(0.0, -np.asarray(z, dtype=float)))


def F7a(x):
    a, b = x
    return np.array([a + b**2, a*b])


def J7a(x):
    a, b = x
    return np.array([[1., 2*b], [b, a]])


def F7c(x):
    return sigmoid(W @ x + B)


def J7c(x):
    p = F7c(x)
    return (p * (1 - p))[:, None] * W


def loss8c(w, x, y):
    p = float(sigmoid(w @ x))
    return (p - y) ** 2


def grad8c(w, x, y):
    p = float(sigmoid(w @ x))
    return 2 * (p - y) * p * (1 - p) * x


def part_a(output_dir):
    theta = np.linspace(0, 2*np.pi, 10_000, endpoint=False)
    u = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    l1   = np.abs(u).sum(axis=1)
    linf = np.abs(u).max(axis=1)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(*(u / l1[:, None]).T,   label=r'$\|x\|_1=1$')
    ax.plot(*u.T,                   label=r'$\|x\|_2=1$')
    ax.plot(*(u / linf[:, None]).T, label=r'$\|x\|_\infty=1$')
    ax.set(aspect='equal', xlabel='$x_1$', ylabel='$x_2$',
           title='Unit circles in $\\mathbb{R}^2$')
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(output_dir / 'unit_circles.png', dpi=150)
    plt.close(fig)

    print('(a) unit vectors u = (cos t, sin t), 10000 directions')
    print(f'  ||u||_1  in [{l1.min():.6f}, {l1.max():.6f}],  bounds [1, sqrt(2)={np.sqrt(2):.6f}]')
    print(f'  ||u||_inf in [{linf.min():.6f}, {linf.max():.6f}], bounds [1/sqrt(2)={1/np.sqrt(2):.6f}, 1]')
    return {'l1_min': float(l1.min()), 'l1_max': float(l1.max()),
            'linf_min': float(linf.min()), 'linf_max': float(linf.max())}


def part_b():
    r = np.random.default_rng(0)
    pts = r.uniform(-2, 2, size=(5, 2))
    e7a = max(np.max(np.abs(numerical_jacobian(F7a, x) - J7a(x))) for x in pts)
    e7c = max(np.max(np.abs(numerical_jacobian(F7c, x) - J7c(x))) for x in pts)
    e8c = []
    for _ in range(5):
        w = r.normal(size=2); x = r.normal(size=2); y = float(r.integers(0, 2))
        e8c.append(np.max(np.abs(numerical_jacobian(lambda w_: loss8c(w_, x, y), w) - grad8c(w, x, y))))
    errors = {'7(a)': float(e7a), '7(c)': float(e7c), '8(c)': float(max(e8c))}
    print('\n(b) max error between numerical and analytic Jacobian at 5 random points:')
    for k, v in errors.items():
        print(f'  problem {k}: {v:.2e}')
    return {'Problem 7(a)': errors['7(a)'], 'Problem 7(c)': errors['7(c)'], 'Problem 8(c)': errors['8(c)']}


def part_c(output_dir):
    hs = 10.0 ** (-np.arange(1, 13, dtype=float))
    u  = lambda t: t**3
    fwd = np.abs((u(1 + hs) - u(1)) / hs - 3)
    ctr = np.abs((u(1 + hs) - u(1 - hs)) / (2*hs) - 3)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(hs[fwd > 0], fwd[fwd > 0], 'o-', label='forward')
    ax.loglog(hs[ctr > 0], ctr[ctr > 0], 's-', label='central')
    ax.set(xlabel='h', ylabel='error', title="u(x)=x³ at x=1, derivative errors")
    ax.legend(); ax.grid(True, which='both', alpha=.25)
    fig.tight_layout()
    fig.savefig(output_dir / 'diff_errors.png', dpi=150)
    plt.close(fig)

    fs = float(np.polyfit(np.log10(hs[:4]), np.log10(fwd[:4]), 1)[0])
    cs = float(np.polyfit(np.log10(hs[:4]), np.log10(ctr[:4]), 1)[0])
    print('\n(c) u(x)=x^3, x=1, true derivative = 3')
    print(f'  {"h":>10}  {"forward":>14}  {"central":>14}')
    for h, f, c in zip(hs, fwd, ctr):
        print(f'  {h:10.0e}  {f:14.6e}  {c:14.6e}')
    print(f'  slope: forward={fs:.3f} (theory 1), central={cs:.3f} (theory 2)')
    return {'h': hs, 'forward_error': fwd, 'central_error': ctr,
            'forward_slope': fs, 'central_slope': cs}


def main():
    out = Path(__file__).resolve().parent / 'results'
    out.mkdir(exist_ok=True)
    part_a(out)
    part_b()
    part_c(out)


if __name__ == '__main__':
    main()
