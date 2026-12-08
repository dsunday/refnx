"""
Regression tests for the JAX reflectivity kernels in ``refnx.reflect._jax_reflect``.

The compiled C Abeles kernel (``refnx.reflect._creflect``) is the reference.
Every JAX kernel that is exposed for use must reproduce it to ~1e-9 relative
(float64), including smeared reflectivity, batching with ``vmap`` and
gradients (NUTS/HMC depend on those).

To test a new kernel implementation, add it to ``KERNELS``.

These tests also run without pytest::

    python refnx/reflect/tests/test_jax_reflect.py
"""

import sys
import traceback

import numpy as np

try:
    import jax
    import jax.numpy as jnp
    from refnx.reflect import _jax_reflect as J

    HAVE_JAX = True
except Exception:  # pragma: no cover - JAX not installed
    HAVE_JAX = False

from refnx.reflect import _creflect as _c
from refnx.reflect import ReflectModel, SLD, reflectivity, use_reflect_backend

try:
    import pytest

    pytestmark = pytest.mark.skipif(not HAVE_JAX, reason="jax not installed")
except ImportError:  # plain-python runner
    pytest = None

# relative / absolute tolerances for float64 agreement with the C kernel.
# (measured agreement of the current kernels is ~1e-13 relative)
RTOL = 1e-9
ATOL = 1e-14


def _kernels():
    """name -> callable(q, layers, scale, bkg) returning R(q); all float64."""
    return {
        "jabeles": lambda q, l, s=1.0, b=0.0: J.jabeles(q, l, scale=s, bkg=b),
        "jabeles_scan": lambda q, l, s=1.0, b=0.0: J.jabeles_scan(
            q, l, scale=s, bkg=b
        ),
        "abeles_jax": lambda q, l, s=1.0, b=0.0: J.abeles_jax(
            q, l, scale=s, bkg=b
        ),
    }


# ---------------------------------------------------------------------------
# slab-stack generators.  Column order: thickness, real SLD, imag SLD, roughness
# (SLD in 1e-6 A^-2).  Row 0 = fronting, row -1 = backing.
# ---------------------------------------------------------------------------
def neutron_stack(n, seed=0):
    rng = np.random.default_rng(seed)
    lay = np.zeros((n + 2, 4))
    lay[0] = [0.0, 2.07, 0.0, 0.0]
    lay[-1] = [0.0, 6.36, 0.0, 3.0 + 5 * rng.random()]
    for i in range(1, n + 1):
        lay[i] = [
            5 + 100 * rng.random(),
            6 * rng.random() - 1,
            0.5 * rng.random(),
            2 + 8 * rng.random(),
        ]
    return lay


def soft_xray_stack(n, seed=0, thick=(10.0, 1000.0)):
    """magnitudes taken from real Brewer8 O/C-edge fits (air fronting)."""
    rng = np.random.default_rng(seed)
    lay = np.zeros((n + 2, 4))
    for i in range(1, n + 1):
        lay[i] = [
            rng.uniform(*thick),
            rng.uniform(-2, 13),
            rng.uniform(0.5, 4.5),
            rng.uniform(0.5, 15),
        ]
    lay[-1] = [0.0, rng.uniform(15, 19), rng.uniform(4, 9), 5.0]
    return lay


Q_NEUTRON = np.linspace(0.005, 0.3, 400)
Q_SOFT = np.geomspace(0.003, 0.15, 300)


def _check(name, got, ref, label):
    got = np.asarray(got)
    assert np.all(np.isfinite(got)), f"{name}/{label}: non-finite output"
    np.testing.assert_allclose(
        got, ref, rtol=RTOL, atol=ATOL, err_msg=f"{name}/{label}"
    )


# ---------------------------------------------------------------------------
# 1. agreement with the C kernel
# ---------------------------------------------------------------------------
def test_layer_counts_vs_c():
    for name, k in _kernels().items():
        for n in (0, 1, 2, 3, 5, 8, 12, 20):
            for gen, q in ((neutron_stack, Q_NEUTRON), (soft_xray_stack, Q_SOFT)):
                lay = gen(n, seed=n)
                _check(name, k(q, lay), _c.abeles(q, lay), f"{gen.__name__} n={n}")


def test_scale_bkg_vs_c():
    lay = soft_xray_stack(5, seed=7)
    for name, k in _kernels().items():
        for s, b in ((1.0, 0.0), (0.95, 1e-8), (1.05, 5e-6), (1e-3, 1e-3)):
            _check(
                name,
                k(Q_SOFT, lay, s, b),
                _c.abeles(Q_SOFT, lay, scale=s, bkg=b),
                f"scale={s} bkg={b}",
            )


def test_edge_cases_vs_c():
    """degenerate / awkward stacks that must stay finite and match."""
    cases = {}
    lay = soft_xray_stack(4, seed=1)
    z = lay.copy()
    z[2, 0] = 0.0
    cases["zero-thickness inner layer"] = z
    z = lay.copy()
    z[:, 3] = 0.0
    cases["zero roughness everywhere"] = z
    z = lay.copy()
    z[1:-1, 2] = 0.0
    cases["no absorption (isld=0)"] = z
    z = lay.copy()
    z[1:-1, 2] *= -1.0
    cases["negative isld (abs taken)"] = z
    z = soft_xray_stack(3, seed=2)
    z[2] = [5000.0, 8.0, 40.0, 3.0]
    cases["very thick, strongly absorbing layer"] = z
    z = neutron_stack(3, seed=3)
    z[2, 0] = 3000.0
    cases["thick low-absorption layer (many fringes)"] = z
    z = soft_xray_stack(2, seed=4)
    z[1:-1, 3] = 60.0
    cases["roughness >> thickness"] = z
    for label, lay in cases.items():
        for name, k in _kernels().items():
            _check(name, k(Q_SOFT, lay), _c.abeles(Q_SOFT, lay), label)
            _check(name, k(Q_NEUTRON, lay), _c.abeles(Q_NEUTRON, lay), label)


def test_critical_edge_and_low_q_vs_c():
    lay = neutron_stack(1, seed=0)
    lay[0, 1] = 6.36  # fronting = high SLD -> a critical edge inside the q range
    lay[-1, 1] = 2.07
    q = np.concatenate([np.geomspace(1e-5, 0.01, 200), np.linspace(0.0101, 0.1, 200)])
    for name, k in _kernels().items():
        _check(name, k(q, lay), _c.abeles(q, lay), "critical edge / low q")


def test_q_shape_preserved():
    lay = soft_xray_stack(3, seed=5)
    q2 = Q_SOFT[:60].reshape(6, 10)
    ref = _c.abeles(q2.ravel(), lay).reshape(6, 10)
    for name, k in _kernels().items():
        got = np.asarray(k(q2, lay))
        assert got.shape == q2.shape, (name, got.shape)
        _check(name, got, ref, "2-D q")


# ---------------------------------------------------------------------------
# 2. kernels agree with each other, incl. under vmap over layer sets
# ---------------------------------------------------------------------------
def test_vmap_batch_vs_c():
    n_batch = 16
    stacks = np.stack([soft_xray_stack(6, seed=i) for i in range(n_batch)])
    ref = np.stack([_c.abeles(Q_SOFT, s) for s in stacks])
    for name in ("jabeles", "jabeles_scan"):
        fn = getattr(J, name)
        f = jax.jit(jax.vmap(lambda l: fn(jnp.asarray(Q_SOFT), l)))
        _check(name, f(jnp.asarray(stacks)), ref, "vmap(layers)")
    # per-candidate q, scale and bkg (the way the fused chi2 kernels call it)
    sc = np.linspace(0.8, 1.2, n_batch)
    bk = np.linspace(0.0, 1e-5, n_batch)
    ref2 = np.stack(
        [_c.abeles(Q_SOFT, s, scale=a, bkg=b) for s, a, b in zip(stacks, sc, bk)]
    )
    for name in ("jabeles", "jabeles_scan"):
        fn = getattr(J, name)
        f = jax.jit(jax.vmap(lambda l, a, b: fn(jnp.asarray(Q_SOFT), l, a, b)))
        _check(name, f(jnp.asarray(stacks), jnp.asarray(sc), jnp.asarray(bk)), ref2, "vmap(scale,bkg)")


def test_kernels_agree_with_each_other():
    ks = _kernels()
    for n in (1, 4, 9, 20):
        lay = soft_xray_stack(n, seed=100 + n)
        a = np.asarray(ks["jabeles"](Q_SOFT, lay))
        for name in ("jabeles_scan", "abeles_jax"):
            np.testing.assert_allclose(
                np.asarray(ks[name](Q_SOFT, lay)), a, rtol=1e-11, atol=1e-16,
                err_msg=f"{name} vs jabeles, n={n}",
            )


def test_legacy_kernels_parity():
    """the fused kernel reproduces the earlier Abeles-matrix kernels (kept as
    _jabeles_legacy / _jabeles_scan_legacy purely as references)."""
    for n in (0, 1, 3, 6, 12):
        lay = soft_xray_stack(n, seed=200 + n)
        new = np.asarray(J.jabeles(Q_SOFT, lay, 0.9, 1e-7))
        for name in ("_jabeles_legacy", "_jabeles_scan_legacy"):
            old = np.asarray(getattr(J, name)(Q_SOFT, lay, 0.9, 1e-7))
            np.testing.assert_allclose(new, old, rtol=1e-11, atol=1e-18, err_msg=f"{name} n={n}")


def test_deep_stack_scan_fallback():
    """> _UNROLL_MAX layers use a lax.scan recursion; it must agree with the
    unrolled one, the C kernel and give the same gradients."""
    q = jnp.asarray(Q_SOFT)
    for n in (1, 5, 60, 130):
        lay = soft_xray_stack(n, seed=300 + n, thick=(2.0, 30.0))
        ref = _c.abeles(Q_SOFT, lay)
        scan = np.asarray(J._parratt_reflectivity(q, lay, jnp.float64, jnp.complex128, unroll_max=0))
        _check("scan-recursion", scan, ref, f"n={n}")
        default = np.asarray(J.jabeles(q, lay))      # n=60/130 take the scan path by default
        _check("jabeles", default, ref, f"n={n}")
    lay = jnp.asarray(soft_xray_stack(8, seed=9))

    def f(unroll_max):
        return lambda l: jnp.sum(jnp.log10(J._parratt_reflectivity(q, l, jnp.float64, jnp.complex128, unroll_max)))

    g_unrolled = np.asarray(jax.grad(f(48))(lay))
    g_scan = np.asarray(jax.grad(f(0))(lay))
    np.testing.assert_allclose(g_scan, g_unrolled, rtol=1e-9, atol=1e-12)


def test_f32_kernel():
    """jabeles_f32: ~1e-7 relative to float64, finite and bounded for thick strongly
    absorbing layers."""
    for n in (1, 4, 8):
        lay = soft_xray_stack(n, seed=400 + n)
        ref = _c.abeles(Q_SOFT, lay)
        got = np.asarray(J.jabeles_f32(Q_SOFT, lay))
        m = ref > 1e-10
        dlog = np.abs(np.log10(got[m]) - np.log10(ref[m]))
        assert dlog.max() < 2e-3 and np.median(dlog) < 1e-5, (n, dlog.max(), np.median(dlog))
    # one strongly absorbing 500 nm layer (upper end of the films studied): finite, and
    # equal to the C kernel
    thick = soft_xray_stack(3, seed=5)
    thick[2] = [5000.0, 8.0, 60.0, 3.0]
    got = np.asarray(J.jabeles_f32(Q_SOFT, thick))
    assert np.all(np.isfinite(got)) and got.max() <= 1.0 + 1e-6
    np.testing.assert_allclose(got, _c.abeles(Q_SOFT, thick), rtol=1e-3, atol=1e-12)
    # scale / bkg applied in float64
    r = np.asarray(J.jabeles_f32(Q_SOFT, soft_xray_stack(2, seed=1), 0.5, 1e-9))
    assert r.dtype == np.float64


# ---------------------------------------------------------------------------
# 3. resolution-smeared reflectivity (Gauss-Legendre, pointwise)
# ---------------------------------------------------------------------------
def test_smeared_pointwise_vs_c():
    lay = soft_xray_stack(6, seed=11)
    for frac in (0.007, 0.03):
        dq = Q_SOFT * frac
        ref = reflectivity(Q_SOFT, lay, scale=1.0, bkg=0.0, dq=dq, quad_order=17, threads=1)
        got = J.jax_smeared_kernel_pointwise(Q_SOFT, lay, dq, quad_order=17)
        np.testing.assert_allclose(got, ref, rtol=RTOL, atol=ATOL, err_msg=f"dq/q={frac}")


def test_reflect_model_jax_backend_vs_c():
    """The 'jax' backend, driven through a real ReflectModel, matches 'c'."""
    air, film, sub = SLD(0 + 0j), SLD(8.0 + 2.5j), SLD(17.0 + 5.0j)
    s = air(0, 0) | film(500, 8) | SLD(6.0 + 0.5j)(20, 3) | sub(0, 5)
    for dq in (0.0, 3.0):
        m = ReflectModel(s, bkg=1e-7, dq=dq)
        with use_reflect_backend("c"):
            ref = m(Q_SOFT)
        with use_reflect_backend("jax"):
            got = m(Q_SOFT)
        if dq == 0.0:  # unsmeared: exact
            np.testing.assert_allclose(got, ref, rtol=RTOL, atol=ATOL)
        else:  # constant dq/q goes through refnx's own convolution on the new kernel
            np.testing.assert_allclose(got, ref, rtol=1e-7, atol=1e-12)


# ---------------------------------------------------------------------------
# 4. gradients (needed for NUTS / HMC / MCLMC)
# ---------------------------------------------------------------------------
def _fd_directional(f, x, d, h):
    return (f(x + h * d) - f(x - h * d)) / (2 * h)


def test_gradient_vs_finite_difference():
    lay = soft_xray_stack(5, seed=21)
    q = jnp.asarray(Q_SOFT)
    rng = np.random.default_rng(0)
    # columns the model actually depends on: thick(1..n), sld/isld/rough(1..n+1)
    # and the fronting SLD (all SLDs are taken relative to it)
    mask = np.ones_like(lay)
    mask[0, :] = 0.0
    mask[0, 1] = 1.0
    mask[-1, 0] = 0.0
    for name in ("jabeles", "jabeles_scan"):
        fn = getattr(J, name)

        def f(l, fn=fn):
            return jnp.sum(jnp.log10(fn(q, l, 1.0, 1e-8)))

        g = np.asarray(jax.grad(f)(jnp.asarray(lay)))
        assert np.all(np.isfinite(g)), f"{name}: non-finite gradient"
        # parameters of the real problem: no gradient flows to masked-out slots
        assert np.all(g[mask == 0.0] == 0.0), f"{name}: gradient on unused slab entries"
        fj = jax.jit(f)
        for t in range(6):
            d = rng.standard_normal(lay.shape) * mask
            d /= np.linalg.norm(d)
            fd = float(_fd_directional(fj, jnp.asarray(lay), jnp.asarray(d), 1e-5))
            an = float(np.sum(g * d))
            assert abs(fd - an) <= 1e-6 * max(abs(an), 1.0), (name, t, fd, an)


def test_gradient_smeared_matches_between_kernels():
    lay = jnp.asarray(soft_xray_stack(6, seed=31))
    q = jnp.asarray(Q_SOFT)
    ks = np.stack([np.asarray(Q_SOFT)] * 1)[0]
    # 17-point smearing grid built the way the Refltools GPU code does
    from refnx.reflect.reflect_model import gauss_legendre

    ab, w = gauss_legendre(17)
    sg = Q_SOFT * 0.03 / (2 * np.sqrt(2 * np.log(2)))
    qq = Q_SOFT[:, None] + 3.5 * sg[:, None] * ab[None, :]
    combo = np.exp(-0.5 * (3.5 * ab) ** 2) / np.sqrt(2 * np.pi) * w
    qq, combo = jnp.asarray(qq), jnp.asarray(combo)

    def make(fn):
        def f(l):
            r = fn(qq, l, 1.0, 0.0)
            sm = jnp.sum(r * combo, -1) * 3.5 + 1e-8
            return jnp.sum(jnp.log10(sm))

        return f

    g_ref = np.asarray(jax.grad(make(J.jabeles))(lay))
    g_scan = np.asarray(jax.grad(make(J.jabeles_scan))(lay))
    np.testing.assert_allclose(g_scan, g_ref, rtol=1e-8, atol=1e-10)


# ---------------------------------------------------------------------------
# plain-python runner (no pytest in the refnxlocal env)
# ---------------------------------------------------------------------------
def _run_all():
    jax.config.update("jax_enable_x64", True)
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for n, f in tests:
        try:
            f()
            print(f"PASS  {n}")
        except Exception:
            failed += 1
            print(f"FAIL  {n}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return failed


if __name__ == "__main__":
    if not HAVE_JAX:
        print("jax not available; nothing to test")
        sys.exit(0)
    sys.exit(1 if _run_all() else 0)
