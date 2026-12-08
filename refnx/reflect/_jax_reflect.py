"""
*Calculates the specular (Neutron or X-ray) reflectivity from a stratified
series of layers.

The refnx code is distributed under the following license:

Copyright (c) 2015 A. R. J. Nelson, ANSTO

Permission to use and redistribute the source code or binary forms of this
software and its documentation, with or without modification is hereby
granted provided that the above notice of copyright, these terms of use,
and the disclaimer of warranty below appear in the source code and
documentation, and that none of the names of above institutions or
authors appear in advertising or endorsement of works derived from this
software without specific prior written permission from all parties.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THIS SOFTWARE.

"""

from functools import reduce

import numpy as np
import jax
import jax.numpy as jnp
from jax import jit

jax.config.update("jax_enable_x64", True)

from refnx.reflect.reflect_model import gauss_legendre

TINY = 1e-30

_FWHM = 2 * np.sqrt(2 * np.log(2.0))
_INTLIMIT = 3.5


def _jabeles_legacy(q, layers, scale=1.0, bkg=0, threads=0):
    # Original Abeles-matrix implementation (builds an (npnts, nlayers+1, 2, 2)
    # tensor).  Kept only as an independent reference for the tests.
    # Note, this code must have 64 bit operation enabled before it is used
    # You can do this with:
    # from jax import config
    # config.update("jax_enable_x64", True)

    qvals = q.astype(jnp.float64)
    flatq = qvals.ravel()

    nlayers = layers.shape[0] - 2
    npnts = flatq.size

    mi00 = jnp.ones((npnts, nlayers + 1), jnp.complex128)

    sld = jnp.zeros(nlayers + 2, jnp.complex128)

    # addition of TINY is to ensure the correct branch cut
    # in the complex sqrt calculation of kn.
    sld = sld.at[1:].add(
        ((layers[1:, 1] - layers[0, 1]) + 1j * (jnp.abs(layers[1:, 2]) + TINY))
        * 1.0e-6
    )

    kn = jnp.sqrt(flatq[:, jnp.newaxis] ** 2.0 / 4.0 - 4.0 * jnp.pi * sld)
    # reflectances for each layer
    # rj.shape = (npnts, nlayers + 1)
    damping = jnp.exp(-2.0 * kn[:, :-1] * kn[:, 1:] * layers[1:, 3] ** 2)
    rj = (kn[:, :-1] - kn[:, 1:]) / (kn[:, :-1] + kn[:, 1:]) * damping

    # characteristic matrices for each layer
    # miNN.shape = (npnts, nlayers + 1)
    if nlayers:
        mi00 = mi00.at[:, 1:].set(
            jnp.exp(kn[:, 1:-1] * 1j * jnp.fabs(layers[1:-1, 0]))
        )
    mi11 = 1.0 / mi00
    mi10 = rj * mi11
    mi01 = rj * mi00

    mi = jnp.zeros((npnts, nlayers + 1, 2, 2), jnp.complex128)

    mi = mi.at[:, :, 0, 0].set(mi00)
    mi = mi.at[:, :, 0, 1].set(mi01)
    mi = mi.at[:, :, 1, 1].set(mi11)
    mi = mi.at[:, :, 1, 0].set(mi10)

    sub = [jnp.squeeze(v) for v in jnp.hsplit(mi, nlayers + 1)]
    mrtot = reduce(jnp.matmul, sub[1:], sub[0])

    r = mrtot[:, 1, 0] / mrtot[:, 0, 0]
    reflectivity = r * jnp.conj(r) * scale
    reflectivity = reflectivity.at[...].add(bkg)

    return jnp.real(jnp.reshape(reflectivity, qvals.shape))


def _jabeles_scan_legacy(q, layers, scale=1.0, bkg=0, threads=0):
    """
    (legacy reference, see jabeles_scan)
    Abeles matrix reflectivity using jax.lax.scan over layers.

    Drop-in replacement for jabeles that avoids building the intermediate
    (npnts, nlayers+1, 2, 2) complex128 tensor and reduce(matmul) chain.
    Represents each 2×2 transfer matrix as four scalar arrays (m00, m01,
    m10, m11) of shape (npnts,) and folds them with lax.scan, letting XLA
    compile the chain as a fused element-wise loop with no GEMM allocation.
    This eliminates the ~1.4 GB peak tensor under full vmap and is required
    for jax.lax.fori_loop compatibility without OOM.

    Numerically identical to jabeles to within floating-point rounding
    (max absolute difference < 1e-14 on tested configurations).
    """
    qvals = q.astype(jnp.float64)
    flatq = qvals.ravel()

    nlayers = layers.shape[0] - 2
    npnts = flatq.size

    sld = jnp.zeros(nlayers + 2, jnp.complex128)
    sld = sld.at[1:].add(
        ((layers[1:, 1] - layers[0, 1]) + 1j * (jnp.abs(layers[1:, 2]) + TINY))
        * 1.0e-6
    )

    kn = jnp.sqrt(flatq[:, jnp.newaxis] ** 2.0 / 4.0 - 4.0 * jnp.pi * sld)
    damping = jnp.exp(-2.0 * kn[:, :-1] * kn[:, 1:] * layers[1:, 3] ** 2)
    rj = (kn[:, :-1] - kn[:, 1:]) / (kn[:, :-1] + kn[:, 1:]) * damping

    # Build matrix-element stacks: shape (nlayers+1, npnts).
    # Row 0 is the fronting interface (no propagation phase, mi00=1).
    # Rows 1..nlayers hold the phase factor for each inner layer.
    ones_row = jnp.ones((1, npnts), jnp.complex128)
    if nlayers:
        phase = jnp.exp(kn[:, 1:-1] * 1j * jnp.abs(layers[1:-1, 0]))  # (npnts, nlayers)
        mi00_stk = jnp.concatenate([ones_row, phase.T], axis=0)         # (nlayers+1, npnts)
    else:
        mi00_stk = ones_row

    mi11_stk = 1.0 / mi00_stk
    rj_T = rj.T                       # (nlayers+1, npnts)
    mi01_stk = rj_T * mi00_stk
    mi10_stk = rj_T * mi11_stk

    def matmul_step(carry, x):
        m00, m01, m10, m11 = carry
        n00, n01, n10, n11 = x
        return (
            m00 * n00 + m01 * n10,
            m00 * n01 + m01 * n11,
            m10 * n00 + m11 * n10,
            m10 * n01 + m11 * n11,
        ), None

    init_carry = (mi00_stk[0], mi01_stk[0], mi10_stk[0], mi11_stk[0])
    xs = (mi00_stk[1:], mi01_stk[1:], mi10_stk[1:], mi11_stk[1:])
    (m00, _, m10, _), _ = jax.lax.scan(matmul_step, init_carry, xs)

    r = m10 / m00
    reflectivity = r * jnp.conj(r) * scale + bkg
    return jnp.real(jnp.reshape(reflectivity, qvals.shape))




# ---------------------------------------------------------------------------
# Fused Parratt-recursion kernel
#
# The reflectivity is evaluated with the Parratt recursion
#
#     X_n = r_n,      X_j = (r_j + X_{j+1} p_{j+1}) / (1 + r_j X_{j+1} p_{j+1}),
#     R = |X_0|^2
#
# where r_j is the (roughness-damped) Fresnel coefficient of interface j and
# p_j = exp(-2i k_j d_j) the two-way phase/absorption factor of layer j.  This is
# algebraically identical to the Abeles transfer-matrix product used by the C
# kernel, but
#   * it needs ONE complex number per recursion step instead of a 2x2 matrix
#     (about half the arithmetic), and
#   * every |p_j| <= 1 and |X_j| <= 1, so nothing can overflow (the Abeles
#     product contains exp(+|Im k| d), which overflows in float32 for thick,
#     strongly absorbing layers).
# The loop over layers has a static trip count, so it is unrolled in Python:
# XLA then fuses the whole recursion into a single elementwise kernel and no
# per-layer intermediate ever touches device memory (the old scan / 4-D tensor
# versions were memory-bandwidth bound).  Very deep stacks (> _UNROLL_MAX
# layers) use a lax.scan carrying one complex number instead, to bound
# compile time.
# ---------------------------------------------------------------------------
_UNROLL_MAX = 48


def _kn(q2_4, re, im):
    """wavevector in a layer: sqrt(q^2/4 - 4 pi (re + i im)), re/im in 1/A^2."""
    return jnp.sqrt(jax.lax.complex(q2_4 - 4.0 * np.pi * re, -4.0 * np.pi * im))


def _fresnel_damped(k0, k1, rough):
    return (k0 - k1) / (k0 + k1) * jnp.exp(-2.0 * k0 * k1 * rough * rough)


def _parratt_reflectivity(q, layers, rdt, cdt, unroll_max=None):
    """
    |r|^2 for slab array `layers` (nlayers + 2, 4) at wavevectors `q` (any shape).
    Computed in real dtype `rdt` / complex dtype `cdt`; returns an array shaped
    like `q` in `rdt`.
    """
    if unroll_max is None:
        unroll_max = _UNROLL_MAX
    q = jnp.asarray(q, rdt)
    lay = jnp.asarray(layers, rdt)
    n = lay.shape[0] - 2          # number of inner layers
    q2_4 = q * q * rdt(0.25)

    # SLD relative to the fronting medium; a TINY imaginary part keeps the complex
    # sqrt on the right branch for non-absorbing layers (fronting stays exactly 0).
    re = jnp.concatenate(
        [jnp.zeros(1, rdt), (lay[1:, 1] - lay[0, 1]) * rdt(1.0e-6)]
    )
    im = jnp.concatenate(
        [jnp.zeros(1, rdt), (jnp.abs(lay[1:, 2]) + rdt(TINY)) * rdt(1.0e-6)]
    )
    d = jnp.abs(lay[:, 0])
    sig = lay[:, 3]

    if n <= unroll_max:
        kn = [_kn(q2_4, re[j], im[j]) for j in range(n + 2)]
        X = _fresnel_damped(kn[n], kn[n + 1], sig[n + 1])
        for j in range(n - 1, -1, -1):
            r = _fresnel_damped(kn[j], kn[j + 1], sig[j + 1])
            t = X * jnp.exp(jnp.asarray(-2j, cdt) * kn[j + 1] * d[j + 1])
            X = (r + t) / (1.0 + r * t)
    else:
        kn_n = _kn(q2_4, re[n], im[n])
        X0 = _fresnel_damped(kn_n, _kn(q2_4, re[n + 1], im[n + 1]), sig[n + 1])

        def step(carry, xs):
            X, kn_next = carry
            re_j, im_j, d_next, sig_next = xs
            kn_j = _kn(q2_4, re_j, im_j)
            r = _fresnel_damped(kn_j, kn_next, sig_next)
            t = X * jnp.exp(jnp.asarray(-2j, cdt) * kn_next * d_next)
            return ((r + t) / (1.0 + r * t), kn_j), None

        xs = (re[:n][::-1], im[:n][::-1], d[1 : n + 1][::-1], sig[1 : n + 1][::-1])
        (X, _), _ = jax.lax.scan(step, (X0, kn_n), xs)

    return (X.real * X.real + X.imag * X.imag).astype(rdt)


def jabeles(q, layers, scale=1.0, bkg=0, threads=0):
    """
    Reflectivity of a slab model, float64, differentiable and vmap-able.

    q : array of wavevectors (any shape); layers : (nlayers + 2, 4) slab array
    [thickness, SLD, iSLD, roughness] (SLD in 1e-6 A^-2).  Returns an array of
    q's shape.  `threads` is accepted for API compatibility and ignored.
    Needs 64-bit mode (jax.config.update("jax_enable_x64", True)).
    """
    R = _parratt_reflectivity(q, layers, jnp.float64, jnp.complex128)
    return R * scale + bkg


def jabeles_f32(q, layers, scale=1.0, bkg=0, threads=0):
    """
    As `jabeles`, but the Parratt recursion runs in complex64 (the result is
    returned in float64, with scale and bkg applied in float64).  About 25x the
    throughput of float64 on GPUs with weak fp64 (RTX 8000/A6000); relative error
    ~1e-7 of the reflectivity.  Intended for population-based searches where the
    final answer is re-evaluated with `jabeles`.
    """
    R = _parratt_reflectivity(q, layers, jnp.float32, jnp.complex64)
    return R.astype(jnp.float64) * scale + bkg


def jabeles_scan(q, layers, scale=1.0, bkg=0, threads=0):
    """Alias of :func:`jabeles` (the earlier scan-based kernel is superseded)."""
    return jabeles(q, layers, scale=scale, bkg=bkg, threads=threads)


abeles_jax = jit(jabeles)


def jax_smeared_kernel_pointwise(qvals, w, dqvals, quad_order=17, threads=0):
    # get the gauss-legendre weights and abscissae
    abscissa, weights = gauss_legendre(quad_order)

    # get the normal distribution at that point
    prefactor = 1.0 / np.sqrt(2 * np.pi)

    def gauss(x):
        return np.exp(-0.5 * x * x)

    gaussvals = prefactor * gauss(abscissa * _INTLIMIT)

    # integration between -3.5 and 3.5 sigma
    va = qvals - _INTLIMIT * dqvals / _FWHM
    vb = qvals + _INTLIMIT * dqvals / _FWHM

    va = va[:, np.newaxis]
    vb = vb[:, np.newaxis]

    qvals_for_res = (np.atleast_2d(abscissa) * (vb - va) + vb + va) / 2.0
    smeared_rvals = abeles_jax(qvals_for_res, w)

    smeared_rvals = np.reshape(smeared_rvals, (qvals.size, abscissa.size))

    smeared_rvals *= np.atleast_2d(gaussvals * weights)
    return np.sum(smeared_rvals, 1) * _INTLIMIT
