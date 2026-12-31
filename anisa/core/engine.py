"""
The calculation engine: model intensity along any number of directions from any number of
populations.

For one direction (unit vector ``q_hat``) and one population the intensity is the orientation
and size average of the single-particle cross section (Allen, eq. 3)::

    I(Q) = 1e8 phi  sum_r v_r / V_r  sum_k W_k  F_r(Q, K(beta, X_k))              [1/cm]

with ``r`` the size classes (volume-fraction shares ``v_r``, volumes ``V_r``), ``k`` the
orientation grid nodes with weights ``W_k = p(alpha_k) b(omega_k) * quadrature weight``
(``sum W = 1``), ``X_k = cos(eta_k)`` from Allen's eq. 1 and ``F`` one of the cross sections in
``anisa.core.formfactor``. Igor evaluated a form-factor lookup table at every one of its
91 x 201 orientation nodes for every Q point. Here:

1. **K binning.** ``F`` depends on the orientation only through ``K``, so the orientation
   weights are binned once onto a grid of K nodes (cubic rule, ``points_per_period`` nodes per
   2 pi of form-factor phase). Each Q point then costs one short dot product instead of a sum
   over the whole orientation grid. The orientation grid itself is made fine enough to resolve
   the oscillations (``resolved_grid_size``), since binning reduces cost, not quadrature error.
2. **Log-space convolution** (formula 4c with a size distribution). The 4c cross section depends
   on radius and orientation only through the product ``R K``, so with ``u = ln(R K)`` the size
   and orientation densities simply convolve: ``rho(u) = rho_R (*) rho_K`` and
   ``I(Q) = sum_u rho(u) A^2(Q e^u)``. This costs ``n_R + n_K`` rather than ``n_R n_K`` form-factor
   evaluations per Q.
3. **Q bands.** The resolution needed grows with Q. Q is split into bands (factor 4 in Q) and
   each is computed at the resolution its own largest Q requires.
4. **Caching.** Weights depend only on the population, ``X`` only on the direction, and the
   intensity shape only on (direction, population, settings); all are cached, so changing a
   population's volume fraction or interference parameters, or one population in a fit,
   recomputes nothing else.
5. **Threads.** Independent (direction x population) tasks run on a thread pool; numpy and scipy
   release the GIL in the large array operations that dominate.

Units: Q in 1/A, intensity in 1/cm (absolute), as in the rest of Anisa.
"""

from __future__ import annotations

import hashlib
import math
import os
import threading
import warnings
from collections import OrderedDict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import fftconvolve

from anisa.core import derived, geometry
from anisa.core.accuracy import Note, cap_warning, collect, merge
from anisa.core.formfactor import (
    cross_section,
    sphere_amplitude,
    sphere_amplitude_sq,
    spheroid_volume,
)
from anisa.core.model import AnisaModel, CalcSettings, Population
from anisa.core.orientation import OrientationGrid
from anisa.core.sizedist import radius_classes, radius_range, volume_density

#: Orientation-grid nodes per unit of ``span = Q R |beta - 1|`` (the total phase advance of the
#: form factor along K). Set from ``benchmarks/convergence.py``: half of these fails at large
#: span, twice these changes nothing.
ALPHA_NODES_PER_SPAN = 1.0
OMEGA_NODES_PER_SPAN = 2.0
#: Hard cap on orientation-grid nodes per task (memory and time). It binds on the user's own
#: ``n_alpha`` x ``n_omega`` too, and a warning is issued whenever it does.
MAX_GRID_NODES = 4_000_000
#: Hard cap on K nodes / log-grid cells (a warning is issued if it binds).
MAX_K_NODES = 400_000
#: Q bands: each band spans this factor in Q.
BAND_RATIO = 4.0
#: Radius classes (direct sum over sizes) per half period of the form-factor oscillation:
#: spacing <= pi / (NYQUIST_FACTOR * Q_max K_max). Midpoint sums on smooth distributions are
#: spectrally accurate above the Nyquist rate.
NYQUIST_FACTOR = 1.5
#: Hard cap on radius classes in the direct sum (a warning is issued if it binds). With formula
#: 4c the direct sum is used for spheres only and is one vectorised contraction: 20 000 classes
#: at 500 Q points take about 0.1 s.
MAX_RADIUS_CLASSES = 20_000
#: Formulas 4a and 4b: the engine raises the number of radius classes on its own only up to
#: this many, because every class costs a full form-factor evaluation on the K grid (400
#: classes of a beta = 0.5 spheroid with formula 4b to Q = 0.1 1/A take about 30 s). The
#: user's ``SizeDistribution.n_bins`` ("Radius cells") raises it further, up to
#: ``MAX_RADIUS_CLASSES``: speed against accuracy is the user's choice there. A warning says
#: when it binds, how many classes full accuracy needs, and up to which Q the result holds.
AUTO_RADIUS_CLASSES_REFRACTION = 400
#: Memory budget of each engine cache [bytes]. An orientation-grid entry can be 32 MB at the grid
#: cap, so a count limit alone could hold several GB; at the default grid an entry is 64 kB
#: and the count limit binds first.
CACHE_BYTES = 256 * 2**20
#: Elements of the (q, K) matrix evaluated at once.
_CHUNK_ELEMENTS = 2_000_000
#: Products (n_R * n_K) above which the log-space convolution uses the FFT.
_FFT_THRESHOLD = 2_000_000

PER_ANGSTROM_TO_PER_CM = derived.PER_ANGSTROM_TO_PER_CM
DELTA_RHO_TO_PER_A2 = 1.0e-16  # cm**-2 -> A**-2


@dataclass
class DirectionResult:
    """Model for one direction.

    Attributes:
        q: Q values [1/A].
        intensity: total model [1/cm]: all populations plus the background.
        populations: each population's contribution, shape ``(n_populations, n_q)``.
        background: the background that was added [1/cm].
    """

    q: np.ndarray
    intensity: np.ndarray
    populations: np.ndarray
    background: float


@dataclass
class ModelResult:
    """Result of :meth:`Engine.evaluate`.

    ``surface_areas`` [cm**2/cm**3] and ``number_densities`` [cm**-3] are per population.
    ``warnings`` lists every resolution cap that bound in this evaluation (see
    :mod:`anisa.core.accuracy`), one message per population and cause; empty when the result
    is resolved everywhere. It is filled from the cache too, so it does not depend on what was
    calculated before.
    """

    directions: list[DirectionResult]
    surface_areas: np.ndarray
    number_densities: np.ndarray
    warnings: list[str] = field(default_factory=list)

    @property
    def total_surface_area(self) -> float:
        return float(np.sum(self.surface_areas))


# ---------------------------------------------------------------------------------------------
# resolution rules
# ---------------------------------------------------------------------------------------------


def _quantise(n: int) -> int:
    """Round ``n`` up to a multiple of 8, or to 16 steps per octave above 128.

    Few distinct grid sizes means more cache hits (a fit that changes a radius slightly keeps
    the same orientation grid) at an average cost of about 3 % more nodes.
    """
    if n <= 128:
        return -(-n // 8) * 8
    step = 1 << (n.bit_length() - 5)  # 2**(floor(log2 n) - 4)
    return -(-n // step) * step


def resolved_grid_size(
    settings: CalcSettings, span: float, minimum: tuple[int, int] = (0, 0)
) -> tuple[int, int]:
    """Orientation-grid size ``(n_alpha, n_omega)`` that resolves the form factor and the
    orientation distribution.

    ``span = Q_max R_max |beta - 1|`` is how far the phase ``Q R K`` of the form factor advances
    as the orientation sweeps from X = 0 to 1; ``minimum`` is what the sharpness of the
    population's orientation distribution needs (``OrientationDistribution.required_nodes``).
    The user's settings are a lower bound; the larger requirement wins. The result never
    exceeds ``MAX_GRID_NODES``, not even when the user's own settings do (a warning says so).
    """
    n_alpha = _quantise(
        max(settings.n_alpha, minimum[0], math.ceil(ALPHA_NODES_PER_SPAN * span) + 8)
    )
    n_omega = _quantise(
        max(settings.n_omega, minimum[1], math.ceil(OMEGA_NODES_PER_SPAN * span) + 8)
    )
    capped = False
    while n_alpha * n_omega > MAX_GRID_NODES:  # keep the aspect, stay within the cap
        capped = True
        n_alpha, n_omega = max(2, int(n_alpha * 0.9)), max(2, int(n_omega * 0.9))
    if capped:
        cap_warning(
            f"orientation grid capped at {n_alpha} x {n_omega} nodes (limit {MAX_GRID_NODES}); "
            f"the requested grid or the form factor (phase span {span:.0f}) needs more, "
            "results may be inaccurate",
            key="orientation grid",
            severity=span,
        )
    return n_alpha, n_omega


def _radius_class_count(
    pop: Population, formula: str, width: float, q_max: float, k_hi: float
) -> int:
    """Radius classes for the direct sum over sizes, with the caps described at
    ``MAX_RADIUS_CLASSES`` and ``AUTO_RADIUS_CLASSES_REFRACTION``.

    ``width = r_hi - r_lo`` [A] is the radius range of the distribution, ``q_max`` the largest Q
    of the band [1/A] and ``k_hi = max(1, beta)``. The midpoint sum is accurate (1e-4) while the
    class spacing stays below ``pi / (NYQUIST_FACTOR Q k_hi)``; above that Q it aliases the
    form-factor oscillations, and errors of several percent and more are possible.
    """
    requested = int(pop.size_dist.n_bins)
    resolving = math.ceil(NYQUIST_FACTOR * width * q_max * k_hi / math.pi)
    needed = max(resolving, requested)
    limit = MAX_RADIUS_CLASSES
    if formula != "4c":
        limit = min(max(AUTO_RADIUS_CLASSES_REFRACTION, requested), MAX_RADIUS_CLASSES)
    if needed <= limit:
        return needed
    if resolving <= limit:  # only the user's request is above the hard cap: still accurate
        cap_warning(
            f"'Radius cells' (n_bins) = {requested} is above the limit of {limit} radius "
            "classes; the limit is used, which is enough for full accuracy here",
            key="radius classes requested",
            stacklevel=3,
        )
        return limit
    q_ok = math.pi * limit / (NYQUIST_FACTOR * width * k_hi)
    message = (
        f"size distribution sampled with {limit} radius classes, {resolving} needed for full "
        f"accuracy up to Q = {q_max:.3g} 1/A: accurate to about Q = {q_ok:.3g} 1/A, errors of "
        "several % or more are possible above"
    )
    if limit < MAX_RADIUS_CLASSES:
        message += (
            f". Raise 'Radius cells' (n_bins, now {requested}) to {resolving} for full accuracy "
            "(slower), or use formula 4c if refraction does not matter"
        )
    cap_warning(message, key="radius classes", severity=resolving, stacklevel=3)
    return limit


def k_node_count(settings: CalcSettings, span: float) -> int:
    """Number of K nodes: ``points_per_period`` per 2 pi of form-factor phase."""
    count = math.ceil(settings.points_per_period * span / (2.0 * math.pi)) + 2
    if count > MAX_K_NODES:
        cap_warning(
            f"K grid capped at {MAX_K_NODES} nodes ({count} needed for phase span {span:.0f}); "
            "high-Q results may be inaccurate",
            key="K grid",
            severity=count,
        )
    return int(min(max(count, 8), MAX_K_NODES))


def q_bands(q: np.ndarray) -> list[np.ndarray]:
    """Split Q into bands of at most ``BAND_RATIO`` in Q, as arrays of indices into ``q``.

    The resolution a band needs is set by its own largest Q, so low-Q bands are cheap.
    """
    if q.size == 0:
        return []
    order = np.argsort(q, kind="stable")
    sorted_q = q[order]
    bands = []
    stop = q.size
    while stop > 0:
        top = sorted_q[stop - 1]
        if top <= 0:
            bands.append(order[:stop])
            break
        start = int(np.searchsorted(sorted_q, top / BAND_RATIO, side="right"))
        start = min(start, stop - 1)  # at least one point per band
        bands.append(order[start:stop])
        stop = start
    return bands


# ---------------------------------------------------------------------------------------------
# caching
# ---------------------------------------------------------------------------------------------


def _nbytes(value) -> int:
    """Memory held by a cached value: arrays, and tuples or lists of them."""
    if isinstance(value, np.ndarray):
        return int(value.nbytes)
    if isinstance(value, tuple | list):
        return sum(_nbytes(v) for v in value)
    return 0


class _LRU:
    """Small thread-safe LRU cache with single-flight computation.

    If several threads ask for the same missing key at once, one computes it and the others
    wait for the result instead of repeating a large calculation. Entries are evicted, oldest
    first, beyond ``maxsize`` entries or ``max_bytes`` of array memory (the newest entry is
    always kept).
    """

    def __init__(self, maxsize: int, max_bytes: int = CACHE_BYTES):
        self.maxsize = maxsize
        self.max_bytes = max_bytes
        self._data: OrderedDict = OrderedDict()
        self._sizes: dict = {}
        self._bytes = 0
        self._pending: dict = {}
        self._lock = threading.Lock()

    def get(self, key, make: Callable[[], object]):
        while True:
            with self._lock:
                if key in self._data:
                    self._data.move_to_end(key)
                    return self._data[key]
                event = self._pending.get(key)
                if event is None:
                    event = self._pending[key] = threading.Event()
                    owner = True
                else:
                    owner = False
            if not owner:
                event.wait()
                continue  # the owner stored the value (or failed: then we become the owner)
            try:
                value = make()
                size = _nbytes(value)
                with self._lock:
                    self._bytes += size - self._sizes.get(key, 0)
                    self._data[key] = value
                    self._sizes[key] = size
                    self._data.move_to_end(key)
                    while len(self._data) > 1 and (
                        len(self._data) > self.maxsize or self._bytes > self.max_bytes
                    ):
                        old, _ = self._data.popitem(last=False)
                        self._bytes -= self._sizes.pop(old)
                return value
            finally:
                with self._lock:
                    self._pending.pop(key, None)
                event.set()

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self._sizes.clear()
            self._bytes = 0

    @property
    def nbytes(self) -> int:
        """Array memory held now."""
        return self._bytes

    def __len__(self) -> int:
        return len(self._data)


def _array_key(arr: np.ndarray) -> tuple:
    arr = np.ascontiguousarray(arr, dtype=float)
    return (arr.shape, hashlib.blake2b(arr.tobytes(), digest_size=16).digest())


# ---------------------------------------------------------------------------------------------
# binning
# ---------------------------------------------------------------------------------------------


def _cubic_deposit(position: np.ndarray, weights: np.ndarray, n_real: int) -> np.ndarray:
    """Spread ``weights`` over equally spaced nodes with cubic Lagrange weights.

    ``position`` is in padded-node units: the ``n_real`` real nodes sit at 1 ... ``n_real``, with
    one padding node at 0 and one at ``n_real + 1``. A sample in the interval ``[i, i + 1]`` is
    shared among nodes ``i - 1 ... i + 2``, so ``sum_k h_k F(node_k)`` equals the weighted sum of
    ``F`` at the samples for any ``F`` that is a cubic polynomial between nodes. The weights sum
    to one, but individual ``h_k`` can be slightly negative.
    """
    i0 = np.clip(np.floor(position).astype(np.intp), 1, n_real - 1)  # interval [i0, i0 + 1]
    t = position - i0
    w_m1 = -t * (t - 1.0) * (t - 2.0) / 6.0
    w_0 = (t + 1.0) * (t - 1.0) * (t - 2.0) / 2.0
    w_1 = -(t + 1.0) * t * (t - 2.0) / 2.0
    w_2 = (t + 1.0) * t * (t - 1.0) / 6.0
    size = n_real + 2
    return (
        np.bincount(i0 - 1, weights * w_m1, size)
        + np.bincount(i0, weights * w_0, size)
        + np.bincount(i0 + 1, weights * w_1, size)
        + np.bincount(i0 + 2, weights * w_2, size)
    )


def _bin_on_k(
    beta: float, x: np.ndarray, weights: np.ndarray, n_nodes: int
) -> tuple[np.ndarray, np.ndarray]:
    """Bin orientation weights onto equally spaced K nodes (cubic rule).

    ``K = sqrt(1 + (beta**2 - 1) X**2)`` lies between ``min(1, beta)`` and ``max(1, beta)``. The
    binning error falls as the fourth power of the node spacing (a linear rule gives the
    square: four times as many nodes for half the error). The padding nodes stay positive
    (``n_nodes`` is raised if needed), which the refraction formulas require.

    Returns:
        ``(k_nodes, h)``, both of length ``n_nodes + 2`` (padded).
    """
    k = np.sqrt(1.0 + (beta * beta - 1.0) * x * x)
    k_lo, k_hi = min(1.0, beta), max(1.0, beta)
    positive = math.ceil(2.0 * (k_hi - k_lo) / k_lo) + 2  # keep k_lo - dk > 0
    if positive > max(n_nodes, MAX_K_NODES):
        # Not capped (negative K nodes would break the refraction formulas), but over the
        # limit: an extreme aspect ratio, only reached for beta below about 5e-6 (review
        # 2026-12-24, L10).
        cap_warning(
            f"K grid needs {positive} nodes for beta = {beta:.3g}, above the limit of "
            f"{MAX_K_NODES}: the calculation is slow and memory-hungry; is beta this extreme?",
            key="K grid beta",
            severity=positive,
        )
    n_nodes = max(n_nodes, positive)
    dk = (k_hi - k_lo) / (n_nodes - 1)
    k_nodes = k_lo - dk + dk * np.arange(n_nodes + 2)
    return k_nodes, _cubic_deposit((k - k_lo) / dk + 1.0, weights, n_nodes)


def _bin_on_ln_k(
    beta: float, x: np.ndarray, weights: np.ndarray, du: float
) -> tuple[float, np.ndarray]:
    """Bin orientation weights onto a uniform grid in ``ln K`` with spacing ``du`` (cubic rule).

    Returns:
        ``(ln_k_first, h)``: ``h[j]`` belongs to ``ln K = ln_k_first + j du`` where the first
        node is the padding node, one cell below ``ln min(1, beta)``.
    """
    ln_k = 0.5 * np.log1p((beta * beta - 1.0) * x * x)
    ln_lo = math.log(min(1.0, beta))
    n_real = max(math.ceil(abs(math.log(beta)) / du) + 1, 4)
    h = _cubic_deposit((ln_k - ln_lo) / du + 1.0, weights, n_real)
    return ln_lo - du, h


# ---------------------------------------------------------------------------------------------
# the engine
# ---------------------------------------------------------------------------------------------


class Engine:
    """Evaluates :class:`~anisa.core.model.AnisaModel` objects, with caching.

    Keep one engine alive across evaluations (a GUI session or a fit) to benefit from the
    caches; results never depend on the cache contents.
    """

    def __init__(self, cache_size: int = 256):
        self._x = _LRU(cache_size)
        self._weights = _LRU(cache_size)
        self._unit = _LRU(cache_size)
        self._sizes = _LRU(cache_size)

    def clear_cache(self) -> None:
        for cache in (self._x, self._weights, self._unit, self._sizes):
            cache.clear()

    # -- cached building blocks -----------------------------------------------------------

    def _orientation(self, geom: tuple[float, float], pop: Population, n_grid: tuple[int, int]):
        """``(cos eta, weights)`` on the orientation grid, flattened."""
        grid = OrientationGrid.make(*n_grid)

        def make_x():
            # X = sin(aq) sin(a) cos(w - wq) + cos(aq) cos(a) (Allen, eq. 1) from outer products
            # of per-axis arrays: far cheaper than building 3-vectors on the full 2D grid.
            q_hat = geometry.q_unit_vector_deg(*geom)
            sin_aq = math.hypot(q_hat[0], q_hat[1])
            omega_q = math.atan2(q_hat[1], q_hat[0]) if sin_aq > 0 else 0.0
            sin_a = np.sqrt(1.0 - grid.cos_alpha**2)
            x = np.outer(sin_aq * sin_a, np.cos(grid.omega - omega_q))
            x += (q_hat[2] * grid.cos_alpha)[:, None]
            return np.clip(x, -1.0, 1.0).ravel()

        x = self._x.get((geom, n_grid), make_x)
        weights = self._weights.get(
            (pop.alpha_dist.key(), pop.omega_dist.key(), n_grid),
            lambda: pop.orientation.weights(grid).ravel(),
        )
        return x, weights

    # -- one (direction, population) task -------------------------------------------------

    def _unit_intensity(
        self, q: np.ndarray, geom: tuple[float, float], pop: Population, settings: CalcSettings
    ) -> tuple[np.ndarray, tuple[Note, ...]]:
        """Orientation- and size-averaged intensity of ``pop`` along ``geom`` for unit volume
        fraction, without interference [1/cm], and the accuracy warnings of its calculation
        (cached with it)."""
        key = (_array_key(q), geom, pop.shape_key(), settings.key())
        return self._unit.get(key, lambda: self._compute_unit_intensity(q, geom, pop, settings))

    def _compute_unit_intensity(
        self, q: np.ndarray, geom: tuple[float, float], pop: Population, settings: CalcSettings
    ) -> tuple[np.ndarray, tuple[Note, ...]]:
        out = np.empty(q.size)
        with collect() as notes:
            for index in q_bands(q):
                out[index] = self._band_intensity(q[index], geom, pop, settings)
        return out, tuple(merge(notes))

    def _band_intensity(
        self, q: np.ndarray, geom: tuple[float, float], pop: Population, settings: CalcSettings
    ) -> np.ndarray:
        beta = float(pop.beta)
        spherical = abs(beta - 1.0) < 1e-9
        polydisperse = pop.size_dist.type != "none"
        if polydisperse and settings.formula == "4c" and not spherical:
            return self._band_log_space(q, geom, pop, settings)
        return self._band_classes(q, geom, pop, settings)

    def _band_classes(
        self, q: np.ndarray, geom: tuple[float, float], pop: Population, settings: CalcSettings
    ) -> np.ndarray:
        """Direct sum over size classes and K nodes (monodisperse, spheres, formulas 4a/4b)."""
        beta = float(pop.beta)
        delta_rho = pop.delta_rho * DELTA_RHO_TO_PER_A2
        q_max = float(q.max())
        k_hi = max(1.0, beta)
        r_lo, r_hi = radius_range(pop.size_dist, pop.radius)
        if pop.size_dist.type == "none":
            radii, share = np.array([float(pop.radius)]), np.array([1.0])
        else:
            n_r = _radius_class_count(pop, settings.formula, r_hi - r_lo, q_max, k_hi)
            radii, share = radius_classes(pop.size_dist, pop.radius, beta, n_r)

        if abs(beta - 1.0) < 1e-9:
            k_nodes, h = np.array([1.0]), np.array([1.0])  # K = 1 for every orientation
        else:
            span = q_max * r_hi * abs(beta - 1.0)
            n_grid = resolved_grid_size(settings, span, pop.orientation.required_nodes())
            x, weights = self._orientation(geom, pop, n_grid)
            k_nodes, h = _bin_on_k(beta, x, weights, k_node_count(settings, span))

        out = np.zeros(q.size)
        if settings.formula == "4c":
            # Closed form: the sum over size classes and K nodes is one contraction,
            #   I = 1e8 drho^2 sum_{r,k} v_r V_r h_k A^2(Q R_r K_k),
            # with no Python loop over the (up to a few hundred) radius classes.
            weight = PER_ANGSTROM_TO_PER_CM * delta_rho**2 * share * spheroid_volume(radii, beta)
            rows = max(1, _CHUNK_ELEMENTS // (radii.size * k_nodes.size))
            for start in range(0, q.size, rows):
                sl = slice(start, start + rows)
                x = q[sl, None, None] * radii[None, :, None] * k_nodes[None, None, :]
                out[sl] = np.einsum("qrk,r,k->q", sphere_amplitude_sq(x), weight, h)
            return out

        rows = max(1, _CHUNK_ELEMENTS // k_nodes.size)
        for radius, v in zip(radii, share, strict=True):
            prefactor = PER_ANGSTROM_TO_PER_CM * v / float(spheroid_volume(radius, beta))
            for start in range(0, q.size, rows):
                sl = slice(start, start + rows)
                f = cross_section(
                    settings.formula,
                    q[sl],
                    k_nodes,
                    float(radius),
                    beta,
                    delta_rho,
                    settings.wavelength,
                )
                out[sl] += prefactor * (f @ h)
        return out

    def _band_log_space(
        self, q: np.ndarray, geom: tuple[float, float], pop: Population, settings: CalcSettings
    ) -> np.ndarray:
        """Formula 4c with a size distribution by convolution in ``u = ln(R K)``."""
        beta = float(pop.beta)
        delta_rho = pop.delta_rho * DELTA_RHO_TO_PER_A2
        q_max = float(q.max())
        k_hi = max(1.0, beta)
        r_lo, r_hi = radius_range(pop.size_dist, pop.radius)
        span = q_max * r_hi * abs(beta - 1.0)
        n_grid = resolved_grid_size(settings, span, pop.orientation.required_nodes())
        x, weights = self._orientation(geom, pop, n_grid)

        # one common cell width in u for both densities; it resolves the largest phase x_max
        x_max = max(q_max * r_hi * k_hi, 1.0)
        du = 2.0 * math.pi / (settings.points_per_period * x_max)
        # ... and the size distribution itself needs at least n_bins cells (at low Q the
        # oscillation alone would allow a handful, too coarse for a peaked distribution)
        du = min(du, math.log(r_hi / r_lo) / pop.size_dist.n_bins)
        du_floor = max(math.log(r_hi / r_lo), abs(math.log(beta))) / MAX_K_NODES
        if du_floor > du:  # the cell cap binds (review 2026-12-24, L10)
            needed = math.ceil(max(math.log(r_hi / r_lo), abs(math.log(beta))) / du)
            cap_warning(
                f"log-space grid capped at {MAX_K_NODES} cells ({needed} needed up to "
                f"Q = {q_max:.3g} 1/A); high-Q results may be inaccurate",
                key="log-space grid",
                severity=needed,
            )
            du = du_floor

        ln_k0, h = _bin_on_ln_k(beta, x, weights, du)
        ln_r0, volume_weight = self._size_density(pop, r_lo, r_hi, du)  # a_i = v_i V_i, grid ln_r0
        if volume_weight.size * h.size > _FFT_THRESHOLD:
            rho = fftconvolve(volume_weight, h)
        else:
            rho = np.convolve(volume_weight, h)
        u = ln_r0 + ln_k0 + du * np.arange(rho.size)
        e_u = np.exp(u)

        out = np.empty(q.size)
        rows = max(1, _CHUNK_ELEMENTS // rho.size)
        for start in range(0, q.size, rows):
            sl = slice(start, start + rows)
            out[sl] = sphere_amplitude_sq(np.outer(q[sl], e_u)) @ rho
        return PER_ANGSTROM_TO_PER_CM * delta_rho**2 * out

    def _size_density(
        self, pop: Population, r_lo: float, r_hi: float, du: float
    ) -> tuple[float, np.ndarray]:
        """Volume-weighted size density on a uniform grid in ``ln R``, as ``v_i V_i``.

        Returns ``(ln_r_first, a)`` with ``a[i]`` the (volume share x particle volume) of the
        cell centred on ``ln R = ln_r_first + i du``; the shares sum to one.
        """
        key = (pop.radius, pop.beta, pop.size_dist.key(), r_lo, r_hi, du)

        def make():
            n = max(math.ceil(math.log(r_hi / r_lo) / du), 4)
            ln_r = math.log(r_lo) + (np.arange(n) + 0.5) * du
            r = np.exp(ln_r)
            share = volume_density(pop.size_dist, pop.radius, pop.beta, r) * r  # per d ln R
            total = share.sum()
            if not (total > 0 and np.isfinite(total)):
                raise ValueError("size distribution has no weight on its radius grid")
            return ln_r[0], (share / total) * spheroid_volume(r, pop.beta)

        return self._sizes.get(key, make)

    # -- public ----------------------------------------------------------------------------

    def evaluate(self, model: AnisaModel, q: Sequence[np.ndarray] | None = None) -> ModelResult:
        """Calculate the model along every direction.

        Args:
            model: directions, populations and settings.
            q: Q grid [1/A] for each direction. If omitted, each direction's measured ``q`` is
                used.

        Returns:
            A :class:`ModelResult`. Directions are evaluated in the order of ``model.directions``.
            The intensity at a non-finite Q (NaN, inf) is NaN.

        Raises:
            ValueError: invalid settings or population parameters (``Population.validate``).
        """
        settings = model.settings
        settings.validate()
        for pop in model.populations:
            pop.validate()
        if q is None:
            q = [d.q for d in model.directions]
        if len(q) != len(model.directions):
            raise ValueError("need one q array per direction")
        q_arrays, finite = [], []
        for i, qi in enumerate(q):
            if qi is None:
                raise ValueError(f"direction {i} has no q values and none were given")
            qi = np.ascontiguousarray(qi, dtype=float)
            q_arrays.append(qi)
            finite.append(np.isfinite(qi))

        n_pop = len(model.populations)
        tasks = [(d, p) for d in range(len(model.directions)) for p in range(n_pop)]
        unit: dict[tuple[int, int], np.ndarray] = {}

        def run(task):
            d, p = task
            direction = model.directions[d]
            out = np.full(q_arrays[d].size, np.nan)
            mask = finite[d]
            notes: tuple[Note, ...] = ()
            if mask.any():
                out[mask], notes = self._unit_intensity(
                    np.ascontiguousarray(q_arrays[d][mask]),
                    direction.geometry_key(),
                    model.populations[p],
                    settings,
                )
            return out, notes

        notes: dict[int, list[Note]] = {p: [] for p in range(n_pop)}
        n_threads = settings.n_threads or os.cpu_count() or 1
        if n_threads > 1 and len(tasks) > 1:
            with ThreadPoolExecutor(max_workers=min(n_threads, len(tasks))) as pool:
                for task, (result, task_notes) in zip(tasks, pool.map(run, tasks), strict=True):
                    unit[task] = result
                    notes[task[1]].extend(task_notes)
        else:
            for task in tasks:
                unit[task], task_notes = run(task)
                notes[task[1]].extend(task_notes)
        accuracy_warnings = []
        for p, pop in enumerate(model.populations):
            name = f"Population {p + 1}" + (f" ({pop.name})" if pop.name else "")
            accuracy_warnings += [f"{name}: {note.message}" for note in merge(notes[p])]
        for message in accuracy_warnings:  # every cap warns, also for a cached result
            warnings.warn(message, RuntimeWarning, stacklevel=2)

        directions = []
        for d, direction in enumerate(model.directions):
            qd = q_arrays[d]
            contributions = np.zeros((n_pop, qd.size))
            for p, pop in enumerate(model.populations):
                contribution = pop.volume_fraction * unit[(d, p)]
                if pop.use_interference:
                    contribution = contribution / (1.0 + pop.pack * sphere_amplitude(qd * pop.eta))
                contributions[p] = contribution
            directions.append(
                DirectionResult(
                    q=qd,
                    intensity=contributions.sum(axis=0) + direction.background,
                    populations=contributions,
                    background=float(direction.background),
                )
            )
        return ModelResult(
            directions=directions,
            surface_areas=np.array([derived.surface_area(p) for p in model.populations]),
            number_densities=np.array([derived.number_density(p) for p in model.populations]),
            warnings=accuracy_warnings,
        )


def calculate(model: AnisaModel, q: Sequence[np.ndarray] | None = None) -> ModelResult:
    """One-shot evaluation with a throw-away engine (no caching across calls)."""
    return Engine().evaluate(model, q)
