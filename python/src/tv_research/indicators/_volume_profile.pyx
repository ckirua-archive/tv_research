# cython: boundscheck=False, wraparound=False, cdivision=True, nonecheck=False
"""Cython rolling volume profile — POC / VAH / VAL on binned intervals."""

import numpy as np
cimport numpy as cnp
from libc.math cimport fabs, fmax, fmin, isnan

ctypedef cnp.float64_t f64
ctypedef cnp.int32_t i32
ctypedef cnp.uint8_t u8

cnp.import_array()


cdef int _price_bin(double val, const f64[:] edges, int n_bins) nogil:
    if val <= edges[0]:
        return 0
    if val >= edges[n_bins]:
        return n_bins - 1
    cdef int b
    for b in range(n_bins):
        if val < edges[b + 1]:
            return b
    return n_bins - 1


cdef void _bar_bins(
    double lo,
    double hi,
    const f64[:] edges,
    int n_bins,
    int* start_bin,
    int* end_bin,
) noexcept nogil:
    start_bin[0] = -1
    end_bin[0] = -1
    if isnan(lo) or isnan(hi):
        return
    if lo > hi:
        lo, hi = hi, lo
    cdef int lo_idx = _price_bin(lo, edges, n_bins)
    cdef int hi_idx = _price_bin(hi, edges, n_bins)
    if lo_idx > hi_idx:
        return
    start_bin[0] = lo_idx
    end_bin[0] = hi_idx


cdef void _hist_add(
    f64[:] hist,
    int start_bin,
    int end_bin,
    double weight,
) noexcept nogil:
    cdef int b
    if start_bin < 0:
        return
    for b in range(start_bin, end_bin + 1):
        hist[b] += weight


cdef void _value_area(
    const f64[:] hist,
    const f64[:] edges,
    int n_bins,
    double va_pct,
    double* poc,
    double* vah,
    double* val,
    double* hvn,
) noexcept nogil:
    cdef double total = 0.0
    cdef int b, poc_bin = 0
    cdef double max_vol = -1.0
    cdef double target, captured, vol_lo, vol_hi
    cdef int lo, hi

    for b in range(n_bins):
        total += hist[b]
        if hist[b] > max_vol:
            max_vol = hist[b]
            poc_bin = b

    if total <= 0.0:
        poc[0] = (edges[0] + edges[n_bins]) * 0.5
        vah[0] = poc[0]
        val[0] = poc[0]
        hvn[0] = 0.0
        return

    poc[0] = (edges[poc_bin] + edges[poc_bin + 1]) * 0.5
    hvn[0] = max_vol / total
    target = total * va_pct
    captured = hist[poc_bin]
    lo = poc_bin
    hi = poc_bin

    while captured < target and (lo > 0 or hi < n_bins - 1):
        vol_lo = hist[lo - 1] if lo > 0 else -1.0
        vol_hi = hist[hi + 1] if hi < n_bins - 1 else -1.0
        if vol_lo >= vol_hi and lo > 0:
            lo -= 1
            captured += hist[lo]
        elif hi < n_bins - 1:
            hi += 1
            captured += hist[hi]
        else:
            lo -= 1
            captured += hist[lo]

    vah[0] = edges[hi + 1]
    val[0] = edges[lo]


def compute_volume_profile_arrays(
    cnp.ndarray[f64, ndim=1] high,
    cnp.ndarray[f64, ndim=1] low,
    cnp.ndarray[f64, ndim=1] close,
    cnp.ndarray[f64, ndim=1] volume,
    Py_ssize_t lookback,
    Py_ssize_t n_bins,
    double va_pct,
    double touch_pct,
):
    cdef Py_ssize_t n = close.shape[0]
    cdef Py_ssize_t i, j, lb
    cdef int nb = <int>n_bins
    cdef int b, start_b, end_b, old_start, old_end
    cdef double lo_bound, hi_bound, pad, vol, w, tol
    cdef double poc_i, vah_i, val_i, hvn_i

    cdef cnp.ndarray[f64, ndim=1] edges = np.empty(nb + 1, dtype=np.float64)
    cdef cnp.ndarray[f64, ndim=1] hist = np.zeros(nb, dtype=np.float64)
    cdef cnp.ndarray[f64, ndim=1] poc = np.full(n, np.nan, dtype=np.float64)
    cdef cnp.ndarray[f64, ndim=1] vah = np.full(n, np.nan, dtype=np.float64)
    cdef cnp.ndarray[f64, ndim=1] val = np.full(n, np.nan, dtype=np.float64)
    cdef cnp.ndarray[u8, ndim=1] in_va = np.zeros(n, dtype=np.uint8)
    cdef cnp.ndarray[u8, ndim=1] near_poc = np.zeros(n, dtype=np.uint8)
    cdef cnp.ndarray[u8, ndim=1] val_touch = np.zeros(n, dtype=np.uint8)
    cdef cnp.ndarray[u8, ndim=1] below_poc = np.zeros(n, dtype=np.uint8)
    cdef cnp.ndarray[f64, ndim=1] hvn = np.zeros(n, dtype=np.float64)

    cdef cnp.ndarray[i32, ndim=1] start_bins = np.full(n, -1, dtype=np.int32)
    cdef cnp.ndarray[i32, ndim=1] end_bins = np.full(n, -1, dtype=np.int32)

    cdef f64[:] h = high
    cdef f64[:] l = low
    cdef f64[:] c = close
    cdef f64[:] v = volume
    cdef f64[:] ed = edges
    cdef f64[:] hs = hist
    cdef f64[:] poc_a = poc
    cdef f64[:] vah_a = vah
    cdef f64[:] val_a = val
    cdef f64[:] hvn_a = hvn

    if n == 0:
        return poc, vah, val, in_va, near_poc, val_touch, below_poc, hvn

    if lookback < 2:
        lookback = 2
    if nb < 4:
        nb = 4

    lo_bound = l[0]
    hi_bound = h[0]
    for i in range(n):
        if l[i] < lo_bound:
            lo_bound = l[i]
        if h[i] > hi_bound:
            hi_bound = h[i]

    pad = (hi_bound - lo_bound) * 0.02 + 1e-8
    for b in range(nb + 1):
        ed[b] = (lo_bound - pad) + (hi_bound - lo_bound + 2.0 * pad) * b / nb

    for j in range(n):
        _bar_bins(l[j], h[j], ed, nb, &start_b, &end_b)
        start_bins[j] = start_b
        end_bins[j] = end_b

    for i in range(n):
        start_b = start_bins[i]
        end_b = end_bins[i]
        vol = v[i]
        if start_b >= 0 and vol > 0.0:
            w = vol / (end_b - start_b + 1)
            _hist_add(hs, start_b, end_b, w)

        if i >= lookback:
            old_start = start_bins[i - lookback]
            old_end = end_bins[i - lookback]
            vol = v[i - lookback]
            if old_start >= 0 and vol > 0.0:
                w = vol / (old_end - old_start + 1)
                _hist_add(hs, old_start, old_end, -w)

        if i + 1 < lookback:
            continue

        _value_area(hs, ed, nb, va_pct, &poc_i, &vah_i, &val_i, &hvn_i)
        poc_a[i] = poc_i
        vah_a[i] = vah_i
        val_a[i] = val_i
        hvn_a[i] = hvn_i

        tol = fabs(c[i]) * touch_pct
        in_va[i] = 1 if (c[i] >= val_i - tol) and (c[i] <= vah_i + tol) else 0
        near_poc[i] = 1 if fabs(c[i] - poc_i) <= tol else 0
        val_touch[i] = 1 if l[i] <= val_i + tol else 0
        below_poc[i] = 1 if c[i] < poc_i else 0

    return (
        poc,
        vah,
        val,
        in_va.astype(np.bool_),
        near_poc.astype(np.bool_),
        val_touch.astype(np.bool_),
        below_poc.astype(np.bool_),
        hvn,
    )
