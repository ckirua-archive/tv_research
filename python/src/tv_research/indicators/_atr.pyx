# cython: boundscheck=False, wraparound=False, cdivision=True, nonecheck=False
"""Cython ATR / EMA / rolling mean."""

import numpy as np
cimport numpy as cnp

ctypedef cnp.float64_t f64

cnp.import_array()


def true_range(
    cnp.ndarray[f64, ndim=1] high,
    cnp.ndarray[f64, ndim=1] low,
    cnp.ndarray[f64, ndim=1] close,
):
    cdef Py_ssize_t n = high.shape[0]
    cdef cnp.ndarray[f64, ndim=1] tr = np.empty(n, dtype=np.float64)
    cdef Py_ssize_t i
    cdef double hl, hc, lc, prev

    cdef f64[:] h = high
    cdef f64[:] l = low
    cdef f64[:] c = close
    cdef f64[:] out = tr

    if n == 0:
        return tr

    out[0] = h[0] - l[0]
    prev = c[0]
    for i in range(1, n):
        hl = h[i] - l[i]
        hc = abs(h[i] - prev)
        lc = abs(l[i] - prev)
        if hl >= hc and hl >= lc:
            out[i] = hl
        elif hc >= lc:
            out[i] = hc
        else:
            out[i] = lc
        prev = c[i]
    return tr


def iir_ema(cnp.ndarray[f64, ndim=1] values, double alpha):
    cdef Py_ssize_t n = values.shape[0]
    cdef cnp.ndarray[f64, ndim=1] out = np.empty(n, dtype=np.float64)
    cdef Py_ssize_t i
    cdef double one_m = 1.0 - alpha

    cdef f64[:] v = values
    cdef f64[:] o = out

    if n == 0:
        return out

    o[0] = v[0]
    for i in range(1, n):
        o[i] = alpha * v[i] + one_m * o[i - 1]
    return out


def wilder_ema(cnp.ndarray[f64, ndim=1] values, int period):
    return iir_ema(values, 1.0 / period)


def span_ema(cnp.ndarray[f64, ndim=1] values, int span):
    return iir_ema(values, 2.0 / (span + 1.0))


def atr(
    cnp.ndarray[f64, ndim=1] high,
    cnp.ndarray[f64, ndim=1] low,
    cnp.ndarray[f64, ndim=1] close,
    int period,
):
    return wilder_ema(true_range(high, low, close), period)


def rolling_mean(cnp.ndarray[f64, ndim=1] values, int window):
    cdef Py_ssize_t n = values.shape[0]
    cdef cnp.ndarray[f64, ndim=1] out = np.empty(n, dtype=np.float64)
    cdef Py_ssize_t i
    cdef double acc = 0.0
    cdef int denom

    cdef f64[:] v = values
    cdef f64[:] o = out

    for i in range(n):
        acc += v[i]
        if i >= window:
            acc -= v[i - window]
        if i + 1 >= window:
            denom = window
        else:
            denom = <int>(i + 1)
        o[i] = acc / denom
    return out
