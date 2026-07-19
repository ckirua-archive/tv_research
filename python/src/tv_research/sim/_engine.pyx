# cython: boundscheck=False, wraparound=False, cdivision=True, nonecheck=False
"""Cython backtest engine."""

import numpy as np
cimport numpy as cnp

ctypedef cnp.float64_t f64
ctypedef cnp.int8_t i8

cnp.import_array()


def run_backtest_arrays(
    cnp.ndarray[f64, ndim=1] open_px,
    cnp.ndarray[f64, ndim=1] close_px,
    cnp.ndarray[i8, ndim=1] signals,
    double fee_bps,
    double slippage_bps,
):
    cdef Py_ssize_t n = open_px.shape[0]
    cdef cnp.ndarray[i8, ndim=1] desired = np.zeros(n, dtype=np.int8)
    cdef cnp.ndarray[i8, ndim=1] pos_change = np.zeros(n, dtype=np.int8)
    cdef cnp.ndarray[f64, ndim=1] bar_return = np.zeros(n, dtype=np.float64)
    cdef cnp.ndarray[f64, ndim=1] equity = np.empty(n, dtype=np.float64)
    cdef Py_ssize_t i
    cdef double cost_rate = (fee_bps + slippage_bps) / 10000.0
    cdef double sig_val, turnover, prev_desired = 0
    cdef i8 des

    cdef f64[:] op = open_px
    cdef f64[:] cp = close_px
    cdef i8[:] sig = signals
    cdef i8[:] des_a = desired
    cdef i8[:] pc = pos_change
    cdef f64[:] br = bar_return
    cdef f64[:] eq = equity

    for i in range(1, n):
        sig_val = sig[i - 1]
        if sig_val > 1:
            des_a[i] = 1
        elif sig_val < -1:
            des_a[i] = -1
        elif sig_val < 0:
            des_a[i] = -1
        elif sig_val > 0:
            des_a[i] = 1
        else:
            des_a[i] = 0

    des_a[0] = 0
    for i in range(n):
        des = des_a[i]
        if i == 0:
            pc[i] = des
        else:
            pc[i] = des - des_a[i - 1]
        turnover = abs(pc[i])
        if op[i] != 0.0:
            br[i] = des * (cp[i] / op[i] - 1.0)
        else:
            br[i] = 0.0
        br[i] -= turnover * cost_rate

    if n > 0:
        eq[0] = 1.0 + br[0]
        for i in range(1, n):
            eq[i] = eq[i - 1] * (1.0 + br[i])

    return bar_return, equity, desired
