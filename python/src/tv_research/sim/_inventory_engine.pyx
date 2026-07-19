# cython: boundscheck=False, wraparound=False, cdivision=True, nonecheck=False
"""Fractional inventory backtest — rebalance toward target each bar."""

import numpy as np
cimport numpy as cnp
from libc.math cimport fabs

ctypedef cnp.float64_t f64

cnp.import_array()


def run_inventory_backtest_arrays(
    cnp.ndarray[f64, ndim=1] open_px,
    cnp.ndarray[f64, ndim=1] close_px,
    cnp.ndarray[f64, ndim=1] targets,
    double fee_bps,
    double slippage_bps,
):
    cdef Py_ssize_t n = open_px.shape[0]
    cdef cnp.ndarray[f64, ndim=1] bar_return = np.zeros(n, dtype=np.float64)
    cdef cnp.ndarray[f64, ndim=1] equity = np.empty(n, dtype=np.float64)
    cdef cnp.ndarray[f64, ndim=1] inventory = np.zeros(n, dtype=np.float64)
    cdef Py_ssize_t i
    cdef double cost_rate = (fee_bps + slippage_bps) / 10000.0
    cdef double inv = 0.0
    cdef double target, delta, turnover, bar_pnl

    cdef f64[:] op = open_px
    cdef f64[:] cp = close_px
    cdef f64[:] tgt = targets
    cdef f64[:] br = bar_return
    cdef f64[:] eq = equity
    cdef f64[:] inv_a = inventory

    for i in range(n):
        target = tgt[i]
        delta = target - inv
        turnover = fabs(delta)
        inv += delta
        inv_a[i] = inv

        bar_pnl = 0.0
        if op[i] != 0.0:
            bar_pnl = inv * (cp[i] / op[i] - 1.0)
        br[i] = bar_pnl - turnover * cost_rate

    if n > 0:
        eq[0] = 1.0 + br[0]
        for i in range(1, n):
            eq[i] = eq[i - 1] * (1.0 + br[i])

    return bar_return, equity, inventory
