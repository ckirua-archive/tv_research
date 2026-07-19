# cython: boundscheck=False, wraparound=False, cdivision=True, nonecheck=False
"""Cython OFIF zone tracker."""

import numpy as np
cimport numpy as cnp
ctypedef cnp.float64_t f64
ctypedef cnp.int32_t i32
ctypedef cnp.int8_t i8
ctypedef cnp.uint8_t u8

cnp.import_array()

ZONE_TOP = 1
ZONE_BOTTOM = 2


cdef inline bint _intersects(double high, double low, double top, double bot) nogil:
    return low <= top and high >= bot


def compute_ofif_arrays(
    cnp.ndarray[f64, ndim=1] open_,
    cnp.ndarray[f64, ndim=1] high,
    cnp.ndarray[f64, ndim=1] low,
    cnp.ndarray[f64, ndim=1] close,
    int max_zones,
):
    cdef Py_ssize_t n = open_.shape[0]
    cdef int cap = max_zones if max_zones > 0 else 1
    cdef int i, j, slot, z_count = 0, z_head = 0
    cdef int n_top, n_bottom, kind, created
    cdef double top_v, bot_v
    cdef double best_top_bottom, best_top_top, best_top_bot
    cdef double best_bottom_top, best_bottom_top_v, best_bottom_bot
    cdef bint has_top_pick, has_bottom_pick

    cdef cnp.ndarray[i32, ndim=1] top_active = np.zeros(n, dtype=np.int32)
    cdef cnp.ndarray[i32, ndim=1] bottom_active = np.zeros(n, dtype=np.int32)
    cdef cnp.ndarray[f64, ndim=1] nearest_top_top = np.full(n, np.nan, dtype=np.float64)
    cdef cnp.ndarray[f64, ndim=1] nearest_top_bottom = np.full(n, np.nan, dtype=np.float64)
    cdef cnp.ndarray[f64, ndim=1] nearest_bottom_top = np.full(n, np.nan, dtype=np.float64)
    cdef cnp.ndarray[f64, ndim=1] nearest_bottom_bottom = np.full(n, np.nan, dtype=np.float64)
    cdef cnp.ndarray[u8, ndim=1] touch_top = np.zeros(n, dtype=np.uint8)
    cdef cnp.ndarray[u8, ndim=1] touch_bottom = np.zeros(n, dtype=np.uint8)

    cdef cnp.ndarray[i8, ndim=1] z_kind = np.zeros(cap, dtype=np.int8)
    cdef cnp.ndarray[f64, ndim=1] z_top = np.zeros(cap, dtype=np.float64)
    cdef cnp.ndarray[f64, ndim=1] z_bottom = np.zeros(cap, dtype=np.float64)
    cdef cnp.ndarray[i32, ndim=1] z_created = np.zeros(cap, dtype=np.int32)
    cdef cnp.ndarray[u8, ndim=1] z_filled = np.zeros(cap, dtype=np.uint8)

    cdef f64[:] o = open_
    cdef f64[:] h = high
    cdef f64[:] l = low
    cdef f64[:] c = close
    cdef i32[:] ta = top_active
    cdef i32[:] ba = bottom_active
    cdef f64[:] ntt = nearest_top_top
    cdef f64[:] ntb = nearest_top_bottom
    cdef f64[:] nbt = nearest_bottom_top
    cdef f64[:] nbb = nearest_bottom_bottom
    cdef u8[:] tt = touch_top
    cdef u8[:] tb = touch_bottom
    cdef i8[:] zk = z_kind
    cdef f64[:] zt = z_top
    cdef f64[:] zb = z_bottom
    cdef i32[:] zcr = z_created
    cdef u8[:] zfl = z_filled

    for i in range(n):
        if i >= 2:
            if l[i - 2] <= o[i - 1] and h[i] >= c[i - 1] and l[i - 2] > h[i]:
                if z_count < cap:
                    slot = (z_head + z_count) % cap
                    z_count += 1
                else:
                    slot = z_head
                    z_head = (z_head + 1) % cap
                zk[slot] = ZONE_TOP
                zt[slot] = l[i - 2]
                zb[slot] = h[i]
                zcr[slot] = i
                zfl[slot] = 0

            if h[i - 2] >= o[i - 1] and l[i] <= c[i - 1] and l[i] > h[i - 2]:
                if z_count < cap:
                    slot = (z_head + z_count) % cap
                    z_count += 1
                else:
                    slot = z_head
                    z_head = (z_head + 1) % cap
                zk[slot] = ZONE_BOTTOM
                zt[slot] = l[i]
                zb[slot] = h[i - 2]
                zcr[slot] = i
                zfl[slot] = 0

        n_top = 0
        n_bottom = 0
        best_top_bottom = np.inf
        best_top_top = np.nan
        best_top_bot = np.nan
        best_bottom_top = -np.inf
        best_bottom_top_v = np.nan
        best_bottom_bot = np.nan
        has_top_pick = 0
        has_bottom_pick = 0

        for j in range(z_count):
            slot = (z_head + j) % cap
            if zfl[slot]:
                continue

            kind = zk[slot]
            top_v = zt[slot]
            bot_v = zb[slot]
            created = zcr[slot]

            if i > created and _intersects(h[i], l[i], top_v, bot_v):
                zfl[slot] = 1
                if kind == ZONE_TOP:
                    tt[i] = 1
                else:
                    tb[i] = 1
                continue

            if kind == ZONE_TOP:
                n_top += 1
                if bot_v >= h[i] and bot_v < best_top_bottom:
                    best_top_bottom = bot_v
                    best_top_top = top_v
                    best_top_bot = bot_v
                    has_top_pick = 1
                elif not has_top_pick:
                    best_top_bottom = bot_v
                    best_top_top = top_v
                    best_top_bot = bot_v
                    has_top_pick = 1
            else:
                n_bottom += 1
                if top_v <= l[i] and top_v > best_bottom_top:
                    best_bottom_top = top_v
                    best_bottom_top_v = top_v
                    best_bottom_bot = bot_v
                    has_bottom_pick = 1
                elif not has_bottom_pick:
                    best_bottom_top = top_v
                    best_bottom_top_v = top_v
                    best_bottom_bot = bot_v
                    has_bottom_pick = 1

        ta[i] = n_top
        ba[i] = n_bottom
        if has_top_pick:
            ntt[i] = best_top_top
            ntb[i] = best_top_bot
        if has_bottom_pick:
            nbt[i] = best_bottom_top_v
            nbb[i] = best_bottom_bot

    return (
        top_active,
        bottom_active,
        nearest_top_top,
        nearest_top_bottom,
        nearest_bottom_top,
        nearest_bottom_bottom,
        touch_top.astype(np.bool_),
        touch_bottom.astype(np.bool_),
    )
