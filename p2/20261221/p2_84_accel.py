#!/usr/bin/env python3
"""Bit-exact C accelerator for the P2.84 calibration decoder.

Replaces p26.decision_matrix and p26.nussinov with identical arithmetic and
tie-breaking. Build the shared library with:
  gcc -O3 -shared -fPIC -o libp2_84_accel.so p2_84_accel.c
"""
from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LIB_PATH = HERE / "libp2_84_accel.so"
_lib = ctypes.CDLL(str(LIB_PATH))

_f32p = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
_i8p = np.ctypeslib.ndpointer(dtype=np.int8, flags="C_CONTIGUOUS")
_i32p = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")

_lib.decision_matrix_c.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                   ctypes.c_void_p, ctypes.c_float,
                                   ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
_lib.nussinov_c.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                            ctypes.c_void_p, ctypes.c_void_p]
_lib.nussinov_c.restype = ctypes.c_int


def decision_matrix(raw, bonus, ids, pool, temperature, length_thresholds, distance_offsets):
    raw = np.ascontiguousarray(raw, dtype=np.float32)
    bonus = np.ascontiguousarray(bonus, dtype=np.float32)
    n = len(ids)
    out = np.empty((n, n), dtype=np.float32)
    if pool is None:
        pool_ptr = None
    else:
        mask = np.zeros((n, n), dtype=np.int8)
        for i, j in pool:
            if 0 <= i < n and 0 <= j < n:
                mask[i, j] = 1
        mask = np.ascontiguousarray(mask)
        pool_ptr = mask.ctypes.data_as(ctypes.c_void_p)
    lthr = np.ascontiguousarray(length_thresholds, dtype=np.float32)
    doff = np.ascontiguousarray(distance_offsets, dtype=np.float32)
    _lib.decision_matrix_c(raw.ctypes.data_as(ctypes.c_void_p),
                           bonus.ctypes.data_as(ctypes.c_void_p), n,
                           pool_ptr, ctypes.c_float(temperature),
                           lthr.ctypes.data_as(ctypes.c_void_p),
                           doff.ctypes.data_as(ctypes.c_void_p),
                           out.ctypes.data_as(ctypes.c_void_p))
    return out


def nussinov(scores, min_loop=3):
    scores = np.ascontiguousarray(scores, dtype=np.float32)
    n = scores.shape[0]
    pi = np.empty(2 * n + 4, dtype=np.int32)
    pj = np.empty(2 * n + 4, dtype=np.int32)
    count = _lib.nussinov_c(scores.ctypes.data_as(ctypes.c_void_p), n, int(min_loop),
                            pi.ctypes.data_as(ctypes.c_void_p),
                            pj.ctypes.data_as(ctypes.c_void_p))
    if count < 0:
        raise RuntimeError("nussinov_c failed")
    return [(int(pi[k]), int(pj[k])) for k in range(count)]


def patch(p25, p26):
    """Patch module globals used by p26.evaluate and p31/v9 calibration."""
    p25.nussinov = nussinov
    p26.nussinov = nussinov
    p26.decision_matrix = decision_matrix
    return p25, p26
