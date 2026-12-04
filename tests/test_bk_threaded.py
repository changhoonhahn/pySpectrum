'''
Check that Bk_periodic_threaded reproduces Bk_periodic.

The two use the same estimator. The threaded version stores the k-shells in
float32 (they come out of a complex64 FFT, so nothing is lost) and sums the
triangles in float64 in a different order, so the outputs should agree up to
double-precision rounding (~1e-12), and the threaded version should be
bit-identical for any number of threads.

Run with pytest, or as a script to also see timings and the differences:

    python tests/test_bk_threaded.py [nthreads]

Note: Bk_periodic holds 41 float64 Ngrid=360 shells (~15 GB of memory).
'''
import os
import time

import h5py
import numpy as np

try:
    import pytest
    numba = pytest.importorskip('numba')
except ImportError:  # running as a script without pytest
    import numba

from pyspectrum import dat_dir
from pyspectrum import pyspectrum as PyS

Lbox = 2600.
KEYS_EXACT = ('i_k1', 'i_k2', 'i_k3', 'counts', 'p0k_sn')
KEYS_CLOSE = ('p0k1', 'p0k2', 'p0k3', 'b123_sn', 'b123', 'q123')
# Tolerance on the differences, measured relative to the magnitude of what the
# estimator actually sums: P(k) + 1/nbar and B(k1,k2,k3) + B_shotnoise, i.e. before
# the shot-noise subtraction. After the subtraction some triangles have |B| ~ 1e-5
# of the shot noise, and a plain relative difference there just measures the
# cancellation. Double-precision rounding gives ~1e-12; summing in single
# precision would give ~1e-5.
RTOL = 1e-10


def _scales(ref):
    '''scale of the raw (pre shot-noise subtraction) value of each output'''
    sc = {key: np.abs(ref[key]) + ref['p0k_sn'] for key in ('p0k1', 'p0k2', 'p0k3')}
    sc['b123_sn'] = np.abs(ref['b123_sn'])
    sc['b123'] = np.abs(ref['b123']) + ref['b123_sn']
    p1, p2, p3 = ref['p0k1'], ref['p0k2'], ref['p0k3']
    sc['q123'] = sc['b123'] / np.abs(p1 * p2 + p1 * p3 + p2 * p3)
    return sc


def _test_box():
    with h5py.File(os.path.join(dat_dir(), 'test_box.hdf5'), 'r') as f:
        return f['xyz'][...].T  # (3, N)


def compare(old, new, verbose=False):
    '''max difference per key between two bispectrum dicts, relative to the scale
    of the raw estimator output (see RTOL); 0 for keys that are identical.'''
    sc = _scales(old)
    out = {}
    for key in KEYS_EXACT + KEYS_CLOSE:
        a, b = np.asarray(old[key], float), np.asarray(new[key], float)
        assert a.shape == b.shape, (key, a.shape, b.shape)
        if np.array_equal(a, b):
            out[key] = 0.
            if verbose: print('%-8s identical' % key)
            continue
        assert key in KEYS_CLOSE, key
        d = np.abs(a - b)
        out[key] = np.max(d / sc[key])
        if verbose:
            print('%-8s difference / raw scale: max = %.1e, median = %.1e   '
                  '(plain relative: max = %.1e, median = %.1e)'
                  % (key, out[key], np.median(d / sc[key]), np.max(d / np.abs(a)),
                     np.median(d / np.abs(a))))
    return out


_cache = {}


def _threaded():
    if 'new' not in _cache:
        _cache['xyz'] = _test_box()
        _cache['new'] = PyS.Bk_periodic_threaded(_cache['xyz'], Lbox=Lbox)
    return _cache['xyz'], _cache['new']


def test_matches_Bk_periodic():
    xyz, threaded = _threaded()
    old = PyS.Bk_periodic(xyz, Lbox=Lbox, fft='pyfftw')
    diff = compare(old, threaded)
    for key in KEYS_EXACT:
        assert diff[key] == 0., key
    for key in KEYS_CLOSE:
        assert diff[key] < RTOL, (key, diff[key])


def test_thread_count_invariant():
    xyz, threaded = _threaded()
    other = PyS.Bk_periodic_threaded(xyz, Lbox=Lbox, nthreads=2)
    for key in KEYS_EXACT + KEYS_CLOSE:
        assert np.array_equal(threaded[key], other[key]), key


if __name__ == '__main__':
    import sys
    nthreads = int(sys.argv[1]) if len(sys.argv) > 1 else numba.get_num_threads()
    xyz = _test_box()
    print('test box: N = %i, Lbox = %.0f' % (xyz.shape[1], Lbox), flush=True)

    PyS.Bk_periodic_threaded(xyz[:, :1000], Lbox=Lbox, nthreads=nthreads)  # compile
    T = {}
    t0 = time.time()
    new = PyS.Bk_periodic_threaded(xyz, Lbox=Lbox, nthreads=nthreads, timing=T)
    print('Bk_periodic_threaded (%i threads): %.1f s  %s'
          % (nthreads, time.time() - t0, {k: round(v, 1) for k, v in T.items()}), flush=True)

    new2 = PyS.Bk_periodic_threaded(xyz, Lbox=Lbox, nthreads=2)
    same = all(np.array_equal(new[k], new2[k]) for k in KEYS_EXACT + KEYS_CLOSE)
    print('%i threads vs 2 threads: %s' % (nthreads, 'bit-identical' if same else 'DIFFERENT'),
          flush=True)

    t0 = time.time()
    old = PyS.Bk_periodic(xyz, Lbox=Lbox, fft='pyfftw')
    print('Bk_periodic: %.1f s' % (time.time() - t0), flush=True)
    diff = compare(old, new, verbose=True)
    ok = same and all(diff[k] == 0. for k in KEYS_EXACT) and all(diff[k] < RTOL for k in KEYS_CLOSE)
    print('PASS' if ok else 'FAIL')
    sys.exit(0 if ok else 1)
