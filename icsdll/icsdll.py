# icsdll.py

# Copyright (c) 2016-2026, Christoph Gohlke
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice,
#    this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

# Any code or documentation derived from this source or its documentation,
# including ports, translations, and reimplementations, whether produced by
# humans or AI, MUST retain the above copyright notice and the license text.

"""Interface to the image correlation spectroscopy library ICSx64.dll.

ICSdll is a Python ctypes interface to the Image Correlation Spectroscopy
Dynamic Link Library (ICSx64.dll) developed at the Laboratory for Fluorescence
Dynamics (LFD) for the Globals for Images SimFCS software.

ICSx64.dll is implemented in C++ using the Intel(r) oneAPI Math Kernel Library
and OpenMP. It provides functions and classes for the analysis of fluorescence
time series data:

- 1D, 2D, and 3D auto- and cross-correlation
- Image pair correlation function (ipCF)
- Airy detector pair correlation function (apCF)
- Image mean square displacement (iMSD)
- Line spatio-temporal image correlation spectroscopy (lSTICS)
- Fit 1D pair correlation functions to the results of ipCF analysis
- Subtract immobile fractions
- Correct photo-bleaching
- 1D DFTs of image stack

:Author: `Christoph Gohlke <https://www.cgohlke.com>`_
:License: BSD-3-Clause
:Version: 2026.12.16
:DOI: `10.5281/zenodo.25221332 <https://doi.org/10.5281/zenodo.25221332>`_

Quickstart
----------

Install the icsdll package and all dependencies from the
`Python Package Index <https://pypi.org/project/icsdll/>`_::

    python -m pip install -U icsdll

The package is available on Windows 64-bit Intel and AMD architectures only.

See the `Documentation <https://www.cgohlke.com/docs/icsdll/>`_
and C++ source code for using the programming interface.

Source code and support are available on
`GitHub <https://github.com/cgohlke/icsdll>`_.

Requirements
------------

This revision was tested with the following requirements and dependencies
(other versions may work):

- `CPython <https://www.python.org>`_ 3.12, 3.13, 3.14, 3.15, win-amd64
- `Numpy <https://pypi.org/project/numpy>`_ 2.5.5
- `Intel(r) oneAPI Math Kernel Library <https://software.intel.com/mkl>`_
  2026.2 (build)
- `Visual Studio 2026 C++ compiler <https://visualstudio.microsoft.com/>`_
  (build)

Revisions
---------

2026.12.16

- Fix buffer overflow in yxt_dft.
- Fix ipcf output shape for points not centered on origin.
- Fix rfftnd.lstics and rfftnd.imsd passing byte strides (breaking).
- Fix ndpointer accepting None for required arguments.
- Fix zyx_deconv (initialization, PSF centering and normalization).
- Fix race condition in yxt.ipcf.
- Fix lstics block validation for asymmetric lines.
- Remove xyt alias for yxt (breaking).
- Make npoints argument of circle keyword-only (breaking).
- Report memory errors and exceptions from OpenMP regions.
- Validate array shapes, dtypes, and lengths before calling DLL functions.
- Return float64 from yxt_dft for all int32 input.
- Default zyx_deconv output dtype to float64 for float64 input.
- Raise ValueError for unsupported dtypes and smooth in yxt_correct_bleaching.
- Add public IcsDll class for interfacing with the C++ library.
- Add type hints.
- Improve documentation, switch to Google style (Python) and Doxygen (C++).
- Drop support for Python 3.11 and numpy 2.0 (SPEC0).
- Support Python 3.15.
- Rebuild package with oneAPI MKL 2026.2.

2026.3.3

- Rename class xyt to yxt to match the C API (breaking).
- Enforce keyword-only arguments (breaking).
- Fix code review issues.
- Improve documentation.
- Rebuild package with oneAPI MKL 2025.3.

2025.8.8

- …

Refer to the CHANGES file for older revisions
and the ics.h header for C++ library changes.

Notes
-----

ICSdll was developed, built, and tested on 64-bit Windows only.

The API is not stable and might change between revisions.

References
----------

1. `ipcf.ipynb <https://github.com/cgohlke/ipcf.ipynb>`_,
   Pair correlation function analysis of fluorescence fluctuations in
   big image time series using Python.
2. `Globals for Images SimFCS <https://www.lfd.uci.edu/globals/>`_,
   Software for fluorescence image acquisition, analysis, and simulation.
3. `Globals for Airyscan <https://www.lfd.uci.edu/globals/>`_,
   Image correlation analysis for the ZEISS(tm) LSM 880 Airyscan detector.

"""

from __future__ import annotations

__version__ = '2026.12.16'

__all__ = [
    'API',
    'IcsDll',
    'IcsError',
    '__version__',
    'bins2times',
    'circle',
    'ipcf_nlsp_1dpcf',
    'logbins',
    'nextpow2',
    'nlsp',
    'numpy_correlate',
    'numpy_correlate1d',
    'points2distances',
    'radial',
    'rfftnd',
    'yxt',
    'yxt_apcf',
    'yxt_correct_bleaching',
    'yxt_dft',
    'yxt_imsd',
    'yxt_ipcf',
    'yxt_lstics',
    'yxt_subtract_immobile',
    'zyx_deconv',
]

import ctypes
import math
import os
import warnings
from ctypes import (
    POINTER,
    c_char_p,
    c_double,
    c_float,
    c_int,
    c_int32,
    c_int64,
    c_size_t,
    c_ssize_t,
)
from typing import TYPE_CHECKING, override

import numpy

if TYPE_CHECKING:
    from collections.abc import Callable, Container, Iterator, Sequence
    from types import TracebackType
    from typing import Any, Literal, Self

    from numpy.typing import ArrayLike, DTypeLike, NDArray


class IcsDll(ctypes.CDLL):
    """Ctypes interface to ICSx64 DLL.

    A module-level instance is available as :py:obj:`API`.

    Constants of the DLL are available as attributes,
    for example :py:attr:`IcsDll.MODE_FCS`.

    Parameters:
        dllname:
            Path to DLL.
            Defaults to ``ICSx64.dll`` in the package directory.

    """

    VERSION: str
    """Version of ICSx64 DLL."""

    FALSE: int = 0
    """Boolean false value of DLL."""

    TRUE: int = 1
    """Boolean true value of DLL."""

    OK: int = 0
    """Return code for success."""

    ERROR: int = -1
    """Return code for unspecified error."""

    VALUE_ERROR: int = -2
    """Return code for invalid argument value."""

    MEMORY_ERROR: int = -3
    """Return code for failed memory allocation."""

    NOTIMPLEMENTED_ERROR: int = -4
    """Return code for not implemented feature."""

    VALUE_ERROR1: int = -201
    """Return code for specific invalid argument value 1."""

    VALUE_ERROR2: int = -202
    """Return code for specific invalid argument value 2."""

    VALUE_ERROR3: int = -203
    """Return code for specific invalid argument value 3."""

    VALUE_ERROR4: int = -204
    """Return code for specific invalid argument value 4."""

    VALUE_ERROR5: int = -205
    """Return code for specific invalid argument value 5."""

    VALUE_ERROR6: int = -206
    """Return code for specific invalid argument value 6."""

    VALUE_ERROR7: int = -207
    """Return code for specific invalid argument value 7."""

    VALUE_ERROR8: int = -208
    """Return code for specific invalid argument value 8."""

    VALUE_ERROR9: int = -209
    """Return code for specific invalid argument value 9."""

    MODE_DEFAULT: int = 0
    """Correlation mode without normalization, centered on zero lag."""

    MODE_TIME: int = 1
    """Flag disabling centering of correlations along axis 0 (time).

    Same as :py:attr:`IcsDll.AXIS0`.
    """

    MODE_FCS: int = 2
    """Flag normalizing correlations by product of means minus 1."""

    MODE_CC: int = 4
    """Flag preallocating buffer for cross-correlation."""

    AXIS0: int = 1
    """Flag disabling centering of correlations along axis 0."""

    AXIS1: int = 8
    """Flag disabling centering of correlations along axis 1."""

    AXIS2: int = 16
    """Flag disabling centering of correlations along axis 2."""

    MASK_DEFAULT: int = 0
    """Default mask mode.

    Same as :py:attr:`IcsDll.MASK_ANY`.
    """

    MASK_ANY: int = 0
    """Mask mode selecting blocks with any non-zero mask value."""

    MASK_FIRST: int = 1
    """Mask mode selecting blocks with non-zero first mask value."""

    MASK_CENTER: int = 2
    """Mask mode selecting blocks with non-zero center mask value."""

    MASK_ALL: int = 4
    """Mask mode selecting blocks with all mask values non-zero."""

    MASK_CLEAR: int = 32
    """Flag zeroing output of blocks not selected by mask."""

    RADIUS: int = 1
    """Radial line mode with lines starting at center."""

    DIAMETER: int = 2
    """Radial line mode with lines centered on center."""

    NLSP_ND: int = 1
    """Reserved nonlinear least squares model. Not supported."""

    NLSP_1DPCF: int = 100
    """Nonlinear least squares model of 1D pair correlation function."""

    ICS_DECONV_DEFAULT: int = 1
    """Default deconvolution algorithm.

    Same as :py:attr:`IcsDll.ICS_DECONV_RICHARDSON_LUCY`.

    """

    ICS_DECONV_RICHARDSON_LUCY: int = 1
    """Richardson-Lucy deconvolution algorithm."""

    ICS_DECONV_WIENER: int = 2
    """Wiener deconvolution algorithm. Not implemented."""

    ICS_DECONV_NOPAD: int = 256
    """Flag padding image only to next power of two for deconvolution."""

    DTYPES: dict[str, str]
    """Map of NumPy dtype characters to DLL function name suffixes."""

    _name_: str

    def __init__(self, dllname: str | None = None) -> None:
        # load DLL and set constants and function prototypes
        self._name_ = 'ICSx64.dll' if dllname is None else dllname
        if dllname is None:
            dllname = os.path.join(os.path.dirname(__file__), self._name_)

        super().__init__(dllname)

        # set constants and function prototypes of ICSx64 DLL
        c_ssize_t_p = POINTER(c_ssize_t)
        c_double_p = POINTER(c_double)
        handle_t = c_size_t

        version = c_char_p.in_dll(self, 'ICS_VERSION').value
        assert version is not None
        self.VERSION = version.decode('ascii')

        self.DTYPES = {
            'l': 'i',
            'i': 'i',
            'h': 'h',
            'H': 'H',
            'd': 'd',
            'f': 'f',
        }

        def ndpointer(
            *,
            dtype: DTypeLike | None = None,
            ndim: int | None = None,
            shape: tuple[int, ...] | None = None,
            flags: Literal['C_CONTIGUOUS'] | None = None,
            null: bool = False,
        ) -> type:
            # return numpy.ctypes.ndpointer type, also accepting None
            # numpy stubs do not accept an optional shape, split by overload
            if shape is None:
                cls = numpy.ctypeslib.ndpointer(dtype, ndim, None, flags)
            else:
                cls = numpy.ctypeslib.ndpointer(
                    dtype, ndim, shape=shape, flags=flags
                )
            if not null:
                return cls

            def from_param(cls_: type, param: Any) -> Any:
                del cls_  # unused
                if param is None:
                    return param
                return cls.from_param(param)

            # subclass to not modify ndpointer types cached by numpy
            return type(
                cls.__name__ + '_or_null',
                (cls,),
                {'from_param': classmethod(from_param)},
            )

        def outer(
            a: str, b: str, /, skip: Container[tuple[str, str]] = ()
        ) -> Iterator[tuple[str, str]]:
            # generate pairs of elements from a and b, skipping those in skip
            return ((x, y) for x in a for y in b if (x, y) not in skip)

        # rfft#d_ functions
        for nd in (1, 2, 3):
            rfftnd = f'rfft{nd}d_'

            func = getattr(self, rfftnd + 'new')
            func.argtypes = [c_ssize_t] * nd + [c_int]
            func.restype = handle_t

            func = getattr(self, rfftnd + 'del')
            func.argtypes = [handle_t]
            func.restype = None

            func = getattr(self, rfftnd + 'mode')
            func.argtypes = [handle_t, c_int]
            func.restype = None

            for i, o in outer('dfihH', 'df'):
                ai = ndpointer(dtype=i, ndim=nd)
                ao = ndpointer(dtype=o, ndim=nd)

                func = getattr(self, rfftnd + f'autocorrelate_{i}{o}')
                func.argtypes = [handle_t, ai, ao, c_ssize_t_p]
                func.restype = c_int

                func = getattr(self, rfftnd + f'crosscorrelate_{i}{o}')
                func.argtypes = [
                    handle_t,
                    ai,
                    ai,
                    ao,
                    c_ssize_t_p,
                    c_ssize_t_p,
                ]
                func.restype = c_int

        # rfft2d_lstics
        for o in 'fd':
            func = getattr(self, f'rfft2d_lstics_{o}')
            func.restype = c_int
            func.argtypes = [
                handle_t,
                ndpointer(dtype=numpy.float64, ndim=3),  # data
                ndpointer(dtype=numpy.float64, ndim=3, null=True),  # channel
                c_ssize_t_p,  # strides in units of double
                ndpointer(dtype=o, ndim=2),  # out
                c_ssize_t_p,  # outstrides
                ndpointer(dtype=numpy.intp, ndim=2, flags='C_CONTIGUOUS'),
                ndpointer(dtype=numpy.intp, ndim=1),  # bins
                c_ssize_t,  # nbins
                c_double,  # filter
            ]

        # rfft3d_imsd
        for o in 'fd':
            func = getattr(self, f'rfft3d_imsd_{o}')
            func.restype = c_int
            func.argtypes = [
                handle_t,
                ndpointer(dtype=numpy.float64, ndim=3),  # data
                ndpointer(dtype=numpy.float64, ndim=3, null=True),  # channel
                c_ssize_t_p,  # strides in units of double
                ndpointer(dtype=o, ndim=3),  # out
                c_ssize_t_p,  # outstrides
                ndpointer(dtype=numpy.intp, ndim=1),  # bins
                c_ssize_t,  # nbins
                c_double,  # filter
            ]

        # nlsp class
        # TODO: test nlsp_ functions
        self.nlsp_new.restype = handle_t
        self.nlsp_new.argtypes = [c_int, c_ssize_t_p]

        self.nlsp_del.restype = None
        self.nlsp_del.argtypes = [handle_t]

        self.nlsp_get.restype = c_int
        self.nlsp_get.argtypes = [
            handle_t,
            c_ssize_t_p,
            c_ssize_t_p,
            c_double_p,
            c_double_p,
        ]

        self.nlsp_set.restype = c_int
        self.nlsp_set.argtypes = [
            handle_t,
            c_ssize_t,
            c_ssize_t,
            ndpointer(dtype=numpy.float64, shape=(6,), null=True),
            c_double,
            c_double,
        ]

        for dt in 'fd':
            func = getattr(self, f'nlsp_eval_{dt}')
            func.restype = c_int
            func.argtypes = [handle_t, ndpointer(dtype=dt), c_ssize_t_p]

            func = getattr(self, f'nlsp_solve_{dt}')
            func.restype = c_int
            func.argtypes = [
                handle_t,
                ndpointer(dtype=dt),  # data
                c_ssize_t_p,  # strides
                ndpointer(dtype=numpy.float64, ndim=1),  # extra
                ndpointer(dtype=numpy.float64, ndim=1, null=True),  # guess
                ndpointer(dtype=numpy.float64, ndim=1, null=True),  # bounds
                ndpointer(dtype=numpy.float64, ndim=1, null=True),  # datasolut
            ]

        # yxt class
        self.yxt_new.restype = handle_t
        self.yxt_new.argtypes = [c_ssize_t_p]

        self.yxt_del.restype = None
        self.yxt_del.argtypes = [handle_t]

        self.yxt_get_buffer.restype = c_double_p
        self.yxt_get_buffer.argtypes = [handle_t, c_ssize_t_p, c_ssize_t_p]

        for ti, to in outer('dfihH', 'df'):
            # yxt_ipcf_*
            func = getattr(self, f'yxt_ipcf_{ti}{to}')
            func.restype = c_int
            func.argtypes = [
                handle_t,
                ndpointer(dtype=ti, ndim=3),  # data
                ndpointer(dtype=ti, ndim=3, null=True),  # channel
                c_ssize_t_p,  # strides
                ndpointer(dtype=to, ndim=4),  # out
                c_ssize_t_p,  # outstrides
                ndpointer(dtype=numpy.intp, ndim=1),  # points
                c_ssize_t,  # npoints
                ndpointer(dtype=numpy.intp, ndim=1),  # bins
                c_ssize_t,  # nbins
                c_double,  # threshold
                c_double,  # filter
                c_int,  # nthreads
            ]

            # yxt_apcf_*
            func = getattr(self, f'yxt_apcf_{ti}{to}')
            func.restype = c_int
            func.argtypes = [
                handle_t,
                ndpointer(dtype=ti, ndim=2),  # data
                c_ssize_t_p,  # strides
                ndpointer(dtype=to, ndim=3),  # out
                c_ssize_t_p,  # outstrides
                ndpointer(dtype=numpy.intp, ndim=1),  # bins
                c_ssize_t,  # nbins
                c_int,  # autocorr
                c_double,  # filter
                c_int,  # nthreads
            ]

            # yxt_imsd_*
            func = getattr(self, f'yxt_imsd_{ti}{to}')
            func.restype = c_int
            func.argtypes = [
                handle_t,
                ndpointer(dtype=ti, ndim=3, null=True),  # data
                c_ssize_t_p,  # strides
                ndpointer(dtype=ti, ndim=3, null=True),  # data1
                c_ssize_t_p,  # strides1
                ndpointer(dtype=numpy.int32, ndim=2, null=True),  # mask
                c_ssize_t_p,  # maskstrides
                c_int,  # maskmode
                ndpointer(dtype=to, ndim=5),  # out
                c_ssize_t_p,  # outstrides
                c_ssize_t_p,  # blocks
                ndpointer(dtype=numpy.intp, ndim=1, null=True),  # bins
                c_ssize_t,  # nbins
                c_double,  # filter
                c_int,  # nthreads
            ]

            # yxt_lstics_*
            func = getattr(self, f'yxt_lstics_{ti}{to}')
            func.restype = c_int
            func.argtypes = [
                handle_t,
                ndpointer(dtype=ti, ndim=3, null=True),  # data
                c_ssize_t_p,  # strides
                ndpointer(dtype=ti, ndim=3, null=True),  # data1
                c_ssize_t_p,  # strides1
                ndpointer(dtype=numpy.int32, ndim=2, null=True),  # mask
                c_ssize_t_p,  # maskstrides
                c_int,  # maskmode
                ndpointer(dtype=to, ndim=5),  # out
                c_ssize_t_p,  # outstrides
                ndpointer(dtype=numpy.intp, ndim=3),  # lines
                c_ssize_t_p,  # lineshape
                c_ssize_t_p,  # blocks
                ndpointer(dtype=numpy.intp, ndim=1),  # bins
                c_ssize_t,  # nbins
                c_double,  # filter
                c_int,  # nthreads
            ]

        # ipcf_nlsp_1dpcf
        for dt in 'f':
            func = getattr(self, f'ipcf_nlsp_1dpcf_{dt}')
            func.restype = c_int
            func.argtypes = [
                ndpointer(dtype=dt, ndim=4),  # ipcf
                c_ssize_t_p,  # shape
                c_ssize_t_p,  # strides
                ndpointer(dtype=dt, ndim=1),  # times
                ndpointer(dtype=dt, ndim=1),  # distances
                ndpointer(dtype=dt, ndim=1),  # args
                ndpointer(dtype=dt, ndim=1, null=True),  # bounds
                ndpointer(dtype=dt, ndim=4, null=True),  # ix
                c_ssize_t_p,  # stridesx
                ndpointer(dtype=dt, ndim=4, null=True),  # ifx
                c_ssize_t_p,  # stridesfx
                ndpointer(dtype=dt, ndim=4, null=True),  # status
                c_ssize_t_p,  # stridestatus
                ndpointer(dtype=dt, ndim=1, null=True),  # settings
                c_int,  # average (bool)
                c_int,  # nthreads
            ]

        # subtract_immobile, yxt_correct_bleaching
        for dt in 'ihH':
            ai = ndpointer(dtype=dt, ndim=3)

            func = getattr(self, f'yxt_subtract_immobile_{dt}')
            func.argtypes = [ai, c_ssize_t_p, c_ssize_t_p, c_int]
            func.restype = c_int

            func = getattr(self, f'yxt_correct_bleaching_{dt}')
            func.argtypes = [
                ai,
                c_ssize_t_p,
                c_ssize_t_p,
                ndpointer(dtype=numpy.float64, ndim=2),
                c_ssize_t_p,
                c_double,
                c_int,
            ]
            func.restype = c_int

        # yxt_dft
        for ti, to in outer('dfihH', 'df', skip={('d', 'f'), ('f', 'd')}):
            func = getattr(self, f'yxt_dft_{ti}{to}')
            func.restype = c_int
            func.argtypes = [
                ndpointer(dtype=ti, ndim=3),  # data
                c_ssize_t_p,  # shape
                c_ssize_t_p,  # strides
                ndpointer(dtype=to, ndim=3),  # out
                c_ssize_t_p,  # outshape
                c_ssize_t_p,  # outstrides
                c_int,  # nthreads
            ]

        # zyx_deconv
        try:
            for ti, to in (('f', 'f'), ('d', 'd'), ('H', 'f')):
                # outer('fH', 'f')
                func = getattr(self, f'zyx_deconv_{ti}{to}')
                func.restype = c_int
                func.argtypes = [
                    ndpointer(dtype=ti, ndim=3),  # image
                    c_ssize_t_p,  # shape
                    c_ssize_t_p,  # strides
                    ndpointer(dtype=ti, ndim=3),  # psf
                    c_ssize_t_p,  # shape
                    c_ssize_t_p,  # strides
                    ndpointer(dtype=to, ndim=3),  # out
                    c_ssize_t_p,  # outshape
                    c_ssize_t_p,  # outstrides
                    c_int,  # niter
                    c_int,  # mode
                    c_int,  # nthreads
                ]
        except AttributeError:
            pass

        # helper functions
        self.radial.restype = c_ssize_t
        self.radial.argtypes = [
            ndpointer(dtype=numpy.intp, ndim=3),
            c_ssize_t,
            c_ssize_t,
            ndpointer(dtype=numpy.float64, ndim=1),
            c_int,
        ]

        self.circle.restype = c_ssize_t
        self.circle.argtypes = [
            c_ssize_t,
            ndpointer(dtype=numpy.intp, ndim=2, null=True),
            c_ssize_t,
        ]

        self.logbins.restype = c_ssize_t
        self.logbins.argtypes = [
            c_ssize_t,
            c_ssize_t,
            ndpointer(dtype=numpy.intp, ndim=1),
        ]

        self.points2distances_f.restype = c_float
        self.points2distances_f.argtypes = [
            ndpointer(dtype=numpy.intp, ndim=2),
            c_ssize_t,
            c_float,
            ndpointer(dtype=numpy.float32, ndim=1),
        ]

        self.points2distances_d.restype = c_double
        self.points2distances_d.argtypes = [
            ndpointer(dtype=numpy.intp, ndim=2),
            c_ssize_t,
            c_double,
            ndpointer(dtype=numpy.float64, ndim=1),
        ]

        self.bins2times_f.restype = c_int
        self.bins2times_f.argtypes = [
            ndpointer(dtype=numpy.intp, ndim=1),
            c_ssize_t,
            c_float,
            ndpointer(dtype=numpy.float32, ndim=1),
        ]

        self.bins2times_d.restype = c_int
        self.bins2times_d.argtypes = [
            ndpointer(dtype=numpy.intp, ndim=1),
            c_ssize_t,
            c_double,
            ndpointer(dtype=numpy.float64, ndim=1),
        ]

        self.nextpow2_i.restype = c_int32
        self.nextpow2_i.argtypes = [c_int32]

        self.nextpow2_q.restype = c_int64
        self.nextpow2_q.argtypes = [c_int64]

    @override
    def __repr__(self) -> str:
        return f'{type(self).__name__}({self._name_!r})'


API = IcsDll()
"""Public instance of :py:class:`IcsDll` for accessing the ICSx64 DLL."""


class IcsError(RuntimeError):
    """Exception raised when ICSx64 DLL function returns error code."""

    def __init__(
        self,
        func: Callable[..., Any],
        err: int | None,
        /,
    ) -> None:
        msg = {
            None: 'NULL',
            API.OK: 'OK',
            API.ERROR: 'ERROR',
            API.VALUE_ERROR: 'VALUE_ERROR',
            API.MEMORY_ERROR: 'MEMORY_ERROR',
            API.NOTIMPLEMENTED_ERROR: 'NOTIMPLEMENTED_ERROR',
            API.VALUE_ERROR1: 'VALUE_ERROR1',
            API.VALUE_ERROR2: 'VALUE_ERROR2',
            API.VALUE_ERROR3: 'VALUE_ERROR3',
            API.VALUE_ERROR4: 'VALUE_ERROR4',
            API.VALUE_ERROR5: 'VALUE_ERROR5',
            API.VALUE_ERROR6: 'VALUE_ERROR6',
            API.VALUE_ERROR7: 'VALUE_ERROR7',
            API.VALUE_ERROR8: 'VALUE_ERROR8',
            API.VALUE_ERROR9: 'VALUE_ERROR9',
        }.get(err, f'unknown error {err}')
        RuntimeError.__init__(self, f'{func.__name__} returned {msg}')


def _func(
    prefix: str,
    /,
    *dtypes: DTypeLike,
) -> Any:
    """Return DLL function for prefix and dtypes or raise ValueError."""
    try:
        suffix = ''.join(API.DTYPES[numpy.dtype(dt).char] for dt in dtypes)
        return getattr(API, prefix + suffix)
    except (KeyError, AttributeError):
        names = ', '.join(str(numpy.dtype(dt)) for dt in dtypes)
        raise ValueError(f'{prefix!r} does not support {names}') from None


def _element_strides(a: NDArray[Any], /) -> ctypes.Array[ctypes.c_ssize_t]:
    """Return strides of array in units of items as ctypes array."""
    if any(s % a.itemsize for s in a.strides):
        raise ValueError('strides must be multiples of itemsize')
    return (ctypes.c_ssize_t * a.ndim)(*(s // a.itemsize for s in a.strides))


class rfftnd:
    """Auto- and cross-correlation of 1D, 2D, or 3D arrays using real FFT.

    By default, correlations are the circular sums of products divided by
    the array size, with zero lag centered at ``shape // 2``.

    """

    def __init__(
        self,
        shape: Sequence[int],
        mode: int,
    ) -> None:
        """Create correlation handle for arrays of shape.

        Parameters:
            shape:
                Shape of data arrays (length 1, 2, or 3).
                All dimensions must be powers of two of at least 2.
            mode:
                Combination of ``IcsDll.MODE_*`` and ``IcsDll.AXIS*`` flags.
                :py:attr:`IcsDll.MODE_FCS` normalizes correlations by the
                product of the array means and subtracts 1.
                :py:attr:`IcsDll.AXIS0`, :py:attr:`IcsDll.AXIS1`, and
                :py:attr:`IcsDll.AXIS2` disable centering of zero lag along
                the respective axis.
                :py:attr:`IcsDll.MODE_CC` preallocates the cross-correlation
                buffer.

        """
        self._handle: int | None = None
        shape = tuple(int(i) for i in shape)
        if len(shape) not in {1, 2, 3}:
            raise ValueError(f'invalid shape {shape!r}')
        self._shape = shape
        self._rfftnd = f'rfft{len(shape)}d_'
        func = getattr(API, self._rfftnd + 'new')
        self._handle = func(*shape, mode)
        if self._handle == 0:
            raise IcsError(func, None)
        self._mode = mode

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of data arrays."""
        return self._shape

    @property
    def mode(self) -> int:
        """Combination of ``IcsDll.MODE_*`` and ``IcsDll.AXIS*`` flags."""
        return self._mode

    @mode.setter
    def mode(self, value: int) -> None:
        self._mode = value
        func = getattr(API, self._rfftnd + 'mode')
        func(self._handle, value)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def close(self) -> None:
        """Release DLL handle."""
        if self._handle:
            func = getattr(API, self._rfftnd + 'del')
            func(self._handle)
        self._handle = None

    def _validate(
        self,
        a: NDArray[Any],
        out: NDArray[Any] | None,
        /,
    ) -> NDArray[Any]:
        """Return validated output array."""
        if a.shape != self._shape:
            raise ValueError(f'shape {a.shape} != {self._shape}')
        if out is None:
            # in-place output must be contiguous float array
            out = a
        elif out.shape != self._shape:
            raise ValueError(f'out shape {out.shape} != {self._shape}')
        if not out.flags['C_CONTIGUOUS']:
            raise ValueError('out must be C-contiguous')
        if out.dtype.char not in 'df':
            raise ValueError(f'out dtype {out.dtype} not float32 or float64')
        return out

    def autocorrelate(
        self,
        a: NDArray[Any],
        /,
        *,
        out: NDArray[Any] | None = None,
    ) -> None:
        """Compute autocorrelation of array.

        Parameters:
            a:
                Input array of handle shape.
            out:
                Float32 or float64 C-contiguous output array of handle shape.
                By default, the result overwrites ``a``, which must be float.

        """
        out = self._validate(a, out)
        func = _func(self._rfftnd + 'autocorrelate_', a.dtype, out.dtype)
        status = func(self._handle, a, out, a.ctypes.strides)
        if status:
            raise IcsError(func, status)

    def crosscorrelate(
        self,
        a: NDArray[Any],
        b: NDArray[Any],
        /,
        *,
        out: NDArray[Any] | None = None,
    ) -> None:
        """Compute cross-correlation of two arrays.

        Parameters:
            a:
                First input array of handle shape.
            b:
                Second input array.
                Must have same shape and dtype as ``a``.
            out:
                Float32 or float64 C-contiguous output array of handle shape.
                By default, the result overwrites ``a``, which must be float.

        """
        out = self._validate(a, out)
        if b.shape != a.shape or b.dtype != a.dtype:
            raise ValueError('a and b must have same shape and dtype')
        func = _func(self._rfftnd + 'crosscorrelate_', a.dtype, out.dtype)
        status = func(
            self._handle, a, b, out, a.ctypes.strides, b.ctypes.strides
        )
        if status:
            raise IcsError(func, status)

    def lstics(
        self,
        data: NDArray[Any],
        /,
        line: ArrayLike,
        bins: ArrayLike,
        *,
        channel: NDArray[Any] | None = None,
        smooth: float = 0.0,
        out: NDArray[Any] | None = None,
    ) -> None:
        """Compute line spatio-temporal correlation along scan line.

        Requires a 2D handle of shape (linelength, t).
        The correlation is FCS-normalized and centered along the line
        regardless of ``mode``, and averaged into time-lag bins.
        ``out`` is not modified if the line intensity is close to zero.

        Parameters:
            data:
                Float64 image time-series, shape (y, x, >=t).
            line:
                (x, y) pixel coordinates of scan line in data,
                shape (linelength, 2).
            bins:
                Increasing upper time-lag bounds of bins.
                For example, from :py:func:`logbins`.
            channel:
                Second float64 channel to cross-correlate with ``data``.
                Must have same shape and strides as ``data``.
            smooth:
                Factor for exponential smoothing of binned correlations.
                Values outside (0, 1) disable smoothing.
            out:
                Float32 or float64 output array, shape (linelength, nbins).
                Required.

        """
        if self._rfftnd != 'rfft2d_':
            raise ValueError('lstics requires rfft2d')
        if out is None:
            raise ValueError('out is required for lstics')
        linelength, ntimes = self._shape
        line = numpy.ascontiguousarray(line, dtype=numpy.intp)
        bins = numpy.ascontiguousarray(bins, dtype=numpy.intp)
        if data.ndim != 3 or data.shape[2] < ntimes:
            raise ValueError('invalid data shape')
        if line.shape != (linelength, 2):
            raise ValueError(f'line shape {line.shape} != ({linelength}, 2)')
        if (
            line.min() < 0
            or line[:, 0].max() >= data.shape[1]
            or line[:, 1].max() >= data.shape[0]
        ):
            raise ValueError('line coordinates out of data bounds')
        if channel is not None and (
            channel.shape != data.shape or channel.strides != data.strides
        ):
            raise ValueError('invalid channel shape or strides')
        if out.shape != (linelength, bins.size):
            raise ValueError(
                f'out shape {out.shape} != ({linelength}, {bins.size})'
            )
        func = _func('rfft2d_lstics_', out.dtype)
        status = func(
            self._handle,
            data,
            channel,
            _element_strides(data),
            out,
            out.ctypes.strides,
            line,
            bins,
            bins.size,
            smooth,
        )
        if status:
            raise IcsError(func, status)

    def imsd(
        self,
        data: NDArray[Any],
        /,
        bins: ArrayLike,
        *,
        channel: NDArray[Any] | None = None,
        smooth: float = 0.0,
        out: NDArray[Any] | None = None,
    ) -> None:
        """Compute spatio-temporal image correlation for iMSD analysis.

        Requires a 3D handle of shape (ysize, xsize, t).
        The correlation is FCS-normalized and centered in y and x
        regardless of ``mode``, and averaged into time-lag bins.
        ``out`` is not modified if the data intensity is close to zero.

        Parameters:
            data:
                Float64 image time-series, shape (>=ysize, >=xsize, >=t).
                Only the first (ysize, xsize, t) items are used.
            bins:
                Increasing upper time-lag bounds of bins.
                For example, from :py:func:`logbins`.
            channel:
                Second float64 channel to cross-correlate with ``data``.
                Must have same shape and strides as ``data``.
            smooth:
                Factor for exponential smoothing of binned correlations.
                Values outside (0, 1) disable smoothing.
            out:
                Float32 or float64 output array, shape (ysize, xsize, nbins).
                Required.

        """
        if self._rfftnd != 'rfft3d_':
            raise ValueError('imsd requires rfft3d')
        if out is None:
            raise ValueError('out is required for imsd')
        bins = numpy.ascontiguousarray(bins, dtype=numpy.intp)
        if data.ndim != 3 or any(
            i < j for i, j in zip(data.shape, self._shape, strict=True)
        ):
            raise ValueError('invalid data shape')
        if channel is not None and (
            channel.shape != data.shape or channel.strides != data.strides
        ):
            raise ValueError('invalid channel shape or strides')
        outshape = (*self._shape[:2], bins.size)
        if out.shape != outshape:
            raise ValueError(f'out shape {out.shape} != {outshape}')
        func = _func('rfft3d_imsd_', out.dtype)
        status = func(
            self._handle,
            data,
            channel,
            _element_strides(data),
            out,
            out.ctypes.strides,
            bins,
            bins.size,
            smooth,
        )
        if status:
            raise IcsError(func, status)


class nlsp:
    """Nonlinear least squares solver with optional bound constraints.

    Uses the MKL trust-region algorithm with reverse communication.
    Only the 1D pair correlation function diffusion model is supported::

        G(tau) = DC / (1 + 4 D tau / w2) * exp(-d2 / (4 D tau + w2))

    where the solution variables are ``DC`` and ``D``, ``w2`` is the
    squared beam waist, and ``d2`` is the squared distance between points.
    Negative data values are fitted as zero.

    """

    def __init__(
        self,
        shape: Sequence[int],
        /,
        *,
        model: str | int = '1dpcf',
    ) -> None:
        """Create solver handle for data of shape.

        Parameters:
            shape:
                Shape of data to fit, (size,).
            model:
                Objective function.
                Only :py:attr:`IcsDll.NLSP_1DPCF` is supported.

        """
        self._handle: int | None = None
        warnings.warn('the nlsp class is untested', stacklevel=2)
        try:
            model = {
                API.NLSP_1DPCF: API.NLSP_1DPCF,
                '1dpcf': API.NLSP_1DPCF,
            }[model]
        except KeyError:
            raise ValueError(f'unsupported model {model!r}') from None
        shape = tuple(int(i) for i in shape)
        if len(shape) != 1 or shape[0] < 1:
            raise ValueError(f'invalid shape {shape!r}')
        self._size = shape[0]
        self._handle = API.nlsp_new(model, (ctypes.c_ssize_t * 1)(*shape))
        if self._handle == 0:
            raise IcsError(API.nlsp_new, None)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def close(self) -> None:
        """Release DLL handle."""
        if self._handle:
            API.nlsp_del(self._handle)
        self._handle = None

    def solve(
        self,
        data: NDArray[Any],
        /,
        extra: NDArray[Any],
        *,
        guess: NDArray[Any] | None = None,
        bounds: NDArray[Any] | None = None,
        solution: NDArray[Any] | None = None,
    ) -> None:
        """Fit model to data.

        Parameters:
            data:
                Float32 or float64 function values to fit, shape (size,).
            extra:
                Float64 time values followed by ``w2`` and ``d2``,
                shape (size + 2,).
            guess:
                Initial guess of (DC, D), shape (2,).
                By default, the previous solution or zeros are used.
            bounds:
                Lower and upper bounds of DC and D,
                (DClower, DCupper, Dlower, Dupper), shape (4,).
                By default, the problem is solved without constraints.
            solution:
                Float64 output array for solution (DC, D), shape (2,).

        """
        if data.shape != (self._size,):
            raise ValueError(f'data shape {data.shape} != ({self._size},)')
        for name, arg, size in (
            ('extra', extra, self._size + 2),
            ('guess', guess, 2),
            ('bounds', bounds, 4),
            ('solution', solution, 2),
        ):
            if arg is not None and arg.shape != (size,):
                raise ValueError(f'{name} shape {arg.shape} != ({size},)')
        func = _func('nlsp_solve_', data.dtype)
        status = func(
            self._handle,
            data,
            data.ctypes.strides,
            extra,
            guess,
            bounds,
            solution,
        )
        if status:
            raise IcsError(func, status)

    def eval(self, data: NDArray[Any], /) -> None:
        """Evaluate model at current solution and store in ``data``."""
        if data.shape != (self._size,):
            raise ValueError(f'data shape {data.shape} != ({self._size},)')
        func = _func('nlsp_eval_', data.dtype)
        status = func(self._handle, data, data.ctypes.strides)
        if status:
            raise IcsError(func, status)

    def get(self) -> tuple[int, int, float, float]:
        """Return status of last solve.

        Values are number of iterations, stop criterion, initial residual,
        and final residual.

        """
        it = ctypes.c_ssize_t()
        st_cr = ctypes.c_ssize_t()
        r1 = ctypes.c_double()
        r2 = ctypes.c_double()
        status = API.nlsp_get(self._handle, it, st_cr, r1, r2)
        if status:
            raise IcsError(API.nlsp_get, status)
        return it.value, st_cr.value, r1.value, r2.value

    def set(
        self,
        *,
        iter1: int = 0,
        iter2: int = 0,
        eps: NDArray[Any] | None = None,
        eps_jac: float = 0.0,
        rs: float = 0.0,
    ) -> None:
        """Set solver parameters.

        Non-positive values of ``iter1``, ``iter2``, ``eps_jac``, and items
        of ``eps`` keep the current settings.

        Parameters:
            iter1:
                Maximum number of iterations of trust-region algorithm.
                Defaults to 400.
            iter2:
                Maximum number of iterations of trial step calculation.
                Defaults to 200.
            eps:
                Float64 stopping criteria, shape (6,).
                Defaults to 1e-10 each.
            eps_jac:
                Precision of Jacobian matrix calculation.
                Defaults to 1e-10.
            rs:
                Initial size of trust region.
                Zero uses MKL default.

        """
        status = API.nlsp_set(self._handle, iter1, iter2, eps, eps_jac, rs)
        if status:
            raise IcsError(API.nlsp_set, status)


class yxt:
    """Correlation analysis of image time-series.

    Data arrays are expected in (y, x, t) axis order, where y and x are
    spatial dimensions and t is the time (frame) dimension.
    Correlation curves are FCS-normalized, averaged into time-lag bins,
    and optionally smoothed.

    """

    def __init__(self, shape: Sequence[int], /) -> None:
        """Create correlation handle for image time-series of shape.

        Parameters:
            shape:
                Shape (y, x, t) of image time-series to analyze.
                The time dimension must be at least 8 and is truncated to
                the nearest lower power of two.

        """
        self._handle: int | None = None
        cshape = (ctypes.c_ssize_t * len(shape))(*shape)
        self._handle = API.yxt_new(cshape)
        if self._handle == 0:
            raise IcsError(API.yxt_new, None)
        # retrieve truncated shape
        API.yxt_get_buffer(self._handle, cshape, None)
        self.shape = int(cshape[0]), int(cshape[1]), int(cshape[2])

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def close(self) -> None:
        """Release DLL handle."""
        if self._handle:
            API.yxt_del(self._handle)
        self._handle = None

    @staticmethod
    def _validate_block_args(
        data: NDArray[Any],
        channel: NDArray[Any] | None,
        mask: ArrayLike | None,
        mask_mode: int | None,
        block: Sequence[int],
        /,
    ) -> tuple[
        NDArray[Any] | None,
        ctypes.Array[ctypes.c_int64] | None,
        NDArray[Any] | None,
        ctypes.Array[ctypes.c_int64] | None,
        int,
        tuple[int, ...],
    ]:
        """Return validated arguments common to imsd and lstics."""
        if channel is not None:
            if channel.shape != data.shape or channel.dtype != data.dtype:
                raise ValueError('invalid channel shape or dtype')
            channel_strides = channel.ctypes.strides
        else:
            channel_strides = None

        if mask is not None:
            mask = numpy.asarray(mask)
            if mask.shape != data.shape[:2]:
                raise ValueError('invalid mask shape')
            mask = mask.astype(numpy.int32, copy=False)
            mask_strides = mask.ctypes.strides
        else:
            mask_strides = None

        if mask_mode is None:
            mask_mode = API.MASK_ANY | API.MASK_CLEAR

        block = tuple(int(i) for i in block)
        if (
            len(block) != 4
            or min(block) < 1
            or block[0] > data.shape[0]
            or block[1] > data.shape[1]
        ):
            raise ValueError(f'invalid block {block!r}')

        return channel, channel_strides, mask, mask_strides, mask_mode, block

    def _validate(self, data: NDArray[Any], /) -> None:
        """Raise ValueError if data shape does not match handle."""
        if (
            data.ndim != 3
            or data.shape[0] != self.shape[0]
            or data.shape[1] != self.shape[1]
            or data.shape[2] < self.shape[2]
        ):
            raise ValueError(
                f'data shape {data.shape} does not match {self.shape}'
            )

    def ipcf(
        self,
        data: NDArray[Any],
        /,
        points: ArrayLike,
        bins: ArrayLike,
        *,
        channel: NDArray[Any] | None = None,
        threshold: float = 0.0,
        smooth: float = 0.0,
        nthreads: int = 0,
        verbose: bool = False,
        out: NDArray[Any] | None = None,
    ) -> NDArray[Any]:
        """Compute pair correlation functions of pixels and their neighbors.

        The time series of each pixel (origin) is cross-correlated with
        the time series of pixels at offsets ``points`` (origin at t,
        point at t + tau). The first bin is replaced by the second.
        Only pixels for which the origin and all points lie inside the
        image are computed.

        Parameters:
            data:
                Image time-series, shape (y, x, >=t).
            points:
                (x, y) pixel offsets of neighbors relative to origin,
                shape (npoints, 2).
                For example, from :py:func:`circle`.
            bins:
                Increasing upper time-lag bounds of bins, at most t // 2.
                For example, from :py:func:`logbins`.
            channel:
                Second channel providing the origin time series.
                Must have same shape and strides as ``data``.
            threshold:
                Pixels with mean intensity less than or equal to this value
                are skipped as origin or point.
            smooth:
                Factor for exponential smoothing of binned correlations.
                Values outside (0, 1) disable smoothing.
            nthreads:
                Number of OpenMP threads (0 = use all available).
            verbose:
                Print shape and stride information.
            out:
                Float32 or float64 output array,
                shape (y', x', npoints, nbins).
                By default, allocated as float32.

        Returns:
            Pair correlation functions, shape (y', x', npoints, nbins).
            Skipped curves are zero.

        """
        self._validate(data)

        if channel is not None and (
            channel.strides != data.strides or channel.shape != data.shape
        ):
            raise ValueError('invalid channel shape')

        points = numpy.ascontiguousarray(points, dtype=numpy.intp)
        if points.ndim != 2 or points.shape[1] != 2 or points.shape[0] < 1:
            raise ValueError(f'invalid points shape {points.shape}')
        bins = numpy.ascontiguousarray(bins, dtype=numpy.intp)
        npoints = points.shape[0]
        nbins = bins.size

        # output covers pixels for which origin and all points are in data
        x0, y0 = numpy.minimum(points.min(axis=0), 0)
        x1, y1 = numpy.maximum(points.max(axis=0), 0)
        outshape = (
            int(data.shape[0] - y1 + y0),
            int(data.shape[1] - x1 + x0),
            npoints,
            nbins,
        )
        if outshape[0] < 1 or outshape[1] < 1:
            raise ValueError('points exceed data shape')
        if out is None:
            out = numpy.zeros(shape=outshape, dtype=numpy.float32)
        elif out.shape != outshape:
            raise ValueError(f'out shape {out.shape} != {outshape}')

        func = _func('yxt_ipcf_', data.dtype, out.dtype)

        if verbose:
            print('data shape =', data.shape)
            print('data strides =', data.strides)
            print('out shape =', out.shape)
            print('out strides =', out.strides)

        status = func(
            self._handle,
            data,
            channel,
            data.ctypes.strides,
            out,
            out.ctypes.strides,
            points.reshape(-1),
            npoints,
            bins,
            nbins,
            threshold,
            smooth,
            nthreads,
        )
        if status != 0:
            raise IcsError(func, status)

        return out

    def apcf(
        self,
        data: NDArray[Any],
        /,
        bins: ArrayLike,
        *,
        autocorr: bool = True,
        smooth: float = 0.0,
        nthreads: int = 0,
        verbose: bool = False,
        out: NDArray[Any] | None = None,
    ) -> NDArray[Any]:
        """Compute pair correlation functions of Airy detector elements.

        The time series of all pairs of detector elements are cross-correlated.
        The first bin is replaced by the second.
        Requires a handle of shape (1, ndet, t).

        Parameters:
            data:
                Detector element time series, shape (ndet, >=t).
            bins:
                Increasing upper time-lag bounds of bins, at most t // 2.
                For example, from :py:func:`logbins`.
            autocorr:
                Include autocorrelations.
                If ``False``, omit the diagonal from the second axis.
            smooth:
                Factor for exponential smoothing of binned correlations.
                Values outside (0, 1) disable smoothing.
            nthreads:
                Number of OpenMP threads (0 = use all available).
            verbose:
                Print shape and stride information.
            out:
                Float32 or float64 output array, shape (ndet, ndet, nbins)
                or (ndet, ndet - 1, nbins) if not ``autocorr``.
                By default, allocated as float32.

        Returns:
            Pair correlation functions, shape (ndet, ndet, nbins)
            or (ndet, ndet - 1, nbins).
            Pairs including a detector with zero intensity are not computed.

        """
        if (
            data.ndim != 2
            or data.shape[0] != self.shape[1]
            or data.shape[1] < self.shape[2]
            or self.shape[0] != 1
        ):
            raise ValueError('invalid data shape')

        bins = numpy.ascontiguousarray(bins, dtype=numpy.intp)
        nbins = bins.size
        if autocorr:
            outshape = data.shape[0], data.shape[0], nbins
        else:
            outshape = data.shape[0], data.shape[0] - 1, nbins
        if out is None:
            out = numpy.zeros(shape=outshape, dtype=numpy.float32)
        elif out.shape != outshape:
            raise ValueError(f'out shape {out.shape} != {outshape}')

        func = _func('yxt_apcf_', data.dtype, out.dtype)

        if verbose:
            print('data shape =', data.shape)
            print('data strides =', data.strides)
            print('out shape =', out.shape)
            print('out strides =', out.strides)

        status = func(
            self._handle,
            data,
            data.ctypes.strides,
            out,
            out.ctypes.strides,
            bins,
            nbins,
            autocorr,
            smooth,
            nthreads,
        )
        if status != 0:
            raise IcsError(func, status)

        return out

    def imsd(
        self,
        data: NDArray[Any],
        /,
        block: Sequence[int],
        bins: int | ArrayLike,
        *,
        channel: NDArray[Any] | None = None,
        mask: ArrayLike | None = None,
        mask_mode: int | None = None,
        smooth: float = 0.0,
        nthreads: int = 0,
        verbose: bool = False,
        out: NDArray[Any] | None = None,
    ) -> NDArray[Any]:
        """Compute image mean square displacement for blocks of image.

        For each block, the spatio-temporal correlation is computed,
        centered at (ysize // 2, xsize // 2), and averaged into time-lag
        bins. Blocks with close to zero intensity are not computed.

        Parameters:
            data:
                Image time-series, shape (y, x, >=t).
            block:
                Block shape and step (ysize, xsize, ystep, xstep).
                Block shape must be powers of two and fit into image.
                Steps must not exceed block shape.
            bins:
                Number of single time-lag bins (lags 0 to bins - 1),
                or increasing upper time-lag bounds of bins.
                At most ``t // 2``.
            channel:
                Second channel to cross-correlate with ``data``.
                Must have same shape and dtype as ``data``.
            mask:
                Spatial mask, shape (y, x).
                Non-zero values select pixels.
            mask_mode:
                Combination of ``IcsDll.MASK_*`` flags defining which blocks
                are selected by mask.
                Defaults to :py:attr:`IcsDll.MASK_ANY` combined with
                :py:attr:`IcsDll.MASK_CLEAR`, which computes blocks
                containing any selected pixel and zeros others.
            smooth:
                Factor for exponential smoothing of binned correlations.
                Values outside (0, 1) disable smoothing.
            nthreads:
                Number of OpenMP threads (0 = use all available).
            verbose:
                Print shape and stride information.
            out:
                Float32 or float64 output array,
                shape (ny, nx, ysize, xsize, nbins).
                By default, allocated as float32.

        Returns:
            Correlations of blocks, shape (ny, nx, ysize, xsize, nbins),
            where ``ny = (y - ysize) // ystep + 1``
            and ``nx = (x - xsize) // xstep + 1``.

        """
        self._validate(data)
        channel, channel_strides, mask, mask_strides, mask_mode, block = (
            self._validate_block_args(data, channel, mask, mask_mode, block)
        )

        if isinstance(bins, (int, numpy.integer)):
            nbins = int(bins)
            cbins = None
        else:
            cbins = numpy.ascontiguousarray(bins, dtype=numpy.intp)
            nbins = cbins.size

        outshape = (
            (data.shape[0] - block[0]) // block[2] + 1,
            (data.shape[1] - block[1]) // block[3] + 1,
            block[0],
            block[1],
            nbins,
        )
        if out is None:
            out = numpy.zeros(shape=outshape, dtype=numpy.float32)
        elif out.shape != outshape:
            raise ValueError(f'out shape {out.shape} != {outshape}')

        cblock = (ctypes.c_ssize_t * 4)(*block)

        func = _func('yxt_imsd_', data.dtype, out.dtype)

        if verbose:
            print('data shape =', data.shape)
            print('data strides =', data.strides)
            print('out shape =', out.shape)
            print('out strides =', out.strides)

        status = func(
            self._handle,
            data,
            data.ctypes.strides,
            channel,
            channel_strides,
            mask,
            mask_strides,
            mask_mode,
            out,
            out.ctypes.strides,
            cblock,
            cbins,
            nbins,
            smooth,
            nthreads,
        )
        if status != 0:
            raise IcsError(func, status)

        return out

    def lstics(
        self,
        data: NDArray[Any],
        /,
        block: Sequence[int],
        lines: ArrayLike,
        bins: ArrayLike,
        *,
        channel: NDArray[Any] | None = None,
        mask: ArrayLike | None = None,
        mask_mode: int | None = None,
        smooth: float = 0.0,
        nthreads: int = 0,
        verbose: bool = False,
        out: NDArray[Any] | None = None,
    ) -> NDArray[Any]:
        """Compute line spatio-temporal correlation for blocks of image.

        For each block and line, the spatio-temporal correlation along the
        line is computed, centered at ``linelength // 2``, and averaged into
        time-lag bins. Lines with close to zero intensity are not computed.

        Parameters:
            data:
                Image time-series, shape (y, x, >=t).
            block:
                Block shape and step (ysize, xsize, ystep, xstep).
                Lines centered at (ysize // 2, xsize // 2) must fit into
                block. Steps must not exceed block shape.
            lines:
                (x, y) pixel offsets of scan lines relative to block center,
                shape (nlines, linelength, 2).
                For example, from :py:func:`radial`.
                Line length must be a power of two and at most half the
                image width and height. At most 1024 lines.
            bins:
                Increasing upper time-lag bounds of bins, at most t // 2.
                For example, from :py:func:`logbins`.
            channel:
                Second channel to cross-correlate with ``data``.
                Must have same shape and dtype as ``data``.
            mask:
                Spatial mask, shape (y, x).
                Non-zero values select pixels.
            mask_mode:
                Combination of ``IcsDll.MASK_*`` flags defining which blocks
                are selected by mask.
                Defaults to :py:attr:`IcsDll.MASK_ANY` combined
                with :py:attr:`IcsDll.MASK_CLEAR`, which computes blocks
                containing any selected pixel and zeros others.
            smooth:
                Factor for exponential smoothing of binned correlations.
                Values outside (0, 1) disable smoothing.
            nthreads:
                Number of OpenMP threads (0 = use all available).
            verbose:
                Print shape and stride information.
            out:
                Float32 or float64 output array,
                shape (ny, nx, nlines, linelength, nbins).
                By default, allocated as float32.

        Returns:
            Line correlations of blocks,
            shape (ny, nx, nlines, linelength, nbins),
            where ``ny = (y - ysize) // ystep + 1``
            and ``nx = (x - xsize) // xstep + 1``.

        """
        self._validate(data)
        channel, channel_strides, mask, mask_strides, mask_mode, block = (
            self._validate_block_args(data, channel, mask, mask_mode, block)
        )

        lines = numpy.ascontiguousarray(lines, dtype=numpy.intp)
        if lines.ndim != 3 or lines.shape[2] != 2:
            raise ValueError(f'invalid lines shape {lines.shape}')
        bins = numpy.ascontiguousarray(bins, dtype=numpy.intp)
        nbins = bins.size

        outshape = (
            (data.shape[0] - block[0]) // block[2] + 1,
            (data.shape[1] - block[1]) // block[3] + 1,
            lines.shape[0],
            lines.shape[1],
            nbins,
        )
        if out is None:
            out = numpy.zeros(shape=outshape, dtype=numpy.float32)
        elif out.shape != outshape:
            raise ValueError(f'out shape {out.shape} != {outshape}')

        cblock = (ctypes.c_ssize_t * 4)(*block)
        lines_shape = (ctypes.c_ssize_t * 3)(*lines.shape)

        func = _func('yxt_lstics_', data.dtype, out.dtype)

        if verbose:
            print('data shape =', data.shape)
            print('data strides =', data.strides)
            print('out shape =', out.shape)
            print('out strides =', out.strides)
            print('lines shape =', lines.shape)

        status = func(
            self._handle,
            data,
            data.ctypes.strides,
            channel,
            channel_strides,
            mask,
            mask_strides,
            mask_mode,
            out,
            out.ctypes.strides,
            lines,
            lines_shape,
            cblock,
            bins,
            nbins,
            smooth,
            nthreads,
        )
        if status != 0:
            raise IcsError(func, status)

        return out


def yxt_ipcf(
    data: NDArray[Any],
    /,
    *,
    radius: int = 4,
    nbins: int = 32,
    smooth: float = 0.7,
    threshold: float = 0.0,
    nthreads: int = 0,
) -> tuple[NDArray[Any], NDArray[numpy.intp], NDArray[numpy.intp]]:
    """Return pair correlation functions of pixels and neighbors on circle.

    Simplified interface to :py:meth:`yxt.ipcf` using :py:func:`circle`
    and :py:func:`logbins`.

    Parameters:
        data:
            Image time-series, shape (y, x, t).
            The time axis is truncated to a power of two.
        radius:
            Radius of circle of neighbor offsets in pixels.
        nbins:
            Maximum number of logarithmically spaced time-lag bins.
        smooth:
            Factor for exponential smoothing of binned correlations.
            Values outside (0, 1) disable smoothing.
        threshold:
            Pixels with mean intensity less than or equal to this value
            are skipped.
        nthreads:
            Number of OpenMP threads (0 = use all available).

    Returns:
        Pair correlation functions, shape (y', x', npoints, nbins),
        time-lag bins, and (x, y) neighbor offsets.

    """
    # make time axis last dimension
    # if data.shape[0] > 8 * data.shape[2]:
    #     data = numpy.moveaxis(data, 0, -1)
    _height, _width, ntimes = data.shape

    # truncate time axis to power of two
    ntimes = 2 ** int(math.log2(ntimes))
    data = data[..., :ntimes]

    bins = logbins(ntimes // 2, nbins)
    # nbins = bins.shape[0]

    points = circle(radius)
    # npoints = points.shape[0]

    with yxt(data.shape) as handle:
        result = handle.ipcf(
            data,
            points,
            bins,
            smooth=smooth,
            threshold=threshold,
            nthreads=nthreads,
        )
    return result, bins, points


def yxt_apcf(
    data: NDArray[Any],
    /,
    *,
    nbins: int = 256,
    autocorr: bool = True,
    smooth: float = 0.7,
    nthreads: int = 0,
) -> tuple[NDArray[Any], NDArray[numpy.intp]]:
    """Return pair correlation functions of Airy detector elements.

    Simplified interface to :py:meth:`yxt.apcf` using :py:func:`logbins`.

    Parameters:
        data:
            Detector element time series, shape (ndet, t).
            The time axis is truncated to a power of two.
        nbins:
            Maximum number of logarithmically spaced time-lag bins.
        autocorr:
            Include autocorrelations.
        smooth:
            Factor for exponential smoothing of binned correlations.
            Values outside (0, 1) disable smoothing.
        nthreads:
            Number of OpenMP threads (0 = use all available).

    Returns:
        Pair correlation functions, shape (ndet, ndet, nbins)
        or (ndet, ndet - 1, nbins), and time-lag bins.

    """
    width, ntimes = data.shape

    # truncate time axis to power of two
    ntimes = 2 ** int(math.log2(ntimes))
    data = data[..., :ntimes]

    bins = logbins(ntimes // 2, nbins)
    # nbins = bins.shape[0]

    with yxt((1, width, ntimes)) as handle:
        result = handle.apcf(
            data, bins, autocorr=autocorr, smooth=smooth, nthreads=nthreads
        )
    return result, bins


def yxt_imsd(
    data: NDArray[Any],
    /,
    *,
    block: Sequence[int] = (32, 32, 4, 4),
    bins: int | ArrayLike = 16,
    smooth: float = 0.0,
    nthreads: int = 0,
) -> NDArray[Any]:
    """Return image mean square displacement correlations of blocks.

    Simplified interface to :py:meth:`yxt.imsd`.

    Parameters:
        data:
            Image time-series, shape (y, x, t).
            The time axis is truncated to a power of two.
        block:
            Block shape and step (ysize, xsize, ystep, xstep).
        bins:
            Number of single time-lag bins (lags 0 to bins - 1),
            or increasing upper time-lag bounds of bins.
        smooth:
            Factor for exponential smoothing of binned correlations.
            Values outside (0, 1) disable smoothing.
        nthreads:
            Number of OpenMP threads (0 = use all available).

    Returns:
        Correlations of blocks, shape (ny, nx, ysize, xsize, nbins).

    """
    with yxt(data.shape) as handle:
        return handle.imsd(data, block, bins, smooth=smooth, nthreads=nthreads)


def yxt_lstics(
    data: NDArray[Any],
    /,
    *,
    block: Sequence[int] = (16, 16, 1, 1),
    nlines: int = 16,
    linelength: int = 8,
    nbins: int = 16,
    smooth: float = 0.0,
    nthreads: int = 0,
) -> tuple[NDArray[Any], NDArray[numpy.intp], NDArray[numpy.intp]]:
    """Return line spatio-temporal correlations of blocks along radial lines.

    Simplified interface to :py:meth:`yxt.lstics` using :py:func:`radial`
    and :py:func:`logbins`.

    Parameters:
        data:
            Image time-series, shape (y, x, t).
            The time axis is truncated to a power of two.
        block:
            Block shape and step (ysize, xsize, ystep, xstep).
        nlines:
            Number of radial lines starting at block center.
        linelength:
            Number of pixels per line. Must be a power of two.
        nbins:
            Maximum number of logarithmically spaced time-lag bins.
        smooth:
            Factor for exponential smoothing of binned correlations.
            Values outside (0, 1) disable smoothing.
        nthreads:
            Number of OpenMP threads (0 = use all available).

    Returns:
        Line correlations of blocks,
        shape (ny, nx, nlines, linelength, nbins),
        time-lag bins, and (x, y) line offsets.

    """
    _height, _width, ntimes = data.shape

    # truncate time axis to power of two
    ntimes = 2 ** int(math.log2(ntimes))
    data = data[..., :ntimes]

    bins = logbins(ntimes // 2, nbins)
    # nbins = bins.shape[0]

    lines = radial(nlines, linelength)

    with yxt(data.shape) as handle:
        result = handle.lstics(
            data, block, lines, bins, smooth=smooth, nthreads=nthreads
        )
    return result, bins, lines


def yxt_subtract_immobile(
    data: NDArray[Any],
    /,
    *,
    nthreads: int = 0,
) -> None:
    """Subtract immobile fraction from image time-series in place.

    Subtract the temporal mean of each pixel and add the mean of the whole
    time-series. Results are rounded and clipped to the integer range.

    Parameters:
        data:
            Image time-series, shape (y, x, t).
            Integer dtype (int16, uint16, or int32).
        nthreads:
            Number of OpenMP threads (0 = use all available).

    """
    if data.ndim != 3:
        raise ValueError('input must be three dimensional')
    func = _func('yxt_subtract_immobile_', data.dtype)
    status = func(data, data.ctypes.shape, data.ctypes.strides, nthreads)
    if status:
        raise IcsError(func, status)


def yxt_correct_bleaching(
    data: NDArray[Any],
    /,
    smooth: float,
    *,
    nthreads: int = 0,
) -> NDArray[numpy.float64]:
    """Correct photo-bleaching in image time-series in place.

    For each pixel, subtract the exponentially smoothed time series,
    scale by the square root of the ratio of the mean to the smoothed
    value to equalize variance, and add the mean.
    Depending on ``smooth``, samples at the beginning and end of the time
    series should be discarded.

    Parameters:
        data:
            Image time-series, shape (y, x, t).
            Integer dtype (int16, uint16, or int32).
        smooth:
            Factor for forward-backward exponential smoothing of time series
            (0 < smooth < 1).
        nthreads:
            Number of OpenMP threads (0 = use all available).

    Returns:
        Mean intensity of each pixel along time axis, shape (y, x).

    """
    if data.ndim != 3:
        raise ValueError('input must be three dimensional')
    if not 0.0 < smooth < 1.0:
        raise ValueError(f'smooth {smooth} not in range (0, 1)')
    func = _func('yxt_correct_bleaching_', data.dtype)
    out = numpy.zeros(data.shape[:2], numpy.float64)
    status = func(
        data,
        data.ctypes.shape,
        data.ctypes.strides,
        out,
        out.ctypes.strides,
        smooth,
        nthreads,
    )
    if status:
        raise IcsError(func, status)
    return out


def yxt_dft(
    data: NDArray[Any],
    /,
    *,
    samples: int = 5,
    nthreads: int = 0,
    asimages: bool = True,
) -> NDArray[Any]:
    """Return first coefficients of DFT along time axis of each pixel.

    Return the unnormalized DC component (sum over time) followed by the
    real and imaginary parts of the next Fourier coefficients:
    Fdc, F1real, F1imag, F2real, F2imag, ...

    Parameters:
        data:
            Image time-series, shape (y, x, t).
            The size of the time axis must be a power of two.
        samples:
            Number of values to return. Must be less than or equal to t + 1.
        nthreads:
            Number of OpenMP threads (0 = use all available).
        asimages:
            Return shape (samples, y, x) so each value is separate image plane.
            If ``False``, return shape (y, x, samples).

    Returns:
        DFT coefficients, shape (samples, y, x) or (y, x, samples).
        Float64 for float64 and int32 input, else float32.

    """
    if data.ndim != 3:
        raise ValueError('input must be three dimensional')

    shape = data.shape
    dtype = (
        numpy.float64
        if API.DTYPES.get(data.dtype.char) in {'d', 'i'}
        else numpy.float32
    )
    if asimages:
        outshape = samples, shape[0], shape[1]
    else:
        outshape = shape[0], shape[1], samples
    result = numpy.zeros(outshape, dtype=dtype)
    out = numpy.moveaxis(result, 0, -1) if asimages else result

    func = _func('yxt_dft_', data.dtype, dtype)

    status = func(
        data,
        data.ctypes.shape,
        data.ctypes.strides,
        out,
        out.ctypes.shape,
        out.ctypes.strides,
        nthreads,
    )
    if status:
        raise IcsError(func, status)
    return result


def zyx_deconv(
    image: NDArray[Any],
    psf: NDArray[Any],
    /,
    *,
    iterations: int = 10,
    dtype: DTypeLike | None = None,
    mode: int = 0,
    nthreads: int = 0,
) -> NDArray[Any]:
    """Return 3D image deconvolved with point spread function.

    Use the Richardson-Lucy algorithm with the image as initial estimate.
    The image is zero-padded to twice the next power of two in each
    dimension, or to the next power of two with
    :py:attr:`IcsDll.ICS_DECONV_NOPAD`.

    Parameters:
        image:
            Image volume, shape (z, y, x).
            Float32, float64, or uint16.
        psf:
            Point spread function centered at shape // 2, shape (z, y, x).
            Must have same dtype as ``image``, a positive sum, and not be
            larger than the padded image. Normalized to unit sum.
        iterations:
            Number of Richardson-Lucy iterations.
        dtype:
            Output dtype.
            Must be float64 for float64 input, else float32 (default).
        mode:
            Algorithm and options.
            :py:attr:`IcsDll.ICS_DECONV_RICHARDSON_LUCY` (default).
            :py:attr:`IcsDll.ICS_DECONV_WIENER` is not implemented.
            Combine with :py:attr:`IcsDll.ICS_DECONV_NOPAD` to reduce
            padding.
        nthreads:
            Number of OpenMP threads (0 = use all available).

    Returns:
        Deconvolved image, shape (z, y, x).

    """
    if image.ndim != 3 or psf.ndim != 3:
        raise ValueError('input must be three dimensional')
    if psf.dtype != image.dtype:
        raise ValueError(f'psf dtype {psf.dtype} != image {image.dtype}')
    if dtype is None:
        dtype = numpy.float64 if image.dtype.char == 'd' else numpy.float32

    out = numpy.zeros(image.shape, dtype=dtype)

    func = _func('zyx_deconv_', image.dtype, out.dtype)

    status = func(
        image,
        image.ctypes.shape,
        image.ctypes.strides,
        psf,
        psf.ctypes.shape,
        psf.ctypes.strides,
        out,
        out.ctypes.shape,
        out.ctypes.strides,
        iterations,
        mode,
        nthreads,
    )
    if status:
        raise IcsError(func, status)
    return out


def ipcf_nlsp_1dpcf(
    ipcf: NDArray[numpy.float32],
    times: ArrayLike,
    distances: ArrayLike,
    guess: ArrayLike,
    *,
    bounds: ArrayLike | None = None,
    ix: NDArray[Any] | Literal[False] | None = None,
    ifx: NDArray[Any] | Literal[False] | None = None,
    status: NDArray[Any] | Literal[False] | None = None,
    settings: ArrayLike | None = None,
    average: bool = False,
    nthreads: int = 0,
) -> tuple[
    NDArray[numpy.float32] | None,
    NDArray[numpy.float32] | None,
    NDArray[numpy.float32] | None,
]:
    """Return diffusion model fitted to pair correlation functions.

    Fit the 1D pair correlation function model of :py:class:`nlsp` to each
    curve of the output of :py:meth:`yxt.ipcf`, excluding the first and
    last bins. Curves starting with NaN are skipped. Outputs of skipped or
    failed fits are not modified.

    Parameters:
        ipcf:
            Float32 pair correlation functions, shape (y, x, npoints, nbins).
        times:
            Times of bins, length nbins.
            For example, from :py:func:`bins2times`.
        distances:
            Distances of points from origin, length npoints.
            If ``average``, the mean of squared distances is used.
        guess:
            Initial guess of DC and D, followed by constant squared
            beam waist w2, length 3.
        bounds:
            Lower and upper bounds of DC and D,
            (DClower, DCupper, Dlower, Dupper).
            By default, the problem is solved without constraints.
        ix:
            Output array for solutions (DC, D),
            shape (y, x, npoints or 1, 2).
            Allocated by default. Not calculated if ``False``.
        ifx:
            Output array for fitted functions,
            shape (y, x, npoints or 1, nbins).
            Allocated by default. Not calculated if ``False``.
        status:
            Output array for number of iterations, stop criterion, initial
            residual, and final residual, shape (y, x, npoints or 1, 4).
            Allocated by default. Not calculated if ``False``.
        settings:
            Solver settings: iter1, iter2, eps[6], eps_jac, and rs.
            Length 10. See :py:meth:`nlsp.set`.
        average:
            Average points before fitting.
        nthreads:
            Number of OpenMP threads (0 = use all available).

    Returns:
        Output arrays ``ix``, ``ifx``, and ``status``, or ``None`` for
        arrays not calculated.

    """
    if ipcf.ndim != 4 or ipcf.shape[3] < 3:
        raise ValueError(f'invalid ipcf shape {ipcf.shape}')

    dtype = ipcf.dtype

    func = _func('ipcf_nlsp_1dpcf_', dtype)

    def asarray(
        arg: ArrayLike,
        size: int,
        name: str,
    ) -> NDArray[numpy.float32]:
        arg = numpy.ascontiguousarray(arg, dtype=dtype).reshape(-1)
        if arg.size != size:
            raise ValueError(f'{name} size {arg.size} != {size}')
        return arg

    times = asarray(times, ipcf.shape[3], 'times')
    guess = asarray(guess, 3, 'guess')
    if bounds is not None:
        bounds = asarray(bounds, 4, 'bounds')
    if settings is not None:
        settings = asarray(settings, 10, 'settings')

    npoints = 1 if average else ipcf.shape[2]
    ifxshape = ipcf.shape[0], ipcf.shape[1], npoints, ipcf.shape[3]
    ixshape = ipcf.shape[0], ipcf.shape[1], npoints, 2
    statusshape = ipcf.shape[0], ipcf.shape[1], npoints, 4

    def output(
        arr: NDArray[Any] | Literal[False] | None,
        shape: tuple[int, ...],
        name: str,
    ) -> NDArray[numpy.float32] | None:
        if arr is None:
            return numpy.zeros(shape=shape, dtype=dtype)
        if arr is False:
            return None
        if arr.shape != shape or arr.dtype != dtype:
            raise ValueError(f'invalid {name} shape or dtype')
        return arr

    ix = output(ix, ixshape, 'ix')
    ifx = output(ifx, ifxshape, 'ifx')
    status = output(status, statusshape, 'status')

    distances = asarray(distances, ipcf.shape[2], 'distances')
    distances = distances * distances
    if average:
        distances = numpy.array([distances.mean()], dtype=dtype)

    ret = func(
        ipcf,
        ipcf.ctypes.shape,
        ipcf.ctypes.strides,
        times,
        distances,
        guess,
        bounds,
        ix,
        None if ix is None else ix.ctypes.strides,
        ifx,
        None if ifx is None else ifx.ctypes.strides,
        status,
        None if status is None else status.ctypes.strides,
        settings,
        average,
        nthreads,
    )
    if ret != 0:
        raise IcsError(func, ret)

    return ix, ifx, status


def points2distances(
    points: ArrayLike,
    /,
    pixelsize: float,
    *,
    dtype: DTypeLike = 'float32',
) -> NDArray[Any]:
    """Return Euclidean distances of integer points from origin.

    Parameters:
        points:
            (x, y) integer coordinates, shape (npoints, 2).
        pixelsize:
            Size of a pixel in physical units.
        dtype:
            Data type of returned distances, float32 or float64.

    """
    func = _func('points2distances_', dtype)
    points = numpy.ascontiguousarray(points, dtype=numpy.intp)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f'invalid points shape {points.shape}')
    distances = numpy.zeros(points.shape[0], dtype)
    ret = func(points, points.shape[0], pixelsize, distances)
    if ret == -1.0:
        raise IcsError(func, ret)
    return distances


def radial(
    nlines: int,
    length: int,
    /,
    *,
    mode: str | int = 'radius',
    offset: ArrayLike | None = None,
) -> NDArray[numpy.intp]:
    """Return (x, y) integer coordinates of radial lines.

    Lines are evenly spaced by angle and sampled at one pixel steps.
    Radius lines start at the center. Diameter lines are centered on it.

    Parameters:
        nlines:
            Number of lines.
        length:
            Number of points per line.
        mode:
            Type of lines.
            :py:attr:`IcsDll.RADIUS` or :py:attr:`IcsDll.DIAMETER`,
            or ``'radius'`` or ``'diameter'``.
        offset:
            (x, y) coordinates of center. Defaults to (0, 0).

    Returns:
        Coordinates, shape (nlines, length, 2).

    """
    if nlines < 1 or length < 1:
        raise ValueError('invalid nbins or length')
    points = numpy.zeros((nlines, length, 2), dtype=numpy.intp)
    mode = {
        API.RADIUS: API.RADIUS,
        API.DIAMETER: API.DIAMETER,
        'radius': API.RADIUS,
        'diameter': API.DIAMETER,
    }[mode]
    if offset is None:
        offset = numpy.zeros(2, numpy.float64)
    else:
        offset = numpy.array(offset).astype(numpy.float64)
        if offset.size < 2:
            raise ValueError('invalid offset')
    status = API.radial(points, nlines, length, offset, mode)
    if status <= 0:
        raise IcsError(API.radial, status)
    return points


def circle(
    radius: int,
    /,
    *,
    npoints: int = 0,
) -> NDArray[numpy.intp]:
    """Return (x, y) integer coordinates of points on circle around origin.

    Points are evenly spaced by angle and rounded to integers.
    They may contain duplicates.

    Parameters:
        radius:
            Radius of circle in pixels.
        npoints:
            Number of points.
            If ``0`` or less, ``4 * round(sqrt(2) * radius)``
            points are returned.

    Returns:
        Coordinates, shape (npoints, 2).

    """
    if npoints <= 0:
        npoints = API.circle(radius, None, 0)
    points = numpy.zeros((npoints, 2), numpy.intp)
    if npoints == 0:
        return points
    ret = API.circle(radius, points, npoints)
    if ret < 0:
        raise IcsError(API.circle, ret)
    return points


def logbins(
    size: int,
    nbins: int,
    /,
) -> NDArray[numpy.intp]:
    """Return logarithmically spaced upper time-lag bounds of bins.

    Bins start at 1 and end at ``size``. Duplicate values are removed,
    so fewer than ``nbins`` values may be returned.

    Parameters:
        size:
            Largest bin bound. Must be greater than 2.
        nbins:
            Maximum number of bins. Must be greater than 2.

    """
    if nbins < 1:
        raise ValueError('invalid nbins')
    bins = numpy.zeros(nbins, numpy.intp)
    nbins = API.logbins(size, nbins, bins)
    if nbins < 0:
        raise IcsError(API.logbins, nbins)
    if nbins != bins.size:
        bins = bins[:nbins].copy()
    return bins


def bins2times(
    bins: ArrayLike,
    frametime: float,
    *,
    dtype: DTypeLike = 'float32',
) -> NDArray[Any]:
    """Return mean time lag of each bin.

    Parameters:
        bins:
            Increasing upper time-lag bounds of bins.
            At least two bins.
        frametime:
            Time between frames.
        dtype:
            Data type of returned times, float32 or float64.

    """
    func = _func('bins2times_', dtype)
    bins = numpy.ascontiguousarray(bins, dtype=numpy.intp)
    times = numpy.zeros(bins.shape[0], dtype)
    status = func(bins, bins.shape[0], frametime, times)
    if status < 0:
        raise IcsError(func, status)
    return times


def nextpow2(n: int, /) -> int:
    """Return smallest power of two greater than or equal to n."""
    return int(API.nextpow2_q(n))


def numpy_correlate(
    a: NDArray[Any],
    b: NDArray[Any],
    /,
    *,
    mode: int = 0,
    axes: Sequence[int] | bool | None = None,
) -> NDArray[numpy.floating[Any]]:
    """Return cross-correlation using ``numpy.fft.fftn``.

    Reference implementation of :py:meth:`rfftnd.crosscorrelate`.

    Parameters:
        a:
            First input array.
        b:
            Second input array, same shape as ``a``.
        mode:
            Combination of ``IcsDll.MODE_*`` flags.
            Only :py:attr:`IcsDll.MODE_FCS` is used.
        axes:
            Axes to shift for centering zero lag.
            ``None`` shifts all axes. ``False`` or empty disables shifting.

    """
    a = numpy.fft.fftn(a)
    b = numpy.fft.fftn(b)
    index = (0,) * a.ndim
    scale = a[index].real * b[index].real / a.size
    a *= b.conj()
    a = numpy.fft.ifftn(a).real
    if axes or axes is None:
        a = numpy.fft.fftshift(a, axes)
    if mode & API.MODE_FCS:
        a /= scale
        a -= 1.0
    return a


def numpy_correlate1d(
    a: NDArray[Any],
    b: NDArray[Any],
    /,
    *,
    mode: int = 0,
    axes: Sequence[int] | bool | None = None,
) -> NDArray[numpy.floating[Any]]:
    """Return 1D cross-correlation using ``numpy.fft.rfft``.

    Reference implementation of :py:meth:`rfftnd.crosscorrelate`.

    Parameters:
        a:
            First 1D input array.
        b:
            Second 1D input array, same shape as ``a``.
        mode:
            Combination of ``API.MODE_*`` flags.
            Only :py:attr:`IcsDll.MODE_FCS` is used.
        axes:
            Axes to shift for centering zero lag.
            ``None`` shifts all axes. ``False`` or empty disables shifting.

    """
    n = a.size
    a = numpy.fft.rfft(a)
    b = numpy.fft.rfft(b)
    scale = a[0].real * b[0].real / n
    a *= b.conj()
    a = numpy.fft.irfft(a, n)
    if axes or axes is None:
        a = numpy.fft.fftshift(a, axes)
    if mode & API.MODE_FCS:
        a /= scale
        a -= 1.0
    return a
