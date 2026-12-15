/* ics.h */

/*
Copyright (c) 2016-2026, Christoph Gohlke
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

/*
Any code or documentation derived from this source or its documentation,
including ports, translations, and reimplementations, whether produced by
humans or AI, MUST retain the above copyright notice and the license text.
*/

/**
@file ics.h
@brief Interface to the ICS DLL.

The ICS Dynamic Link Library implements functions and classes for image
correlation spectroscopy.

@author Christoph Gohlke (https://www.cgohlke.com)
@copyright BSD 3-Clause
@version 2026.12.16

@par Requirements
- Intel oneAPI Math Kernel Library 2026
- Microsoft Visual Studio 2026

@par Notes
To use MKL threading, link to
mkl_intel_lp64.lib;mkl_intel_thread.lib;mkl_core.lib;libiomp5md.lib
else
mkl_intel_lp64.lib;mkl_core.lib;mkl_sequential.lib

@par Conventions
- Functions of the C API return ICS_OK on success or a negative error
  code: one of the ICS_*_ERROR constants or an MKL DFTI/TR status code.
- Suffixes of C API function names denote input and output data types:
  @c d double, @c f float, @c i int32_t, @c h int16_t, @c H uint16_t.
  For example, rfft1d_autocorrelate_hf() takes int16_t input and writes
  float output.
- Strides are the number of bytes required in each dimension to advance
  from one item to the next within the dimension.
- Families of type-specific functions are documented as member groups.
  Set @c DISTRIBUTE_GROUP_DOC = YES in the Doxyfile to apply the
  documentation to each member.

@par Revisions

2026.12.16

- Fix buffer overflow in yxt_dft.
- Fix race condition in yxt::ipcf.
- Fix lstics block validation for asymmetric lines.
- Fix zyx_deconv initialization and PSF centering/normalization.
- Report memory errors and exceptions from OpenMP regions.
- Return DFTI error codes as int.
- Check C API handles for NULL.
- Use thread-local MKL thread settings.
- Upgrade to oneAPI MKL 2026.
- Document code in Doxygen format.

2026.3.3

- Fix code review issues.

2025.1.6

- Upgrade to oneAPI MKL 2025.

2024.1.6

- Upgrade to oneAPI MKL 2024.

2023.1.6

- Use Visual Studio 2022.

2022.2.6

- Switch to oneAPI MKL.

2021.3.2

- Add deconvolution functions (WIP).

2019.7.10

- API change for nlsp_solve_.
- Fix Visual Studio 2019 compile error.

2018.7.18

- Add function to fit diffusion to ipcf results.
- Add nlsp solver and functions.

2017.11.29

- Add and export psf_ functions.
- Export fft2d library functions.

2017.10.2

- Add yxt_correct_bleaching_ functions.
- Export yxt_apcf_ functions.
- Add apcf function to yxt class.

2017.8.15

- Add radial helper function.
- Export yxt_lstics_ and rfft3d_lstics_ functions.
- Add lstics function to rfft3d and yxt classes.

2017.2.10

- Add yxt_subtract_immobile_ functions to subtract immobile fractions.

2017.1.28

- Add yxt_crosscorrelate_hf compatibility function for SimFCS.
- Change float argument of yxt_pcf_ functions to double (breaking).
- Rename yxt_crosscorrelate_ functions to yxt_pcf_ (breaking).
- Export yxt_imsd_ and rfft3d_imsd_ functions.
- Add imsd function to rfft3d and yxt classes.

2016.12.30

- Add symmetry speedups to yxt_crosscorrelate function.
- Fix logbins function. Inputs (256, 9) and (32, 4) returned wrong results.
- Simplify average function.
- Disable OpenMP in debug build.
- Add MKL implementations of rfft1d, rfft2d, and rfft3d.
- Remove option to compile with fft2d.

2016.6.22

- Add npoints parameter to circle function.

2016.6.10

- Initial release.

*/

#ifndef ICS_H
#define ICS_H

#include "ics_version.h"

#include <stdint.h>

#if defined(_MSC_VER)
/** @brief Signed size type, as in POSIX. */
typedef ptrdiff_t ssize_t;
#define SSIZE_MAX INTPTR_MAX /**< Maximum value of ssize_t. */
#define SSIZE_MIN INTPTR_MIN /**< Minimum value of ssize_t. */
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846 /**< pi */
#endif

/**
 * @def ICS_API
 * @brief Storage-class specifier of exported functions and variables.
 *
 * Define ICS_EXPORTS when building the DLL and ICS_USEDLL when linking to it.
 */
#ifdef ICS_USEDLL
#define ICS_API extern __declspec(dllimport)
#elif defined ICS_EXPORTS
#define ICS_API extern __declspec(dllexport)
#else
#define ICS_API
#endif

/** @name Boolean values
 *  @{ */
#define ICS_FALSE 0
#define ICS_TRUE 1
/** @} */

/** @name Return and error codes
 *  @{ */
#define ICS_OK 0                    /**< Success. */
#define ICS_ERROR -1                /**< Unspecified error. */
#define ICS_VALUE_ERROR -2          /**< Invalid argument value. */
#define ICS_MEMORY_ERROR -3         /**< Memory allocation failed. */
#define ICS_NOTIMPLEMENTED_ERROR -4 /**< Feature is not implemented. */

#define ICS_VALUE_ERROR1 -201 /**< Invalid argument value, check 1. */
#define ICS_VALUE_ERROR2 -202 /**< Invalid argument value, check 2. */
#define ICS_VALUE_ERROR3 -203 /**< Invalid argument value, check 3. */
#define ICS_VALUE_ERROR4 -204 /**< Invalid argument value, check 4. */
#define ICS_VALUE_ERROR5 -205 /**< Invalid argument value, check 5. */
#define ICS_VALUE_ERROR6 -206 /**< Invalid argument value, check 6. */
#define ICS_VALUE_ERROR7 -207 /**< Invalid argument value, check 7. */
#define ICS_VALUE_ERROR8 -208 /**< Invalid argument value, check 8. */
#define ICS_VALUE_ERROR9 -209 /**< Invalid argument value, check 9. */
/** @} */

/** @name Correlation mode flags
 *  Bit flags for the @p mode argument of the rfft classes.
 *  @{ */
#define ICS_MODE_DEFAULT 0 /**< Center and normalize by number of samples. */
#define ICS_MODE_TIME 1 /**< Do not center results in axis 0/time. */
#define ICS_MODE_FCS 2  /**< Normalize results according to FCS. */
#define ICS_MODE_CC 4   /**< Allocate second buffer for cross correlation. */

#define ICS_AXIS0 1  /**< Do not center correlation results in axis 0. */
#define ICS_AXIS1 8  /**< Do not center correlation results in axis 1. */
#define ICS_AXIS2 16 /**< Do not center correlation results in axis 2. */
/** @} */

/** @name Mask modes
 *  Define how a mask selects a block in yxt::imsd and yxt::lstics.
 *  @{ */
#define ICS_MASK_DEFAULT 0 /**< Same as ICS_MASK_ANY. */
#define ICS_MASK_ANY 0    /**< Any one mask value must be true. */
#define ICS_MASK_FIRST 1  /**< First mask value must be true. */
#define ICS_MASK_CENTER 2 /**< Center mask value must be true. */
#define ICS_MASK_ALL 4    /**< All mask values must be true. */
#define ICS_MASK_CLEAR 32 /**< Clear output if not calculated. */
/** @} */

/** @name Line modes of radial()
 *  @{ */
#define ICS_RADIUS 1   /**< Line segments start at center. */
#define ICS_DIAMETER 2 /**< Line segments pass through center. */
/** @} */

/** @name Nonlinear least squares models
 *  @{ */
#define ICS_NLSP_ND 1      /**< Maximum number of data dimensions. */
#define ICS_NLSP_1DPCF 100 /**< 1D pair correlation function model. */
/** @} */

/** @name Deconvolution modes
 *  @{ */
#define ICS_DECONV_DEFAULT 1         /**< Richardson-Lucy algorithm. */
#define ICS_DECONV_RICHARDSON_LUCY 1 /**< Richardson-Lucy algorithm. */
#define ICS_DECONV_WIENER 2          /**< Wiener filter. Not implemented. */
#define ICS_DECONV_NOPAD 256 /**< Do not pad image to reduce wrap-around. */
/** @} */

/* C++ API */

#ifdef __cplusplus

#include "mkl.h"
#include "mkl_dfti.h"
#include "mkl_rci.h"
#include "mkl_types.h"
#include "mkl_service.h"

/**
 * @brief Auto- and cross-correlation of 1D data using MKL real DFT.
 *
 * Results are centered unless ICS_AXIS0 is set in mode.
 */
struct rfft1d {
   public:
    rfft1d(const ssize_t shape0, const int mode = 0);

    ~rfft1d();

    /**
     * @brief Set mode flags.
     * @param[in] mode Combination of ICS_MODE_* and ICS_AXIS* flags.
     */
    void
    set_mode(int mode)
    {
        mode_ = mode;
    }

    template <typename Ti, typename To>
    void
    autocorrelate(const Ti *data, To *out, const ssize_t *strides = NULL);

    template <typename Ti, typename To>
    void
    crosscorrelate(
        const Ti *data0,
        const Ti *data1,
        To *out,
        const ssize_t *strides0 = NULL,
        const ssize_t *strides1 = NULL);

   private:
    DFTI_DESCRIPTOR_HANDLE dfti_handle_; /**< MKL DFT descriptor. */
    int mode_;                           /**< Mode flags. */
    ssize_t n0_;  /**< Shape of input and output arrays. */
    double suma_; /**< Sum of data in a_. */
    double *a_;   /**< Input/output buffer. */
    double *b_;   /**< Cross correlation buffer. */

    void
    alloc_();

    void
    free_();

    template <typename T>
    void
    copy_input_(double *a, const T *data, const ssize_t *strides);

    template <typename T>
    void
    copy_output_(
        T *out,
        double *a,
        const double scale = 1.0,
        const double offset = 0.0);
};

/**
 * @brief Auto- and cross-correlation of 2D data using MKL real DFT.
 *
 * Results are centered unless ICS_AXIS0 or ICS_AXIS1 are set in mode.
 */
struct rfft2d {
   public:
    rfft2d(const ssize_t shape0, const ssize_t shape1, const int mode = 0);

    ~rfft2d();

    /** @copydoc rfft1d::set_mode */
    void
    set_mode(int mode)
    {
        mode_ = mode;
    }

    template <typename Ti, typename To>
    void
    autocorrelate(const Ti *data, To *out, const ssize_t *strides = NULL);

    template <typename Ti, typename To>
    void
    crosscorrelate(
        const Ti *data0,
        const Ti *data1,
        To *out,
        const ssize_t *strides0 = NULL,
        const ssize_t *strides1 = NULL);

    template <typename To>
    void
    lstics(
        const double *data,
        const double *channel,
        const ssize_t *strides,
        To *out,
        const ssize_t *outstrides,
        const ssize_t *line,
        const ssize_t *bins,
        const ssize_t nbins,
        const double filter);

   private:
    DFTI_DESCRIPTOR_HANDLE dfti_handle_; /**< MKL DFT descriptor. */
    int mode_;                           /**< Mode flags. */
    ssize_t n0_, n1_;  /**< Shape of input and output arrays. */
    ssize_t size_;     /**< Size of internal buffers. */
    ssize_t shape_[2]; /**< Shape of internal buffers. */
    MKL_LONG rstrides_[3]; /**< DFTI strides of real domain. */
    MKL_LONG cstrides_[3]; /**< DFTI strides of complex domain. */
    double suma_; /**< Sum of data in a_. */
    double *a_;   /**< Input/output buffer. */
    double *b_;   /**< Cross correlation buffer. */

    void
    alloc_();

    void
    free_();

    template <typename T>
    void
    copy_input_(double *a, const T *data, const ssize_t *strides);

    template <typename T>
    void
    copy_output_(
        T *out,
        double *a,
        const double scale = 1.0,
        const double offset = 0.0);

    void
    copy_input_(
        double *a,
        const double *data,
        const ssize_t *strides,
        const ssize_t *points);
};

/**
 * @brief Auto- and cross-correlation of 3D data using MKL real DFT.
 *
 * Results are centered unless ICS_AXIS0, ICS_AXIS1, or ICS_AXIS2 are set
 * in mode. Only some combinations of axis flags are implemented.
 */
struct rfft3d {
   public:
    rfft3d(
        const ssize_t shape0,
        const ssize_t shape1,
        const ssize_t shape2,
        const int mode = 0);

    ~rfft3d();

    /** @copydoc rfft1d::set_mode */
    void
    set_mode(int mode)
    {
        mode_ = mode;
    }

    template <typename Ti, typename To>
    void
    autocorrelate(const Ti *data, To *out, const ssize_t *strides = NULL);

    template <typename Ti, typename To>
    void
    crosscorrelate(
        const Ti *data0,
        const Ti *data1,
        To *out,
        const ssize_t *strides0 = NULL,
        const ssize_t *strides1 = NULL);

    template <typename To>
    void
    imsd(
        const double *data,
        const double *channel,
        const ssize_t *strides,
        To *out,
        const ssize_t *outstrides,
        const ssize_t *bins,
        const ssize_t nbins,
        const double filter);

   private:
    DFTI_DESCRIPTOR_HANDLE dfti_handle_; /**< MKL DFT descriptor. */
    int mode_;                           /**< Mode flags. */
    ssize_t n0_, n1_, n2_; /**< Shape of input and output arrays. */
    ssize_t size_;         /**< Size of internal buffers. */
    ssize_t shape_[3];     /**< Shape of internal buffers. */
    MKL_LONG rstrides_[4]; /**< DFTI strides of real domain. */
    MKL_LONG cstrides_[4]; /**< DFTI strides of complex domain. */
    double suma_; /**< Sum of data in a_. */
    double *a_;   /**< Input/output buffer. */
    double *b_;   /**< Cross correlation buffer. */

    void
    alloc_();

    void
    free_();

    void
    set_strides_();

    template <typename T>
    void
    copy_input_(double *a, const T *data, const ssize_t *strides);

    template <typename T>
    void
    copy_output_(
        T *out,
        double *a,
        const double scale = 1.0,
        const double offset = 0.0);
};

/**
 * @brief 3D real buffer with in-place and out-of-place MKL DFT.
 *
 * Building block of zyx_deconv. The last dimension of the internal buffer
 * is padded to hold the complex conjugate-even DFT.
 *
 * @tparam T Floating point type of buffer: float or double.
 */
template <typename T>
struct zyx {
   public:
    zyx(const ssize_t *shape);

    ~zyx();

    T *
    zyx_get_buffer(ssize_t *shape = NULL, ssize_t *strides = NULL);

    /** @brief Return number of elements in data region of buffer. */
    ssize_t
    size()
    {
        return n0_ * n1_ * n2_;
    };

    template <typename Ti>
    void
    copy_input(const Ti *data, const ssize_t *shape, const ssize_t *strides);

    template <typename Ti>
    T
    copy_input_wrapped(
        const Ti *data, const ssize_t *shape, const ssize_t *strides);

    void
    copy_from(zyx<T> &other);

    void
    set_nthreads(const int nthreads);

    template <typename To>
    void
    copy_output(To *out, const ssize_t *shape, const ssize_t *strides);

    void
    dfti_forward();

    void
    dfti_forward(zyx<T> &out);

    void
    dfti_backward();

    void
    dfti_backward(zyx<T> &out);

    void
    complex_multiply(zyx<T> &b);

    void
    complex_multiply_conj(zyx<T> &b);

    void
    real_multiply(const T b);

    void
    real_multiply(zyx<T> &b);

    void
    real_divide(const T b);

    void
    real_divide(zyx<T> &b);

    void
    real_divide_by_self(zyx<T> &b);

    void
    real_const(const T c);

   private:
    DFTI_DESCRIPTOR_HANDLE dfti_handle_; /**< MKL DFT descriptor. */
    ssize_t n0_, n1_, n2_; /**< Shape of input and output arrays. */
    ssize_t size_;         /**< Size of internal buffers. */
    ssize_t shape_[3];     /**< Shape of internal buffers. */
    MKL_LONG rstrides_[4]; /**< DFTI strides of real domain. */
    MKL_LONG cstrides_[4]; /**< DFTI strides of complex domain. */
    T suma_;               /**< Sum of data in a_. */
    T *a_;                 /**< Input/output buffer. */
    int nthreads_ = 1;     /**< Number of OpenMP threads. */

    void
    alloc_();

    void
    free_();

    void
    set_placement_(bool inplace = true);
};

/**
 * @brief Deconvolution of 3D images using FFT.
 * @tparam T Floating point type of computations: float or double.
 */
template <typename T>
struct zyx_deconv {
   public:
    zyx_deconv(const ssize_t *shape);

    ~zyx_deconv();

    template <typename Ti>
    void
    set_image(const Ti *data, const ssize_t *shape, const ssize_t *strides);

    template <typename Ti>
    void
    set_psf(const Ti *data, const ssize_t *shape, const ssize_t *strides);

    template <typename To>
    void
    get_image(To *out, const ssize_t *shape, const ssize_t *strides);

    void
    richardson_lucy(const int niter, const int nthreads = 0);

   private:
    zyx<T> *img_; /**< Observed image. */
    zyx<T> *obj_; /**< Estimated object. */
    zyx<T> *otf_; /**< Optical transfer function, DFT of PSF. */
    zyx<T> *tmp_; /**< Work buffer. */
};

/**
 * @brief Image correlation analysis of image time series.
 *
 * Caches time series of a yxt image stack, or their forward DFTs, in an
 * internal buffer that can be reused for successive analyses.
 */
struct yxt {
   public:
    yxt(const ssize_t *size);
    ~yxt();

    double *
    yxt_get_buffer(ssize_t *shape, ssize_t *strides);

    template <typename Ti, typename To>
    void
    apcf(
        const Ti *data,
        const ssize_t *strides,
        To *out,
        const ssize_t *outstrides,
        const ssize_t *bins,
        const ssize_t nbins,
        const int autocorr = ICS_FALSE,
        const double filter = 0.7,
        const int nthreads = 0);

    template <typename Ti, typename To>
    void
    ipcf(
        const Ti *data,
        const Ti *channel,
        const ssize_t *strides,
        To *out,
        const ssize_t *outstrides,
        const ssize_t *points,
        const ssize_t npoints,
        const ssize_t *bins,
        const ssize_t nbins,
        const double threshold = 0.0,
        const double filter = 0.7,
        const int nthreads = 0);

    template <typename Ti, typename Tm, typename To>
    void
    imsd(
        const Ti *data,
        const ssize_t *strides,
        const Ti *data1,
        const ssize_t *strides1,
        const Tm *mask,
        const ssize_t *maskstrides,
        const int32_t maskmode,
        To *out,
        const ssize_t *outstrides,
        const ssize_t *block,
        const ssize_t *bins,
        const ssize_t nbins,
        const double filter = 0.7,
        const int nthreads = 0);

    template <typename Ti, typename Tm, typename To>
    void
    lstics(
        const Ti *data,
        const ssize_t *strides,
        const Ti *data1,
        const ssize_t *strides1,
        const Tm *mask,
        const ssize_t *maskstrides,
        const int32_t maskmode,
        To *out,
        const ssize_t *outstrides,
        const ssize_t *lines,
        const ssize_t *linesshape,
        const ssize_t *blocks,
        const ssize_t *bins,
        const ssize_t nbins,
        const double filter = 0.7,
        const int nthreads = 0);

   private:
    ssize_t ysize_, xsize_, tsize_; /**< Shape of input region/array. */
    double *a_;                     /**< Buffer for data. */
    double *b_;                     /**< Buffer for channel. */
    ssize_t size_;                  /**< Size of internal buffers. */
    ssize_t shape_[3];              /**< Shape of internal buffers. */
    ssize_t strides_[3]; /**< Strides of internal buffers in doubles. */
};

/** @brief Extra data passed to objective functions of nlsp. */
struct nlsp_extra_t {
    void *y; /**< Function values f(x) to fit. */
    void *x; /**< Values of x axis and constants. */
};

/**
 * @brief Nonlinear least squares problem solver.
 *
 * Uses the MKL Trust-Region algorithm, optionally with boundary
 * constraints.
 */
struct nlsp {
   public:
    nlsp(int model, ssize_t *shape);

    ~nlsp();

    template <typename Ti>
    void
    solve(
        const Ti *data,
        const ssize_t *strides,
        void *extra,
        double *guess,
        double *bounds,
        double *solution);

    template <typename To>
    void
    eval(To *data, const ssize_t *strides);

    void
    set(MKL_INT iter1, MKL_INT iter2, double *eps, double eps_jac_, double rs);

    void
    get(MKL_INT *, MKL_INT *, double *, double *);

   private:
    /** User's objective function. */
    USRFCNXD objective_ = NULL;
    /** Extra data for objective function. */
    nlsp_extra_t *extra_ = NULL;
    /** TR solver handle with boundary constraints. */
    _TRNSPBC_HANDLE_t handle_bc_ = NULL;
    /** TR solver handle without constraints. */
    _TRNSP_HANDLE_t handle_ = NULL;
    /** Number of function variables. */
    MKL_INT n_ = 0;
    /** Dimension of function value. */
    MKL_INT m_ = 0;
    /** Maximum number of iterations. */
    MKL_INT iter1_ = 0;
    /** Maximum number of iterations of calculation of trial-step. */
    MKL_INT iter2_ = 0;
    /** Initial step bound. */
    double rs_ = 0.0;
    /** Precisions for stop-criteria. */
    double eps_[6];
    /** Precision of the Jacobian matrix calculation. */
    double eps_jac_;
    /** Solution vector contains values x for f(x). */
    double *x_ = NULL;
    /** Data to fit. */
    double *y_ = NULL;
    /** Function value vector: fvec[i] = (yi - fi(x)). */
    double *fvec_ = NULL;
    /** Jacobian matrix. */
    double *fjac_ = NULL;
    /** Lower bounds. */
    double *lw_ = NULL;
    /** Upper bounds. */
    double *up_ = NULL;
    /** Dimension of input data. */
    int ndim_ = 0;
    /** Shape of input data. */
    ssize_t shape_[ICS_NLSP_ND];
};

template <typename Ti, typename To, typename Tx>
void
ipcf_nlsp_1dpcf(
    const Ti *ipcf,
    const ssize_t *shape,
    const ssize_t *strides,
    const Tx *times,
    const Tx *distances,
    const Tx *args,
    const Tx *bounds,
    Tx *ix,
    const ssize_t *stridesx,
    To *ifx,
    const ssize_t *stridesfx,
    Tx *status,
    const ssize_t *stridesstatus,
    const Tx *settings = NULL,
    const bool average = false,
    const int nthreads = 0);

/* extern objective functions */
extern "C" {
/**
 * @brief Objective function for fitting 1D pair correlation functions.
 *
 * Model: f(t) = dc / (1 + 4 D t / w2) * exp(-d2 / (4 D t + w2)).
 *
 * @param[in] m Number of data points.
 * @param[in] n Number of variables. Must be 2.
 * @param[in] x Variables: dc, D.
 * @param[out] f Residuals max(y, 0) - f(t), or f(t) if y is NULL.
 * @param[in] extra Pointer to nlsp_extra_t. Its y member points to m
 *     function values or is NULL. Its x member points to m times followed
 *     by the constants w2 (squared waist) and d2 (squared distance).
 */
ICS_API void
nlsp_1dpcf(MKL_INT *m, MKL_INT *n, double *x, double *f, void *extra);
}

#else
struct zyx;
struct yxt;
struct rfft1d;
struct rfft2d;
struct rfft3d;
struct nlsp;
#endif

/* C API */

/** @brief Opaque handle to rfft1d instance. */
typedef struct rfft1d *rfft1d_handle;
/** @brief Opaque handle to rfft2d instance. */
typedef struct rfft2d *rfft2d_handle;
/** @brief Opaque handle to rfft3d instance. */
typedef struct rfft3d *rfft3d_handle;
/** @brief Opaque handle to yxt instance. */
typedef struct yxt *yxt_handle;
/** @brief Opaque handle to nlsp instance. */
typedef struct nlsp *nlsp_handle;

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Version string of the ICS library. */
ICS_API const char *ICS_VERSION;

/* rfft1d class */

/**
 * @brief Create rfft1d instance.
 * @param[in] shape0 Size of data. Must be a power of 2 greater than 1.
 * @param[in] mode Combination of ICS_MODE_* and ICS_AXIS0 flags.
 * @return Handle to new instance, or NULL on failure.
 */
ICS_API rfft1d_handle
rfft1d_new(ssize_t shape0, int mode);

/**
 * @brief Delete rfft1d instance.
 * @param[in] handle Handle returned by rfft1d_new(). May be NULL.
 */
ICS_API void rfft1d_del(rfft1d_handle handle);

/**
 * @brief Set mode flags of rfft1d instance.
 * @param[in] handle Handle returned by rfft1d_new().
 * @param[in] mode Combination of ICS_MODE_* and ICS_AXIS0 flags.
 */
ICS_API void
rfft1d_mode(rfft1d_handle handle, int mode);

/** @name rfft1d_autocorrelate
 *  @{ */

/**
 * @brief Autocorrelate 1D data.
 *
 * @param[in] handle Handle returned by rfft1d_new().
 * @param[in] data Input array of shape0 items.
 * @param[out] out Output array of shape0 items.
 * @param[in] strides Byte stride of data. If NULL, data is contiguous.
 * @return ICS_OK on success, else error code.
 * @see rfft1d::autocorrelate
 */
ICS_API int
rfft1d_autocorrelate_dd(
    rfft1d_handle handle, const double *data, double *out, ssize_t *strides);

ICS_API int
rfft1d_autocorrelate_df(
    rfft1d_handle handle, const double *data, float *out, ssize_t *strides);

ICS_API int
rfft1d_autocorrelate_ff(
    rfft1d_handle handle, const float *data, float *out, ssize_t *strides);

ICS_API int
rfft1d_autocorrelate_fd(
    rfft1d_handle handle, const float *data, double *out, ssize_t *strides);

ICS_API int
rfft1d_autocorrelate_if(
    rfft1d_handle handle, const int *data, float *out, ssize_t *strides);

ICS_API int
rfft1d_autocorrelate_id(
    rfft1d_handle handle, const int *data, double *out, ssize_t *strides);

ICS_API int
rfft1d_autocorrelate_hf(
    rfft1d_handle handle, const int16_t *data, float *out, ssize_t *strides);

ICS_API int
rfft1d_autocorrelate_hd(
    rfft1d_handle handle,
    const int16_t *data,
    double *out,
    ssize_t *strides);

ICS_API int
rfft1d_autocorrelate_Hf(
    rfft1d_handle handle,
    const uint16_t *data,
    float *out,
    ssize_t *strides);

ICS_API int
rfft1d_autocorrelate_Hd(
    rfft1d_handle handle,
    const uint16_t *data,
    double *out,
    ssize_t *strides);

/** @} */

/** @name rfft1d_crosscorrelate
 *  @{ */

/**
 * @brief Cross-correlate 1D data.
 *
 * @param[in] handle Handle returned by rfft1d_new().
 * @param[in] data0 First input array of shape0 items.
 *     If NULL, reuse the DFT of data0 from the previous call.
 * @param[in] data1 Second input array of shape0 items.
 * @param[out] out Output array of shape0 items.
 * @param[in] strides0 Byte stride of data0. If NULL, data0 is contiguous.
 * @param[in] strides1 Byte stride of data1. If NULL, data1 is contiguous.
 * @return ICS_OK on success, else error code.
 * @see rfft1d::crosscorrelate
 */
ICS_API int
rfft1d_crosscorrelate_dd(
    rfft1d_handle handle,
    const double *data0,
    const double *data1,
    double *out,
    ssize_t *strides0,
    ssize_t *strides1);

ICS_API int
rfft1d_crosscorrelate_df(
    rfft1d_handle handle,
    const double *data0,
    const double *data1,
    float *out,
    ssize_t *strides0,
    ssize_t *strides1);

ICS_API int
rfft1d_crosscorrelate_ff(
    rfft1d_handle handle,
    const float *data0,
    const float *data1,
    float *out,
    ssize_t *strides0,
    ssize_t *strides1);

ICS_API int
rfft1d_crosscorrelate_fd(
    rfft1d_handle handle,
    const float *data0,
    const float *data1,
    double *out,
    ssize_t *strides0,
    ssize_t *strides1);

ICS_API int
rfft1d_crosscorrelate_if(
    rfft1d_handle handle,
    const int *data0,
    const int *data1,
    float *out,
    ssize_t *strides0,
    ssize_t *strides1);

ICS_API int
rfft1d_crosscorrelate_id(
    rfft1d_handle handle,
    const int *data0,
    const int *data1,
    double *out,
    ssize_t *strides0,
    ssize_t *strides1);

ICS_API int
rfft1d_crosscorrelate_hf(
    rfft1d_handle handle,
    const int16_t *data0,
    const int16_t *data1,
    float *out,
    ssize_t *strides0,
    ssize_t *strides1);

ICS_API int
rfft1d_crosscorrelate_hd(
    rfft1d_handle handle,
    const int16_t *data0,
    const int16_t *data1,
    double *out,
    ssize_t *strides0,
    ssize_t *strides1);

ICS_API int
rfft1d_crosscorrelate_Hf(
    rfft1d_handle handle,
    const uint16_t *data0,
    const uint16_t *data1,
    float *out,
    ssize_t *strides0,
    ssize_t *strides1);

ICS_API int
rfft1d_crosscorrelate_Hd(
    rfft1d_handle handle,
    const uint16_t *data0,
    const uint16_t *data1,
    double *out,
    ssize_t *strides0,
    ssize_t *strides1);

/** @} */

/* rfft2d class */

/**
 * @brief Create rfft2d instance.
 * @param[in] shape0 Size of data in first dimension.
 *     Must be a power of 2 greater than 1.
 * @param[in] shape1 Size of data in second dimension.
 *     Must be a power of 2 greater than 1.
 * @param[in] mode Combination of ICS_MODE_* and ICS_AXIS* flags.
 * @return Handle to new instance, or NULL on failure.
 */
ICS_API rfft2d_handle
rfft2d_new(ssize_t shape0, ssize_t shape1, int mode);

/**
 * @brief Delete rfft2d instance.
 * @param[in] handle Handle returned by rfft2d_new(). May be NULL.
 */
ICS_API void rfft2d_del(rfft2d_handle handle);

/**
 * @brief Set mode flags of rfft2d instance.
 * @param[in] handle Handle returned by rfft2d_new().
 * @param[in] mode Combination of ICS_MODE_* and ICS_AXIS* flags.
 */
ICS_API void
rfft2d_mode(rfft2d_handle handle, int mode);

/** @name rfft2d_autocorrelate
 *  @{ */

/**
 * @brief Autocorrelate 2D data.
 *
 * @param[in] handle Handle returned by rfft2d_new().
 * @param[in] data Input array of shape (shape0, shape1).
 * @param[out] out Contiguous output array of shape (shape0, shape1).
 * @param[in] strides Byte strides of data in 2 dimensions.
 *     If NULL, data is C-contiguous.
 * @return ICS_OK on success, else error code.
 * @see rfft2d::autocorrelate
 */
ICS_API int
rfft2d_autocorrelate_dd(
    rfft2d_handle handle, const double *data, double *out, ssize_t *strides);

ICS_API int
rfft2d_autocorrelate_df(
    rfft2d_handle handle, const double *data, float *out, ssize_t *strides);

ICS_API int
rfft2d_autocorrelate_ff(
    rfft2d_handle handle, const float *data, float *out, ssize_t *strides);

ICS_API int
rfft2d_autocorrelate_fd(
    rfft2d_handle handle, const float *data, double *out, ssize_t *strides);

ICS_API int
rfft2d_autocorrelate_if(
    rfft2d_handle handle, const int *data, float *out, ssize_t *strides);

ICS_API int
rfft2d_autocorrelate_id(
    rfft2d_handle handle, const int *data, double *out, ssize_t *strides);

ICS_API int
rfft2d_autocorrelate_hf(
    rfft2d_handle handle, const int16_t *data, float *out, ssize_t *strides);

ICS_API int
rfft2d_autocorrelate_hd(
    rfft2d_handle handle,
    const int16_t *data,
    double *out,
    ssize_t *strides);

ICS_API int
rfft2d_autocorrelate_Hf(
    rfft2d_handle handle,
    const uint16_t *data,
    float *out,
    ssize_t *strides);

ICS_API int
rfft2d_autocorrelate_Hd(
    rfft2d_handle handle,
    const uint16_t *data,
    double *out,
    ssize_t *strides);

/** @} */

/** @name rfft2d_crosscorrelate
 *  @{ */

/**
 * @brief Cross-correlate 2D data.
 *
 * @param[in] handle Handle returned by rfft2d_new().
 * @param[in] data0 First input array of shape (shape0, shape1).
 *     If NULL, reuse the DFT of data0 from the previous call.
 * @param[in] data1 Second input array of shape (shape0, shape1).
 * @param[out] out Contiguous output array of shape (shape0, shape1).
 * @param[in] strides0 Byte strides of data0 in 2 dimensions.
 *     If NULL, data0 is C-contiguous.
 * @param[in] strides1 Byte strides of data1 in 2 dimensions.
 *     If NULL, data1 is C-contiguous.
 * @return ICS_OK on success, else error code.
 * @see rfft2d::crosscorrelate
 */
ICS_API int
rfft2d_crosscorrelate_dd(
    rfft2d_handle handle,
    const double *data0,
    const double *data1,
    double *out,
    ssize_t *strides0,
    ssize_t *strides1);

ICS_API int
rfft2d_crosscorrelate_df(
    rfft2d_handle handle,
    const double *data0,
    const double *data1,
    float *out,
    ssize_t *strides0,
    ssize_t *strides1);

ICS_API int
rfft2d_crosscorrelate_ff(
    rfft2d_handle handle,
    const float *data0,
    const float *data1,
    float *out,
    ssize_t *strides0,
    ssize_t *strides1);

ICS_API int
rfft2d_crosscorrelate_fd(
    rfft2d_handle handle,
    const float *data0,
    const float *data1,
    double *out,
    ssize_t *strides0,
    ssize_t *strides1);

ICS_API int
rfft2d_crosscorrelate_if(
    rfft2d_handle handle,
    const int *data0,
    const int *data1,
    float *out,
    ssize_t *strides0,
    ssize_t *strides1);

ICS_API int
rfft2d_crosscorrelate_id(
    rfft2d_handle handle,
    const int *data0,
    const int *data1,
    double *out,
    ssize_t *strides0,
    ssize_t *strides1);

ICS_API int
rfft2d_crosscorrelate_hf(
    rfft2d_handle handle,
    const int16_t *data0,
    const int16_t *data1,
    float *out,
    ssize_t *strides0,
    ssize_t *strides1);

ICS_API int
rfft2d_crosscorrelate_hd(
    rfft2d_handle handle,
    const int16_t *data0,
    const int16_t *data1,
    double *out,
    ssize_t *strides0,
    ssize_t *strides1);

ICS_API int
rfft2d_crosscorrelate_Hf(
    rfft2d_handle handle,
    const uint16_t *data0,
    const uint16_t *data1,
    float *out,
    ssize_t *strides0,
    ssize_t *strides1);

ICS_API int
rfft2d_crosscorrelate_Hd(
    rfft2d_handle handle,
    const uint16_t *data0,
    const uint16_t *data1,
    double *out,
    ssize_t *strides0,
    ssize_t *strides1);

/** @} */

/** @name rfft2d_lstics
 *  @{ */

/**
 * @brief Calculate line STICS function of points in yxt buffer.
 *
 * Correlates the time series of shape0 points along a line in 2D.
 * The rfft2d instance must be created with shape (line length, number of
 * time points).
 *
 * @param[in] handle Handle returned by rfft2d_new().
 * @param[in] data 3D yxt array of time series.
 * @param[in] channel 3D yxt array of time series of second channel.
 *     If NULL or data, data is autocorrelated.
 * @param[in] strides Strides of data and channel in units of doubles,
 *     not bytes.
 * @param[out] out 2D output array of shape (line length, nbins).
 * @param[in] outstrides Byte strides of out in 2 dimensions.
 * @param[in] line Array of shape0 (x, y) coordinates relative to data.
 * @param[in] bins Strictly increasing bin end indices along time axis.
 * @param[in] nbins Number of bins.
 * @param[in] filter Factor for exponential smoothing of binned curves.
 * @return ICS_OK on success, else error code.
 * @see rfft2d::lstics
 */
ICS_API int
rfft2d_lstics_f(
    rfft2d_handle handle,
    const double *data,
    const double *channel,
    ssize_t *strides,
    float *out,
    ssize_t *outstrides,
    ssize_t *line,
    ssize_t *bins,
    ssize_t nbins,
    double filter);

ICS_API int
rfft2d_lstics_d(
    rfft2d_handle handle,
    const double *data,
    const double *channel,
    ssize_t *strides,
    double *out,
    ssize_t *outstrides,
    ssize_t *line,
    ssize_t *bins,
    ssize_t nbins,
    double filter);

/** @} */

/* rfft3d class */

/**
 * @brief Create rfft3d instance.
 * @param[in] shape0 Size of data in first dimension.
 *     Must be a power of 2 greater than 1.
 * @param[in] shape1 Size of data in second dimension.
 *     Must be a power of 2 greater than 1.
 * @param[in] shape2 Size of data in third dimension.
 *     Must be a power of 2 greater than 1.
 * @param[in] mode Combination of ICS_MODE_* and ICS_AXIS* flags.
 * @return Handle to new instance, or NULL on failure.
 */
ICS_API rfft3d_handle
rfft3d_new(ssize_t shape0, ssize_t shape1, ssize_t shape2, int mode);

/**
 * @brief Delete rfft3d instance.
 * @param[in] handle Handle returned by rfft3d_new(). May be NULL.
 */
ICS_API void rfft3d_del(rfft3d_handle handle);

/**
 * @brief Set mode flags of rfft3d instance.
 * @param[in] handle Handle returned by rfft3d_new().
 * @param[in] mode Combination of ICS_MODE_* and ICS_AXIS* flags.
 */
ICS_API void
rfft3d_mode(rfft3d_handle handle, int mode);

/** @name rfft3d_autocorrelate
 *  @{ */

/**
 * @brief Autocorrelate 3D data.
 *
 * @param[in] handle Handle returned by rfft3d_new().
 * @param[in] data Input array of shape (shape0, shape1, shape2).
 * @param[out] out Contiguous output array of shape (shape0, shape1, shape2).
 * @param[in] strides Byte strides of data in 3 dimensions.
 *     If NULL, data is C-contiguous.
 * @return ICS_OK on success, else error code.
 * @see rfft3d::autocorrelate
 */
ICS_API int
rfft3d_autocorrelate_dd(
    rfft3d_handle handle, const double *data, double *out, ssize_t *strides);

ICS_API int
rfft3d_autocorrelate_df(
    rfft3d_handle handle, const double *data, float *out, ssize_t *strides);

ICS_API int
rfft3d_autocorrelate_ff(
    rfft3d_handle handle, const float *data, float *out, ssize_t *strides);

ICS_API int
rfft3d_autocorrelate_fd(
    rfft3d_handle handle, const float *data, double *out, ssize_t *strides);

ICS_API int
rfft3d_autocorrelate_if(
    rfft3d_handle handle, const int *data, float *out, ssize_t *strides);

ICS_API int
rfft3d_autocorrelate_id(
    rfft3d_handle handle, const int *data, double *out, ssize_t *strides);

ICS_API int
rfft3d_autocorrelate_hf(
    rfft3d_handle handle, const int16_t *data, float *out, ssize_t *strides);

ICS_API int
rfft3d_autocorrelate_hd(
    rfft3d_handle handle,
    const int16_t *data,
    double *out,
    ssize_t *strides);

ICS_API int
rfft3d_autocorrelate_Hf(
    rfft3d_handle handle,
    const uint16_t *data,
    float *out,
    ssize_t *strides);

ICS_API int
rfft3d_autocorrelate_Hd(
    rfft3d_handle handle,
    const uint16_t *data,
    double *out,
    ssize_t *strides);

/** @} */

/** @name rfft3d_crosscorrelate
 *  @{ */

/**
 * @brief Cross-correlate 3D data.
 *
 * @param[in] handle Handle returned by rfft3d_new().
 * @param[in] data0 First input array of shape (shape0, shape1, shape2).
 *     If NULL, reuse the DFT of data0 from the previous call.
 * @param[in] data1 Second input array of shape (shape0, shape1, shape2).
 * @param[out] out Contiguous output array of shape (shape0, shape1, shape2).
 * @param[in] strides0 Byte strides of data0 in 3 dimensions.
 *     If NULL, data0 is C-contiguous.
 * @param[in] strides1 Byte strides of data1 in 3 dimensions.
 *     If NULL, data1 is C-contiguous.
 * @return ICS_OK on success, else error code.
 * @see rfft3d::crosscorrelate
 */
ICS_API int
rfft3d_crosscorrelate_dd(
    rfft3d_handle handle,
    const double *data0,
    const double *data1,
    double *out,
    ssize_t *strides0,
    ssize_t *strides1);

ICS_API int
rfft3d_crosscorrelate_df(
    rfft3d_handle handle,
    const double *data0,
    const double *data1,
    float *out,
    ssize_t *strides0,
    ssize_t *strides1);

ICS_API int
rfft3d_crosscorrelate_ff(
    rfft3d_handle handle,
    const float *data0,
    const float *data1,
    float *out,
    ssize_t *strides0,
    ssize_t *strides1);

ICS_API int
rfft3d_crosscorrelate_fd(
    rfft3d_handle handle,
    const float *data0,
    const float *data1,
    double *out,
    ssize_t *strides0,
    ssize_t *strides1);

ICS_API int
rfft3d_crosscorrelate_if(
    rfft3d_handle handle,
    const int *data0,
    const int *data1,
    float *out,
    ssize_t *strides0,
    ssize_t *strides1);

ICS_API int
rfft3d_crosscorrelate_id(
    rfft3d_handle handle,
    const int *data0,
    const int *data1,
    double *out,
    ssize_t *strides0,
    ssize_t *strides1);

ICS_API int
rfft3d_crosscorrelate_hf(
    rfft3d_handle handle,
    const int16_t *data0,
    const int16_t *data1,
    float *out,
    ssize_t *strides0,
    ssize_t *strides1);

ICS_API int
rfft3d_crosscorrelate_hd(
    rfft3d_handle handle,
    const int16_t *data0,
    const int16_t *data1,
    double *out,
    ssize_t *strides0,
    ssize_t *strides1);

ICS_API int
rfft3d_crosscorrelate_Hf(
    rfft3d_handle handle,
    const uint16_t *data0,
    const uint16_t *data1,
    float *out,
    ssize_t *strides0,
    ssize_t *strides1);

ICS_API int
rfft3d_crosscorrelate_Hd(
    rfft3d_handle handle,
    const uint16_t *data0,
    const uint16_t *data1,
    double *out,
    ssize_t *strides0,
    ssize_t *strides1);

/** @} */

/** @name rfft3d_imsd
 *  @{ */

/**
 * @brief Calculate image mean square displacement of block in yxt buffer.
 *
 * The rfft3d instance must be created with shape (block length,
 * block width, number of time points).
 *
 * @param[in] handle Handle returned by rfft3d_new().
 * @param[in] data 3D yxt array of time series.
 * @param[in] channel 3D yxt array of time series of second channel.
 *     If NULL or data, data is autocorrelated.
 * @param[in] strides Strides of data and channel in units of doubles,
 *     not bytes.
 * @param[out] out 3D output array of shape (shape0, shape1, nbins).
 * @param[in] outstrides Byte strides of out in 3 dimensions.
 * @param[in] bins Strictly increasing bin end indices along time axis.
 * @param[in] nbins Number of bins.
 * @param[in] filter Factor for exponential smoothing of binned curves.
 * @return ICS_OK on success, else error code.
 * @see rfft3d::imsd
 */
ICS_API int
rfft3d_imsd_f(
    rfft3d_handle handle,
    const double *data,
    const double *channel,
    ssize_t *strides,
    float *out,
    ssize_t *outstrides,
    ssize_t *bins,
    ssize_t nbins,
    double filter);

ICS_API int
rfft3d_imsd_d(
    rfft3d_handle handle,
    const double *data,
    const double *channel,
    ssize_t *strides,
    double *out,
    ssize_t *outstrides,
    ssize_t *bins,
    ssize_t nbins,
    double filter);

/** @} */

/* yxt class */

/**
 * @brief Create yxt instance.
 * @param[in] shape Sizes of data in y, x, and t dimensions.
 * @return Handle to new instance, or NULL on failure.
 * @see yxt::yxt
 */
ICS_API yxt_handle
yxt_new(const ssize_t *shape);

/**
 * @brief Delete yxt instance.
 * @param[in] handle Handle returned by yxt_new(). May be NULL.
 */
ICS_API void yxt_del(yxt_handle handle);

/**
 * @brief Return pointer to internal buffer of yxt instance.
 * @param[in] handle Handle returned by yxt_new().
 * @param[out] shape If not NULL, receives 3 sizes of the data region.
 * @param[out] strides If not NULL, receives 3 byte strides of buffer.
 * @return Pointer to internal buffer, or NULL if handle is NULL.
 */
ICS_API double *
yxt_get_buffer(yxt_handle handle, ssize_t *shape, ssize_t *strides);

/** @name yxt_apcf
 *  @{ */

/**
 * @brief Calculate all pair correlation functions for Airy detector.
 * @param[in] handle Handle returned by yxt_new().
 * @copydetails yxt::apcf
 * @return ICS_OK on success, else error code.
 */
ICS_API int
yxt_apcf_df(
    yxt_handle handle,
    const double *data,
    ssize_t *strides,
    float *out,
    ssize_t *outstrides,
    ssize_t *bins,
    ssize_t nbins,
    int autocorr,
    double filter,
    int nthreads);

ICS_API int
yxt_apcf_ff(
    yxt_handle handle,
    const float *data,
    ssize_t *strides,
    float *out,
    ssize_t *outstrides,
    ssize_t *bins,
    ssize_t nbins,
    int autocorr,
    double filter,
    int nthreads);

ICS_API int
yxt_apcf_if(
    yxt_handle handle,
    const int32_t *data,
    ssize_t *strides,
    float *out,
    ssize_t *outstrides,
    ssize_t *bins,
    ssize_t nbins,
    int autocorr,
    double filter,
    int nthreads);

ICS_API int
yxt_apcf_hf(
    yxt_handle handle,
    const int16_t *data,
    ssize_t *strides,
    float *out,
    ssize_t *outstrides,
    ssize_t *bins,
    ssize_t nbins,
    int autocorr,
    double filter,
    int nthreads);

ICS_API int
yxt_apcf_Hf(
    yxt_handle handle,
    const uint16_t *data,
    ssize_t *strides,
    float *out,
    ssize_t *outstrides,
    ssize_t *bins,
    ssize_t nbins,
    int autocorr,
    double filter,
    int nthreads);

ICS_API int
yxt_apcf_dd(
    yxt_handle handle,
    const double *data,
    ssize_t *strides,
    double *out,
    ssize_t *outstrides,
    ssize_t *bins,
    ssize_t nbins,
    int autocorr,
    double filter,
    int nthreads);

ICS_API int
yxt_apcf_fd(
    yxt_handle handle,
    const float *data,
    ssize_t *strides,
    double *out,
    ssize_t *outstrides,
    ssize_t *bins,
    ssize_t nbins,
    int autocorr,
    double filter,
    int nthreads);

ICS_API int
yxt_apcf_id(
    yxt_handle handle,
    const int32_t *data,
    ssize_t *strides,
    double *out,
    ssize_t *outstrides,
    ssize_t *bins,
    ssize_t nbins,
    int autocorr,
    double filter,
    int nthreads);

ICS_API int
yxt_apcf_hd(
    yxt_handle handle,
    const int16_t *data,
    ssize_t *strides,
    double *out,
    ssize_t *outstrides,
    ssize_t *bins,
    ssize_t nbins,
    int autocorr,
    double filter,
    int nthreads);

ICS_API int
yxt_apcf_Hd(
    yxt_handle handle,
    const uint16_t *data,
    ssize_t *strides,
    double *out,
    ssize_t *outstrides,
    ssize_t *bins,
    ssize_t nbins,
    int autocorr,
    double filter,
    int nthreads);

/** @} */

/** @name yxt_ipcf
 *  @{ */

/**
 * @brief Calculate pair correlation functions for all pixels in image series.
 * @param[in] handle Handle returned by yxt_new().
 * @copydetails yxt::ipcf
 * @return ICS_OK on success, else error code.
 */
ICS_API int
yxt_ipcf_df(
    yxt_handle handle,
    const double *data,
    const double *channel,
    ssize_t *strides,
    float *out,
    ssize_t *outstrides,
    ssize_t *points,
    ssize_t npoints,
    ssize_t *bins,
    ssize_t nbins,
    double threshold,
    double filter,
    int nthreads);

ICS_API int
yxt_ipcf_ff(
    yxt_handle handle,
    const float *data,
    const float *channel,
    ssize_t *strides,
    float *out,
    ssize_t *outstrides,
    ssize_t *points,
    ssize_t npoints,
    ssize_t *bins,
    ssize_t nbins,
    double threshold,
    double filter,
    int nthreads);

ICS_API int
yxt_ipcf_if(
    yxt_handle handle,
    const int32_t *data,
    const int32_t *channel,
    ssize_t *strides,
    float *out,
    ssize_t *outstrides,
    ssize_t *points,
    ssize_t npoints,
    ssize_t *bins,
    ssize_t nbins,
    double threshold,
    double filter,
    int nthreads);

ICS_API int
yxt_ipcf_hf(
    yxt_handle handle,
    const int16_t *data,
    const int16_t *channel,
    ssize_t *strides,
    float *out,
    ssize_t *outstrides,
    ssize_t *points,
    ssize_t npoints,
    ssize_t *bins,
    ssize_t nbins,
    double threshold,
    double filter,
    int nthreads);

ICS_API int
yxt_ipcf_Hf(
    yxt_handle handle,
    const uint16_t *data,
    const uint16_t *channel,
    ssize_t *strides,
    float *out,
    ssize_t *outstrides,
    ssize_t *points,
    ssize_t npoints,
    ssize_t *bins,
    ssize_t nbins,
    double threshold,
    double filter,
    int nthreads);

ICS_API int
yxt_ipcf_dd(
    yxt_handle handle,
    const double *data,
    const double *channel,
    ssize_t *strides,
    double *out,
    ssize_t *outstrides,
    ssize_t *points,
    ssize_t npoints,
    ssize_t *bins,
    ssize_t nbins,
    double threshold,
    double filter,
    int nthreads);

ICS_API int
yxt_ipcf_fd(
    yxt_handle handle,
    const float *data,
    const float *channel,
    ssize_t *strides,
    double *out,
    ssize_t *outstrides,
    ssize_t *points,
    ssize_t npoints,
    ssize_t *bins,
    ssize_t nbins,
    double threshold,
    double filter,
    int nthreads);

ICS_API int
yxt_ipcf_id(
    yxt_handle handle,
    const int32_t *data,
    const int32_t *channel,
    ssize_t *strides,
    double *out,
    ssize_t *outstrides,
    ssize_t *points,
    ssize_t npoints,
    ssize_t *bins,
    ssize_t nbins,
    double threshold,
    double filter,
    int nthreads);

ICS_API int
yxt_ipcf_hd(
    yxt_handle handle,
    const int16_t *data,
    const int16_t *channel,
    ssize_t *strides,
    double *out,
    ssize_t *outstrides,
    ssize_t *points,
    ssize_t npoints,
    ssize_t *bins,
    ssize_t nbins,
    double threshold,
    double filter,
    int nthreads);

ICS_API int
yxt_ipcf_Hd(
    yxt_handle handle,
    const uint16_t *data,
    const uint16_t *channel,
    ssize_t *strides,
    double *out,
    ssize_t *outstrides,
    ssize_t *points,
    ssize_t npoints,
    ssize_t *bins,
    ssize_t nbins,
    double threshold,
    double filter,
    int nthreads);

/** @} */

/** @name yxt_imsd
 *  @{ */

/**
 * @brief Calculate image mean square displacement for blocks in image series.
 * @param[in] handle Handle returned by yxt_new().
 * @copydetails yxt::imsd
 * @return ICS_OK on success, else error code.
 */
ICS_API int
yxt_imsd_df(
    yxt_handle handle,
    const double *data,
    ssize_t *strides,
    const double *data1,
    ssize_t *strides1,
    const int32_t *mask,
    ssize_t *maskstrides,
    int32_t maskmode,
    float *out,
    ssize_t *outstrides,
    ssize_t *block,
    ssize_t *bins,
    ssize_t nbins,
    double filter,
    int nthreads);

ICS_API int
yxt_imsd_ff(
    yxt_handle handle,
    const float *data,
    ssize_t *strides,
    const float *data1,
    ssize_t *strides1,
    const int32_t *mask,
    ssize_t *maskstrides,
    int32_t maskmode,
    float *out,
    ssize_t *outstrides,
    ssize_t *block,
    ssize_t *bins,
    ssize_t nbins,
    double filter,
    int nthreads);

ICS_API int
yxt_imsd_if(
    yxt_handle handle,
    const int32_t *data,
    ssize_t *strides,
    const int32_t *data1,
    ssize_t *strides1,
    const int32_t *mask,
    ssize_t *maskstrides,
    int32_t maskmode,
    float *out,
    ssize_t *outstrides,
    ssize_t *block,
    ssize_t *bins,
    ssize_t nbins,
    double filter,
    int nthreads);

ICS_API int
yxt_imsd_hf(
    yxt_handle handle,
    const int16_t *data,
    ssize_t *strides,
    const int16_t *data1,
    ssize_t *strides1,
    const int32_t *mask,
    ssize_t *maskstrides,
    int32_t maskmode,
    float *out,
    ssize_t *outstrides,
    ssize_t *block,
    ssize_t *bins,
    ssize_t nbins,
    double filter,
    int nthreads);

ICS_API int
yxt_imsd_Hf(
    yxt_handle handle,
    const uint16_t *data,
    ssize_t *strides,
    const uint16_t *data1,
    ssize_t *strides1,
    const int32_t *mask,
    ssize_t *maskstrides,
    int32_t maskmode,
    float *out,
    ssize_t *outstrides,
    ssize_t *block,
    ssize_t *bins,
    ssize_t nbins,
    double filter,
    int nthreads);

ICS_API int
yxt_imsd_dd(
    yxt_handle handle,
    const double *data,
    ssize_t *strides,
    const double *data1,
    ssize_t *strides1,
    const int32_t *mask,
    ssize_t *maskstrides,
    int32_t maskmode,
    double *out,
    ssize_t *outstrides,
    ssize_t *block,
    ssize_t *bins,
    ssize_t nbins,
    double filter,
    int nthreads);

ICS_API int
yxt_imsd_fd(
    yxt_handle handle,
    const float *data,
    ssize_t *strides,
    const float *data1,
    ssize_t *strides1,
    const int32_t *mask,
    ssize_t *maskstrides,
    int32_t maskmode,
    double *out,
    ssize_t *outstrides,
    ssize_t *block,
    ssize_t *bins,
    ssize_t nbins,
    double filter,
    int nthreads);

ICS_API int
yxt_imsd_id(
    yxt_handle handle,
    const int32_t *data,
    ssize_t *strides,
    const int32_t *data1,
    ssize_t *strides1,
    const int32_t *mask,
    ssize_t *maskstrides,
    int32_t maskmode,
    double *out,
    ssize_t *outstrides,
    ssize_t *block,
    ssize_t *bins,
    ssize_t nbins,
    double filter,
    int nthreads);

ICS_API int
yxt_imsd_hd(
    yxt_handle handle,
    const int16_t *data,
    ssize_t *strides,
    const int16_t *data1,
    ssize_t *strides1,
    const int32_t *mask,
    ssize_t *maskstrides,
    int32_t maskmode,
    double *out,
    ssize_t *outstrides,
    ssize_t *block,
    ssize_t *bins,
    ssize_t nbins,
    double filter,
    int nthreads);

ICS_API int
yxt_imsd_Hd(
    yxt_handle handle,
    const uint16_t *data,
    ssize_t *strides,
    const uint16_t *data1,
    ssize_t *strides1,
    const int32_t *mask,
    ssize_t *maskstrides,
    int32_t maskmode,
    double *out,
    ssize_t *outstrides,
    ssize_t *block,
    ssize_t *bins,
    ssize_t nbins,
    double filter,
    int nthreads);

/** @} */

/** @name yxt_lstics
 *  @{ */

/**
 * @brief Calculate line STICS functions for blocks in image series.
 * @param[in] handle Handle returned by yxt_new().
 * @copydetails yxt::lstics
 * @return ICS_OK on success, else error code.
 */
ICS_API int
yxt_lstics_df(
    yxt_handle handle,
    const double *data,
    ssize_t *strides,
    const double *data1,
    ssize_t *strides1,
    const int32_t *mask,
    ssize_t *maskstrides,
    int32_t maskmode,
    float *out,
    ssize_t *outstrides,
    ssize_t *lines,
    ssize_t *linesshape,
    ssize_t *blocks,
    ssize_t *bins,
    ssize_t nbins,
    double filter,
    int nthreads);

ICS_API int
yxt_lstics_ff(
    yxt_handle handle,
    const float *data,
    ssize_t *strides,
    const float *data1,
    ssize_t *strides1,
    const int32_t *mask,
    ssize_t *maskstrides,
    int32_t maskmode,
    float *out,
    ssize_t *outstrides,
    ssize_t *lines,
    ssize_t *linesshape,
    ssize_t *blocks,
    ssize_t *bins,
    ssize_t nbins,
    double filter,
    int nthreads);

ICS_API int
yxt_lstics_if(
    yxt_handle handle,
    const int32_t *data,
    ssize_t *strides,
    const int32_t *data1,
    ssize_t *strides1,
    const int32_t *mask,
    ssize_t *maskstrides,
    int32_t maskmode,
    float *out,
    ssize_t *outstrides,
    ssize_t *lines,
    ssize_t *linesshape,
    ssize_t *blocks,
    ssize_t *bins,
    ssize_t nbins,
    double filter,
    int nthreads);

ICS_API int
yxt_lstics_hf(
    yxt_handle handle,
    const int16_t *data,
    ssize_t *strides,
    const int16_t *data1,
    ssize_t *strides1,
    const int32_t *mask,
    ssize_t *maskstrides,
    int32_t maskmode,
    float *out,
    ssize_t *outstrides,
    ssize_t *lines,
    ssize_t *linesshape,
    ssize_t *blocks,
    ssize_t *bins,
    ssize_t nbins,
    double filter,
    int nthreads);

ICS_API int
yxt_lstics_Hf(
    yxt_handle handle,
    const uint16_t *data,
    ssize_t *strides,
    const uint16_t *data1,
    ssize_t *strides1,
    const int32_t *mask,
    ssize_t *maskstrides,
    int32_t maskmode,
    float *out,
    ssize_t *outstrides,
    ssize_t *lines,
    ssize_t *linesshape,
    ssize_t *blocks,
    ssize_t *bins,
    ssize_t nbins,
    double filter,
    int nthreads);

ICS_API int
yxt_lstics_dd(
    yxt_handle handle,
    const double *data,
    ssize_t *strides,
    const double *data1,
    ssize_t *strides1,
    const int32_t *mask,
    ssize_t *maskstrides,
    int32_t maskmode,
    double *out,
    ssize_t *outstrides,
    ssize_t *lines,
    ssize_t *linesshape,
    ssize_t *blocks,
    ssize_t *bins,
    ssize_t nbins,
    double filter,
    int nthreads);

ICS_API int
yxt_lstics_fd(
    yxt_handle handle,
    const float *data,
    ssize_t *strides,
    const float *data1,
    ssize_t *strides1,
    const int32_t *mask,
    ssize_t *maskstrides,
    int32_t maskmode,
    double *out,
    ssize_t *outstrides,
    ssize_t *lines,
    ssize_t *linesshape,
    ssize_t *blocks,
    ssize_t *bins,
    ssize_t nbins,
    double filter,
    int nthreads);

ICS_API int
yxt_lstics_id(
    yxt_handle handle,
    const int32_t *data,
    ssize_t *strides,
    const int32_t *data1,
    ssize_t *strides1,
    const int32_t *mask,
    ssize_t *maskstrides,
    int32_t maskmode,
    double *out,
    ssize_t *outstrides,
    ssize_t *lines,
    ssize_t *linesshape,
    ssize_t *blocks,
    ssize_t *bins,
    ssize_t nbins,
    double filter,
    int nthreads);

ICS_API int
yxt_lstics_hd(
    yxt_handle handle,
    const int16_t *data,
    ssize_t *strides,
    const int16_t *data1,
    ssize_t *strides1,
    const int32_t *mask,
    ssize_t *maskstrides,
    int32_t maskmode,
    double *out,
    ssize_t *outstrides,
    ssize_t *lines,
    ssize_t *linesshape,
    ssize_t *blocks,
    ssize_t *bins,
    ssize_t nbins,
    double filter,
    int nthreads);

ICS_API int
yxt_lstics_Hd(
    yxt_handle handle,
    const uint16_t *data,
    ssize_t *strides,
    const uint16_t *data1,
    ssize_t *strides1,
    const int32_t *mask,
    ssize_t *maskstrides,
    int32_t maskmode,
    double *out,
    ssize_t *outstrides,
    ssize_t *lines,
    ssize_t *linesshape,
    ssize_t *blocks,
    ssize_t *bins,
    ssize_t nbins,
    double filter,
    int nthreads);

/** @} */

/*
ICS_API int yxt_subtract_immobile_d(double* data, ssize_t* shape, ssize_t*
strides, int nthreads);

ICS_API int yxt_subtract_immobile_f(float* data, ssize_t* shape, ssize_t*
strides, int nthreads);
*/

/** @name yxt_subtract_immobile
 *  @{ */

/**
 * @brief Subtract immobile fraction from image series in-place.
 * @copydetails yxt_subtract_immobile
 * @return ICS_OK on success, else error code.
 */
ICS_API int
yxt_subtract_immobile_i(
    int32_t *data, ssize_t *shape, ssize_t *strides, int nthreads);

ICS_API int
yxt_subtract_immobile_h(
    int16_t *data, ssize_t *shape, ssize_t *strides, int nthreads);

ICS_API int
yxt_subtract_immobile_H(
    uint16_t *data, ssize_t *shape, ssize_t *strides, int nthreads);

/** @} */

/** @name yxt_correct_bleaching
 *  @{ */

/**
 * @brief Correct photobleaching of image series in-place.
 * @copydetails yxt_correct_bleaching
 * @return ICS_OK on success, else error code.
 */
ICS_API int
yxt_correct_bleaching_i(
    int32_t *data,
    ssize_t *shape,
    ssize_t *strides,
    double *mean,
    ssize_t *meanstrides,
    double filter,
    int nthreads);

ICS_API int
yxt_correct_bleaching_h(
    int16_t *data,
    ssize_t *shape,
    ssize_t *strides,
    double *mean,
    ssize_t *meanstrides,
    double filter,
    int nthreads);

ICS_API int
yxt_correct_bleaching_H(
    uint16_t *data,
    ssize_t *shape,
    ssize_t *strides,
    double *mean,
    ssize_t *meanstrides,
    double filter,
    int nthreads);

/** @} */

/*
ICS_API int yxt_median_f(float* data, ssize_t* shape, ssize_t* strides, float*
out, ssize_t* outstrides, int radius, int nthreads);

ICS_API int yxt_median_d(double* data, ssize_t* shape, ssize_t* strides,
double* out, ssize_t* outstrides, int radius, int nthreads);
*/

/* ics helper functions */

/**
 * @brief Compute integer coordinates of line segments through center.
 *
 * @param[out] points Output array of x, y coordinates.
 *     Must hold 2 * length * nlines values.
 * @param[in] nlines Number of lines to compute.
 * @param[in] length Number of points per line.
 * @param[in] offset Offset of coordinates in x and y dimensions.
 *     If NULL, no offset is applied.
 * @param[in] mode Defines if line segments are radius (ICS_RADIUS) or
 *     diameter (ICS_DIAMETER).
 * @return Number of points computed, or -1 on invalid arguments.
 */
ICS_API ssize_t
radial(
    ssize_t *points,
    const ssize_t nlines,
    const ssize_t length,
    double *offset,
    const int mode);

/**
 * @brief Compute integer x, y coordinates of circle of radius.
 *
 * @param[in] radius Radius of the circle to compute.
 * @param[out] points Output array of x, y coordinates.
 *     Must hold 2 * npoints values.
 *     Depending on npoints and radius, points might contain duplicate
 *     coordinates. If NULL, return npoints without computing coordinates.
 * @param[in] npoints Number of circular points/angles to compute.
 *     If zero, a circle is drawn using up to
 *     4 * floor(sqrt(2) * radius + 0.5) points, which points must hold.
 * @return Number of points, or ICS_VALUE_ERROR.
 */
ICS_API ssize_t
circle(const ssize_t radius, ssize_t *points, ssize_t npoints);

/**
 * @brief Set bins to exponentially increasing integers up to size.
 *
 * For example, logbins(32, 32, bins) returns 20 and sets bins to
 * [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 16, 18, 20, 22, 25, 28, 32].
 *
 * @param[in] size Maximum value of bins. Must be > 2.
 * @param[in] nbins Maximum number of bins. Must be > 2.
 * @param[out] bins Output array. Must hold nbins values.
 * @return Number of unique integers stored in bins, or ICS_VALUE_ERROR.
 */
ICS_API ssize_t
logbins(const ssize_t size, const ssize_t nbins, ssize_t *bins);

/** @name bins2times
 *  @{ */

/**
 * @brief Calculate center times of bins.
 * @param[in] bins Strictly increasing bin end indices, for example
 *     returned by logbins().
 * @param[in] nbins Number of bins. Must be > 1.
 * @param[in] frametime Duration of one time sample.
 * @param[out] times Output array of nbins center times.
 * @return ICS_OK on success, else error code.
 */
ICS_API int
bins2times_f(
    const ssize_t *bins,
    const ssize_t nbins,
    const float frametime,
    float *times);

ICS_API int
bins2times_d(
    const ssize_t *bins,
    const ssize_t nbins,
    const double frametime,
    double *times);

/** @} */

/** @name points2distances
 *  @{ */

/**
 * @brief Compute distances of integer coordinates to origin.
 * @param[in] points Array of npoints x, y coordinates.
 * @param[in] npoints Number of points. Must be > 0.
 * @param[in] pixelsize Size of pixel.
 * @param[out] distances Output array of npoints distances.
 * @return Average distance, or -1.0 on error.
 */
ICS_API float
points2distances_f(
    const ssize_t *points,
    const ssize_t npoints,
    const float pixelsize,
    float *distances);

ICS_API double
points2distances_d(
    const ssize_t *points,
    const ssize_t npoints,
    const double pixelsize,
    double *distances);

/** @} */

/**
 * @brief Return next highest power of two of 32-bit value.
 * @param[in] n Value to round up.
 * @return Smallest power of two >= n, or 0 if n <= 0.
 */
ICS_API int32_t
nextpow2_i(int32_t n);

/** @copydoc nextpow2_i */
ICS_API int64_t
nextpow2_q(int64_t n);

/*
ICS_API int smooth_f(ssize_t size, float* data, float filter);
ICS_API int smooth_d(ssize_t size, double* data, double filter);
ICS_API int average_dd(ssize_t size, ssize_t nbins, double* data, ssize_t*
bins, double* out, double scale, double offset); ICS_API int average_df(ssize_t
size, ssize_t nbins, double* data, ssize_t* bins, float* out, double scale,
double offset); ICS_API int average_ff(ssize_t size, ssize_t nbins, float*
data, ssize_t* bins, float* out, double scale, double offset); ICS_API ssize_t
linbins(const ssize_t size, const ssize_t nbins, ssize_t* bins); ICS_API void
minmax_n(ssize_t npoints, ssize_t ndim, ssize_t* points, ssize_t* out);
*/

#ifdef ICS_SIMFCS
/**
 * @brief Compatibility function for SimFCS.
 * @deprecated Use yxt_ipcf_hf(). Note the float filter argument.
 */
ICS_API int
yxt_crosscorrelate_hf(
    yxt_handle handle,
    const int16_t *data,
    const int16_t *channel,
    ssize_t *strides,
    float *out,
    ssize_t *outstrides,
    ssize_t *points,
    ssize_t npoints,
    ssize_t *bins,
    ssize_t nbins,
    double threshold,
    float filter,
    int nthreads);
#endif

/* nlsp class */

/**
 * @brief Create nlsp instance.
 * @param[in] model Objective function. One of ICS_NLSP_*.
 * @param[in] shape Shape of input data.
 * @return Handle to new instance, or NULL on failure.
 * @see nlsp::nlsp
 */
ICS_API nlsp_handle
nlsp_new(int model, ssize_t *shape);

/**
 * @brief Delete nlsp instance.
 * @param[in] handle Handle returned by nlsp_new(). May be NULL.
 */
ICS_API void nlsp_del(nlsp_handle handle);

/** @name nlsp_solve
 *  @{ */

/**
 * @brief Solve nonlinear least squares problem.
 * @param[in] handle Handle returned by nlsp_new().
 * @copydetails nlsp::solve
 * @return ICS_OK on success, else error code.
 */
ICS_API int
nlsp_solve_f(
    nlsp_handle handle,
    const float *data,
    ssize_t *strides,
    void *extra,
    double *guess,
    double *bounds,
    double *solution);

ICS_API int
nlsp_solve_d(
    nlsp_handle handle,
    const double *data,
    ssize_t *strides,
    void *extra,
    double *guess,
    double *bounds,
    double *solution);

/** @} */

/** @name nlsp_eval
 *  @{ */

/**
 * @brief Evaluate objective function using current solution.
 * @param[in] handle Handle returned by nlsp_new().
 * @copydetails nlsp::eval
 * @return ICS_OK on success, else error code.
 */
ICS_API int
nlsp_eval_f(nlsp_handle handle, float *data, const ssize_t *strides);

ICS_API int
nlsp_eval_d(nlsp_handle handle, double *data, const ssize_t *strides);

/** @} */

/**
 * @brief Get solver status.
 * @param[in] handle Handle returned by nlsp_new().
 * @copydetails nlsp::get
 * @return ICS_OK on success, else error code.
 */
ICS_API int
nlsp_get(
    nlsp_handle handle, ssize_t *iter, ssize_t *st_cr, double *r1, double *r2);

/**
 * @brief Set solver parameters.
 * @param[in] handle Handle returned by nlsp_new().
 * @copydetails nlsp::set
 * @return ICS_OK on success, else error code.
 */
ICS_API int
nlsp_set(
    nlsp_handle handle,
    ssize_t iter1,
    ssize_t iter2,
    double *eps,
    double eps_jac,
    double rs);

/**
 * @brief Fit 1D pair correlation functions to output of yxt_ipcf.
 * @copydetails ipcf_nlsp_1dpcf
 * @return ICS_OK on success, else error code.
 */
ICS_API int
ipcf_nlsp_1dpcf_f(
    const float *ipcf,
    const ssize_t *shape,
    const ssize_t *strides,
    const float *times,
    const float *distances,
    const float *args,
    const float *bounds,
    float *ix,
    const ssize_t *stridesx,
    float *ifx,
    const ssize_t *stridesfx,
    float *status,
    const ssize_t *stridesstatus,
    const float *settings,
    const int average,
    const int nthreads);

/* DFT */

/** @name yxt_dft
 *  @{ */

/**
 * @brief Calculate 1D DFTs along last dimension of image of time series.
 * @copydetails yxt_dft
 * @return ICS_OK on success, else error code.
 */
ICS_API int
yxt_dft_ff(
    const float *data,
    ssize_t *shape,
    ssize_t *strides,
    float *out,
    ssize_t *outshape,
    ssize_t *outstrides,
    int nthreads);

ICS_API int
yxt_dft_if(
    const int *data,
    ssize_t *shape,
    ssize_t *strides,
    float *out,
    ssize_t *outshape,
    ssize_t *outstrides,
    int nthreads);

ICS_API int
yxt_dft_hf(
    const int16_t *data,
    ssize_t *shape,
    ssize_t *strides,
    float *out,
    ssize_t *outshape,
    ssize_t *outstrides,
    int nthreads);

ICS_API int
yxt_dft_Hf(
    const uint16_t *data,
    ssize_t *shape,
    ssize_t *strides,
    float *out,
    ssize_t *outshape,
    ssize_t *outstrides,
    int nthreads);

ICS_API int
yxt_dft_dd(
    const double *data,
    ssize_t *shape,
    ssize_t *strides,
    double *out,
    ssize_t *outshape,
    ssize_t *outstrides,
    int nthreads);

ICS_API int
yxt_dft_id(
    const int *data,
    ssize_t *shape,
    ssize_t *strides,
    double *out,
    ssize_t *outshape,
    ssize_t *outstrides,
    int nthreads);

ICS_API int
yxt_dft_hd(
    const int16_t *data,
    ssize_t *shape,
    ssize_t *strides,
    double *out,
    ssize_t *outshape,
    ssize_t *outstrides,
    int nthreads);

ICS_API int
yxt_dft_Hd(
    const uint16_t *data,
    ssize_t *shape,
    ssize_t *strides,
    double *out,
    ssize_t *outshape,
    ssize_t *outstrides,
    int nthreads);

/** @} */

/* Deconvolution */

/** @name zyx_deconv
 *  @{ */

/**
 * @brief Deconvolve 3D image with point spread function.
 * @copydetails zyx_deconv_
 * @return ICS_OK on success, else error code.
 */
ICS_API int
zyx_deconv_ff(
    const float *image,
    const ssize_t *shapei,
    const ssize_t *stridesi,
    const float *psf,
    const ssize_t *shapep,
    const ssize_t *stridesp,
    float *out,
    const ssize_t *shapeo,
    const ssize_t *strideso,
    int niter,
    int mode,
    int nthreads);

ICS_API int
zyx_deconv_dd(
    const double *image,
    const ssize_t *shapei,
    const ssize_t *stridesi,
    const double *psf,
    const ssize_t *shapep,
    const ssize_t *stridesp,
    double *out,
    const ssize_t *shapeo,
    const ssize_t *strideso,
    int niter,
    int mode,
    int nthreads);

ICS_API int
zyx_deconv_Hf(
    const uint16_t *image,
    const ssize_t *shapei,
    const ssize_t *stridesi,
    const uint16_t *psf,
    const ssize_t *shapep,
    const ssize_t *stridesp,
    float *out,
    const ssize_t *shapeo,
    const ssize_t *strideso,
    int niter,
    int mode,
    int nthreads);

/** @} */

#ifdef ICS_PSF
/* Point Spread Function */

/**
 * @brief Calculate point spread function.
 *
 * Calculate the PSF for unpolarized or circular polarized light according
 * to the diffraction theory of Richards and Wolf. See supporting
 * information of B Huang et al. Chem Phys Chem (5) 1523-31, 2004.
 * The result is normalized to the value at the origin.
 *
 * @param[in] type PSF type: 0 for excitation, 1 for emission.
 * @param[out] data Output array of shape (shape[0], shape[1]).
 * @param[in] shape Shape of data array in u and v dimensions.
 * @param[in] uvdim Size of data array in optical units in u and v
 *     dimensions.
 * @param[in] M Lateral magnification factor.
 * @param[in] sinalpha Numerical aperture / refractive index of medium.
 * @param[in] beta Underfilling ratio (1.0).
 * @param[in] gamma Excitation wavelength / emission wavelength /
 *     refractive index (1.0).
 * @param[in] intsteps Number of steps for integrating over theta (50).
 * @return 0 on success, -1 on error.
 */
ICS_API int
psf(int type,
    double *data,
    const ssize_t *shape,
    const double *uvdim,
    double M,
    double sinalpha,
    double beta,
    double gamma,
    int intsteps);

/**
 * @brief Calculate observation volume for unpolarized light.
 *
 * Multiply the excitation PSF with the convolution of the emission PSF and
 * detector kernel. The PSFs and the detector kernel must have equal
 * physical sizes per pixel. The PSFs must be in zr space, the detector
 * kernel in xy space. The result is normalized to the value at the origin.
 *
 * @param[in] dimz Size of PSF arrays in z dimension.
 * @param[in] dimr Size of PSF arrays in r dimension.
 * @param[in] dimd Size of square detector array.
 * @param[out] obsvol Output array of shape (dimz, dimr).
 * @param[in] ex_psf Excitation PSF array of shape (dimz, dimr).
 * @param[in] em_psf Emission PSF array of shape (dimz, dimr).
 * @param[in] detector Detector kernel array of shape (dimd, dimd).
 *     If NULL, use approximation for large pinholes (widefield).
 *     If dimd < 2, use approximation for very small pinholes.
 * @return 0 on success, -1 on error.
 */
ICS_API int
psf_obsvol(
    ssize_t dimz,
    ssize_t dimr,
    ssize_t dimd,
    double *obsvol,
    const double *ex_psf,
    const double *em_psf,
    const double *detector);

/**
 * @brief Calculate detector kernel for integration over pinhole.
 *
 * Uses the trapezoid rule.
 *
 * @param[in] corners Pinhole shape: 0 for round, 4 for square.
 * @param[out] out Output array of shape (dim, dim).
 * @param[in] dim Size of out array.
 * @param[in] radius Outer radius of round pinhole or inner radius of square
 *     pinhole.
 * @return 0 on success, -1 on error.
 */
ICS_API int
psf_pinhole_kernel(int corners, double *out, ssize_t dim, double radius);

/**
 * @brief Apply rotational symmetry around first dimension.
 * @param[in] data Input array of shape (dimz, dimr).
 * @param[out] out Output array of shape (dimz, dimr, dimr).
 * @param[in] dimz Size of data in z dimension.
 * @param[in] dimr Size of data in r dimension.
 * @return 0 on success, -1 on error.
 */
ICS_API int
psf_zr2zxy(const double *data, double *out, ssize_t dimz, ssize_t dimr);

/**
 * @brief Calculate 2D Gaussian distribution.
 * @param[out] out Output array of shape (shape[0], shape[1]).
 * @param[in] shape Shape of out array.
 * @param[in] sigma Standard deviations in z and r dimensions.
 * @return 0 on success, -1 on error.
 */
ICS_API int
psf_gaussian2d(double *out, const ssize_t *shape, const double *sigma);

/**
 * @brief Calculate Gaussian parameters approximating point spread function.
 *
 * According to B Zhang et al. Appl. Optics (46) 1819-29, 2007.
 *
 * @param[out] sz Standard deviation in axial dimension.
 * @param[out] sr Standard deviation in radial dimension.
 * @param[in] lex Excitation wavelength.
 * @param[in] lem Emission wavelength.
 * @param[in] NA Numerical aperture.
 * @param[in] n Refractive index of medium.
 * @param[in] r Pinhole radius. Ignored if widefield.
 * @param[in] widefield If non-zero, calculate widefield PSF, else confocal.
 * @param[in] paraxial If non-zero, use paraxial approximation.
 * @return 0 on success, -1 on error.
 */
ICS_API int
psf_gaussian_sigma(
    double *sz,
    double *sr,
    double lex,
    double lem,
    double NA,
    double n,
    double r,
    int widefield,
    int paraxial);
#endif

#ifdef __cplusplus
}
#endif

#ifdef ICS_FFT2D
/* FFT2D library */
#include "fft2d.h"
#endif

#endif /* ICS_H */
