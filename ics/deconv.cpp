/**
 * @file deconv.cpp
 * @brief Implementation of the zyx and zyx_deconv classes.
 */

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

#include <omp.h>
#include <cmath>
#include <cstdlib>
#include <algorithm>
#include <limits>

#include "ics.h"
#include "ics.hpp"

/* zyx C++ API */

/**
 * @brief Construct zyx instance.
 * @param[in] shape 3 sizes of buffer in z, y, and x dimensions.
 *     Each must be a power of 2 greater than 1.
 * @throws int ICS_VALUE_ERROR, ICS_MEMORY_ERROR, or MKL DFTI status.
 */
template <typename T>
zyx<T>::zyx(const ssize_t *shape)
{
    if ((shape[0] < 2) || (shape[0] > INT32_MAX) || !ispow2(shape[0]) ||
        (shape[1] < 2) || (shape[1] > INT32_MAX) || !ispow2(shape[1]) ||
        (shape[2] < 2) || (shape[2] > INT32_MAX - 2) || !ispow2(shape[2])) {
        throw ICS_VALUE_ERROR;
    }

    dfti_handle_ = 0;
    n0_ = shape[0];
    n1_ = shape[1];
    n2_ = shape[2];
    suma_ = static_cast<T>(0.0);
    a_ = NULL;

    alloc_();

    try {
        int status;
        MKL_LONG length[] = {
            static_cast<MKL_LONG>(n0_),
            static_cast<MKL_LONG>(n1_),
            static_cast<MKL_LONG>(n2_)};

        status = DftiCreateDescriptor(
            &dfti_handle_,
            (sizeof(T) == 4) ? DFTI_SINGLE : DFTI_DOUBLE,
            DFTI_REAL,
            3,
            length);
        if (status)
            throw status;
        status = DftiSetValue(
            dfti_handle_, DFTI_CONJUGATE_EVEN_STORAGE, DFTI_COMPLEX_COMPLEX);
        if (status)
            throw status;
        // status = DftiSetValue(dfti_handle_, DFTI_PACKED_FORMAT,
        // DFTI_CCE_FORMAT); if (status) throw status; status =
        // DftiSetValue(dfti_handle_, DFTI_PLACEMENT, DFTI_INPLACE); if
        // (status) throw status;

        status = DftiSetValue(dfti_handle_, DFTI_FWD_STRIDES, rstrides_);
        if (status)
            throw status;
        status = DftiSetValue(dfti_handle_, DFTI_BWD_STRIDES, cstrides_);
        if (status)
            throw status;
    }
    catch (...) {
        free_();
        if (dfti_handle_) {
            DftiFreeDescriptor(&dfti_handle_);
            dfti_handle_ = NULL;
        }
        throw;
    }
}

/** @brief Destruct zyx instance and release buffer and descriptor. */
template <typename T>
zyx<T>::~zyx()
{
    free_();

    if (dfti_handle_) {
        DftiFreeDescriptor(&dfti_handle_);
        dfti_handle_ = NULL;
    }
}

/**
 * @brief Allocate zeroed internal buffer and initialize DFTI strides.
 * @throws int ICS_MEMORY_ERROR.
 */
template <typename T>
void
zyx<T>::alloc_()
{
    shape_[0] = n0_;
    shape_[1] = n1_;
    shape_[2] = n2_ + MKL_ALIGN / sizeof(T);

    size_ = shape_[0] * shape_[1] * shape_[2];

    rstrides_[0] = 0;
    rstrides_[1] = static_cast<MKL_LONG>(shape_[2] * shape_[1]);
    rstrides_[2] = static_cast<MKL_LONG>(shape_[2]);
    rstrides_[3] = 1;

    cstrides_[0] = 0;
    cstrides_[1] = rstrides_[1] / 2;
    cstrides_[2] = rstrides_[2] / 2;
    cstrides_[3] = 1;

    // input/output data
    a_ = static_cast<T *>(mkl_malloc(size_ * sizeof(T), MKL_ALIGN));
    if (a_ == NULL) {
        throw ICS_MEMORY_ERROR;
    }
    std::fill(a_, a_ + size_, static_cast<T>(0.0));
}

/** @brief Free internal buffer. */
template <typename T>
void
zyx<T>::free_()
{
    if (a_ != NULL)
        mkl_free(a_);

    a_ = NULL;
}

/**
 * @brief Configure DFTI descriptor for in-place or out-of-place transform.
 * @param[in] inplace If true, configure in-place transform.
 * @throws int MKL DFTI status on failure.
 */
template <typename T>
void
zyx<T>::set_placement_(bool inplace)
{
    int status;
    status = DftiSetValue(
        dfti_handle_,
        DFTI_PLACEMENT,
        inplace ? DFTI_INPLACE : DFTI_NOT_INPLACE);
    if (status)
        throw status;
    status = DftiCommitDescriptor(dfti_handle_);
    if (status)
        throw status;
}

/**
 * @brief Return pointer to internal buffer.
 * @param[out] shape If not NULL, receives 3 sizes of the padded buffer.
 * @param[out] strides If not NULL, receives 3 byte strides of buffer.
 * @return Pointer to internal buffer.
 */
template <typename T>
T *
zyx<T>::zyx_get_buffer(ssize_t *shape, ssize_t *strides)
{
    if (shape != NULL) {
        shape[0] = shape_[0];
        shape[1] = shape_[1];
        shape[2] = shape_[2];
    }
    if (strides != NULL) {
        strides[0] = rstrides_[1] * sizeof(T);
        strides[1] = rstrides_[2] * sizeof(T);
        strides[2] = rstrides_[3] * sizeof(T);
    }
    return a_;
}

/**
 * @brief Copy input array to center of zeroed buffer.
 * @tparam Ti Element type of data.
 * @param[in] data 3D input array.
 * @param[in] shape 3 sizes of data. Must not exceed buffer shape.
 * @param[in] strides 3 byte strides of data.
 * @throws int ICS_VALUE_ERROR.
 */
template <typename T>
template <typename Ti>
void
zyx<T>::copy_input(
    const Ti *data, const ssize_t *shape, const ssize_t *strides)
{
    if ((data == NULL) || (shape == NULL) || (strides == NULL)) {
        throw ICS_VALUE_ERROR;
    }
    if ((n0_ < shape[0]) || (n1_ < shape[1]) || (n2_ < shape[2])) {
        throw ICS_VALUE_ERROR;
    }

    const ssize_t s0 = rstrides_[1];
    const ssize_t s1 = rstrides_[2];
    // s2 = 1
    const ssize_t o0 = (n0_ - shape[0]) / 2;
    const ssize_t o1 = (n1_ - shape[1]) / 2;
    const ssize_t o2 = (n2_ - shape[2]) / 2;

    std::fill(a_, a_ + size_, static_cast<T>(0.0));

#pragma omp parallel for num_threads(nthreads_)
    for (ssize_t z = 0; z < shape[0]; z++) {
        for (ssize_t y = 0; y < shape[1]; y++) {
            T *pbuff = a_ + (z + o0) * s0 + (y + o1) * s1 + o2;

            const char *pdata = reinterpret_cast<const char *>(data) +
                                z * strides[0] + y * strides[1];

            for (ssize_t x = 0; x < shape[2]; x++) {
                pbuff[x] =
                    static_cast<T>(*reinterpret_cast<const Ti *>(pdata));
                pdata += strides[2];
            }
        }
    }
}

/**
 * @brief Copy input array to zeroed buffer with center at index 0.
 *
 * The input is circularly shifted such that its center element
 * shape / 2 is at the origin of the buffer.
 *
 * @tparam Ti Element type of data.
 * @param[in] data 3D input array.
 * @param[in] shape 3 sizes of data. Must not exceed buffer shape.
 * @param[in] strides 3 byte strides of data.
 * @return Sum of input values.
 * @throws int ICS_VALUE_ERROR.
 */
template <typename T>
template <typename Ti>
T
zyx<T>::copy_input_wrapped(
    const Ti *data, const ssize_t *shape, const ssize_t *strides)
{
    if ((data == NULL) || (shape == NULL) || (strides == NULL)) {
        throw ICS_VALUE_ERROR;
    }
    if ((n0_ < shape[0]) || (n1_ < shape[1]) || (n2_ < shape[2])) {
        throw ICS_VALUE_ERROR;
    }

    const ssize_t s0 = rstrides_[1];
    const ssize_t s1 = rstrides_[2];
    const ssize_t c0 = shape[0] / 2;
    const ssize_t c1 = shape[1] / 2;
    const ssize_t c2 = shape[2] / 2;
    double sum = 0.0;

    std::fill(a_, a_ + size_, static_cast<T>(0.0));

    for (ssize_t z = 0; z < shape[0]; z++) {
        const ssize_t iz = (z - c0 + n0_) % n0_;
        for (ssize_t y = 0; y < shape[1]; y++) {
            const ssize_t iy = (y - c1 + n1_) % n1_;
            const char *pdata = reinterpret_cast<const char *>(data) +
                                z * strides[0] + y * strides[1];
            for (ssize_t x = 0; x < shape[2]; x++) {
                const ssize_t ix = (x - c2 + n2_) % n2_;
                const T v =
                    static_cast<T>(*reinterpret_cast<const Ti *>(pdata));
                a_[iz * s0 + iy * s1 + ix] = v;
                sum += (double)v;
                pdata += strides[2];
            }
        }
    }
    return static_cast<T>(sum);
}

/**
 * @brief Copy buffer of other instance of same shape.
 * @param[in] other Instance to copy from.
 * @throws int ICS_VALUE_ERROR if sizes differ.
 */
template <typename T>
void
zyx<T>::copy_from(zyx<T> &other)
{
    if (other.size() != size()) {
        throw ICS_VALUE_ERROR;
    }
    const T *b = other.zyx_get_buffer();
    std::copy(b, b + size_, a_);
}

/**
 * @brief Set number of OpenMP threads used in loops.
 * @param[in] nthreads Number of threads. Zero or less means default.
 */
template <typename T>
void
zyx<T>::set_nthreads(const int nthreads)
{
    nthreads_ = (nthreads > 0) ? nthreads : omp_get_max_threads();
}

/**
 * @brief Copy center of buffer to output array.
 * @tparam To Element type of output.
 * @param[out] data 3D output array.
 * @param[in] shape 3 sizes of data. Must not exceed buffer shape.
 * @param[in] strides 3 byte strides of data.
 * @throws int ICS_VALUE_ERROR.
 */
template <typename T>
template <typename To>
void
zyx<T>::copy_output(To *data, const ssize_t *shape, const ssize_t *strides)
{
    if ((data == NULL) || (shape == NULL) || (strides == NULL)) {
        throw ICS_VALUE_ERROR;
    }
    if ((n0_ < shape[0]) || (n1_ < shape[1]) || (n2_ < shape[2])) {
        throw ICS_VALUE_ERROR;
    }

    const ssize_t s0 = rstrides_[1];
    const ssize_t s1 = rstrides_[2];
    // s2 = 1
    const ssize_t o0 = (n0_ - shape[0]) / 2;
    const ssize_t o1 = (n1_ - shape[1]) / 2;
    const ssize_t o2 = (n2_ - shape[2]) / 2;

#pragma omp parallel for num_threads(nthreads_)
    for (ssize_t z = 0; z < shape[0]; z++) {
        for (ssize_t y = 0; y < shape[1]; y++) {
            const T *pbuff = a_ + (z + o0) * s0 + (y + o1) * s1 + o2;
            char *pdata = reinterpret_cast<char *>(data) + z * strides[0] +
                          y * strides[1];

            for (ssize_t x = 0; x < shape[2]; x++) {
                *reinterpret_cast<To *>(pdata) = static_cast<To>(pbuff[x]);
                pdata += strides[2];
            }
        }
    }
}

/**
 * @brief Set all buffer elements to constant.
 * @param[in] c Value to set.
 */
template <typename T>
void
zyx<T>::real_const(const T c)
{
#pragma omp parallel for num_threads(nthreads_)
    for (ssize_t i = 0; i < size_; i++) {
        a_[i] = c;
    }
}

/**
 * @brief Multiply complex buffer by complex buffer of other in-place.
 * @param[in] other Instance of same shape containing a DFT.
 */
template <typename T>
void
zyx<T>::complex_multiply(zyx<T> &other)
{
    // #pragma omp simd
    T *a = a_;
    const T *b = other.zyx_get_buffer();
#pragma omp parallel for num_threads(nthreads_)
    for (ssize_t i = 0; i < size_; i += 2) {
        const T ar = a[i];
        const T ai = a[i + 1];
        const T br = b[i];
        const T bi = b[i + 1];
        a[i] = ar * br - ai * bi;
        a[i + 1] = ai * br + ar * bi;
    }
}

/**
 * @brief Multiply complex buffer by complex conjugate of other in-place.
 * @param[in] other Instance of same shape containing a DFT.
 */
template <typename T>
void
zyx<T>::complex_multiply_conj(zyx<T> &other)
{
    // #pragma omp simd
    T *a = a_;
    const T *b = other.zyx_get_buffer();
#pragma omp parallel for num_threads(nthreads_)
    for (ssize_t i = 0; i < size_; i += 2) {
        const T ar = a[i];
        const T ai = a[i + 1];
        const T br = b[i];
        const T bi = b[i + 1];
        a[i] = ar * br + ai * bi;
        a[i + 1] = ai * br - ar * bi;
    }
}

/**
 * @brief Multiply buffer by scalar in-place.
 * @param[in] b Factor.
 */
template <typename T>
void
zyx<T>::real_multiply(const T b)
{
    // #pragma omp simd
    T *a = a_;
#pragma omp parallel for num_threads(nthreads_)
    for (ssize_t i = 0; i < size_; i++) {
        a[i] *= b;
    }
}

/**
 * @brief Multiply buffer elementwise by buffer of other in-place.
 * @param[in] other Instance of same shape.
 */
template <typename T>
void
zyx<T>::real_multiply(zyx<T> &other)
{
    // #pragma omp simd
    T *a = a_;
    const T *b = other.zyx_get_buffer();
#pragma omp parallel for num_threads(nthreads_)
    for (ssize_t i = 0; i < size_; i++) {
        a[i] *= b[i];
    }
}

/**
 * @brief Divide buffer by scalar in-place.
 * @param[in] b Divisor. If zero, the buffer is zeroed.
 */
template <typename T>
void
zyx<T>::real_divide(const T b)
{
    // #pragma omp simd
    T *a = a_;
    const T c = (b == static_cast<T>(0.0)) ? static_cast<T>(0.0)
                                           : static_cast<T>(1.0) / b;
#pragma omp parallel for num_threads(nthreads_)
    for (ssize_t i = 0; i < size_; i++) {
        a[i] *= c;
    }
}

/**
 * @brief Divide buffer elementwise by buffer of other in-place.
 *
 * Elements where other is zero are set to zero.
 *
 * @param[in] other Instance of same shape.
 */
template <typename T>
void
zyx<T>::real_divide(zyx<T> &other)
{
    // #pragma omp simd
    T *a = a_;
    const T *b = other.zyx_get_buffer();
#pragma omp parallel for num_threads(nthreads_)
    for (ssize_t i = 0; i < size_; i++) {
        if (b[i] == static_cast<T>(0.0)) {
            a[i] = static_cast<T>(0.0);
        }
        else {
            a[i] /= b[i];
        }
    }
}

/**
 * @brief Divide buffer of other elementwise by buffer in-place.
 *
 * Elements where the buffer is zero are left unchanged.
 *
 * @param[in] other Instance of same shape.
 */
template <typename T>
void
zyx<T>::real_divide_by_self(zyx<T> &other)
{
    // #pragma omp simd
    T *a = a_;
    const T *b = other.zyx_get_buffer();
#pragma omp parallel for num_threads(nthreads_)
    for (ssize_t i = 0; i < size_; i++) {
        if (a[i] != static_cast<T>(0.0)) {
            a[i] = b[i] / a[i];
        }
    }
}

/**
 * @brief Compute forward DFT of buffer in-place.
 * @throws int MKL DFTI status on failure.
 */
template <typename T>
void
zyx<T>::dfti_forward()
{
    set_placement_(true);
    const int status = (int)DftiComputeForward(dfti_handle_, a_);
    if (status)
        throw status;
}

/**
 * @brief Compute forward DFT of buffer and store in other instance.
 * @param[out] out Instance of same shape receiving the DFT.
 * @throws int MKL DFTI status on failure.
 */
template <typename T>
void
zyx<T>::dfti_forward(zyx<T> &out)
{
    T *b = out.zyx_get_buffer();
    set_placement_(false);
    const int status = (int)DftiComputeForward(dfti_handle_, a_, b);
    if (status)
        throw status;
}

/**
 * @brief Compute unnormalized backward DFT of buffer in-place.
 * @throws int MKL DFTI status on failure.
 */
template <typename T>
void
zyx<T>::dfti_backward()
{
    set_placement_(true);
    const int status = (int)DftiComputeBackward(dfti_handle_, a_);
    if (status)
        throw status;
}

/**
 * @brief Compute unnormalized backward DFT of buffer and store in other.
 * @param[out] out Instance of same shape receiving the result.
 * @throws int MKL DFTI status on failure.
 */
template <typename T>
void
zyx<T>::dfti_backward(zyx<T> &out)
{
    T *b = out.zyx_get_buffer();
    set_placement_(false);
    const int status = (int)DftiComputeBackward(dfti_handle_, a_, b);
    if (status)
        throw status;
}

/* zyx_deconv C++ API */

/**
 * @brief Construct zyx_deconv instance.
 * @param[in] shape 3 sizes of internal buffers in z, y, and x dimensions.
 *     Each must be a power of 2 greater than 1.
 * @throws int ICS_VALUE_ERROR, ICS_MEMORY_ERROR, or MKL DFTI status.
 */
template <typename T>
zyx_deconv<T>::zyx_deconv(const ssize_t *shape)
{
    img_ = NULL;
    obj_ = NULL;
    otf_ = NULL;
    tmp_ = NULL;

    if ((shape[0] < 2) || (shape[0] > INT32_MAX) || !ispow2(shape[0]) ||
        (shape[1] < 2) || (shape[1] > INT32_MAX) || !ispow2(shape[1]) ||
        (shape[2] < 2) || (shape[2] > INT32_MAX - 2) || !ispow2(shape[2])) {
        throw ICS_VALUE_ERROR;
    }

    try {
        img_ = new zyx<T>(shape);
        obj_ = new zyx<T>(shape);
        otf_ = new zyx<T>(shape);
        tmp_ = new zyx<T>(shape);
    }
    catch (...) {
        delete img_;
        delete obj_;
        delete otf_;
        delete tmp_;
        img_ = obj_ = otf_ = tmp_ = NULL;
        throw;
    }
}

/** @brief Destruct zyx_deconv instance and release buffers. */
template <typename T>
zyx_deconv<T>::~zyx_deconv()
{
    if (img_ != NULL) {
        delete img_;
    }
    if (obj_ != NULL) {
        delete obj_;
    }
    if (otf_ != NULL) {
        delete otf_;
    }
    if (tmp_ != NULL) {
        delete tmp_;
    }
}

/*
template <typename T>
void zyx_deconv<T>::set_object(const T* c)
{
    obj_->real_const(c);
}
*/

/**
 * @brief Set image to deconvolve and initial estimate of object.
 * @tparam Ti Element type of data.
 * @param[in] data 3D image array.
 * @param[in] shape 3 sizes of data. Must not exceed buffer shape.
 * @param[in] strides 3 byte strides of data.
 * @throws int ICS_VALUE_ERROR.
 */
template <typename T>
template <typename Ti>
void
zyx_deconv<T>::set_image(
    const Ti *data, const ssize_t *shape, const ssize_t *strides)
{
    img_->copy_input(data, shape, strides);
    // initial estimate of object is the image
    obj_->copy_from(*img_);
}

/**
 * @brief Set point spread function.
 *
 * The PSF is centered at shape / 2, normalized to unit sum, and
 * transformed to the optical transfer function.
 *
 * @tparam Ti Element type of data.
 * @param[in] data 3D PSF array.
 * @param[in] shape 3 sizes of data. Must not exceed buffer shape.
 * @param[in] strides 3 byte strides of data.
 * @throws int ICS_VALUE_ERROR if sum of PSF is not positive, or MKL DFTI
 *     status.
 */
template <typename T>
template <typename Ti>
void
zyx_deconv<T>::set_psf(
    const Ti *data, const ssize_t *shape, const ssize_t *strides)
{
    const T sum = otf_->copy_input_wrapped(data, shape, strides);
    if (!(sum > static_cast<T>(0.0))) {
        throw ICS_VALUE_ERROR;
    }
    otf_->real_divide(sum);
    otf_->dfti_forward();
}

/**
 * @brief Copy estimated object to output array.
 * @tparam To Element type of output.
 * @param[out] out 3D output array.
 * @param[in] shape 3 sizes of out. Must not exceed buffer shape.
 * @param[in] strides 3 byte strides of out.
 * @throws int ICS_VALUE_ERROR.
 */
template <typename T>
template <typename To>
void
zyx_deconv<T>::get_image(To *out, const ssize_t *shape, const ssize_t *strides)
{
    obj_->copy_output(out, shape, strides);
}

/**
 * @brief Run Richardson-Lucy deconvolution iterations.
 * @param[in] niter Number of iterations.
 * @param[in] nthreads Number of OpenMP threads. Zero means default.
 * @throws int MKL DFTI status on failure.
 */
template <typename T>
void
zyx_deconv<T>::richardson_lucy(const int niter, const int nthreads)
{
    img_->set_nthreads(nthreads);
    obj_->set_nthreads(nthreads);
    otf_->set_nthreads(nthreads);
    tmp_->set_nthreads(nthreads);

    const T size = static_cast<T>(1.0) / static_cast<T>(obj_->size());

    for (int i = 0; i < niter; i++) {
        obj_->dfti_forward(*tmp_);
        tmp_->complex_multiply(*otf_);
        tmp_->dfti_backward();
        tmp_->real_multiply(size);
        tmp_->real_divide_by_self(*img_);
        tmp_->dfti_forward();
        tmp_->complex_multiply_conj(*otf_);
        tmp_->dfti_backward();
        tmp_->real_multiply(size);
        obj_->real_multiply(*tmp_);
    }
}

/**
 * @brief Deconvolve 3D image with point spread function.
 *
 * Image and PSF are zero-padded to the next powers of 2. Unless
 * ICS_DECONV_NOPAD is set, the padded size is at least one larger than the
 * image to reduce wrap-around artifacts.
 *
 * @param[in] image 3D image array.
 * @param[in] shapei 3 sizes of image.
 * @param[in] stridesi 3 byte strides of image.
 * @param[in] psf 3D point spread function array. Must have positive sum.
 * @param[in] shapep 3 sizes of psf.
 * @param[in] stridesp 3 byte strides of psf.
 * @param[out] out 3D output array of deconvolved image.
 * @param[in] shapeo 3 sizes of out. Must equal shapei.
 * @param[in] strideso 3 byte strides of out.
 * @param[in] niter Number of iterations. Must be >= 0.
 * @param[in] mode Combination of ICS_DECONV_* flags. Only
 *     ICS_DECONV_RICHARDSON_LUCY is implemented.
 * @param[in] nthreads Number of OpenMP threads. Zero means default.
 * @throws int ICS_VALUE_ERROR, ICS_MEMORY_ERROR, ICS_NOTIMPLEMENTED_ERROR,
 *     or MKL DFTI status.
 */
template <typename Ti, typename T>
void
zyx_deconv_(
    const Ti *image,
    const ssize_t *shapei,
    const ssize_t *stridesi,
    const Ti *psf,
    const ssize_t *shapep,
    const ssize_t *stridesp,
    T *out,
    const ssize_t *shapeo,
    const ssize_t *strideso,
    int niter,
    int mode,
    int nthreads)
{
    if ((image == NULL) || (shapei == NULL) || (stridesi == NULL) ||
        (psf == NULL) || (shapep == NULL) || (stridesp == NULL) ||
        (out == NULL) || (shapeo == NULL) || (strideso == NULL) ||
        (niter < 0)) {
        throw ICS_VALUE_ERROR;
    }
    if ((shapeo[0] != shapei[0]) || (shapeo[1] != shapei[1]) ||
        (shapeo[2] != shapei[2])) {
        throw ICS_VALUE_ERROR;
    }

    if ((mode & (ICS_DECONV_RICHARDSON_LUCY | ICS_DECONV_WIENER)) == 0) {
        mode |= ICS_DECONV_DEFAULT;
    }
    if (mode & ICS_DECONV_WIENER) {
        throw ICS_NOTIMPLEMENTED_ERROR;
    }
    if (!(mode & ICS_DECONV_RICHARDSON_LUCY)) {
        throw ICS_VALUE_ERROR;
    }

    ssize_t shape[3];
    shape[0] = nextpow2(shapei[0]);
    shape[1] = nextpow2(shapei[1]);
    shape[2] = nextpow2(shapei[2]);

    if (!(mode & ICS_DECONV_NOPAD)) {
        shape[0] = nextpow2(shape[0] + 1);
        shape[1] = nextpow2(shape[1] + 1);
        shape[2] = nextpow2(shape[2] + 1);
    }

    zyx_deconv<T> *deconv = new zyx_deconv<T>(shape);
    try {
        deconv->set_image(image, shapei, stridesi);
        deconv->set_psf(psf, shapep, stridesp);
        deconv->richardson_lucy(niter, nthreads);
        deconv->get_image(out, shapeo, strideso);
    }
    catch (...) {
        delete deconv;
        throw;
    }
    delete deconv;
}

/* zyx_deconv C API */

#define ZYX_DECONV(function_name, input_type, compute_type) \
    int function_name(                                      \
        const input_type *image,                            \
        const ssize_t *shapei,                              \
        const ssize_t *stridesi,                            \
        const input_type *psf,                              \
        const ssize_t *shapep,                              \
        const ssize_t *stridesp,                            \
        compute_type *out,                                  \
        const ssize_t *shapeo,                              \
        const ssize_t *strideso,                            \
        int niter,                                          \
        int mode,                                           \
        int nthreads)                                       \
    {                                                       \
        try {                                               \
            zyx_deconv_(                                    \
                image,                                      \
                shapei,                                     \
                stridesi,                                   \
                psf,                                        \
                shapep,                                     \
                stridesp,                                   \
                out,                                        \
                shapeo,                                     \
                strideso,                                   \
                niter,                                      \
                mode,                                       \
                nthreads);                                  \
        }                                                   \
        catch (const int e) {                               \
            return e;                                       \
        }                                                   \
        catch (...) {                                       \
            return ICS_ERROR;                               \
        }                                                   \
        return ICS_OK;                                      \
    }

ZYX_DECONV(zyx_deconv_ff, float, float)
ZYX_DECONV(zyx_deconv_dd, double, double)
ZYX_DECONV(zyx_deconv_Hf, uint16_t, float)
