/**
 * @file ics.hpp
 * @brief Common inlined functions for the ICS library.
 *
 * Internal header. Not part of the public API.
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

#ifndef ICS_HPP
#define ICS_HPP

#include <algorithm>
#include <iterator>

/** @brief Number of bytes to align buffers allocated with mkl_malloc. */
#define MKL_ALIGN 64

/**
 * @brief Number of doubles appended to last dimension of FFT buffers.
 *
 * Must be >= 2, <= MKL_ALIGN / 8, and divisible by 2.
 */
#define MKL_ALIGN_D 8

/* definitions implemented in ics.cpp */

/**
 * @brief Validate shape array.
 * @param[in] shape Sizes of dimensions.
 * @param[in] ndims Number of dimensions.
 * @return ICS_OK if all sizes are positive, else ICS_VALUE_ERROR.
 */
int
validate_shape(const ssize_t *shape, const ssize_t ndims);

/**
 * @brief Validate bins array.
 * @param[in] bins Strictly increasing bin end indices.
 * @param[in] nbins Number of bins.
 * @param[in] size Maximum allowed value of last bin.
 * @return ICS_OK if bins are valid, else ICS_VALUE_ERROR.
 */
int
validate_bins(const ssize_t *bins, const ssize_t nbins, const ssize_t size);

/**
 * @brief Return minimum and maximum in each dimension of array of points.
 * @param[in] npoints Number of points.
 * @param[in] ndim Number of dimensions of each point.
 * @param[in] points Flattened array of npoints * ndim coordinates.
 * @param[out] out Array of 2 * ndim values: min0, max0, min1, max1, ...
 */
void
minmax(
    const ssize_t npoints,
    const ssize_t ndim,
    const ssize_t *points,
    ssize_t *out);

/**
 * @brief Return number of index pairs in upper triangle of n x n matrix.
 * @param[in] n Size of matrix.
 * @param[in] diag If non-zero, include diagonal.
 * @return n * (n + 1) / 2 if diag, else n * (n - 1) / 2.
 */
ssize_t
triangular_number(const ssize_t n, int diag);

/**
 * @brief Return row and column of tn-th index pair in upper triangle.
 * @param[in] n Size of matrix.
 * @param[in] tn Linear index into upper triangle.
 * @param[out] x Row index.
 * @param[out] y Column index.
 * @param[in] diag If non-zero, include diagonal.
 */
void
triangular_number_coordinates(
    const ssize_t n, const ssize_t tn, ssize_t *x, ssize_t *y, int diag);

/**
 * @brief Return if number is a power of 2 greater than 1.
 * @param[in] n Number to test.
 * @return Non-zero if n is a power of 2 and greater than 1.
 */
inline int
ispow2(const int n)
{
    return (n > 1) & ((n & (n - 1)) == 0);
}

/** @copydoc ispow2(const int) */
inline int
ispow2(const ssize_t n)
{
    return (n > 1) & ((n & (n - 1)) == 0);
}

/**
 * @brief Return next highest power of two of 64-bit value.
 *
 * See https://graphics.stanford.edu/~seander/bithacks.html#RoundUpPowerOf2
 *
 * @param[in] n Value to round up.
 * @return Smallest power of two >= n, or 0 if n <= 0.
 */
inline int64_t
nextpow2(int64_t n)
{
    if (n <= 0) {
        return 0;
    }
    n--;
    n |= n >> 1;
    n |= n >> 2;
    n |= n >> 4;
    n |= n >> 8;
    n |= n >> 16;
    n |= n >> 32;
    n++;
    return n;
}

/**
 * @brief Return next highest power of two of 32-bit value.
 * @param[in] n Value to round up.
 * @return Smallest power of two >= n, or 0 if n <= 0.
 */
inline int32_t
nextpow2(int32_t n)
{
    if (n <= 0) {
        return 0;
    }
    n--;
    n |= n >> 1;
    n |= n >> 2;
    n |= n >> 4;
    n |= n >> 8;
    n |= n >> 16;
    n++;
    return n;
}

/**
 * @brief Reverse vector in-place.
 * @tparam T Element type.
 * @param[in,out] a Vector to reverse.
 * @param[in] size Number of elements in a.
 */
template <typename T>
inline void
reverse(T *a, const ssize_t size)
{
    std::reverse(a, a + size);
    // for (ssize_t i = 0, j = size - 1; i < size / 2; i++, j--) {
    //     const T t = a[i];
    //     a[i] = a[j];
    //     a[j] = t;
    // }
}

/**
 * @brief Scale vector in-place.
 * @tparam T Element type.
 * @param[in,out] a Vector to scale.
 * @param[in] size Number of elements in a.
 * @param[in] scale Factor to multiply elements with.
 */
template <typename T>
inline void
normalize(T *a, const ssize_t size, const T scale)
{
    std::transform(a, a + size, a, [scale](T v) { return v * scale; });
    // for (ssize_t i = 0; i < size; i++) {
    //     a[i] *= scale;
    // }
}

/**
 * @brief Scale and shift vector in-place.
 * @tparam T Element type.
 * @param[in,out] a Vector to normalize: a = a * scale + offset.
 * @param[in] size Number of elements in a.
 * @param[in] scale Factor to multiply elements with.
 * @param[in] offset Value to add to scaled elements.
 */
template <typename T>
inline void
normalize(T *a, const ssize_t size, const T scale, const T offset)
{
    std::transform(
        a, a + size, a, [scale, offset](T v) { return v * scale + offset; });
    // for (ssize_t i = 0; i < size; i++) {
    //     a[i] = a[i] * scale + offset;
    // }
}

/**
 * @brief Copy vector b to r with type conversion.
 * @tparam Ti Input element type.
 * @tparam To Output element type.
 * @param[out] r Output vector.
 * @param[in] b Input vector.
 * @param[in] size Number of elements to copy.
 */
template <typename Ti, typename To>
inline void
copy(To *r, const Ti *b, const ssize_t size)
{
    std::transform(b, b + size, r, [](Ti v) { return (To)v; });
    // for (ssize_t i = 0; i < size; i++) {
    //     r[i] = (To)b[i];
    // }
}

/**
 * @brief Copy vector b to strided vector a with type conversion.
 * @tparam Ti Input element type.
 * @tparam To Output element type.
 * @param[out] a Strided output vector.
 * @param[in] b Contiguous input vector.
 * @param[in] size Number of elements to copy.
 * @param[in] stride Number of bytes between elements of a.
 */
template <typename Ti, typename To>
inline void
copy(To *a, const Ti *b, const ssize_t size, const ssize_t stride)
{
    char *p = (char *)a;
    for (ssize_t i = 0; i < size; i++) {
        *((To *)p) = (To)b[i];
        p += stride;
    }
}

/**
 * @brief Copy reverse of vector b to r with type conversion.
 * @tparam Ti Input element type.
 * @tparam To Output element type.
 * @param[out] r Output vector.
 * @param[in] b Input vector.
 * @param[in] size Number of elements to copy.
 */
template <typename Ti, typename To>
inline void
copy_r(To *r, const Ti *b, const ssize_t size)
{
    std::transform(
        std::make_reverse_iterator(b + size),
        std::make_reverse_iterator(b),
        r,
        [](Ti v) { return (To)v; });
    // for (ssize_t i = 0, j = size - 1; i < size; i++, j--) {
    //     r[i] = (To)b[j];
    // }
}

/**
 * @brief Copy scaled vector b to r with type conversion.
 * @tparam Ti Input element type.
 * @tparam To Output element type.
 * @param[out] r Output vector: r = b * scale.
 * @param[in] b Input vector.
 * @param[in] size Number of elements to copy.
 * @param[in] scale Factor to multiply elements with.
 */
template <typename Ti, typename To>
inline void
copy(To *r, const Ti *b, const ssize_t size, const Ti scale)
{
    std::transform(b, b + size, r, [scale](Ti v) { return (To)(v * scale); });
    // for (ssize_t i = 0; i < size; i++) {
    //     r[i] = (To)(b[i] * scale);
    // }
}

/**
 * @brief Copy scaled and shifted vector b to r with type conversion.
 * @tparam Ti Input element type.
 * @tparam To Output element type.
 * @param[out] r Output vector: r = b * scale + offset.
 * @param[in] b Input vector.
 * @param[in] size Number of elements to copy.
 * @param[in] scale Factor to multiply elements with.
 * @param[in] offset Value to add to scaled elements.
 */
template <typename Ti, typename To>
inline void
copy(To *r, const Ti *b, const ssize_t size, const Ti scale, const Ti offset)
{
    std::transform(b, b + size, r, [scale, offset](Ti v) {
        return (To)(v * scale + offset);
    });
    // for (ssize_t i = 0; i < size; i++) {
    //     r[i] = (To)(b[i] * scale + offset);
    // }
}

/**
 * @brief Multiply interleaved complex vector by its conjugate in-place.
 *
 * Computes the power spectrum: a[i] = |a[i]|^2, imaginary parts set to 0.
 *
 * @param[in,out] a Interleaved complex vector (re, im, re, im, ...).
 * @param[in] size Number of doubles in a (twice the number of complex).
 */
inline void
complex_multiply(double *a, const ssize_t size)
{
    // #pragma omp simd
    for (ssize_t i = 0; i < size; i += 2) {
        const double re = a[i];
        const double im = a[i + 1];
        a[i] = re * re + im * im;
        a[i + 1] = 0.0;
    }
}

/**
 * @brief Multiply a by complex conjugate of b and store in b.
 * @param[in] a Interleaved complex vector.
 * @param[in,out] b Interleaved complex vector. Overwritten with a * conj(b).
 * @param[in] size Number of doubles in a and b.
 */
inline void
complex_multiply(double *a, double *b, const ssize_t size)
{
    // #pragma omp simd
    for (ssize_t i = 0; i < size; i += 2) {
        const double ar = a[i];
        const double ai = a[i + 1];
        const double br = b[i];
        const double bi = b[i + 1];
        b[i] = ar * br + ai * bi;
        b[i + 1] = ai * br - ar * bi;
    }
}

/**
 * @brief Multiply a by complex conjugate of b and store in r.
 * @param[out] r Interleaved complex output vector: r = a * conj(b).
 * @param[in] a Interleaved complex vector.
 * @param[in] b Interleaved complex vector.
 * @param[in] size Number of doubles in r, a, and b.
 */
inline void
complex_multiply_(
    double *r, const double *a, const double *b, const ssize_t size)
{
    // #pragma omp simd
    for (ssize_t i = 0; i < size; i += 2) {
        const double br = b[i];
        const double bi = b[i + 1];
        const double ar = a[i];
        const double ai = a[i + 1];
        r[i] = ar * br + ai * bi;
        r[i + 1] = ai * br - ar * bi;
    }
}

/** @copydoc complex_multiply_ */
inline void
complex_multiply(
    double *r, const double *a, const double *b, const ssize_t size)
{
    // #pragma omp simd
    for (ssize_t i = 0; i < size / 2; i++) {
        const double br = *b++;
        const double bi = *b++;
        const double ar = *a++;
        const double ai = *a++;
        *r++ = ar * br + ai * bi;
        *r++ = ai * br - ar * bi;
    }
}

/**
 * @brief Multiply a by complex conjugate of b and store in r.
 *
 * For vectors in DFTI_PERM_FORMAT only, where the first two doubles hold
 * the real-valued DC and Nyquist components.
 *
 * @param[out] r Output vector in DFTI_PERM_FORMAT.
 * @param[in] a Vector in DFTI_PERM_FORMAT.
 * @param[in] b Vector in DFTI_PERM_FORMAT.
 * @param[in] size Number of doubles in r, a, and b.
 */
inline void
complex_multiply_perm(
    double *r, const double *a, const double *b, const ssize_t size)
{
    r[0] = a[0] * b[0];
    r[1] = a[1] * b[1];
    for (ssize_t i = 2; i < size; i += 2) {
        const double br = b[i];
        const double bi = b[i + 1];
        const double ar = a[i];
        const double ai = a[i + 1];
        r[i] = ar * br + ai * bi;
        r[i + 1] = ai * br - ar * bi;
    }
}

/**
 * @brief Average data into bins in-place.
 *
 * Bin j contains the mean of data[bins[j-1]:bins[j]], with bins[-1] = 0.
 *
 * @tparam T Element type.
 * @param[in,out] data Vector of at least bins[nbins-1] elements.
 *     The first nbins elements are overwritten with the averages.
 * @param[in] bins Strictly increasing bin end indices.
 * @param[in] nbins Number of bins.
 */
template <typename T>
inline void
average(T *data, const ssize_t *bins, const ssize_t nbins)
{
    double s = 0.0;
    for (ssize_t i = 0; i < bins[0]; i++) {
        s += data[i];
    }
    data[0] = (T)((s / (double)bins[0]));
    for (ssize_t j = 1; j < nbins; j++) {
        s = 0.0;
        for (ssize_t i = bins[j - 1]; i < bins[j]; i++) {
            s += data[i];
        }
        data[j] = (T)((s / (double)(bins[j] - bins[j - 1])));
    }
}

/**
 * @brief Average data into bins.
 * @tparam Ti Input element type.
 * @tparam To Output element type.
 * @param[out] out Vector of nbins averages.
 * @param[in] data Vector of at least bins[nbins-1] elements.
 * @param[in] bins Strictly increasing bin end indices.
 * @param[in] nbins Number of bins.
 */
template <typename Ti, typename To>
inline void
average(To *out, const Ti *data, const ssize_t *bins, const ssize_t nbins)
{
    double s = 0.0;
    for (ssize_t i = 0; i < bins[0]; i++) {
        s += data[i];
    }
    out[0] = (To)((s / (double)bins[0]));
    for (ssize_t j = 1; j < nbins; j++) {
        s = 0.0;
        for (ssize_t i = bins[j - 1]; i < bins[j]; i++) {
            s += data[i];
        }
        out[j] = (To)((s / (double)(bins[j] - bins[j - 1])));
    }
}

/**
 * @brief Smooth vector in-place by forward-backward exponential filter.
 * @tparam T Element type.
 * @param[in,out] data Vector to smooth.
 * @param[in] size Number of elements in data.
 * @param[in] filter Smoothing factor. No smoothing unless 0 < filter < 1.
 */
template <typename T>
inline void
smooth(T *data, const ssize_t size, const T filter)
{
    if ((filter > 0.0) && (filter < 1.0)) {
        const T filter1 = (T)1.0 - filter;
        for (ssize_t i = 1; i < size; i++) {
            data[i] = data[i] * filter1 + data[i - 1] * filter;
        }
        for (ssize_t i = size - 2; i >= 0; i--) {
            data[i] = data[i] * filter1 + data[i + 1] * filter;
        }
    }
}

/**
 * @brief Average, normalize, and smooth correlation function.
 *
 * Applies average(), normalize(), and smooth() to a and copies the
 * result to strided out.
 *
 * @tparam Ti Element type of a.
 * @tparam To Element type of out.
 * @param[in,out] a Correlation function. Used as work buffer.
 * @param[out] out Strided output vector of nbins elements.
 * @param[in] stride Number of bytes between elements of out.
 * @param[in] bins Strictly increasing bin end indices.
 * @param[in] nbins Number of bins.
 * @param[in] scale Factor to multiply averages with.
 * @param[in] offset Value to add to scaled averages.
 * @param[in] filter Exponential smoothing factor.
 * @param[in] skipfirst If true, replace first bin with second bin.
 * @param[in] size If > 0, use reversed second half of correlation function
 *     of this size, that is negative lag times.
 */
template <typename Ti, typename To>
inline void
anscf(
    Ti *a,
    To *out,
    const ssize_t stride,
    const ssize_t *bins,
    const ssize_t nbins,
    const double scale,
    const double offset,
    const double filter,
    const bool skipfirst,
    ssize_t size = 0)
{
    if (size > 0) {
        // use second half of correlation function
        for (ssize_t i = 1, j = size - 1; i < size / 2; i++, j--) {
            a[i] = a[j];
        }
    }

    average(a, bins, nbins);
    normalize(a, nbins, scale, offset);
    if (skipfirst)
        a[0] = a[1];
    smooth(a, nbins, filter);
    copy(out, a, nbins, stride);
}

/**
 * @brief Return if rectangular region is selected by mask.
 *
 * A mask value != 0 means a pixel is selected, that is not masked.
 *
 * @tparam Tm Mask element type.
 * @param[in] mask 2D mask array. If NULL, all regions are selected.
 * @param[in] strides Byte strides of mask in y and x dimensions.
 * @param[in] y Top coordinate of region.
 * @param[in] x Left coordinate of region.
 * @param[in] length Size of region in y dimension.
 * @param[in] width Size of region in x dimension.
 * @param[in] mode One of ICS_MASK_ANY, ICS_MASK_FIRST, ICS_MASK_CENTER,
 *     or ICS_MASK_ALL.
 * @return True if region is selected.
 */
template <typename Tm>
inline bool
selected(
    const Tm *mask,
    const ssize_t *strides,
    const ssize_t y,
    const ssize_t x,
    const ssize_t length,
    const ssize_t width,
    const int32_t mode)
{
    if ((mask == NULL) || (strides == NULL)) {
        return true;
    }

    if (mode & ICS_MASK_FIRST) {
        const Tm *m = (Tm *)((char *)mask + y * strides[0] + x * strides[1]);
        return m[0] != (Tm)0;
    }

    if (mode & ICS_MASK_CENTER) {
        const Tm *m = (Tm *)((char *)mask + (y + length / 2) * strides[0] +
                             (x + width / 2) * strides[1]);
        return m[0] != (Tm)0;
    }

    if (mode & ICS_MASK_ALL) {
        for (ssize_t i = y; i < y + length; i++) {
            for (ssize_t j = x; j < x + width; j++) {
                const Tm *m =
                    (Tm *)((char *)mask + i * strides[0] + j * strides[1]);
                if (*m == (Tm)0) {
                    return false;
                }
            }
        }
        return true;
    }

    // ICS_MASK_ANY
    for (ssize_t i = y; i < y + length; i++) {
        for (ssize_t j = x; j < x + width; j++) {
            const Tm *m =
                (Tm *)((char *)mask + i * strides[0] + j * strides[1]);
            if (*m != (Tm)0) {
                return true;
            }
        }
    }
    return false;
}

/**
 * @brief Add integer to value in-place, clamped to range of value type.
 * @tparam Td Integer type of data.
 * @tparam Ti Integer type of value.
 * @param[in,out] data Pointer to value to modify.
 * @param[in] value Value to add.
 */
template <typename Td, typename Ti>
inline void
add_int(Td *data, const Ti value)
{
    const int64_t d = (int64_t)(*data) + (int64_t)value;
    if (d <= static_cast<int64_t>(std::numeric_limits<Td>::min())) {
        *data = std::numeric_limits<Td>::min();
    }
    else if (d >= static_cast<int64_t>(std::numeric_limits<Td>::max())) {
        *data = std::numeric_limits<Td>::max();
    }
    else {
        *data = static_cast<Td>(d);
    }
}

/** @brief Add value to double in-place without clamping. */
template <typename Tv>
inline void
add_int(double *data, const Tv value)
{
    *data += (double)value;
}

/** @brief Add value to float in-place without clamping. */
template <typename Tv>
inline void
add_int(float *data, const Tv value)
{
    *data += (float)value;
}

/**
 * @brief Add float to integer in-place, rounded and clamped to range.
 * @tparam Td Integer type of data.
 * @tparam Tf Floating point type of value.
 * @param[in,out] data Pointer to value to modify.
 * @param[in] value Value to add.
 */
template <typename Td, typename Tf>
inline void
add_float(Td *data, const Tf value)
{
    const Tf d = (Tf)(*data) + value;
    if (d <= static_cast<Tf>(std::numeric_limits<Td>::min()) + (Tf)0.5) {
        *data = std::numeric_limits<Td>::min();
    }
    else if (d >= static_cast<Tf>(std::numeric_limits<Td>::max()) - (Tf)0.5) {
        *data = std::numeric_limits<Td>::max();
    }
    else if (d > (Tf)0.0) {
        *data = (Td)(d + 0.5);
    }
    else {
        *data = (Td)(d - 0.5);  // not needed for unsigned
    }
}

/** @brief Add value to float in-place without rounding or clamping. */
template <typename Tf>
inline void
add_float(float *data, const Tf value)
{
    *data += (float)value;
}

/** @brief Add value to double in-place without rounding or clamping. */
template <typename Tf>
inline void
add_float(double *data, const Tf value)
{
    *data += (double)value;
}

/**
 * @brief Record first error code from within OpenMP parallel region.
 * @param[in,out] error Shared error code. Only set if ICS_OK.
 * @param[in] value Error code to record.
 */
inline void
set_error(int &error, const int value)
{
#pragma omp critical(ics_set_error)
    {
        if (error == ICS_OK) {
            error = value;
        }
    }
}

/**
 * @brief Limit MKL to one thread in calling thread during object lifetime.
 *
 * RAII guard used in OpenMP regions to prevent oversubscription.
 */
struct mkl_single_thread {
    int previous_; /**< Previous thread-local number of MKL threads. */
    mkl_single_thread() : previous_(mkl_set_num_threads_local(1)) {}
    ~mkl_single_thread() { mkl_set_num_threads_local(previous_); }
};

#endif /* ICS_HPP */
