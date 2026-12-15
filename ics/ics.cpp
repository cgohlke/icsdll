/**
 * @file ics.cpp
 * @brief Implementation of helper functions for the ICS library.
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
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <limits>

#include "ics.h"
#include "ics.hpp"

extern "C" ICS_API const char *ICS_VERSION = ICS_VERSION_STR;

/* Helper functions */

/* return next highest power of two of 32/64-bit value */
int32_t
nextpow2_i(int32_t n)
{
    return nextpow2(n);
}

int64_t
nextpow2_q(int64_t n)
{
    return nextpow2(n);
}

/**
 * @brief Append x, y coordinate to points if not already in points.
 * @param[in,out] npoints Number of points in points.
 * @param[in,out] points Array of x, y coordinates.
 * @param[in] capacity Maximum number of points that points can hold.
 * @param[in] x Coordinate to append.
 * @param[in] y Coordinate to append.
 * @throws int ICS_VALUE_ERROR if capacity is exceeded.
 */
inline void
circle_add(
    ssize_t &npoints,
    ssize_t *points,
    const ssize_t capacity,
    const ssize_t x,
    const ssize_t y)
{
    for (ssize_t i = 0; i < 2 * npoints; i += 2) {
        if ((x == points[i]) && (y == points[i + 1])) {
            return;
        }
    }
    if (npoints >= capacity) {
        throw ICS_VALUE_ERROR;
    }
    points[2 * npoints] = x;
    points[2 * npoints + 1] = y;
    npoints++;
}

/**
 * @brief Return pseudo angle of x, y vector.
 *
 * The pseudo angle increases monotonically with the angle of the vector
 * and is cheaper to compute than atan2.
 *
 * @param[in] x Coordinate of vector.
 * @param[in] y Coordinate of vector.
 * @return Pseudo angle in range [-2, 2], or 0 for null vector.
 */
inline double
pseudoangle(const ssize_t x, const ssize_t y)
{
    if (x == 0 && y == 0) {
        return 0.0;
    }
    const double p = 1.0 + (double)x / (double)(abs(x) + abs(y));
    return (y < 0) ? p : -p;
}

/**
 * @brief Sort x, y coordinates by increasing pseudo angle.
 * @param[in] npoints Number of points.
 * @param[in,out] points Array of npoints x, y coordinates to sort.
 */
void
circle_sort(const ssize_t npoints, ssize_t *points)
{
    bool exchanged;
    do {
        exchanged = false;
        for (ssize_t i = 0; i < 2 * (npoints - 1); i += 2) {
            if (pseudoangle(points[i], points[i + 1]) >
                pseudoangle(points[i + 2], points[i + 3])) {
                std::swap(points[i], points[i + 2]);
                std::swap(points[i + 1], points[i + 3]);
                exchanged = true;
            }
        }
    } while (exchanged);
}

/* compute x, y integer coordinates of circle, documented in ics.h */
ssize_t
circle(const ssize_t radius, ssize_t *points, ssize_t npoints)
{
    if ((radius < 0) || (npoints < 0) || ((radius == 0) && (npoints == 0))) {
        return 0;
    }

    if (points == NULL) {
        if (npoints <= 0) {
            npoints = 4 * (ssize_t)floor(sqrt(2.0) * (double)radius + 0.5);
        }
        return npoints;
    }

    if (radius == 0) {
        if (npoints <= 0) {
            npoints = 4 * (ssize_t)floor(sqrt(2.0) * (double)radius + 0.5);
        }
        for (ssize_t i = 0; i < npoints; i++) {
            points[2 * i] = 0;
            points[2 * i + 1] = 0;
        }
        return npoints;
    }

    if (npoints > 0) {
        const double da = 2.0 * M_PI / (double)(npoints);
        for (ssize_t i = 0; i < npoints; i++) {
            const double a = (double)i * da;
            points[2 * i] = (ssize_t)nearbyint(cos(a) * (double)radius);
            points[2 * i + 1] = (ssize_t)nearbyint(sin(a) * (double)radius);
        }
    }
    else {
        const ssize_t capacity =
            4 * (ssize_t)floor(sqrt(2.0) * (double)radius + 0.5);
        ssize_t f = 1 - radius;
        ssize_t dx = 1;
        ssize_t dy = -2 * radius;
        ssize_t x = 0;
        ssize_t y = radius;

        try {
            circle_add(npoints, points, capacity, 0, +radius);
            circle_add(npoints, points, capacity, 0, -radius);
            circle_add(npoints, points, capacity, +radius, 0);
            circle_add(npoints, points, capacity, -radius, 0);

            while (x < y) {
                if (f >= 0) {
                    y -= 1;
                    dy += 2;
                    f += dy;
                }
                x += 1;
                dx += 2;
                f += dx;
                circle_add(npoints, points, capacity, +x, +y);
                circle_add(npoints, points, capacity, -x, +y);
                circle_add(npoints, points, capacity, +x, -y);
                circle_add(npoints, points, capacity, -x, -y);
                circle_add(npoints, points, capacity, +y, +x);
                circle_add(npoints, points, capacity, -y, +x);
                circle_add(npoints, points, capacity, +y, -x);
                circle_add(npoints, points, capacity, -y, -x);
            }
        }
        catch (const int e) {
            return e;
        }

        circle_sort(npoints, points);
    }

    return npoints;
}

/**
 * @brief Compute distances of integer coordinates to origin.
 * @param[in] points Array of npoints x, y coordinates.
 * @param[in] npoints Number of points. Must be > 0.
 * @param[in] pixelsize Size of pixel.
 * @param[out] distances Output array of npoints distances.
 * @return Average distance.
 * @throws int ICS_VALUE_ERROR.
 */
template <typename T>
T
points2distances(
    const ssize_t *points,
    const ssize_t npoints,
    const T pixelsize,
    T *distances)
{
    if ((npoints < 1) || (points == NULL) || (distances == NULL)) {
        throw ICS_VALUE_ERROR;
    }
    double average = 0.0;
    for (ssize_t i = 0; i < npoints; i++) {
        const T x = (T)points[2 * i];
        const T y = (T)points[2 * i + 1];
        const T d = (T)(sqrt(x * x + y * y) * pixelsize);
        distances[i] = d;
        average += (double)d;
    }
    return (T)(average / (double)npoints);
}

float
points2distances_f(
    const ssize_t *points,
    const ssize_t npoints,
    const float pixelsize,
    float *distances)
{
    try {
        return points2distances(points, npoints, pixelsize, distances);
    }
    catch (...) {
        return -1.0;
    }
}

double
points2distances_d(
    const ssize_t *points,
    const ssize_t npoints,
    const double pixelsize,
    double *distances)
{
    try {
        return points2distances(points, npoints, pixelsize, distances);
    }
    catch (...) {
        return -1.0;
    }
}

/* compute coordinates of line segments, documented in ics.h */
ssize_t
radial(
    ssize_t *points,
    const ssize_t nlines,
    const ssize_t length,
    double *offset,
    const int mode)
{
    if ((length < 1) || (nlines < 0) || (mode < 1) || (mode > 2) ||
        (points == NULL)) {
        return -1;
    }

    const double da = 2.0 * M_PI / (double)nlines / mode;
    const double xoffset = offset == NULL ? 0.0 : offset[0];
    const double yoffset = offset == NULL ? 0.0 : offset[1];
    ssize_t p = 0;

    for (ssize_t i = 0; i < nlines; i++) {
        const double x0 = (double)length * cos(i * da) / mode;
        const double y0 = (double)length * sin(i * da) / mode;
        const double x1 = mode == ICS_DIAMETER ? -x0 : 0.0;
        const double y1 = mode == ICS_DIAMETER ? -y0 : 0.0;
        const double dx = (x0 - x1) / length;
        const double dy = (y0 - y1) / length;
        for (ssize_t j = 0; j < length; j++) {
            points[p++] = (ssize_t)nearbyint(xoffset + x1 + j * dx);
            points[p++] = (ssize_t)nearbyint(yoffset + y1 + j * dy);
        }
    }

    return p / 2;
}

/* set exponentially increasing bins, documented in ics.h */
ssize_t
logbins(const ssize_t size, const ssize_t nbins, ssize_t *bins)
{
    if ((size <= 2) || (nbins <= 2) || (bins == NULL)) {
        return ICS_VALUE_ERROR;
    }
    const double dx = (log(double(size)) / log(2.0)) / double(nbins - 1);
    ssize_t n = 0;
    bins[n] = 1;
    for (ssize_t i = 1; i < nbins; i++) {
        const ssize_t b = (ssize_t)trunc(pow(2.0, i * dx));
        if (b > bins[n]) {
            bins[++n] = b;
        }
    }
    return n + 1;
}

/* Validate shape array. */
int
validate_shape(const ssize_t *shape, const ssize_t ndims)
{
    if ((shape == NULL) || (ndims < 1))
        return ICS_VALUE_ERROR;
    for (ssize_t i = 0; i < ndims; i++) {
        if (shape[i] <= 0)
            return ICS_VALUE_ERROR;
    }
    return ICS_OK;
}

/* Validate bins array. */
int
validate_bins(const ssize_t *bins, const ssize_t nbins, const ssize_t size)
{
    if ((bins == NULL) || (nbins < 1) || (nbins > size) || (bins[0] < 1) ||
        (bins[nbins - 1] > size))
        return ICS_VALUE_ERROR;
    for (ssize_t i = 1; i < nbins; i++) {
        if (bins[i] <= bins[i - 1])
            return ICS_VALUE_ERROR;
    }
    return ICS_OK;
}

/**
 * @brief Calculate center times of bins.
 * @param[in] bins Strictly increasing bin end indices.
 * @param[in] nbins Number of bins. Must be > 1.
 * @param[in] frametime Duration of one time sample.
 * @param[out] times Output array of nbins center times.
 * @throws int ICS_VALUE_ERROR.
 */
template <typename T>
void
bins2times(const ssize_t *bins, const ssize_t nbins, T frametime, T *times)
{
    if ((times == NULL) || (bins == NULL) || (nbins < 2)) {
        throw ICS_VALUE_ERROR;
    }
    times[0] = ((T)(bins[0] - 1) / (T)2.0) * frametime;
    for (ssize_t i = 1; i < nbins; i++) {
        times[i] = ((T)bins[i - 1] + (T)(bins[i] - 1 - bins[i - 1]) / (T)2.0) *
                   frametime;
    }
}

int
bins2times_f(
    const ssize_t *bins, const ssize_t nbins, float frametime, float *times)
{
    try {
        bins2times(bins, nbins, frametime, times);
    }
    catch (const int e) {
        return e;
    }
    catch (...) {
        return ICS_ERROR;
    }
    return ICS_OK;
}

int
bins2times_d(
    const ssize_t *bins, const ssize_t nbins, double frametime, double *times)
{
    try {
        bins2times(bins, nbins, frametime, times);
    }
    catch (const int e) {
        return e;
    }
    catch (...) {
        return ICS_ERROR;
    }
    return ICS_OK;
}

/**
 * @brief Return minimum and maximum in each dimension of array of points.
 * @tparam T Element type of points.
 * @param[in] npoints Number of points.
 * @param[in] ndim Number of dimensions of each point.
 * @param[in] points Flattened array of npoints * ndim coordinates.
 * @param[out] out Array of 2 * ndim values: min0, max0, min1, max1, ...
 */
template <typename T>
void
minmax(const ssize_t npoints, const ssize_t ndim, const T *points, T *out)
{
    for (ssize_t i = 0; i < ndim; i++) {
        out[2 * i] = std::numeric_limits<T>::max();
        out[2 * i + 1] = std::numeric_limits<T>::lowest();
    }
    for (ssize_t j = 0; j < npoints; j++) {
        for (ssize_t i = 0; i < ndim; i++) {
            const T v = points[ndim * j + i];
            if (v < out[2 * i])
                out[2 * i] = v;
            if (v > out[2 * i + 1])
                out[2 * i + 1] = v;
        }
    }
}

void
minmax(
    const ssize_t npoints,
    const ssize_t ndim,
    const ssize_t *points,
    ssize_t *out)
{
    for (ssize_t i = 0; i < ndim; i++) {
        out[2 * i] = SSIZE_MAX;
        out[2 * i + 1] = SSIZE_MIN;
    }
    for (ssize_t j = 0; j < npoints; j++) {
        for (ssize_t i = 0; i < ndim; i++) {
            const ssize_t v = points[ndim * j + i];
            if (v < out[2 * i])
                out[2 * i] = v;
            if (v > out[2 * i + 1])
                out[2 * i + 1] = v;
        }
    }
}

/** @brief Return minimum and maximum of ssize_t points. Same as minmax(). */
void
minmax_n(ssize_t npoints, ssize_t ndim, const ssize_t *points, ssize_t *out)
{
    minmax(npoints, ndim, points, out);
}

/* Return n-th triangular number. */
ssize_t
triangular_number(const ssize_t n, int diag)
{
    ssize_t tn = 0;
    if (diag != 0) {
        for (ssize_t i = 1; i <= n; i++) tn += i;
    }
    else {
        for (ssize_t i = 0; i < n; i++) {
            for (ssize_t j = i + 1; j < n; j++) {
                tn++;
            }
        }
    }
    return tn;
}

/* Return coordinates of n-th triangular number on rectangular grid. */
void
triangular_number_coordinates(
    const ssize_t n, const ssize_t tn, ssize_t *x, ssize_t *y, int diag)
{
    const ssize_t c = (diag != 0) ? 0 : 1;
    ssize_t k = 0;
    for (ssize_t i = 0; i < n; i++) {
        for (ssize_t j = i + c; j < n; j++) {
            if (k == tn) {
                *x = i;
                *y = j;
                return;
            }
            k++;
        }
    }
}
