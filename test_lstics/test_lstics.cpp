/* test_lstics.cpp */

#include <cstdio>
#include <cstdlib>
#include <ctime>

#include "ics.h"

int
main()
{
    // shape of input data in y, x, t dimensions
    ssize_t shape[3] = {64, 64, 32000};
    // block size and advancements in y and x dimension
    // lines must fit inside block
    ssize_t block[4] = {16, 16, 2, 2};
    // number of lines, line length (must be power of two), 2
    ssize_t linesshape[3] = {16, 8, 2};
    ssize_t nbins = 16;
    double filter = 0.0;  // no smoothing
    int nthreads = 0;

    printf(
        "Data shape=(%zd, %zd, %zd) dtype=uint16\n",
        shape[0],
        shape[1],
        shape[2]);
    size_t data_size =
        static_cast<size_t>(shape[0]) * shape[1] * shape[2] * sizeof(uint16_t);
    constexpr ssize_t su = static_cast<ssize_t>(sizeof(uint16_t));
    ssize_t strides[3] = {
        /* y */ su * shape[1],
        /* x */ su,
        /* t */ su * shape[1] * shape[0],
    };

    // allocate buffer to contain the whole file
    uint16_t *data = static_cast<uint16_t *>(malloc(data_size));
    if (data == NULL) {
        fputs("Memory error: data", stderr);
        return 1;
    }

    // open input file
    FILE *pfile;
    errno_t err = fopen_s(&pfile, "Simulation_Channel.bin", "rb");
    if (err != 0) {
        fputs("File open error", stderr);
        free(data);
        return 2;
    }
    // read file into data array
    size_t result = fread(data, 1, data_size, pfile);
    if (result != data_size) {
        fputs("File read error", stderr);
        fclose(pfile);
        free(data);
        return 3;
    }
    // close file
    fclose(pfile);

    // divide by 4
    // for (ssize_t i = 0; i < data_size/2; i++) data[i] /= 4;

    int status;
    clock_t t;
    double duration;

    // subtract immobile fraction inplace
    if (1) {
        t = clock();
        status = yxt_subtract_immobile_H(data, shape, strides, nthreads);
        if (status != ICS_OK) {
            fputs("yxt_subtract_immobile_H failed", stderr);
            free(data);
            return 4;
        }
        duration = (static_cast<double>(clock() - t)) / CLOCKS_PER_SEC;
        printf("Subtract immobile fraction: %f s\n", duration);
    }

    t = clock();

    // line coordinates
    ssize_t *lines = static_cast<ssize_t *>(malloc(
        static_cast<size_t>(linesshape[0]) * linesshape[1] * linesshape[2] *
        sizeof(ssize_t)));
    if (lines == NULL) {
        fputs("Memory error: lines", stderr);
        free(data);
        return 5;
    }
    if (radial(lines, linesshape[0], linesshape[1], NULL, ICS_RADIUS) !=
        linesshape[0] * linesshape[1]) {
        fputs("radial failed\n", stderr);
        free(lines);
        free(data);
        return 13;
    }

    // open yxt handle
    yxt_handle handle = yxt_new(shape);
    if (handle == NULL) {
        fputs("Memory error: yxt_handle", stderr);
        free(lines);
        free(data);
        return 6;
    }

    // get handle shape; tsize is cropped to power of two
    yxt_get_buffer(handle, shape, NULL);
    printf(
        "Buffer shape=(%zd, %zd, %zd) dtype=float64\n",
        shape[0],
        shape[1],
        shape[2]);

    // log-bins array
    ssize_t *bins = static_cast<ssize_t *>(malloc(nbins * sizeof(ssize_t)));
    if (bins == NULL) {
        fputs("Memory error: bins", stderr);
        yxt_del(handle);
        free(lines);
        free(data);
        return 7;
    }
    nbins = logbins(shape[2] / 2, nbins, bins);
    if (nbins < 1) {
        fputs("logbins failed\n", stderr);
        yxt_del(handle);
        free(bins);
        free(lines);
        free(data);
        return 14;
    }
    printf("Bins");
    for (ssize_t i = 0; i < nbins; i++) {
        printf(" %zd", bins[i]);
    }
    printf("\n");

    // output array
    // yxt_lstics requires dimension order length, width, number of lines, line
    // length, nbins
    ssize_t outshape[5] = {
        (shape[0] - block[0]) / block[2] + 1,
        (shape[1] - block[1]) / block[3] + 1,
        linesshape[0],
        linesshape[1],
        nbins,
    };
    printf(
        "Output shape=(%zd, %zd, %zd, %zd, %zd) dtype=float32\n",
        outshape[0],
        outshape[1],
        outshape[2],
        outshape[3],
        outshape[4]);
    ssize_t out_count =
        outshape[0] * outshape[1] * outshape[2] * outshape[3] * outshape[4];
    size_t out_bytes = static_cast<size_t>(out_count) * sizeof(float);
    float *out = static_cast<float *>(malloc(out_bytes));
    if (out == NULL) {
        fputs("Memory error: out", stderr);
        yxt_del(handle);
        free(bins);
        free(lines);
        free(data);
        return 8;
    }
    constexpr ssize_t sf = static_cast<ssize_t>(sizeof(float));
    ssize_t outstrides[5] = {
        sf * outshape[4] * outshape[3] * outshape[2] * outshape[1],
        sf * outshape[4] * outshape[3] * outshape[2],
        sf * outshape[4] * outshape[3],
        sf * outshape[4],
        sf,
    };
    // initialize output to something non-zero
    for (ssize_t i = 0; i < out_count; i++) {
        out[i] = 1.11f;
    }

    // create a mask
    constexpr ssize_t si = static_cast<ssize_t>(sizeof(int32_t));
    int32_t *mask = static_cast<int32_t *>(
        malloc(static_cast<size_t>(shape[0]) * shape[1] * sizeof(int32_t)));
    if (mask == NULL) {
        fputs("Memory error: mask", stderr);
        yxt_del(handle);
        free(out);
        free(bins);
        free(lines);
        free(data);
        return 9;
    }
    ssize_t maskstrides[] = {si * shape[1], si};
    for (ssize_t i = 0; i < shape[0]; i++) {
        for (ssize_t j = 0; j < shape[1]; j++) {
            mask[i * shape[1] + j] = 1;  // ((i < 32) && (j < 32)) ? 1 : 0;
        }
    }
    // mask[shape[0] * shape[1] - 1] = 1;

    // auto correlate lines
    status = yxt_lstics_Hf(
        handle,
        data,
        strides,
        NULL,  // no second channel
        NULL,
        NULL,  // mask,
        NULL,  // maskstrides,
        ICS_MASK_ANY | ICS_MASK_CLEAR,
        out,
        outstrides,
        lines,
        linesshape,
        block,
        bins,
        nbins,
        filter,
        nthreads);

    if (status != ICS_OK) {
        fputs("yxt_lstics_Hf failed", stderr);
        yxt_del(handle);
        free(mask);
        free(out);
        free(bins);
        free(lines);
        free(data);
        return 10;
    }
    duration = (static_cast<double>(clock() - t)) / CLOCKS_PER_SEC;
    printf("Duration: %f s\n", duration);

    // open output file
    err = fopen_s(&pfile, "Simulation_Channel.lstics.bin", "wb");
    if (err != 0) {
        fputs("File open error", stderr);
        yxt_del(handle);
        free(mask);
        free(out);
        free(bins);
        free(lines);
        free(data);
        return 11;
    }
    // write out array to file
    result = fwrite(out, 1, out_bytes, pfile);
    if (result != out_bytes) {
        fputs("File write error", stderr);
        fclose(pfile);
        yxt_del(handle);
        free(mask);
        free(out);
        free(bins);
        free(lines);
        free(data);
        return 12;
    }
    // close file
    fclose(pfile);

    // close handle and free memory
    yxt_del(handle);
    free(mask);
    free(out);
    free(bins);
    free(lines);
    free(data);

    return 0;
}
