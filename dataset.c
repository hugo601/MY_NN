//
// Created by me on 2026/5/30.
//

#include "dataset.h"
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>

#include "mat.h"
#include "mnist_c/mnist_meta.h"

Mat *Mat_load_double_bin(const char *path, size_t row, size_t col)
{
    FILE *fp = fopen(path, "rb");
    if (fp == NULL) {
        fprintf(stderr, "Failed to open %s\n", path);
        return NULL;
    }

    Mat *mat = Mat_new(row, col, 0);

    size_t need = row * col;
    size_t got = fread(mat->data, sizeof(double), need, fp);

    fclose(fp);

    if (got != need) {
        fprintf(stderr, "Read error: %s, expected %zu doubles, got %zu\n",
                path, need, got);
        Mat_destroy(&mat);
        return NULL;
    }

    return mat;
}

uint8_t *load_u8_labels(const char *path, size_t count)
{
    FILE *fp = fopen(path, "rb");
    if (fp == NULL) {
        fprintf(stderr, "Failed to open %s\n", path);
        return NULL;
    }

    uint8_t *labels = malloc(count * sizeof(uint8_t));
    if (labels == NULL) {
        fclose(fp);
        return NULL;
    }

    size_t got = fread(labels, sizeof(uint8_t), count, fp);
    fclose(fp);

    if (got != count) {
        fprintf(stderr, "Read label error: %s\n", path);
        free(labels);
        return NULL;
    }

    return labels;
}
