//
// Created by me on 2026/5/30.
//

#ifndef NN_DATASET_H
#define NN_DATASET_H

#include "mat.h"
Mat *Mat_load_double_bin(const char *path, size_t row, size_t col);
uint8_t *load_u8_labels(const char *path, size_t count);
#endif //NN_DATASET_H