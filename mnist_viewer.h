//
// Created by me on 2026/5/30.
//

#ifndef NN_MNIST_VIEWER_H
#define NN_MNIST_VIEWER_H
#include <stddef.h>
#include "mat.h"

void show_mnist_image_window(Mat *X, size_t index, int label);
#endif //NN_MNIST_VIEWER_H