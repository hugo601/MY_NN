#ifndef NN_NN_H
#define NN_NN_H

#include "layer.h"

typedef struct {
    Layer **layers;
    size_t num_layers;
} NN;

NN *NN_new(size_t shape_len,
           const size_t *shape,
           const ActivationFunctionsType *acts);

Mat *NN_forward(NN *nn, Mat *input);
void NN_backward(NN *nn, Mat *Y, double lr);
void NN_backward_with_grad(NN *nn, Mat *dOut, double lr);
void NN_train(NN *nn, Mat *X, Mat *Y, size_t epochs, double lr);
void NN_train_mini_batch(NN *nn, Mat *X, Mat *Y, size_t epochs, double lr, size_t batch_size);
void NN_destroy(NN *nn);

uint8_t NN_Save(NN *nn, const char *filepath);



#endif
