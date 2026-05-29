#include "nn.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

NN *NN_new(size_t shape_len,
           const size_t *shape,
           const ActivationFunctionsType *acts)
{
    assert(shape_len >= 2);
    assert(shape != NULL);
    assert(acts != NULL);

    NN *nn = (NN *)malloc(sizeof(NN));
    assert(nn != NULL);

    nn->num_layers = shape_len - 1;
    nn->layers = (Layer **)malloc(sizeof(Layer *) * nn->num_layers);
    assert(nn->layers != NULL);

    for (size_t i = 0; i < nn->num_layers; i++) {
        nn->layers[i] = Layer_new(shape[i], shape[i + 1], acts[i]);
    }

    return nn;
}

Mat *NN_forward(NN *nn, Mat *input)
{
    assert(nn != NULL);
    assert(input != NULL);

    Mat *out = input;

    for (size_t i = 0; i < nn->num_layers; i++) {
        out = Layer_forward(nn->layers[i], out);
    }

    return out;
}

void NN_backward(NN *nn, Mat *Y, double lr)
{
    assert(nn != NULL);
    assert(Y != NULL);
    assert(nn->num_layers > 0);

    Layer *last_layer = nn->layers[nn->num_layers - 1];
    Mat *pred = last_layer->A;

    assert(pred != NULL && pred->row == Y->row && pred->col == Y->col);

    Mat *dA  = MSE_loss_derivative(pred, Y);

    for (size_t i = nn->num_layers; i > 0; i--) {
        size_t idx = i - 1;
        Mat *dA_prev = Layer_backward(nn->layers[idx], dA, lr);

        Mat_destroy(&dA);
        dA = dA_prev;
    }

    Mat_destroy(&dA);
}

void NN_train(NN *nn, Mat *X, Mat *Y, size_t epochs, double lr)
{
    assert(nn != NULL && X != NULL && Y != NULL);

    for (size_t epoch = 0; epoch < epochs; epoch++) {
        Mat *pred = NN_forward(nn, X);
        double loss = MSE_loss(pred, Y);

        NN_backward(nn, Y, lr);

        if (epoch % 100 == 0) {
            printf("epoch = %zu, loss = %lf\n", epoch, loss);
        }
    }
}

void NN_destroy(NN *nn)
{
    if (nn == NULL) {
        return;
    }

    for (size_t i = 0; i < nn->num_layers; i++) {
        Layer_destroy(nn->layers[i]);
    }

    free(nn->layers);
    free(nn);
}

double MSE_loss(Mat *pred, Mat *truth)
{
    assert(pred != NULL);
    assert(truth != NULL);
    assert(pred->row == truth->row);
    assert(pred->col == truth->col);

    double sum = 0.0;
    size_t n = pred->row * pred->col;

    for (size_t i = 0; i < n; i++) {
        double diff = pred->data[i] - truth->data[i];
        sum += diff * diff;
    }

    return sum / (double)n;
}

Mat *MSE_loss_derivative(Mat *pred, Mat *truth) {
    Mat *dA = Mat_sub(pred, truth);
    size_t n = pred->row * pred->col;

    Mat_Mul_Scale(dA, 2.0 / (double)n);
    return dA;

}
double CrossEntropy_loss(Mat *pred, Mat *truth) {
    assert(pred != NULL);
    assert(truth != NULL);


}
