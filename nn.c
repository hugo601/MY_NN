#include "nn.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "layer.h"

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

    Mat *prob = Mat_new(pred->row, pred->col, 1);
    softmax(pred, prob);
    Mat *dA  = SoftmaxCrossEntropy_derivative(prob, Y);
    Mat_destroy(&prob);

    for (size_t i = nn->num_layers; i > 0; i--) {
        size_t idx = i - 1;
        Mat *dA_prev = Layer_backward(nn->layers[idx], dA, lr);

        Mat_destroy(&dA);
        dA = dA_prev;
    }

    Mat_destroy(&dA);
}

void NN_backward_with_grad(NN *nn, Mat *dOut, double lr)
{
    assert(nn != NULL);
    assert(dOut != NULL);
    assert(nn->num_layers > 0);

    Mat *dA = Mat_copy(dOut);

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
    NN_train_mini_batch(nn, X, Y, epochs, lr, X->row);
}

void NN_train_mini_batch(NN *nn, Mat *X, Mat *Y, size_t epochs, double lr, size_t batch_size)
{
    assert(nn != NULL && X != NULL && Y != NULL);
    assert(X->row == Y->row);

    if (batch_size == 0 || batch_size > X->row) {
        batch_size = X->row;
    }

    for (size_t epoch = 0; epoch < epochs; epoch++) {
        double epoch_loss = 0.0;
        size_t seen = 0;

        for (size_t start = 0; start < X->row; start += batch_size) {
            size_t rows = X->row - start;
            if (rows > batch_size) {
                rows = batch_size;
            }

            Mat *batch_x = Mat_rows(X, start, rows);
            Mat *batch_y = Mat_rows(Y, start, rows);
            Mat *pred = NN_forward(nn, batch_x);
            Mat *temp = Mat_new(pred->row , pred->col , 1);
            softmax(pred, temp);
            double loss = CrossEntropy_loss(temp, batch_y);
            Mat *deriv = SoftmaxCrossEntropy_derivative(temp ,batch_y);
            NN_backward_with_grad(nn, deriv, lr);

            epoch_loss += loss * (double)rows;
            seen += rows;

            Mat_destroy(&deriv);
            Mat_destroy(&temp);
            Mat_destroy(&batch_x);
            Mat_destroy(&batch_y);
        }

        if (epoch % 10 == 0 || epoch + 1 == epochs) {
            printf("epoch = %zu, loss = %lf\n", epoch, epoch_loss / (double)seen);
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

uint8_t NN_Save(NN *nn, const char *filepath) {

}
