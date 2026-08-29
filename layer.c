#include "layer.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static double _sigmoid(double x)
{
    return 1.0 / (1.0 + exp(-x));
}

static double _sigmoidDerivative(double x)
{
    double y = _sigmoid(x);
    return y * (1.0 - y);
}

static void sigmoid(Mat *mat)
{
    assert(mat != NULL);

    for (size_t i = 0; i < mat->row * mat->col; i++) {
        mat->data[i] = _sigmoid(mat->data[i]);
    }
}

static void sigmoidDerivative(Mat *mat)
{
    assert(mat != NULL);

    for (size_t i = 0; i < mat->row * mat->col; i++) {
        mat->data[i] = _sigmoidDerivative(mat->data[i]);
    }
}

static double _relu(double x)
{
    return x > 0.0 ? x : 0.0;
}

static double _reluDerivative(double x)
{
    return x > 0.0 ? 1.0 : 0.0;
}

static void relu(Mat *mat)
{
    assert(mat != NULL);

    for (size_t i = 0; i < mat->row * mat->col; i++) {
        mat->data[i] = _relu(mat->data[i]);
    }
}

static void reluDerivative(Mat *mat)
{
    assert(mat != NULL);

    for (size_t i = 0; i < mat->row * mat->col; i++) {
        mat->data[i] = _reluDerivative(mat->data[i]);
    }
}

static void tanhActivation(Mat *mat)
{
    assert(mat != NULL);

    for (size_t i = 0; i < mat->row * mat->col; i++) {
        mat->data[i] = tanh(mat->data[i]);
    }
}

static void tanhDerivative(Mat *mat)
{
    assert(mat != NULL);

    for (size_t i = 0; i < mat->row * mat->col; i++) {
        double y = tanh(mat->data[i]);
        mat->data[i] = 1.0 - y * y;
    }
}
void softmax(Mat *mat , Mat *output) {
    assert(mat != NULL && output != NULL);
    assert(mat->row == output->row && mat->col == output->col);

    for (size_t row = 0; row < mat->row; row++) {
        double max_val = MAT_POS(mat, row, 0);
        for (size_t col = 1; col < mat->col; col++) {
            double value = MAT_POS(mat, row, col);
            if (value > max_val) {
                max_val = value;
            }
        }

        double sum = 0.0;
        for (size_t col = 0; col < mat->col; col++) {
            double e = exp(MAT_POS(mat, row, col) - max_val);
            MAT_POS(output, row, col) = e;
            sum += e;
        }

        for (size_t col = 0; col < mat->col; col++) {
            MAT_POS(output, row, col) /= sum;
        }
    }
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

    assert(pred->row == truth->row && pred->col == truth->col);
    double loss = 0.0;
    for (size_t i = 0; i < pred->row * pred->col; i++) {
        double p = pred->data[i] < 1e-12 ? 1e-12 : pred->data[i];
        loss += -truth->data[i]  * log(p);
    }
    return loss / (double)pred->row;

}

Mat *SoftmaxCrossEntropy_derivative(Mat *pred, Mat *truth) {
    assert(pred->col == truth->col && pred->row == truth->row);
    Mat *deriv = Mat_sub(pred, truth);
    Mat_Mul_Scale(deriv, 1.0 / (double)pred->row);
    return deriv;
}
Layer *Layer_new(size_t input_size,
                 size_t output_size,
                 ActivationFunctionsType activation_type)
{
    Layer *layer = (Layer *)malloc(sizeof(Layer));
    assert(layer != NULL);

    layer->input_size = input_size;
    layer->output_size = output_size;

    layer->W = Mat_new(input_size, output_size, 1);
    layer->b = Mat_new(1, output_size, 1);

    layer->dW = Mat_new(input_size, output_size, 1);
    layer->db = Mat_new(1, output_size, 1);

    layer->input = NULL;
    layer->Z = NULL;
    layer->A = NULL;
    layer->dZ = NULL;
    // He initialization
    Mat_Fill_Random(layer->W);
    Mat_Mul_Scale(layer->W, sqrt(2.0 / (double)input_size));

    switch (activation_type) {
        case RELU:
            layer->activationFunction.activateFunction = relu;
            layer->activationFunction.activateFunctionDerivative = reluDerivative;
            break;

        case SIGMOID:
            layer->activationFunction.activateFunction = sigmoid;
            layer->activationFunction.activateFunctionDerivative = sigmoidDerivative;
            break;

        case TANH:
            layer->activationFunction.activateFunction = tanhActivation;
            layer->activationFunction.activateFunctionDerivative = tanhDerivative;
            break;

        case NONE:
            layer->activationFunction.activateFunction = NULL;
            layer->activationFunction.activateFunctionDerivative = NULL;
            break;

        default:
            printf("Unknown activation function\n");
            layer->activationFunction.activateFunction = NULL;
            layer->activationFunction.activateFunctionDerivative = NULL;
            break;
    }

    return layer;
}

Mat *Layer_forward(Layer *layer, Mat *input)
{
    assert(layer != NULL);
    assert(input != NULL);
    assert(input->col == layer->input_size);

    Mat_destroy(&layer->input);
    Mat_destroy(&layer->Z);
    Mat_destroy(&layer->A);

    layer->input = Mat_copy(input);
    layer->Z = Mat_Mul(input, layer->W);

    Mat_add_vector(layer->Z, layer->b);

    layer->A = Mat_copy(layer->Z);

    if (layer->activationFunction.activateFunction != NULL) {
        layer->activationFunction.activateFunction(layer->A);
    }

    return layer->A;
}

Mat *Layer_backward(Layer *layer, Mat *dA, double lr)
{
    assert(layer != NULL);
    assert(dA != NULL);
    assert(layer->input != NULL);
    assert(layer->Z != NULL);
    assert(dA->col == layer->output_size);

    Mat_destroy(&layer->dZ);
    layer->dZ = Mat_copy(dA);

    if (layer->activationFunction.activateFunctionDerivative != NULL) {
        Mat *act_deriv = Mat_copy(layer->Z);
        layer->activationFunction.activateFunctionDerivative(act_deriv);
        Mat_dot(layer->dZ, act_deriv);
        Mat_destroy(&act_deriv);
    }

    Mat *input_T = Mat_transpose(layer->input);

    Mat_destroy(&layer->dW);
    layer->dW = Mat_Mul(input_T, layer->dZ);

    Mat_destroy(&layer->db);
    layer->db = Mat_col_sum(layer->dZ);

    Mat *W_T = Mat_transpose(layer->W);
    Mat *dA_prev = Mat_Mul(layer->dZ, W_T);

    SGD(layer->W, layer->dW, lr);
    SGD(layer->b, layer->db, lr);

    Mat_destroy(&input_T);
    Mat_destroy(&W_T);

    return dA_prev;
}

void Layer_destroy(Layer *layer)
{
    if (layer == NULL) {
        return;
    }

    Mat_destroy(&layer->W);
    Mat_destroy(&layer->b);
    Mat_destroy(&layer->dW);
    Mat_destroy(&layer->db);
    Mat_destroy(&layer->input);
    Mat_destroy(&layer->Z);
    Mat_destroy(&layer->A);
    Mat_destroy(&layer->dZ);

    free(layer);
}
