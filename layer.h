#ifndef NN_LAYER_H
#define NN_LAYER_H

#include "mat.h"

typedef enum {
    RELU,
    SIGMOID,
    TANH,
    NONE,
    SOFTMAX,
} ActivationFunctionsType;

typedef void (*ActivateFunction)(Mat *);

typedef struct {
    ActivateFunction activateFunction;
    ActivateFunction activateFunctionDerivative;
} ActivationFunctions;

typedef struct {
    size_t input_size;
    size_t output_size;

    Mat *W;
    Mat *b;

    Mat *dW;
    Mat *db;

    Mat *input;
    Mat *Z;
    Mat *A;
    Mat *dZ;

    ActivationFunctions activationFunction;
} Layer;

Mat *SoftmaxCrossEntropy_derivative(Mat *pred, Mat *truth) ;
double CrossEntropy_loss(Mat *pred , Mat *truth);
Mat *MSE_loss_derivative(Mat *pred, Mat *truth);
double MSE_loss(Mat *pred, Mat *truth);
void softmax(Mat *mat , Mat *output);
Layer *Layer_new(size_t input_size,
                 size_t output_size,
                 ActivationFunctionsType activation_type);

Mat *Layer_forward(Layer *layer, Mat *input);
Mat *Layer_backward(Layer *layer, Mat *dA, double lr);

void Layer_destroy(Layer *layer);

#endif
