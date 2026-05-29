#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "dataset.h"
#include "mnist_c/mnist_meta.h"
#include "mnist_viewer.h"
#include "mat.h"
#include "nn.h"
void XOR_Test(void) {
    srand((unsigned int)time(NULL));

    size_t shape[] = {2,16,1};
    ActivationFunctionsType acts[] = {
        RELU,
         SIGMOID,
         NONE,
     };

    NN *nn = NN_new(3, shape, acts);
    double data_x[8] = {
        0,0,
        1,0,
        0,1,
        1,1,
    };
    double data_y[4] = {
        0,
        1,
        1,
        0
    };
    Mat *X = Mat_from_array(data_x, 4, 2);
    Mat *Y = Mat_from_array(data_y, 4, 1);
    NN_train(nn, X, Y, 100000, 1);

    Mat *pred = NN_forward(nn, X);

    printf("prediction log value:\n");
    Mat_print(pred);

    Mat_destroy(&X);
    Mat_destroy(&Y);
    NN_destroy(nn);
}
int main(void)
{
    Mat *train_x = Mat_load_double_bin(
       "C:\\Users\\me\\CLionProjects\\NN\\mnist_c\\train_x.bin",
       MNIST_TRAIN_COUNT,
       MNIST_INPUT_SIZE
   );

    Mat *train_y = Mat_load_double_bin(
        "C:\\Users\\me\\CLionProjects\\NN\\mnist_c\\train_y.bin",
        MNIST_TRAIN_COUNT,
        MNIST_NUM_CLASSES
    );

    uint8_t *train_labels = load_u8_labels(
        "C:\\Users\\me\\CLionProjects\\NN\\mnist_c\\train_labels_u8.bin",
        MNIST_TRAIN_COUNT
    );

    if (train_x == NULL || train_y == NULL || train_labels == NULL) {
        return 1;
    }

    printf("train_x: %zu x %zu\n", train_x->row, train_x->col);
    printf("train_y: %zu x %zu\n", train_y->row, train_y->col);

    printf("first label = %u\n", train_labels[0]);


    Mat_destroy(&train_x);
    Mat_destroy(&train_y);
    free(train_labels);


    return 0;
}
