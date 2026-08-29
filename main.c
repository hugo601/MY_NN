#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "dataset.h"
#include "mnist_c/mnist_meta.h"
#include "mnist_viewer.h"
#include "mat.h"
#include "nn.h"

static void print_predictions(Mat *prob, const uint8_t *labels, size_t max_rows)
{
    size_t rows = prob->row < max_rows ? prob->row : max_rows;

    for (size_t row = 0; row < rows; row++) {
        size_t pred = 0;
        double best = MAT_POS(prob, row, 0);

        for (size_t col = 1; col < prob->col; col++) {
            double value = MAT_POS(prob, row, col);
            if (value > best) {
                best = value;
                pred = col;
            }
        }

        printf("sample %zu: pred=%zu, label=%u, confidence=%lf\n",
               row, pred, labels[row], best);
    }
}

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

void MnistTest(void) {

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

       size_t shape[] = {28*28 ,128,64,10};
    ActivationFunctionsType acts[] = {
        RELU,
        RELU,
        NONE
    };
    NN *network = NN_new(4 , shape ,acts );
    NN_train_mini_batch(network, train_x, train_y, 10, 0.05, 128);

    Mat *sample_x = Mat_rows(train_x, 0, 10);
    Mat *pred = NN_forward(network, sample_x);
    Mat *prob = Mat_new(pred->row, pred->col, 1);
    softmax(pred, prob);
    printf("sample predictions:\n");
    print_predictions(prob, train_labels, 10);
    Mat_destroy(&prob);
    Mat_destroy(&sample_x);


    Mat_destroy(&train_x);
    Mat_destroy(&train_y);
    NN_destroy(network);
    free(train_labels);
}

int main(void)
{

//    MnistTest();
    double x1[]= {-1,0,0,0,1,1,0,1,-1};
    double x2[]= {1,0,0,0,0.5,0.5,0,0.5,-0.5};
    Mat * mat1 = Mat_from_array(x1,3,3);
    Mat * mat2 = Mat_from_array(x2,3,3);
    Mat * mat3 = Mat_Mul(mat1, mat2);
    Mat_print(mat1);
    printf("\n");

    Mat_print(mat2);
    printf("\n");
    Mat_print(mat3);


    return 0;
}
