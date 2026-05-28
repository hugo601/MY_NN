#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "mat.h"
#include "nn.h"

int main(void)
{
    srand((unsigned int)time(NULL));

    size_t shape[] = {3, 16, 16, 1};

    ActivationFunctionsType acts[] = {
        RELU,
        RELU,
        NONE
    };

    NN *nn = NN_new(4, shape, acts);

    Mat *X = Mat_new(4, 3, 1);
    Mat *Y = Mat_new(4, 1, 1);

    MAT_POS(X, 0, 0) = log(1.0);
    MAT_POS(X, 0, 1) = log(2.0);
    MAT_POS(X, 0, 2) = log(4.0);
    MAT_POS(Y, 0, 0) = log(8.0);

    MAT_POS(X, 1, 0) = log(2.0);
    MAT_POS(X, 1, 1) = log(4.0);
    MAT_POS(X, 1, 2) = log(8.0);
    MAT_POS(Y, 1, 0) = log(16.0);

    MAT_POS(X, 2, 0) = log(3.0);
    MAT_POS(X, 2, 1) = log(6.0);
    MAT_POS(X, 2, 2) = log(12.0);
    MAT_POS(Y, 2, 0) = log(24.0);

    MAT_POS(X, 3, 0) = log(5.0);
    MAT_POS(X, 3, 1) = log(10.0);
    MAT_POS(X, 3, 2) = log(20.0);
    MAT_POS(Y, 3, 0) = log(40.0);

    NN_train(nn, X, Y, 5000, 0.001);

    Mat *pred = NN_forward(nn, X);

    printf("prediction log value:\n");
    Mat_print(pred);

    printf("real prediction value:\n");
    for (size_t i = 0; i < pred->row; i++) {
        printf("%lf\n", exp(MAT_POS(pred, i, 0)));
    }

    Mat_destroy(X);
    Mat_destroy(Y);
    NN_destroy(nn);

    return 0;
}
