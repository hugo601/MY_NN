#ifndef NN_MAT_H
#define NN_MAT_H

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAT_POS(mat, x, y) (mat)->data[(x) * (mat)->col + (y)]

typedef struct Mat {
    size_t col;
    size_t row;
    double *data;
} Mat;

Mat *Mat_new(size_t row, size_t col, uint8_t is_zero);
void Mat_destroy(Mat **mat);

Mat *Mat_from_array(double *data, size_t row, size_t col);
Mat *Mat_copy(Mat *mat);
Mat *Mat_rows(Mat *mat, size_t start_row, size_t row_count);

Mat *Mat_Mul(Mat *mat1, Mat *mat2);
Mat *Mat_add(Mat *mat1, Mat *mat2);
Mat *Mat_sub(Mat *a, Mat *b);
Mat *Mat_transpose(Mat *mat);
Mat *Mat_col_sum(Mat *mat);

void Mat_print(Mat *mat);
void Mat_Mul_Scale(Mat *mat, double scaler);
void Mat_Fill_Random(Mat *mat);
void Mat_dot(Mat *a, Mat *b);
void SGD(Mat *param, Mat *grad, double lr);
void Mat_clear(Mat *mat);
void Mat_add_vector(Mat *mat, Mat *bias);

#endif
