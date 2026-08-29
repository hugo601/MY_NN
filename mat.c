#include "mat.h"

#define MIN1 -1.0
#define MAX1 1.0

Mat *Mat_new(size_t row, size_t col, uint8_t is_zero)
{
    Mat *mat = (Mat *)malloc(sizeof(Mat));
    assert(mat != NULL);

    mat->row = row;
    mat->col = col;
    mat->data = (double *)malloc(row * col * sizeof(double));
    assert(mat->data != NULL);

    if (is_zero) {
        memset(mat->data, 0, row * col * sizeof(double));
    }

    return mat;
}

void Mat_destroy(Mat **mat)
{
    if (mat == NULL || *mat == NULL) {
        return;
    }

    free((*mat)->data);
    free(*mat);
    *mat = NULL;
}

Mat *Mat_from_array(double *data, size_t row, size_t col)
{
    assert(data != NULL);

    Mat *newmat = Mat_new(row, col, 1);
    memcpy(newmat->data, data, sizeof(double) * row * col);

    return newmat;
}

Mat *Mat_copy(Mat *mat)
{
    assert(mat != NULL);

    Mat *newmat = Mat_new(mat->row, mat->col, 1);
    memcpy(newmat->data, mat->data, mat->row * mat->col * sizeof(double));

    return newmat;
}

Mat *Mat_rows(Mat *mat, size_t start_row, size_t row_count)
{
    assert(mat != NULL);
    assert(start_row <= mat->row);
    assert(row_count <= mat->row - start_row);

    Mat *out = Mat_new(row_count, mat->col, 0);
    memcpy(out->data,
           mat->data + start_row * mat->col,
           row_count * mat->col * sizeof(double));

    return out;
}

Mat *Mat_Mul(Mat *mat1, Mat *mat2)
{
    assert(mat1 != NULL);
    assert(mat2 != NULL);
    assert(mat1->col == mat2->row);

    Mat *newmat = Mat_new(mat1->row, mat2->col, 1);

    for (size_t row = 0; row < mat1->row; row++) {
        for (size_t k = 0; k < mat1->col; k++) {
            double a = MAT_POS(mat1, row, k);
            for (size_t col = 0; col < mat2->col; col++) {
                MAT_POS(newmat, row, col) += a * MAT_POS(mat2, k, col);
            }
        }
    }

    return newmat;
}

Mat *Mat_add(Mat *mat1, Mat *mat2)
{
    assert(mat1 != NULL);
    assert(mat2 != NULL);
    assert(mat1->row == mat2->row);
    assert(mat1->col == mat2->col);

    Mat *newmat = Mat_new(mat1->row, mat1->col, 1);

    for (size_t i = 0; i < mat1->row * mat1->col; i++) {
        newmat->data[i] = mat1->data[i] + mat2->data[i];
    }

    return newmat;
}

Mat *Mat_sub(Mat *a, Mat *b)
{
    assert(a != NULL);
    assert(b != NULL);
    assert(a->row == b->row);
    assert(a->col == b->col);

    Mat *out = Mat_new(a->row, a->col, 1);

    for (size_t i = 0; i < a->row * a->col; i++) {
        out->data[i] = a->data[i] - b->data[i];
    }

    return out;
}

Mat *Mat_transpose(Mat *mat)
{
    assert(mat != NULL);

    Mat *out = Mat_new(mat->col, mat->row, 1);

    for (size_t i = 0; i < mat->row; i++) {
        for (size_t j = 0; j < mat->col; j++) {
            MAT_POS(out, j, i) = MAT_POS(mat, i, j);
        }
    }

    return out;
}

Mat *Mat_col_sum(Mat *mat)
{
    assert(mat != NULL);

    Mat *out = Mat_new(1, mat->col, 1);

    for (size_t i = 0; i < mat->row; i++) {
        for (size_t j = 0; j < mat->col; j++) {
            MAT_POS(out, 0, j) += MAT_POS(mat, i, j);
        }
    }

    return out;
}

void Mat_print(Mat *mat)
{
    assert(mat != NULL);

    for (size_t i = 0; i < mat->row; i++) {
        for (size_t j = 0; j < mat->col; j++) {
            printf("%lf\t", MAT_POS(mat, i, j));
        }
        printf("\n");
    }
}

void Mat_Mul_Scale(Mat *mat, double scaler)
{
    assert(mat != NULL);

    for (size_t i = 0; i < mat->row * mat->col; i++) {
        mat->data[i] *= scaler;
    }
}

void Mat_Fill_Random(Mat *mat)
{
    assert(mat != NULL);

    for (size_t i = 0; i < mat->row * mat->col; i++) {
        mat->data[i] = MIN1 + (double)rand() / RAND_MAX * (MAX1 - MIN1);
    }
}

void Mat_dot(Mat *a, Mat *b)
{
    assert(a != NULL);
    assert(b != NULL);
    assert(a->row == b->row);
    assert(a->col == b->col);

    for (size_t i = 0; i < a->row * a->col; i++) {
        a->data[i] *= b->data[i];
    }
}

void SGD(Mat *param, Mat *grad, double lr)
{
    assert(param != NULL);
    assert(grad != NULL);
    assert(param->row == grad->row);
    assert(param->col == grad->col);

    for (size_t i = 0; i < param->row * param->col; i++) {
        param->data[i] -= lr * grad->data[i];
    }
}

void Mat_clear(Mat *mat)
{
    assert(mat != NULL);

    memset(mat->data, 0, mat->row * mat->col * sizeof(double));
}

void Mat_add_vector(Mat *mat, Mat *bias)
{
    assert(mat != NULL);
    assert(bias != NULL);
    assert(bias->row == 1);
    assert(bias->col == mat->col);

    for (size_t i = 0; i < mat->row; i++) {
        for (size_t j = 0; j < mat->col; j++) {
            MAT_POS(mat, i, j) += MAT_POS(bias, 0, j);
        }
    }
}
