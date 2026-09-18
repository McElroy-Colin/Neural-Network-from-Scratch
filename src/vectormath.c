// Code file for common vectormath operations.

#include "vectormath.h"


void matvec_mult(const float *restrict A, const float *restrict x, int rows, int cols, float *restrict out) {
    for (int r = 0; r < rows; r++) {
        float sum = 0.0;
        for (int c = 0; c < cols; c++) {
            sum += A[r*cols + c] * x[c];
        }

        out[r] = sum;
    }

    return;
}


void matrix_mult(const float *restrict A, const float *restrict B, int A_rows, int A_cols, int B_cols, float *restrict out) {
    for (int r = 0; r < A_rows; r++) {
        for (int c = 0; c < B_cols; c++) {
            float sum = 0.0;
            for (int i = 0; i < A_cols; i++) {
                sum += A[r*A_cols + i] * B[i*B_cols + c];
            }

            out[r*B_cols + c] = sum;
        }
    }

    return;
}


void matrix_mult_transp(const float *restrict A, const float *restrict B, int A_rows, int A_cols, int B_rows, float *restrict out) {
    for (int r = 0; r < A_rows; r++) {
        for (int c = 0; c < B_rows; c++) {
            float sum = 0.0;
            for (int i = 0; i < A_cols; i++) {
                sum += A[r*A_cols + i] * B[c*A_cols + i];
            }
            out[r*B_rows + c] = sum;
        }
    }

    return;
}


void vec_add(float *x, const float *y, int length) {
    for (int i = 0; i < length; i++) {
        x[i] += y[i];
    }

    return;
}


void matvec_add(float *A, const float *b, int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            int index = r*rows + c;
            A[index] = A[index] + b[c];
        }
    }

    return;
}