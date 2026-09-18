// Header for common vectormath operations

#ifndef VECTORMATH_H
#define VECTORMATH_H


/*
Multiply a given row-major matrix by a given vector. Store the result in the output buffer.
This function assumes that `rows` and `cols` are >0, and that `A` has dimension `rows x cols` and `x` is length `cols`.
This function also assumes that `out` is pre-allocated of length `rows`.
Note, this function may not work properly if `x == out`.

Parameters:
    `A`: Row-major matrix to multiply, must have length `rows*cols`.
    `x`: Vector to multiply on `A`, must have length `cols`.
    `rows`/`cols`: Dimensions of the matrix `A` and vector `x`.
    `out`: Pre-allocated output buffer to store the result, must have length `rows`. (output)
*/
void matvec_mult(const float *restrict A, const float *restrict x, int rows, int cols, float *restrict out);


/*
Multiply a given row-major matrix by the other given row-major matrix. Store the result row-major in the output buffer.
This function assumes that `A_rows`, `A_cols`, and  `B_cols` are >0.
This function also assumes that `A` has dimension `A_rows x A_cols` and `B` has dimensions `A_cols x B_cols`.
This function also assumes that `out` is pre-allocated of length `A_rows*B_cols`.

Parameters:
    `A`: Row-major matrix to multiply, must have length `A_rows*A_cols`.
    `B` Other row-major matrix to multiply, must have length `A_cols*B_cols`.
    `A_rows`/`A_cols`/`B_cols`: Dimensions of the matricies `A` and `B`.
    `out`: Pre-allocated output buffer to store the result, must have length `A_rows*B_cols`. (output)
*/
void matrix_mult(const float *restrict A, const float *restrict B, int A_rows, int A_cols, int B_cols, float *restrict out);


/*
Multiply a given row-major matrix by the transpose of the other given row-major matrix. Store the result row-major in the output buffer.
This function assumes that `A_rows`, `A_cols`, and  `B_cols` are >0.
This function also assumes that `A` has dimension `A_rows x A_cols` and `B` has dimensions `B_rows x A_cols`.
This function also assumes that `out` is pre-allocated of length `A_rows*B_cols`.

Parameters:
    `A`: Row-major matrix to multiply, must have length `A_rows*A_cols`.
    `B` Column-major matrix to multiply, must have length `B_rows*A_cols`.
    `A_rows`/`A_cols`/`B_rows`: Dimensions of the matricies `A` and `B`.
    `out`: Pre-allocated output buffer to store the result, must have length `A_rows*B_cols`. (output)
*/
void matrix_mult_transp(const float *restrict A, const float *restrict B, int A_rows, int A_cols, int B_rows, float *restrict out);


/*
Add the given vectors element-wise in-place on the first vector `x`.

Parameters:
    `x`: First vector to add, holds the result after the function call, must have length `length`.
    `y`: Second vector to add, must have length `length`.
    `length`: Number of elements in each vector.
*/
void vec_add(float *x, const float *y, int length);


/*
Add the vector `b` to every row of the matrix `A` in-place.
Assume `A` has dimensions `rows x cols` and `b` has length `cols`.
*/
void matvec_add(float *A, const float *b, int rows, int cols);


#endif