#include "matrix.h"

/* Library for matrix multiplication, addition
and other matrix-helper tasks. */

static bool mat_is_valid(const Mat *matrix)
{
	if 	(
		matrix == NULL ||
		matrix->rows == 0 ||
		matrix->cols == 0 ||			
		matrix->data == NULL
		) 
	{
		return false;
	}

	return true;
}

static bool mat_binary_args_valid(const Mat *A, const Mat *B, const Mat *out)
{
	return mat_is_valid(A) && mat_is_valid(B) && mat_is_valid(out);
}

static bool mat_same_shape(const Mat *A, const Mat *B)
{
	return A->rows == B->rows &&
		A->cols == B->cols;
}


/* Perform matrix multiplication (square and rectangular matrices) */ 
bool mat_mul(const Mat *A, const Mat *B, Mat *out)
{

	if (!mat_binary_args_valid(A, B, out) ||
		A->cols != B->rows ||
		out->rows != A->rows ||
		out->cols != B->cols) {
		return false;
	}

	// check against same memory address for A,B and out
	if (A->data == out->data || B->data == out->data) {
		return false;
	}

	/* matrix * column vector special case */
	if (B->cols == 1) {
		for (size_t i = 0; i < A->rows; i++) {
			float sum = 0.f;
			for (size_t j = 0; j < A->cols; j++) {
				sum += A->data[i * A->cols + j] * B->data[j];
			}
			out->data[i] = sum;
		}
		return true;
	}

	for (size_t i = 0; i < (A->rows); i++){
		for (size_t j = 0; j < out->cols; j++) {
			out->data[i * out->cols + j] = 0.f;
		}

		for (size_t k = 0; k < (A->cols); k++){
			float a = A->data[i * A->cols + k];
			for (size_t j = 0; j < (B->cols); j++){
				out->data[i*(out->cols) + j] += a * B->data[k * B->cols + j];
			}

		}
	}
	return true;
}

/* Perform matrix addition;
 * only applicable for same-dimensional matrices */
bool mat_add(const Mat *A, const Mat *B, Mat *out)
{
	
	if (!mat_binary_args_valid(A, B, out) ||
		!mat_same_shape(A, B) ||
		!mat_same_shape(A, out)) {
		return false;
	}

	for (size_t i = 0; i < A->rows * A->cols; i++) {
		out->data[i] = A->data[i] + B->data[i];
	}

	return true;

}

/* C = A - B */
bool mat_sub(const Mat *A, const Mat *B, Mat *out)
{
	
	if (!mat_binary_args_valid(A, B, out) ||
		!mat_same_shape(A, B) ||
		!mat_same_shape(A, out)) {
		return false;
	}

	for (size_t i = 0; i < A->rows * A->cols; i++) {
		out->data[i] = A->data[i] - B->data[i];
	}

	return true;
}

bool mat_scale(const Mat *A, const float c, Mat *out)
{
	if (!mat_is_valid(A) ||
	!mat_is_valid(out)) {
			return false;
		}

	if (!mat_same_shape(A, out)) {
		return false;
	}

	for (size_t i = 0; i < A->rows * A->cols; i++) {
		out->data[i] = c*A->data[i];
	}

	return true;

}


bool mat_transpose(const Mat *A, Mat *A_T)
{
	/* We want to turn a row into a column (and vice versa) */
	
	if (!(mat_is_valid(A) && mat_is_valid(A_T))) {
		return false;
	}
	// check for dimensions
	if ((A->rows != A_T->cols) || (A->cols != A_T->rows)) {
		return false;
	}
	
	// check pointers distinct
	if (A->data == A_T->data) {
		return false;
	}

	const size_t A_rows = A->rows;
	const size_t A_cols = A->cols;
	

	// perform transposition
	for (size_t i = 0; i < A_rows; i++) {
		for (size_t j = 0; j < A_cols; j++) {
			A_T->data[j*A_rows + i] = A->data[i*A_cols + j];
		}
	}

	return true;
}

/* Perform elementwise multiplication of two matrices.
 * Cij = Aij * Bij */
bool mat_elem_mul(const Mat *A, const Mat *B, Mat *out)
{

	if (!(mat_binary_args_valid(A,B, out))) {
		return false;
	}

	if (!(mat_same_shape(A,B) &&
		mat_same_shape(A, out))) {
		return false;
	}

	for (size_t i = 0; i < A->rows * A->cols; i++) {
		out->data[i] = A->data[i] * B->data[i];
	}

	return true;

}

/* Add a 1 x cols row vector to every row of A */
bool mat_add_row(const Mat *A, const Mat *row, Mat *out)
{
	if (!mat_binary_args_valid(A, row, out) ||
			!mat_same_shape(A, out) ||
			row->rows != 1 ||
			row->cols != A->cols) {
				return false;
			}

	if (row->data == out->data) {
		return false;
	}

	for (size_t i = 0; i < A->rows; i++) {
		for (size_t j = 0; j < A->cols; j++) {
			out->data[i * A->cols + j] = A->data[i * A->cols + j] + row->data[j];
		}
	}

	return true;
}

/* Add all rows of A together into a 1 x cols row vector. */
bool mat_sum_rows(const Mat *A, Mat *out)
{
	if (!mat_is_valid(A) || !mat_is_valid(out)) {
		return false;
	}

	if (out->rows != 1 || out->cols != A->cols || A->data == out->data) {
		return false;
	}

	for (size_t j = 0; j < A->cols; j++) {
		out->data[j] = 0.f;
	}

	for (size_t i = 0; i < A->rows; i++) {
		for (size_t j = 0; j < A->cols; j++) {
			out->data[j] += A->data[i * A->cols + j];
		}
	}

	return true;
}

/* Dynamically allocate memory for a Mat struct */
bool mat_new(Mat *m, size_t rows, size_t cols)
{
    if (!m || rows == 0 || cols == 0) {
        return false;
    }
    float *data = calloc(rows*cols, sizeof(float));
    if (!data) {
        return false;
    }

    m->rows = rows;
    m->cols = cols;
    m->data = data;

    return true;
}

void mat_free(Mat *m)
{
	if (!m) {
		return;
	}

	free(m->data);
	m->data = NULL;
	m->rows = 0;
	m->cols = 0;
}