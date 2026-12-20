#include "matrix.h"

/* Library for matrix multiplication. 
 * (mxn) (pxq) for any integers m,n,p,q*/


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
    if (!mat_is_valid(A) || !mat_is_valid(B) || !mat_is_valid(out)) {
        return false;
    }

    if (A->data == out->data || B->data == out->data) {
        return false;
    }

    return true;
}

static bool mat_same_shape(const Mat *A, const Mat *B)
{
    return A->rows == B->rows &&
           A->cols == B->cols &&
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
		!mat_same_shape(A, B)) {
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
		!mat_same_shape(A, B)) {
		return false;
	}

	for (size_t i = 0; i < A->rows * A->cols; i++) {
		out->data[i] = A->data[i] - B->data[i];
	}

	return false;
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

}
