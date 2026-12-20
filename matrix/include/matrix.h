#ifndef MATRIX_H
#define MATRIX_H
#include <stdbool.h>
#include <stddef.h>
#include <strings.h>

typedef struct {
	size_t rows;
	size_t cols;
	float *data;
} Mat;


/* Perform matrix multiplication */
bool mat_mul(const Mat *A, const Mat *B, Mat *out);

bool mat_add(const Mat *A, const Mat *B, Mat *out);
#endif
