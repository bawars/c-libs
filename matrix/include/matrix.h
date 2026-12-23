#ifndef MATRIX_H
#define MATRIX_H
#include <stdbool.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>


typedef struct {
	size_t rows;
	size_t cols;
	float *data;
} Mat;


/* Perform matrix multiplication */
bool mat_mul(const Mat *A, const Mat *B, Mat *out);

bool mat_add(const Mat *A, const Mat *B, Mat *out);

bool mat_sub(const Mat *A, const Mat *B, Mat *out);

bool mat_scale(const Mat *A, const float c, Mat *out);

bool mat_transpose(const Mat *A, Mat *A_T);

bool mat_elem_mul(const Mat *A, const Mat *B, Mat *out);

bool mat_add_row(const Mat *A, const Mat *row, Mat *out);

bool mat_sum_rows(const Mat *A, Mat *out);

bool mat_new(Mat *m, size_t rows, size_t cols);

void mat_free(Mat *m);


#endif
