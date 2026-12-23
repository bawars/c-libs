#include <stdio.h>
#include <math.h>
#include <stdbool.h>

#include "matrix.h"

#define N 3U
#define DIM_HIDDEN 2
#define NUM_LAYERS 2U
#define DIM_OUT 1

/* Struct holds what one layer uses in H = XW + b */
typedef struct {
    Mat W; /* inputs x neurons */
    Mat b; /* 1 x neurons */
    Mat H; /* samples x neurons */
    bool relu; 
    Mat delta; /* samples x neurons: the error*/
    Mat dW; /* same shape as W (its derivative)*/
    Mat db; /* same shape as b */
    Mat AT; /* transpose of current layers input; inputs x samples (n_in x S)*/
    Mat WT; /* transpose of W (neurons x input) (n x n_in)*/
} Layer;



static float relu(const float h)
{
	float y;
	y = (h < 0) ? 0 : h;
	return y;
}


static bool layer_forward(Layer *layer, const Mat *X)
{
    if (!mat_mul(X, &layer->W, &layer->H)) {
        return false;
    }

    if (!mat_add_row(&layer->H, &layer->b, &layer->H)) {
        return false;
    }

    size_t rows = layer->H.rows;
    size_t cols = layer->H.cols;

    if (layer->relu) {
       for (size_t i = 0; i < rows*cols; i++) {
            layer->H.data[i] = relu(layer->H.data[i]);
        }
    }

    return true;
}


static bool forward(Layer *layers, size_t n, const Mat *X)
{
    if (!layers || !X || n == 0) {
        return false;
    }

    if (!layer_forward(&layers[0], X)) {
        return false;
    }

    for (size_t i = 1; i < n; i++) {
        if (!layer_forward(&layers[i], &layers[i-1].H)) {
            return false;
        }
    }

    return true;
}



/* current layers calculated mean square loss */
static bool mse_loss(const Mat *H, const Mat *T, float *loss)
{

    if (!(H && T && loss &&
        H->data && T->data)) {
        return false;
    }

    if (H->rows != T->rows || 
        H->cols != T->cols) {
            return false;
        }
    
    float sum = 0.f;
    size_t rows = H->rows;
    size_t cols = H->cols;

    for (size_t i = 0; i < rows * cols; i++) {
        sum += (H->data[i] - T->data[i])*(H->data[i] - T->data[i]);
    }

    *loss = sum / (rows*cols);
    return true;


}


/* The final layers error/delta is written */
static bool output_error(Layer *layer, const Mat *T)
{
    if (!mat_sub(&layer->H, T, &layer->delta)) {
        return false;
    }
    float scale = 2.0f / (float)(T->rows * T->cols);

    if (!mat_scale(&layer->delta, scale, &layer->delta)) {
        return false;
    }

    return true;
}

/* edits delta in place where H[i] == 0 */
static bool relu_backward(Mat *delta, const Mat *H)
{
    if (!delta || !H ||
    !H->data || !delta->data) {
        return false;
    }

    if (delta->rows != H->rows ||
        delta->cols != H->cols) {
            return false;
        }
    
    for (size_t i = 0; i < delta->rows * delta->cols; i++) {
        if (H->data[i] <= 0) {
            delta->data[i] = 0;
        }
    }

    return true;
}

static bool layer_backward(Layer *layer, const Mat *A, Layer *prev)
{
    if (!layer || !A) {
        return false;
    }

    if (!mat_transpose(A, &layer->AT)) {
        return false;
    }
    // how L changes with each weight; dW = A^T * delta
    if (!mat_mul(&layer->AT, &layer->delta, &layer->dW)) {
        return false;
    }

    // sum the rows of delta 
    if (!mat_sum_rows(&layer->delta, &layer->db)) {
        return false;
    }


    // pass error back into the previous layer; skip the first layer
    if (!prev) {
        return true;
    }

    if (!mat_transpose(&layer->W, &layer->WT)) {
        return false;
    }

    if (!mat_mul(&layer->delta, &layer->WT, &prev->delta)) {  //   dL/dH_prev
        return false;
    }

    if (prev->relu &&
        !relu_backward(&prev->delta, &prev->H)) {   // dL/dz_prev
        return false;
    }

    

    return true;
}

/* run layer_backward on every layer of our network. the full backpass */
static bool backward(Layer *layers, size_t n, const Mat *X)
{

    if (!layers || !X || n == 0) {
        return false;
    }

    // last layer down to layer 1
    for (size_t i = n - 1; i >= 1; i--) {
        if (!layer_backward(&layers[i], &layers[i-1].H, &layers[i-1])) {
            return false;
        }
    }

    // handle i=0 case, input layer. prev (3rd arg) is NULL
    if (!layer_backward(&layers[0], X, NULL)) {
        return false;
    } 
    
    return true;
}


/* one gradient descent step on every layer: W = W - lr*dW, b = b - lr*db */
static bool update(Layer *layers, size_t n, float lr)
{
    if (!layers || n == 0) {
        return false;
    }

    for (size_t i = 0; i < n; i++) {
        Layer *layer = &layers[i];

        // W = W - lr * dW
        if (!mat_scale(&layer->dW, lr, &layer->dW)) {
            return false;
        }

        if (!mat_sub(&layer->W, &layer->dW, &layer->W)) {
            return false;
        }

        // b = b - lr * db
        if (!mat_scale(&layer->db, lr, &layer->db)) {
            return false;
        }

        if (!mat_sub(&layer->b, &layer->db, &layer->b)) {
            return false;
        }
    }

    return true;
}

int main(void)
{
    /* input and target: 1 sample */
    float x[] = {1.0f, 2.0f, 3.0f};
    float t[] = {1.0f};

    Mat X = {.rows = 1, .cols = 3, .data = x};
    Mat T = {.rows = 1, .cols = 1, .data = t};

    /* layer 1: 3 inputs, 2 neurons */
    float w1[] = {1.0f, -2.0f, 3.0f, 2.0f, -1.0f, -4.0f};
    float b1[] = {1.0f, 2.0f};
    float h1[2], d1[2], dw1[6], db1[2], at1[3], wt1[6];

    /* layer 2 (output): 2 inputs, 1 neuron */
    float w2[] = {0.5f, -1.0f};
    float b2[] = {0.5f};
    float h2[1], d2[1], dw2[2], db2[1], at2[2], wt2[2];

    Layer layers[NUM_LAYERS] = {
        {
            .W     = {.rows = 3, .cols = 2, .data = w1},
            .b     = {.rows = 1, .cols = 2, .data = b1},
            .H     = {.rows = 1, .cols = 2, .data = h1},
            .relu  = true,
            .delta = {.rows = 1, .cols = 2, .data = d1},
            .dW    = {.rows = 3, .cols = 2, .data = dw1},
            .db    = {.rows = 1, .cols = 2, .data = db1},
            .AT    = {.rows = 3, .cols = 1, .data = at1},
            .WT    = {.rows = 2, .cols = 3, .data = wt1}
        },
        {
            .W     = {.rows = 2, .cols = 1, .data = w2},
            .b     = {.rows = 1, .cols = 1, .data = b2},
            .H     = {.rows = 1, .cols = 1, .data = h2},
            .relu  = false,
            .delta = {.rows = 1, .cols = 1, .data = d2},
            .dW    = {.rows = 2, .cols = 1, .data = dw2},
            .db    = {.rows = 1, .cols = 1, .data = db2},
            .AT    = {.rows = 2, .cols = 1, .data = at2},
            .WT    = {.rows = 1, .cols = 2, .data = wt2}
        }
    };

    Layer *out = &layers[NUM_LAYERS - 1];
    const float lr = 0.01f;
    const size_t steps = 50;
    float loss;

    /* training loop */
    for (size_t i = 0; i < steps; i++) {
        if (!forward(layers, NUM_LAYERS, &X) ||
            !mse_loss(&out->H, &T, &loss) ||
            !output_error(out, &T) ||
            !backward(layers, NUM_LAYERS, &X) ||
            !update(layers, NUM_LAYERS, lr)) {
            printf("Fail at step %zu\n", i);
            return 1;
        }

        if (i % 10 == 0) {
            printf("step %zu  loss %f\n", i, loss);
        }
    }

    /* final prediction with the trained weights */
    if (!forward(layers, NUM_LAYERS, &X)) {
        printf("Fail\n");
        return 1;
    }
    printf("prediction %f  target %f\n", out->H.data[0], T.data[0]);

    return 0;
}


