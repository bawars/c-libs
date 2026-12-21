#include <stdio.h>
#include <math.h>
#include <stdbool.h>

#include "matrix.h"

#define N 2U
#define DIM_HIDDEN 2
#define DIM_OUT 2
#define NUM_LAYERS 2U

/* Struct holds what one layer uses in H = XW + b */
typedef struct {
    Mat W; /* inputs x neurons */
    Mat b; /* 1 x neurons */
    Mat H; /* samples x neurons */
    bool relu; 
    Mat delta; /* samples x neurons: the error*/
} Layer;

typedef struct {
	float x[N];
	float W[DIM_HIDDEN*N];
	float b[DIM_HIDDEN];
	float h[DIM_HIDDEN];
} state;


static void weighted_sum(state *z)
{
	float sum = 0.f;
	for (size_t i = 0; i < DIM_HIDDEN; i++){	
		sum = z->b[i];
		for (size_t j = 0; j < N; j++){
			sum += (z->W[i*N + j])*(z->x[j]);	
		}
		z->h[i] = sum;
	}
}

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


/* make one forward pass */
static void forward_pass(state *z, float *y)
{
        /* get first raw output z = Wx + b */
        weighted_sum(z); // populates h in state struct, which is fed into ReLU;

	size_t k = sizeof(z->h)/sizeof(z->h[0]);
        for (size_t i = 0; i < k; i++) {
        	y[i] = relu(z->h[i]);

        }
}



static void run_forward_passes(state *z, size_t num_layers, const float *W_out, const float *b_out, float *y, float *hidden)
{
	
	for (size_t i = 0; i < num_layers; i++){ 
		float *output = (i + 1 < num_layers) ? z[i + 1].x : hidden;
		forward_pass(&z[i], output);
	}
		
	for (size_t i = 0; i < DIM_OUT; i++){

		float sum = b_out[i];
		for (size_t j = 0; j < DIM_HIDDEN; j++){
			sum += W_out[i*DIM_HIDDEN + j] * hidden[j];
		}

		y[i] = sum;
	}
}


static float mean_square_error(const float *prediction, const float *target, size_t dim)
{
	/* prediction, target are dim-dimensional arrays; */
	
	float sq_error = 0.f;
	for (size_t i=0; i < dim; i++){
		sq_error += (target[i] - prediction[i])*(target[i] - prediction[i]);
	}
	
	sq_error /= (float)dim;
	return sq_error;
}


static void loss_gradient(const float *prediction, const float *target, size_t dim, float *gradient)
{
	/* compute the gradient of each element of prediction/target arrays
	 * How sensitive is the loss to the prediction y[i]? */
	for (size_t i = 0; i < dim; i++) {
		gradient[i] = (2.0f*(prediction[i] - target[i])) / (float)dim;
	}
}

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

static void output_layer_gradients(const float *gradient, const float *hidden,
		float *dW_out, float *db_out, size_t grad_dim, size_t neuron_dim)
{
	/* How sensitive is the loss to each weight nad bias which produce y[i]? 
	 * dL/dW = dL/dy * dy/dW*/

	for (size_t i = 0; i < grad_dim; i++) {
		db_out[i] = gradient[i];
		for (size_t j = 0; j < neuron_dim; j++) {
			dW_out[i * neuron_dim + j] = gradient[i] * hidden[j];		
		}
	}
}

static void update_output_layer(const float *dW_out, const float *db_out, float *W_out, float *b_out,  size_t grad_dim, size_t neuron_dim, float learn_rate)
{
	/* apply one gradient descent step apply one gradient descent step */
	/* We overwrite the old W, b arrays with their updated value */

	
	// update
	for (size_t i = 0; i < grad_dim; i++) {
		b_out[i] -= learn_rate * db_out[i];

		for (size_t j=0; j < neuron_dim; j++){
			W_out[i*neuron_dim + j] -= learn_rate * dW_out[i*neuron_dim + j];
		}
	}
}


bool run_N_updates(state z[], float *W_out, float *b_out,
                   const float *target, const float learn_rate,
                   size_t N_iter)
{
    if (z == NULL || W_out == NULL ||
        b_out == NULL || target == NULL) {
        return false;
    }

    float hidden[DIM_HIDDEN];
    float y[DIM_OUT];
    float gradient[DIM_OUT];
    float dW_out[DIM_OUT * DIM_HIDDEN];
    float db_out[DIM_OUT];
    float loss;

    for (size_t i = 0; i < N_iter; i++) {

        run_forward_passes(z, NUM_LAYERS, W_out, b_out, y, hidden);

        if (i % 10 == 0) {
            loss = mean_square_error(y, target, DIM_OUT);
            printf("Loss after %zu updates: %e\n", i, loss);
        }

        loss_gradient(y, target, DIM_OUT, gradient);

        output_layer_gradients(gradient, hidden, dW_out, db_out,
                               DIM_OUT, DIM_HIDDEN);

        update_output_layer(dW_out, db_out, W_out, b_out,
                            DIM_OUT, DIM_HIDDEN, learn_rate);
    }

    /* Final evaluation */
    run_forward_passes(z, NUM_LAYERS, W_out, b_out, y, hidden);
    loss = mean_square_error(y, target, DIM_OUT);

    printf("\n------ Final Data -------\n");
    printf("--- MSE:     %e\n\n", loss);

    for (size_t i = 0; i < DIM_OUT; i++) {
        printf("--- PREDICTED[%zu]:     %f\n"
               "--- TARGET[%zu]:        %f\n",
               i, y[i], i, target[i]);
    }

    return true;
}

int main(void)
{
    float x[] = {0.1f, 0.1f};
    Mat X = {.rows = 1, .cols = 2, .data = x};

    float W0[] = {1.0f, 0.0f, 0.0f, 1.0f};
    float b0[] = {0.0f, 0.0f};
    float H0[2];

    float W1[] = {1.0f, 0.0f, 0.0f, 1.0f};
    float b1[] = {0.0f, 0.0f};
    float H1[2];

    float W2[] = {10.0f, 0.0f, 1.0f, 10.0f};
    float b2[] = {1.0f, 2.0f};
    float H2[2];
    float D2[2];

    Layer net[3] = {
        {
            .W = {.rows = 2, .cols = 2, .data = W0},
            .b = {.rows = 1, .cols = 2, .data = b0},
            .H = {.rows = 1, .cols = 2, .data = H0},
            .relu = true
        },
        {
            .W = {.rows = 2, .cols = 2, .data = W1},
            .b = {.rows = 1, .cols = 2, .data = b1},
            .H = {.rows = 1, .cols = 2, .data = H1},
            .relu = true
        },
        /* output layer */
        {
            .W = {.rows = 2, .cols = 2, .data = W2},
            .b = {.rows = 1, .cols = 2, .data = b2},
            .H = {.rows = 1, .cols = 2, .data = H2},
            .delta = {.rows = 1, .cols = 2, .data = D2},
            .relu = false
        },
    };

    if (!forward(net, 3, &X)) {
        return 1;
    }

    printf("prediction: %f %f\n", H2[0], H2[1]);

    float target[] = {1.0f, 5.0f};
    Mat T = {.rows = 1, .cols = 2, .data = target};

    float mse = mean_square_error(&H2[0], &target[0], 2);
    printf("mse = %f\n", mse);

    if (!output_error(&net[2], &T)) {
        return 1;
    }

    printf("output error: %f %f\n", D2[0], D2[1]);

    return 0;
}


