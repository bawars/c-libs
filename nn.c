#include <stdio.h>
#include <math.h>
#include <stdbool.h>
#define N 2U
#define M 2
#define OUT_SIZE 2
#define NUM_LAYERS 2U

typedef struct {
	float x[N];
	float W[M*N];
	float b[M];
	float h[M];
} state;


bool weighted_sum(state *z)
{
	if (!z) return false;
	
	float sum = 0.f;
	for (size_t i = 0; i < M; i++){	
		sum = z->b[i];
		for (size_t j = 0; j < N; j++){
			sum += (z->W[i*N + j])*(z->x[j]);	
		}
		z->h[i] = sum;
	}
	return true;
}

bool relu(const float *h, float* y)
{
	if (!h || !y) return false;

	*y = (*h < 0) ? 0 : *h;
	return true;
}




/* make one forward pass */
bool forward_pass(state *z, float* y)
{
        if (!z || !y) return false;

        /* get first raw output z = Wx + b */
        weighted_sum(z); // populates h in state struct, which is fed into ReLU;

	size_t k = sizeof(z->h)/sizeof(z->h[0]);
        for (size_t i = 0; i < k; i++) {
                relu(&z->h[i], &y[i]);

        }
        return true;
}



bool run_forward_passes(state *z, size_t num_layers, const float *W_out, const float *b_out, float *y, float *hidden)
{
	// z->h before ReLU,
	// y is f(z->h) i.e. where f: ReLu
	
	if (!z || !W_out || !b_out || !y || !hidden || num_layers == 0) return false; 
	for (size_t i = 0; i < num_layers; i++){ 
		float *output = (i + 1 < num_layers) ? z[i + 1].x : hidden;
		if (!forward_pass(&z[i], output)) return false;
	}
		
	for (size_t i = 0; i < OUT_SIZE; i++){

		float sum = b_out[i];
		for (size_t j = 0; j < M; j++){
			sum += W_out[i*M + j] * hidden[j];
		}

		y[i] = sum;
	}

	return true;
}


bool mean_square_error(const float *prediction, const float *target, size_t dim, float *msq_error)
{
	/* prediction, target are dim-dimensional arrays; msq_error is a pointer of type float*/
	
	if (!msq_error || !prediction || !target || dim == 0) return false;
	
	float sq_error = 0;
	for (size_t i=0; i < dim; i++){
		sq_error += (target[i] - prediction[i])*(target[i] - prediction[i]);
	}
	
	*msq_error = sq_error/(float)dim;
	return true;
}


bool loss_gradient(const float *prediction, const float *target, size_t dim, float *gradient)
{
	/* compute the gradient of each element of prediction/target arrays
	 * How sensitive is the loss to the prediction y[i]? */
	if (!prediction || !target || !gradient || dim == 0) {
		return false;
	}
	for (size_t i = 0; i < dim; i++) {
		gradient[i] = (2*(prediction[i] - target[i])) / (float)dim;
	}
	
	return true;
}


bool output_layer_gradients(const float *gradient, const float *hidden,
		float *dW_out, float *db_out, size_t grad_dim, size_t neuron_dim)
{
	/* How sensitive is the loss to each weight nad bias which produce y[i]? 
	 * dL/dW = dL/dy * dy/dW*/

	if (!gradient || !hidden || !dW_out || !db_out || 
			grad_dim == 0 || neuron_dim == 0) return false;

	for (size_t i = 0; i < grad_dim; i++) {
		db_out[i] = gradient[i];
		for (size_t j = 0; j < neuron_dim; j++) {
			dW_out[i * neuron_dim + j] = gradient[i] * hidden[j];		
		}
	}
	return true;

}

bool update_output_layer(const float *dW_out, const float *db_out, float *W_out, float *b_out,  size_t grad_dim, size_t neuron_dim, float learn_rate)
{
	/* apply one gradient descent step apply one gradient descent step */
	/* We overwrite the old W, b arrays with their updated value */

	if (!dW_out || !db_out || !W_out || !b_out || 
					grad_dim == 0 ||
							neuron_dim == 0) {
		return false;
	}
	
	// update
	for (size_t i = 0; i < grad_dim; i++) {
		b_out[i] -= learn_rate * db_out[i];

		for (size_t j=0; j < neuron_dim; j++){
			W_out[i*neuron_dim + j] -= learn_rate * dW_out[i*neuron_dim + j];
		}
	}
	return true;
}



int main(void)
{
    state z = {
        .x = {0.1f, 0.1f},
        .W = {1.0f, 0.0f, 0.0f, 1.0f},
        .b = {0.0f, 0.0f},
        .h = {0.0f, 0.0f}
    };
    state layers[NUM_LAYERS] = {z, z};

    /* Each output neuron has M weights and one bias. */
    float W_out[OUT_SIZE * M] = {10.0f, 1.0f, 0.0f, 10.0f};
    float b_out[OUT_SIZE] = {1.0f, 2.0f};
    const float target[OUT_SIZE] = {1.0f, 5.0f};
    const float learn_rate = 0.1f;

    float hidden[M];
    float y[OUT_SIZE];
    float loss;
    float gradient[OUT_SIZE];
    float dW_out[OUT_SIZE * M];
    float db_out[OUT_SIZE];

    /* Forward pass with the original weights and biases. */
    if (!run_forward_passes(layers, NUM_LAYERS, W_out, b_out, y, hidden)) {
        return 1;
    }
    if (!mean_square_error(y, target, OUT_SIZE, &loss)) {
        return 1;
    }

    printf("Loss before update: %.5f\n", loss);
    for (size_t i = 0; i < OUT_SIZE; i++) {
        for (size_t j = 0; j < M; j++) {
            printf("W_out[%zu,%zu] = %.3f  ", i, j, W_out[i * M + j]);
        }
        printf("b_out[%zu] = %.3f\n", i, b_out[i]);
    }

    /* Compute gradients and take one output-layer update step. */
    if (!loss_gradient(y, target, OUT_SIZE, gradient)) {
        return 1;
    }
    if (!output_layer_gradients(gradient, hidden, dW_out, db_out, OUT_SIZE, M)) {
        return 1;
    }
    if (!update_output_layer(dW_out, db_out, W_out, b_out, OUT_SIZE, M, learn_rate)) {
        return 1;
    }

    /* Run the same input again to measure the effect of the update. */
    if (!run_forward_passes(layers, NUM_LAYERS, W_out, b_out, y, hidden)) {
        return 1;
    }
    if (!mean_square_error(y, target, OUT_SIZE, &loss)) {
        return 1;
    }

    printf("\nLoss after update: %.5f\n", loss);
    for (size_t i = 0; i < OUT_SIZE; i++) {
        for (size_t j = 0; j < M; j++) {
            printf("W_out[%zu,%zu] = %.3f  ", i, j, W_out[i * M + j]);
        }
        printf("b_out[%zu] = %.3f  y[%zu] = %.4f\n", i, b_out[i], i, y[i]);
    }

    return 0;
}


