#include <stdio.h>
#include <math.h>
#include <stdbool.h>
#define N 2U
#define M 2U
#define OUT_SIZE 1U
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



bool run_forward_passes(state *z, size_t num_layers, const float *W_out, const float *b_out, float *y)
{
	// z->h before ReLU,
	// y is f(z->h) i.e. where f: ReLu
	
	if (!z) return false; 
	float hidden[M];	
	for (size_t i = 0; i < num_layers; i++){ 
		float *output = (i + 1 < num_layers) ? z[i + 1].x : hidden;
		if (!forward_pass(&z[i], output)) return false;
	}

	return true;
}




int main(void)
{
	
	state z = {
	.x = {0.1f, 0.1f},
	.W = {1.0f, 0.f, 0.f, 1.0f},
	.b = {0.0f, 0.0f},
	.h = {0.0f, 0.0f}
	};
	
	state layers[2] = {z, z};
	size_t k = sizeof(layers) / sizeof(layers[0]);

	float W_out[OUT_SIZE * M] = {1.0f, 1.0f};
	float b_out[OUT_SIZE] = {0.0f};
	float y[OUT_SIZE] = {0.f};


	run_forward_passes(layers, k, W_out, b_out, y); 
	printf("y is %f\n", y[1]);
	return 0;
}
