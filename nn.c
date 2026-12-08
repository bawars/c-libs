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



bool run_forward_passes(state *z, size_t num_layers, float *y)
{
	// z->h before ReLU,
	// y is f(z->h) i.e. where f: ReLu
	
	if (!z) return false; 
	
	size_t n = sizeof(z->h)/sizeof(z->h[0]);

	state h[num_layers + 1];
	for (size_t i = 0; i < num_layers; i++){
		forward_pass(z,h[i].x);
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
	
	return 0;
}
