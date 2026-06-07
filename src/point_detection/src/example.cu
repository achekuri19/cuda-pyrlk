#include <cstdio>

#include <point_detection/example.hpp>

__global__
void add_kernel(const float* x, float* y, int n) {
  // Naive implementation: single thread processes all elements
  for (int i = 0; i < n; ++i) {
    y[i] = x[i] + y[i];
  }
}

// Low-level CUDA implementation: operates on GPU pointers only
void add_arr_impl(int n, float* d_x, float* d_y) {
  // Assumes d_x and d_y are already on GPU
  add_kernel<<<1, 1>>>(d_x, d_y, n);
  cudaDeviceSynchronize();
}

// High-level API: handles all memory management
void add_arr(int n, float* x, float* y) {
  float *d_x, *d_y;

  // Allocate GPU memory
  cudaMalloc(&d_x, n * sizeof(float));
  cudaMalloc(&d_y, n * sizeof(float));

  // Copy arrays x and y to the GPU
  cudaMemcpy(d_x, x, n * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_y, y, n * sizeof(float), cudaMemcpyHostToDevice);

  // Call the low-level implementation
  add_arr_impl(n, d_x, d_y);

  // Copy result array d_y back to CPU y
  cudaMemcpy(y, d_y, n * sizeof(float), cudaMemcpyDeviceToHost);

  // Free GPU memory
  cudaFree(d_x);
  cudaFree(d_y);
}