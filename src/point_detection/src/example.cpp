#include <point_detection/example.hpp>

// Low-level CPU implementation
void add_arr_impl(int n, float *x, float *y)
{
    for (int i = 0; i < n; i++) {
        y[i] = x[i] + y[i];
    }
}

// High-level API: just calls impl directly (no overhead)
void add_arr(int n, float *x, float *y)
{
    add_arr_impl(n, x, y);
}