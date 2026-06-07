/**
 * @brief High-level API: Add two arrays (CPU pointers)
 * Handles all memory transfers and allocation internally
 * 
 * @param n Number of elements
 * @param x First array (CPU memory)
 * @param y Second/storage array (CPU memory, holds x + y)
 */
void add_arr(int n, float *x, float *y);

/**
 * @brief Low-level implementation API: Add two arrays
 * 
 * CPU version: Operates on CPU pointers directly
 * CUDA version: Operates on GPU pointers (caller must manage memory)
 * 
 * @param n Number of elements
 * @param x First array (CPU for CPU impl, GPU for CUDA impl)
 * @param y Second/storage array (CPU for CPU impl, GPU for CUDA impl)
 */
void add_arr_impl(int n, float *x, float *y);