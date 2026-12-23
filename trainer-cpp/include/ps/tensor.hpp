#pragma once

// Dense float tensor and the primitive kernels shared by the whole trainer.
// Storage is row-major: element (r, c) of a 2-D tensor is data[r * cols + c].

#include <vector>

namespace ps {

struct Tensor {
    std::vector<int> shape;  // e.g. {B, in}
    std::vector<float> data;  // row-major

    Tensor() = default;
    explicit Tensor(std::vector<int> shape, float fill = 0.f);

    int size() const;  // product of shape (0 when shape is empty)
    int rows() const;  // shape[0] (0 when empty)
    int cols() const;  // shape[1], or 1 for 1-D tensors

    float* ptr();
    const float* ptr() const;

    float& operator()(int r, int c);
    float operator()(int r, int c) const;

    void zero();
    void fill(float v);
};

// out[M, N] = a[M, K] * b[K, N] (out is resized when needed).
void matmul(const Tensor& a, const Tensor& b, Tensor& out);
// out += a * b (out must already have the result shape).
void matmul_accum(const Tensor& a, const Tensor& b, Tensor& out);
float dot_f32(const float* a, const float* b, int n);
void add_scaled(float* dst, const float* src, float s, int n);
// Softmax over every row of a 2-D tensor, in place.
void softmax_rows(Tensor& x);

}  // namespace ps
