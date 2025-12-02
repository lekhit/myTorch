#pragma once
#include "tensor.h"

namespace Ops {
// Matrix Multiplication: C = A * B (Supports broadcasting/batching)
void matmul(const Tensor &A, const Tensor &B, Tensor &C);

// Element-wise addition: C = A + B
void add(const Tensor &A, const Tensor &B, Tensor &C);

// Element-wise addition with broadcasting (vector bias): C = A + b
void add_bias(const Tensor &A, const Tensor &b, Tensor &C);

// Element-wise subtraction: C = A - B
void sub(const Tensor &A, const Tensor &B, Tensor &C);

// Element-wise multiplication: C = A * B
void mul(const Tensor &A, const Tensor &B, Tensor &C);

// Scalar multiplication: C = A * scalar
void mul_scalar(const Tensor &A, float scalar, Tensor &C);

// Transpose (2D only for now): B = A.T
void transpose(const Tensor &A, Tensor &B);

// Permute dimensions (for Multi-Head Attention)
// dims: vector of dimension indices in the new order
void permute(const Tensor &A, const std::vector<int> &dims, Tensor &B);

// Reshape/View
void reshape(const Tensor &A, const std::vector<int> &new_shape, Tensor &B);

// Batched Matrix Multiplication
void matmul(const Tensor &A, const Tensor &B, Tensor &C);

// Upper Triangular Mask (for Causal Attention)
// Sets elements below the diagonal to 0, others to 1 (or vice versa depending
// on implementation, usually we want a mask of 1s to keep) Here: Create a mask
// tensor where elements above k-th diagonal are 1, others 0. For causal masking
// in GPT: we usually want lower triangular to be 1 (visible), upper 0 (masked).
// Let's stick to PyTorch style: triu returns upper triangular part.
void triu(const Tensor &A, Tensor &B, int k = 0);

// Masked Fill: Replaces elements where mask is 1 (true) with value
void masked_fill(Tensor &A, const Tensor &mask, float value);

// Embedding Lookup
// input: indices (int), weight: embeddings (float)
void embedding(const Tensor &input, const Tensor &weight, Tensor &output);
void embedding_backward(const Tensor &input, const Tensor &dvalues,
                        Tensor &dweight);

// Layer Normalization
void layer_norm(const Tensor &input, const Tensor &gamma, const Tensor &beta,
                Tensor &output, float eps = 1e-5);
void layer_norm_backward(const Tensor &dvalues, const Tensor &input,
                         const Tensor &gamma, const Tensor &beta,
                         Tensor &dinput, Tensor &dgamma, Tensor &dbeta,
                         float eps = 1e-5);

// Activation: GELU
void gelu(const Tensor &input, Tensor &output);
void gelu_backward(const Tensor &input, const Tensor &dvalues, Tensor &dinputs);

// Activation: ReLU
void relu(const Tensor &input, Tensor &output);
void relu_backward(const Tensor &input, const Tensor &dvalues, Tensor &dinputs);

// Activation: Softmax (Stable)
void softmax(const Tensor &input, Tensor &output);

// Loss: Categorical Cross Entropy
// Returns a scalar loss (but stored in a 1-element Tensor or float)
float cross_entropy_loss(const Tensor &y_pred, const Tensor &y_true);

// Combined Softmax + Cross Entropy Backward
void softmax_cross_entropy_backward(const Tensor &y_pred, const Tensor &y_true,
                                    Tensor &dinputs);

// Argmax (for accuracy)
std::vector<int> argmax(const Tensor &input, int axis);
} // namespace Ops
