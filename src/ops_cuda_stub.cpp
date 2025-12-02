#include "ops.h"
#include <stdexcept>
#include <vector>

namespace Ops {

void matmul_cuda(const Tensor &A, const Tensor &B, Tensor &C) {
  throw std::runtime_error("CUDA not available");
}
void add_cuda(const Tensor &A, const Tensor &B, Tensor &C) {
  throw std::runtime_error("CUDA not available");
}
void add_bias_cuda(const Tensor &A, const Tensor &b, Tensor &C) {
  throw std::runtime_error("CUDA not available");
}
void sub_cuda(const Tensor &A, const Tensor &B, Tensor &C) {
  throw std::runtime_error("CUDA not available");
}
void mul_cuda(const Tensor &A, const Tensor &B, Tensor &C) {
  throw std::runtime_error("CUDA not available");
}
void mul_scalar_cuda(const Tensor &A, float scalar, Tensor &C) {
  throw std::runtime_error("CUDA not available");
}
void transpose_cuda(const Tensor &A, Tensor &B) {
  throw std::runtime_error("CUDA not available");
}
void permute_cuda(const Tensor &A, const std::vector<int> &dims, Tensor &B) {
  throw std::runtime_error("CUDA not available");
}
void triu_cuda(const Tensor &A, Tensor &B, int k) {
  throw std::runtime_error("CUDA not available");
}
void masked_fill_cuda(Tensor &A, const Tensor &mask, float value) {
  throw std::runtime_error("CUDA not available");
}
void embedding_cuda(const Tensor &input, const Tensor &weight, Tensor &output) {
  throw std::runtime_error("CUDA not available");
}
void embedding_backward_cuda(const Tensor &input, const Tensor &dvalues,
                             Tensor &dweight) {
  throw std::runtime_error("CUDA not available");
}
void layer_norm_cuda(const Tensor &input, const Tensor &gamma,
                     const Tensor &beta, Tensor &output, float eps) {
  throw std::runtime_error("CUDA not available");
}
void layer_norm_backward_cuda(const Tensor &dvalues, const Tensor &input,
                              const Tensor &gamma, const Tensor &beta,
                              Tensor &dinput, Tensor &dgamma, Tensor &dbeta,
                              float eps) {
  throw std::runtime_error("CUDA not available");
}
void gelu_cuda(const Tensor &input, Tensor &output) {
  throw std::runtime_error("CUDA not available");
}
void gelu_backward_cuda(const Tensor &input, const Tensor &dvalues,
                        Tensor &dinputs) {
  throw std::runtime_error("CUDA not available");
}
void relu_cuda(const Tensor &input, Tensor &output) {
  throw std::runtime_error("CUDA not available");
}
void relu_backward_cuda(const Tensor &input, const Tensor &dvalues,
                        Tensor &dinputs) {
  throw std::runtime_error("CUDA not available");
}
void softmax_cuda(const Tensor &input, Tensor &output) {
  throw std::runtime_error("CUDA not available");
}
float cross_entropy_loss_cuda(const Tensor &y_pred, const Tensor &y_true) {
  throw std::runtime_error("CUDA not available");
}
void softmax_cross_entropy_backward_cuda(const Tensor &y_pred,
                                         const Tensor &y_true,
                                         Tensor &dinputs) {
  throw std::runtime_error("CUDA not available");
}
std::vector<int> argmax_cuda(const Tensor &input, int axis) {
  throw std::runtime_error("CUDA not available");
}

} // namespace Ops
