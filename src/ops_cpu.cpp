#include "ops.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif

namespace Ops {

// Helper to check shapes
void check_device(const Tensor &A, const Tensor &B) {
  if (A.device != B.device)
    throw std::runtime_error("Device mismatch");
}

void matmul_cpu(const Tensor &A, const Tensor &B, Tensor &C) {
  // A: [M, K], B: [K, N], C: [M, N]
  int M = A.shape[0];
  int K = A.shape[1];
  int N = B.shape[1];

  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      float sum = 0.0f;
      for (int k = 0; k < K; ++k) {
        sum += A.data[m * K + k] * B.data[k * N + n];
      }
      C.data[m * N + n] = sum;
    }
  }
}

void add_cpu(const Tensor &A, const Tensor &B, Tensor &C) {
  for (int i = 0; i < A.size; ++i)
    C.data[i] = A.data[i] + B.data[i];
}

void add_bias_cpu(const Tensor &A, const Tensor &b, Tensor &C) {
  // A: [Batch, Features], b: [Features]
  int batch_size = A.shape[0];
  int features = A.shape[1];
  for (int i = 0; i < batch_size; ++i) {
    for (int j = 0; j < features; ++j) {
      C.data[i * features + j] = A.data[i * features + j] + b.data[j];
    }
  }
}

void sub_cpu(const Tensor &A, const Tensor &B, Tensor &C) {
  for (int i = 0; i < A.size; ++i)
    C.data[i] = A.data[i] - B.data[i];
}

void mul_cpu(const Tensor &A, const Tensor &B, Tensor &C) {
  for (int i = 0; i < A.size; ++i)
    C.data[i] = A.data[i] * B.data[i];
}

void mul_scalar_cpu(const Tensor &A, float scalar, Tensor &C) {
  for (int i = 0; i < A.size; ++i)
    C.data[i] = A.data[i] * scalar;
}

void transpose_cpu(const Tensor &A, Tensor &B) {
  // A: [M, N] -> B: [N, M]
  int M = A.shape[0];
  int N = A.shape[1];
  for (int i = 0; i < M; ++i) {
    for (int j = 0; j < N; ++j) {
      B.data[j * M + i] = A.data[i * N + j];
    }
  }
}

void relu_cpu(const Tensor &input, Tensor &output) {
  for (int i = 0; i < input.size; ++i) {
    output.data[i] = std::max(0.0f, input.data[i]);
  }
}

void relu_backward_cpu(const Tensor &input, const Tensor &dvalues,
                       Tensor &dinputs) {
  for (int i = 0; i < input.size; ++i) {
    dinputs.data[i] = (input.data[i] > 0) ? dvalues.data[i] : 0.0f;
  }
}

void softmax_cpu(const Tensor &input, Tensor &output) {
  // Input: [Batch, Classes]
  int batch_size = input.shape[0];
  int classes = input.shape[1];

  for (int i = 0; i < batch_size; ++i) {
    float max_val = -1e9;
    for (int j = 0; j < classes; ++j) {
      max_val = std::max(max_val, input.data[i * classes + j]);
    }

    float sum_exp = 0.0f;
    for (int j = 0; j < classes; ++j) {
      float exp_val = std::exp(input.data[i * classes + j] - max_val);
      output.data[i * classes + j] = exp_val;
      sum_exp += exp_val;
    }

    for (int j = 0; j < classes; ++j) {
      output.data[i * classes + j] /= sum_exp;
    }
  }
}

float cross_entropy_loss_cpu(const Tensor &y_pred, const Tensor &y_true) {
  // y_pred: [Batch, Classes], y_true: [Batch] (indices)
  int batch_size = y_pred.shape[0];
  int classes = y_pred.shape[1];
  float total_loss = 0.0f;

  for (int i = 0; i < batch_size; ++i) {
    int true_class = static_cast<int>(y_true.data[i]);
    float conf = y_pred.data[i * classes + true_class];
    conf = std::max(1e-7f, std::min(1.0f - 1e-7f, conf)); // Clip
    total_loss += -std::log(conf);
  }
  return total_loss / batch_size; // Mean loss
}

void softmax_cross_entropy_backward_cpu(const Tensor &y_pred,
                                        const Tensor &y_true, Tensor &dinputs) {
  // y_pred: [Batch, Classes] (Softmax output)
  // y_true: [Batch] (indices)
  int batch_size = y_pred.shape[0];
  int classes = y_pred.shape[1];

  for (int i = 0; i < batch_size; ++i) {
    int true_class = static_cast<int>(y_true.data[i]);
    for (int j = 0; j < classes; ++j) {
      float grad = y_pred.data[i * classes + j];
      if (j == true_class) {
        grad -= 1.0f;
      }
      dinputs.data[i * classes + j] = grad / batch_size;
    }
  }
}

std::vector<int> argmax_cpu(const Tensor &input, int axis) {
  int batch_size = input.shape[0];
  int classes = input.shape[1];
  std::vector<int> result(batch_size);

  for (int i = 0; i < batch_size; ++i) {
    float max_val = -1e9;
    int max_idx = 0;
    for (int j = 0; j < classes; ++j) {
      if (input.data[i * classes + j] > max_val) {
        max_val = input.data[i * classes + j];
        max_idx = j;
      }
    }
    result[i] = max_idx;
  }
  return result;
}

// --- New CPU Implementations ---

void permute_cpu(const Tensor &A, const std::vector<int> &dims, Tensor &B) {
  // General n-dim permute
  // This is a naive implementation.
  int rank = A.shape.size();
  int size = A.size;

  // Calculate strides for A
  std::vector<int> stride_A(rank);
  stride_A[rank - 1] = 1;
  for (int i = rank - 2; i >= 0; --i) {
    stride_A[i] = stride_A[i + 1] * A.shape[i + 1];
  }

  // Calculate strides for B
  std::vector<int> stride_B(rank);
  stride_B[rank - 1] = 1;
  for (int i = rank - 2; i >= 0; --i) {
    stride_B[i] = stride_B[i + 1] * B.shape[i + 1];
  }

  for (int i = 0; i < size; ++i) {
    // Convert linear index 'i' in B to multi-dim index
    int temp = i;
    std::vector<int> coords_B(rank);
    for (int d = 0; d < rank; ++d) {
      coords_B[d] = temp / stride_B[d];
      temp %= stride_B[d];
    }

    // Map to coords in A using 'dims'
    // dims[j] tells which dimension of A corresponds to dimension j of B
    // So coords_A[dims[j]] = coords_B[j]
    // Wait, standard permute semantics: B[i, j, k] = A[perm[i], perm[j],
    // perm[k]]? No, B.shape[i] = A.shape[dims[i]]. And B[d0, d1, ...] =
    // A[mapped_d0, mapped_d1, ...] where mapped_d_k comes from the dimension
    // dims[k] of A. So if dims = {1, 0}, B[x, y] = A[y, x]. coords_A[dims[d]] =
    // coords_B[d]

    int offset_A = 0;
    for (int d = 0; d < rank; ++d) {
      offset_A += coords_B[d] * stride_A[dims[d]];
    }

    B.data[i] = A.data[offset_A];
  }
}

void reshape_cpu(const Tensor &A, const std::vector<int> &new_shape,
                 Tensor &B) {
  // Just copy data, B should already have correct shape from constructor or
  // resize But here we assume B is already allocated with correct size.
  // Actually, reshape usually returns a new view or copy.
  // Our API: reshape(A, shape, B). B is output.
  if (A.size != B.size) {
    throw std::runtime_error("Reshape size mismatch");
  }
  std::memcpy(B.data, A.data, A.size * sizeof(float));
}

void matmul_batched_cpu(const Tensor &A, const Tensor &B, Tensor &C) {
  // Supports 2D, 3D, 4D matmul with broadcasting on batch dims
  // A: [..., M, K], B: [..., K, N] -> C: [..., M, N]

  int rank = A.shape.size();
  // Assume last 2 dims are matrices
  int M = A.shape[rank - 2];
  int K = A.shape[rank - 1];
  int N = B.shape.back(); // B is [..., K, N] or [K, N]

  // Calculate batch size (product of all dims except last 2)
  int batch_size = 1;
  for (int i = 0; i < rank - 2; ++i)
    batch_size *= A.shape[i];

  int stride_A = M * K;
  int stride_B = K * N;
  int stride_C = M * N;

  // Handle broadcasting if B is 2D but A is > 2D
  if (B.shape.size() == 2 && rank > 2) {
    stride_B = 0; // Reuse B for all batches
  }

  for (int b = 0; b < batch_size; ++b) {
    float *a_ptr = A.data + b * stride_A;
    float *b_ptr = B.data + b * stride_B;
    float *c_ptr = C.data + b * stride_C;

    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
          sum += a_ptr[m * K + k] * b_ptr[k * N + n];
        }
        c_ptr[m * N + n] = sum;
      }
    }
  }
}

void triu_cpu(const Tensor &A, Tensor &B, int k) {
  // A is likely square matrix or batch of them.
  // We assume A is [..., N, N]
  int rank = A.shape.size();
  int N = A.shape[rank - 1];
  int M = A.shape[rank - 2];
  int batch = A.size / (M * N);

  for (int i = 0; i < A.size; ++i) {
    // recover row, col
    int idx_in_matrix = i % (M * N);
    int r = idx_in_matrix / N;
    int c = idx_in_matrix % N;

    if (c >= r + k) {
      B.data[i] = A.data[i]; // Keep
    } else {
      B.data[i] = 0.0f; // Zero out
    }
  }
}

void masked_fill_cpu(Tensor &A, const Tensor &mask, float value) {
  for (int i = 0; i < A.size; ++i) {
    if (mask.data[i] != 0.0f) { // Assuming mask is 1.0 for true
      A.data[i] = value;
    }
  }
}

void embedding_cpu(const Tensor &input, const Tensor &weight, Tensor &output) {
  // input: [Batch, SeqLen] (indices)
  // weight: [Vocab, EmbedDim]
  // output: [Batch, SeqLen, EmbedDim]

  int vocab_size = weight.shape[0];
  int embed_dim = weight.shape[1];
  int num_indices = input.size;

  for (int i = 0; i < num_indices; ++i) {
    int idx = static_cast<int>(input.data[i]);
    if (idx < 0 || idx >= vocab_size) {
      // Handle error or ignore
      continue;
    }
    // Copy embedding vector
    const float *src = weight.data + idx * embed_dim;
    float *dst = output.data + i * embed_dim;
    std::memcpy(dst, src, embed_dim * sizeof(float));
  }
}

void embedding_backward_cpu(const Tensor &input, const Tensor &dvalues,
                            Tensor &dweight) {
  // dvalues: [Batch, SeqLen, EmbedDim]
  // input: [Batch, SeqLen]
  // dweight: [Vocab, EmbedDim]

  int embed_dim = dweight.shape[1];
  int num_indices = input.size;

  // Initialize dweight to 0 (assumed done by caller or we do it here)
  // dweight.fill(0.0f); // Caller should ensure this if accumulating

  for (int i = 0; i < num_indices; ++i) {
    int idx = static_cast<int>(input.data[i]);
    const float *grad = dvalues.data + i * embed_dim;
    float *dw = dweight.data + idx * embed_dim;

    for (int j = 0; j < embed_dim; ++j) {
      dw[j] += grad[j];
    }
  }
}

void layer_norm_cpu(const Tensor &input, const Tensor &gamma,
                    const Tensor &beta, Tensor &output, float eps) {
  // input: [..., Dim]
  // gamma, beta: [Dim]
  int dim = input.shape.back();
  int num_samples = input.size / dim;

  for (int i = 0; i < num_samples; ++i) {
    float *inp = input.data + i * dim;
    float *out = output.data + i * dim;

    // Mean
    float mean = 0.0f;
    for (int j = 0; j < dim; ++j)
      mean += inp[j];
    mean /= dim;

    // Variance
    float var = 0.0f;
    for (int j = 0; j < dim; ++j)
      var += (inp[j] - mean) * (inp[j] - mean);
    var /= dim;

    float std_dev = std::sqrt(var + eps);

    // Normalize and Scale/Shift
    for (int j = 0; j < dim; ++j) {
      float normalized = (inp[j] - mean) / std_dev;
      out[j] = normalized * gamma.data[j] + beta.data[j];
    }
  }
}

void layer_norm_backward_cpu(const Tensor &dvalues, const Tensor &input,
                             const Tensor &gamma, const Tensor &beta,
                             Tensor &dinput, Tensor &dgamma, Tensor &dbeta,
                             float eps) {
  int dim = input.shape.back();
  int num_samples = input.size / dim;

  for (int i = 0; i < num_samples; ++i) {
    const float *dvar = dvalues.data + i * dim;
    const float *inp = input.data + i * dim;
    float *din = dinput.data + i * dim;

    // Recompute mean/std
    float mean = 0.0f;
    for (int j = 0; j < dim; ++j)
      mean += inp[j];
    mean /= dim;

    float var = 0.0f;
    for (int j = 0; j < dim; ++j)
      var += (inp[j] - mean) * (inp[j] - mean);
    var /= dim;
    float std_inv = 1.0f / std::sqrt(var + eps);

    float dmean = 0.0f;
    float dstd_inv = 0.0f;

    for (int j = 0; j < dim; ++j) {
      float norm = (inp[j] - mean) * std_inv;

      // Gradients for gamma/beta
      dgamma.data[j] += dvar[j] * norm;
      dbeta.data[j] += dvar[j];

      float dnorm = dvar[j] * gamma.data[j];
      din[j] = dnorm * std_inv; // Part 1

      dstd_inv += dnorm * (inp[j] - mean);
      dmean -= dnorm * std_inv;
    }

    float dvar_val = dstd_inv * -0.5f * std::pow(std_inv, 3); // dL/dVar

    for (int j = 0; j < dim; ++j) {
      float dval_dvar = 2.0f * (inp[j] - mean) / dim;
      din[j] += dvar_val * dval_dvar;
      dmean -= dvar_val * dval_dvar;
    }

    for (int j = 0; j < dim; ++j) {
      din[j] += dmean / dim;
    }
  }
}

void gelu_cpu(const Tensor &input, Tensor &output) {
  for (int i = 0; i < input.size; ++i) {
    float x = input.data[i];
    // Approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    const float c1 = 0.7978845608f; // sqrt(2/pi)
    const float c2 = 0.044715f;
    float tanh_val = std::tanh(c1 * (x + c2 * x * x * x));
    output.data[i] = 0.5f * x * (1.0f + tanh_val);
  }
}

void gelu_backward_cpu(const Tensor &input, const Tensor &dvalues,
                       Tensor &dinputs) {
  for (int i = 0; i < input.size; ++i) {
    float x = input.data[i];
    float dy = dvalues.data[i];

    const float c1 = 0.7978845608f;
    const float c2 = 0.044715f;
    float x3 = x * x * x;
    float inner = c1 * (x + c2 * x3);
    float tanh_val = std::tanh(inner);
    float sech2 = 1.0f - tanh_val * tanh_val;

    float dx = 0.5f * (1.0f + tanh_val) +
               0.5f * x * sech2 * c1 * (1.0f + 3.0f * c2 * x * x);
    dinputs.data[i] = dy * dx;
  }
}

// Dispatcher declarations (CUDA versions)
extern void matmul_cuda(const Tensor &A, const Tensor &B, Tensor &C);
extern void add_cuda(const Tensor &A, const Tensor &B, Tensor &C);
extern void add_bias_cuda(const Tensor &A, const Tensor &b, Tensor &C);
extern void sub_cuda(const Tensor &A, const Tensor &B, Tensor &C);
extern void mul_cuda(const Tensor &A, const Tensor &B, Tensor &C);
extern void mul_scalar_cuda(const Tensor &A, float scalar, Tensor &C);
extern void transpose_cuda(const Tensor &A, Tensor &B);
extern void permute_cuda(const Tensor &A, const std::vector<int> &dims,
                         Tensor &B);
extern void triu_cuda(const Tensor &A, Tensor &B, int k);
extern void masked_fill_cuda(Tensor &A, const Tensor &mask, float value);
extern void embedding_cuda(const Tensor &input, const Tensor &weight,
                           Tensor &output);
extern void embedding_backward_cuda(const Tensor &input, const Tensor &dvalues,
                                    Tensor &dweight);
extern void layer_norm_cuda(const Tensor &input, const Tensor &gamma,
                            const Tensor &beta, Tensor &output, float eps);
extern void layer_norm_backward_cuda(const Tensor &dvalues, const Tensor &input,
                                     const Tensor &gamma, const Tensor &beta,
                                     Tensor &dinput, Tensor &dgamma,
                                     Tensor &dbeta, float eps);
extern void gelu_cuda(const Tensor &input, Tensor &output);
extern void gelu_backward_cuda(const Tensor &input, const Tensor &dvalues,
                               Tensor &dinputs);

extern void relu_cuda(const Tensor &input, Tensor &output);
extern void relu_backward_cuda(const Tensor &input, const Tensor &dvalues,
                               Tensor &dinputs);
extern void softmax_cuda(const Tensor &input, Tensor &output);
extern float cross_entropy_loss_cuda(const Tensor &y_pred,
                                     const Tensor &y_true);
extern void softmax_cross_entropy_backward_cuda(const Tensor &y_pred,
                                                const Tensor &y_true,
                                                Tensor &dinputs);
extern std::vector<int> argmax_cuda(const Tensor &input, int axis);

// Main Dispatchers
void matmul(const Tensor &A, const Tensor &B, Tensor &C) {
  if (A.device == Device::CPU)
    matmul_batched_cpu(A, B, C); // Use batched version for all
  else
    matmul_cuda(A, B, C);
}
void add(const Tensor &A, const Tensor &B, Tensor &C) {
  if (A.device == Device::CPU)
    add_cpu(A, B, C);
  else
    add_cuda(A, B, C);
}
void add_bias(const Tensor &A, const Tensor &b, Tensor &C) {
  if (A.device == Device::CPU)
    add_bias_cpu(A, b, C);
  else
    add_bias_cuda(A, b, C);
}
void sub(const Tensor &A, const Tensor &B, Tensor &C) {
  if (A.device == Device::CPU)
    sub_cpu(A, B, C);
  else
    sub_cuda(A, B, C);
}
void mul(const Tensor &A, const Tensor &B, Tensor &C) {
  if (A.device == Device::CPU)
    mul_cpu(A, B, C);
  else
    mul_cuda(A, B, C);
}
void mul_scalar(const Tensor &A, float scalar, Tensor &C) {
  if (A.device == Device::CPU)
    mul_scalar_cpu(A, scalar, C);
  else
    mul_scalar_cuda(A, scalar, C);
}
void transpose(const Tensor &A, Tensor &B) {
  if (A.device == Device::CPU)
    transpose_cpu(A, B);
  else
    transpose_cuda(A, B);
}

void permute(const Tensor &A, const std::vector<int> &dims, Tensor &B) {
  if (A.device == Device::CPU)
    permute_cpu(A, dims, B);
  else
    permute_cuda(A, dims, B);
}

void reshape(const Tensor &A, const std::vector<int> &new_shape, Tensor &B) {
  // Reshape is metadata only mostly, but we need to copy data to new tensor B
  // In our API, B is a separate tensor.
  // If B is on GPU, we need to copy on GPU.
  if (A.device == Device::CPU) {
    reshape_cpu(A, new_shape, B);
  } else {
    // For GPU, we can just do a device-to-device copy of flat data
    // We can reuse reshape_cpu logic if we just access raw pointers? No.
    // Just use cudaMemcpy
    if (A.size != B.size)
      throw std::runtime_error("Reshape size mismatch");
#ifdef USE_CUDA
    cudaMemcpy(B.data, A.data, A.size * sizeof(float),
               cudaMemcpyDeviceToDevice);
#else
    throw std::runtime_error("CUDA not enabled");
#endif
  }
}

void triu(const Tensor &A, Tensor &B, int k) {
  if (A.device == Device::CPU)
    triu_cpu(A, B, k);
  else
    triu_cuda(A, B, k);
}

void masked_fill(Tensor &A, const Tensor &mask, float value) {
  if (A.device == Device::CPU)
    masked_fill_cpu(A, mask, value);
  else
    masked_fill_cuda(A, mask, value);
}

void embedding(const Tensor &input, const Tensor &weight, Tensor &output) {
  if (input.device == Device::CPU)
    embedding_cpu(input, weight, output);
  else
    embedding_cuda(input, weight, output);
}

void embedding_backward(const Tensor &input, const Tensor &dvalues,
                        Tensor &dweight) {
  if (input.device == Device::CPU)
    embedding_backward_cpu(input, dvalues, dweight);
  else
    embedding_backward_cuda(input, dvalues, dweight);
}

void layer_norm(const Tensor &input, const Tensor &gamma, const Tensor &beta,
                Tensor &output, float eps) {
  if (input.device == Device::CPU)
    layer_norm_cpu(input, gamma, beta, output, eps);
  else
    layer_norm_cuda(input, gamma, beta, output, eps);
}

void layer_norm_backward(const Tensor &dvalues, const Tensor &input,
                         const Tensor &gamma, const Tensor &beta,
                         Tensor &dinput, Tensor &dgamma, Tensor &dbeta,
                         float eps) {
  if (input.device == Device::CPU)
    layer_norm_backward_cpu(dvalues, input, gamma, beta, dinput, dgamma, dbeta,
                            eps);
  else
    layer_norm_backward_cuda(dvalues, input, gamma, beta, dinput, dgamma, dbeta,
                             eps);
}

void gelu(const Tensor &input, Tensor &output) {
  if (input.device == Device::CPU)
    gelu_cpu(input, output);
  else
    gelu_cuda(input, output);
}

void gelu_backward(const Tensor &input, const Tensor &dvalues,
                   Tensor &dinputs) {
  if (input.device == Device::CPU)
    gelu_backward_cpu(input, dvalues, dinputs);
  else
    gelu_backward_cuda(input, dvalues, dinputs);
}

void relu(const Tensor &input, Tensor &output) {
  if (input.device == Device::CPU)
    relu_cpu(input, output);
  else
    relu_cuda(input, output);
}
void relu_backward(const Tensor &input, const Tensor &dvalues,
                   Tensor &dinputs) {
  if (input.device == Device::CPU)
    relu_backward_cpu(input, dvalues, dinputs);
  else
    relu_backward_cuda(input, dvalues, dinputs);
}
void softmax(const Tensor &input, Tensor &output) {
  if (input.device == Device::CPU)
    softmax_cpu(input, output);
  else
    softmax_cuda(input, output);
}
float cross_entropy_loss(const Tensor &y_pred, const Tensor &y_true) {
  if (y_pred.device == Device::CPU)
    return cross_entropy_loss_cpu(y_pred, y_true);
  else
    return cross_entropy_loss_cuda(y_pred, y_true);
}
void softmax_cross_entropy_backward(const Tensor &y_pred, const Tensor &y_true,
                                    Tensor &dinputs) {
  if (y_pred.device == Device::CPU)
    softmax_cross_entropy_backward_cpu(y_pred, y_true, dinputs);
  else
    softmax_cross_entropy_backward_cuda(y_pred, y_true, dinputs);
}
std::vector<int> argmax(const Tensor &input, int axis) {
  if (input.device == Device::CPU)
    return argmax_cpu(input, axis);
  else
    return argmax_cuda(input, axis);
}
} // namespace Ops
