#include "ops.h"
#include <cmath>
#include <cuda_runtime.h>
#include <iostream>
#include <vector>

namespace Ops {

#define BLOCK_SIZE 16

// --- Kernels ---

__global__ void matmul_kernel(const float *A, const float *B, float *C, int M,
                              int K, int N) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;

  if (row < M && col < N) {
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
      sum += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = sum;
  }
}

__global__ void matmul_batched_kernel(const float *A, const float *B, float *C,
                                      int M, int K, int N, int stride_A,
                                      int stride_B, int stride_C) {
  int batch = blockIdx.z;
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;

  if (row < M && col < N) {
    const float *A_ptr = A + batch * stride_A;
    const float *B_ptr = B + batch * stride_B;
    float *C_ptr = C + batch * stride_C;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
      sum += A_ptr[row * K + k] * B_ptr[k * N + col];
    }
    C_ptr[row * N + col] = sum;
  }
}

__global__ void add_kernel(const float *A, const float *B, float *C, int size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size)
    C[idx] = A[idx] + B[idx];
}

__global__ void add_bias_kernel(const float *A, const float *b, float *C,
                                int batch_size, int features) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int size = batch_size * features;
  if (idx < size) {
    int feature_idx = idx % features;
    C[idx] = A[idx] + b[feature_idx];
  }
}

__global__ void sub_kernel(const float *A, const float *B, float *C, int size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size)
    C[idx] = A[idx] - B[idx];
}

__global__ void mul_kernel(const float *A, const float *B, float *C, int size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size)
    C[idx] = A[idx] * B[idx];
}

__global__ void mul_scalar_kernel(const float *A, float scalar, float *C,
                                  int size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size)
    C[idx] = A[idx] * scalar;
}

__global__ void transpose_kernel(const float *A, float *B, int M, int N) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;

  if (x < N && y < M) {
    B[x * M + y] = A[y * N + x];
  }
}

__global__ void permute_kernel(const float *A, float *B, int size, int rank,
                               const int *stride_A, const int *stride_B,
                               const int *dims) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size) {
    int temp = i;
    int offset_A = 0;
    for (int d = 0; d < rank; ++d) {
      int coord = temp / stride_B[d];
      temp %= stride_B[d];
      offset_A += coord * stride_A[dims[d]];
    }
    B[i] = A[offset_A];
  }
}

__global__ void triu_kernel(const float *A, float *B, int size, int M, int N,
                            int k) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size) {
    // Assuming last two dims are M x N
    // We need to map linear idx to (row, col) within the last two dims
    int in_batch_idx = idx % (M * N);
    int row = in_batch_idx / N;
    int col = in_batch_idx % N;

    if (col >= row + k) {
      B[idx] = A[idx];
    } else {
      B[idx] = 0.0f;
    }
  }
}

__global__ void masked_fill_kernel(float *A, const float *mask, float value,
                                   int size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size) {
    if (mask[idx] == 0.0f) { // Assuming mask 0 means "fill" based on usage
      A[idx] = value;
    }
  }
}

__global__ void embedding_kernel(const float *input, const float *weight,
                                 float *output, int num_indices, int embed_dim,
                                 int vocab_size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < num_indices) {
    int token_id = (int)input[idx];
    if (token_id >= 0 && token_id < vocab_size) {
      for (int i = 0; i < embed_dim; ++i) {
        output[idx * embed_dim + i] = weight[token_id * embed_dim + i];
      }
    }
  }
}

__global__ void embedding_backward_kernel(const float *input,
                                          const float *dvalues, float *dweight,
                                          int num_indices, int embed_dim) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < num_indices) {
    int token_id = (int)input[idx];
    for (int i = 0; i < embed_dim; ++i) {
      atomicAdd(&dweight[token_id * embed_dim + i],
                dvalues[idx * embed_dim + i]);
    }
  }
}

__global__ void layer_norm_kernel(const float *input, const float *gamma,
                                  const float *beta, float *output, int dim,
                                  int num_samples, float eps) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < num_samples) {
    const float *inp = input + idx * dim;
    float *out = output + idx * dim;

    float mean = 0.0f;
    for (int i = 0; i < dim; ++i)
      mean += inp[i];
    mean /= dim;

    float var = 0.0f;
    for (int i = 0; i < dim; ++i)
      var += (inp[i] - mean) * (inp[i] - mean);
    var /= dim;

    float std_dev = sqrtf(var + eps);

    for (int i = 0; i < dim; ++i) {
      out[i] = gamma[i] * (inp[i] - mean) / std_dev + beta[i];
    }
  }
}

__global__ void layer_norm_backward_kernel(const float *dvalues,
                                           const float *input,
                                           const float *gamma,
                                           const float *beta, float *dinput,
                                           float *dgamma, float *dbeta, int dim,
                                           int num_samples, float eps) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < num_samples) {
    const float *dval = dvalues + idx * dim;
    const float *inp = input + idx * dim;
    float *din = dinput + idx * dim;

    float mean = 0.0f;
    for (int i = 0; i < dim; ++i)
      mean += inp[i];
    mean /= dim;

    float var = 0.0f;
    for (int i = 0; i < dim; ++i)
      var += (inp[i] - mean) * (inp[i] - mean);
    var /= dim;

    float std_inv = 1.0f / sqrtf(var + eps);

    float dmean = 0.0f;
    float dvar = 0.0f;

    for (int i = 0; i < dim; ++i) {
      float x_hat = (inp[i] - mean) * std_inv;
      float dgam = dval[i] * x_hat;
      atomicAdd(&dgamma[i], dgam);
      atomicAdd(&dbeta[i], dval[i]);

      float dx_hat = dval[i] * gamma[i];
      dvar += dx_hat * (inp[i] - mean) * -0.5f * std_inv * std_inv * std_inv;
      dmean += dx_hat * -std_inv;
    }

    for (int i = 0; i < dim; ++i) {
      float dx_hat = dval[i] * gamma[i];
      din[i] =
          dx_hat * std_inv + dvar * 2.0f * (inp[i] - mean) / dim + dmean / dim;
    }
  }
}

__global__ void gelu_kernel(const float *input, float *output, int size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size) {
    float x = input[idx];
    output[idx] =
        0.5f * x *
        (1.0f + tanhf(sqrtf(2.0f / M_PI) * (x + 0.044715f * x * x * x)));
  }
}

__global__ void gelu_backward_kernel(const float *input, const float *dvalues,
                                     float *dinputs, int size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size) {
    float x = input[idx];
    float cdf =
        0.5f * (1.0f + tanhf(sqrtf(2.0f / M_PI) * (x + 0.044715f * x * x * x)));
    float pdf = expf(-0.5f * x * x) / sqrtf(2.0f * M_PI); // Approx derivative
    // Exact derivative of GELU approx:
    // 0.5 * (1 + tanh(...)) + 0.5 * x * sech^2(...) * ...
    // Using a simpler approx for backward or exact? Let's use exact for the
    // approx formula.
    float k = sqrtf(2.0f / M_PI);
    float arg = k * (x + 0.044715f * x * x * x);
    float tanh_arg = tanhf(arg);
    float sech_sq = 1.0f - tanh_arg * tanh_arg;
    float d_arg = k * (1.0f + 3.0f * 0.044715f * x * x);
    float grad = 0.5f * (1.0f + tanh_arg) + 0.5f * x * sech_sq * d_arg;

    dinputs[idx] = dvalues[idx] * grad;
  }
}

__global__ void relu_kernel(const float *input, float *output, int size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size) {
    output[idx] = fmaxf(0.0f, input[idx]);
  }
}

__global__ void relu_backward_kernel(const float *input, const float *dvalues,
                                     float *dinputs, int size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size) {
    dinputs[idx] = (input[idx] > 0) ? dvalues[idx] : 0.0f;
  }
}

__global__ void softmax_kernel_simple(const float *input, float *output,
                                      int classes, int batch_size) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < batch_size) {
    float max_val = -1e9f;
    for (int j = 0; j < classes; ++j) {
      max_val = fmaxf(max_val, input[row * classes + j]);
    }

    float sum_exp = 0.0f;
    for (int j = 0; j < classes; ++j) {
      sum_exp += expf(input[row * classes + j] - max_val);
    }

    for (int j = 0; j < classes; ++j) {
      output[row * classes + j] =
          expf(input[row * classes + j] - max_val) / sum_exp;
    }
  }
}

__global__ void softmax_cross_entropy_backward_kernel(const float *y_pred,
                                                      const float *y_true,
                                                      float *dinputs,
                                                      int classes,
                                                      int batch_size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total_elements = batch_size * classes;

  if (idx < total_elements) {
    int row = idx / classes;
    int col = idx % classes;
    int true_class = (int)y_true[row];

    float grad = y_pred[idx];
    if (col == true_class) {
      grad -= 1.0f;
    }
    dinputs[idx] = grad / batch_size;
  }
}

// --- Host Wrappers ---

void permute_cuda(const Tensor &A, const std::vector<int> &dims, Tensor &B) {
  int rank = A.shape.size();
  int size = A.size;

  // Calculate strides
  std::vector<int> stride_A(rank);
  stride_A[rank - 1] = 1;
  for (int i = rank - 2; i >= 0; --i)
    stride_A[i] = stride_A[i + 1] * A.shape[i + 1];

  std::vector<int> stride_B(rank);
  stride_B[rank - 1] = 1;
  for (int i = rank - 2; i >= 0; --i)
    stride_B[i] = stride_B[i + 1] * B.shape[i + 1];

  // Copy metadata to device
  int *d_stride_A;
  int *d_stride_B;
  int *d_dims;
  cudaMalloc(&d_stride_A, rank * sizeof(int));
  cudaMalloc(&d_stride_B, rank * sizeof(int));
  cudaMalloc(&d_dims, rank * sizeof(int));

  cudaMemcpy(d_stride_A, stride_A.data(), rank * sizeof(int),
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_stride_B, stride_B.data(), rank * sizeof(int),
             cudaMemcpyHostToDevice);
  cudaMemcpy(d_dims, dims.data(), rank * sizeof(int), cudaMemcpyHostToDevice);

  int threads = 256;
  int blocks = (size + threads - 1) / threads;
  permute_kernel<<<blocks, threads>>>(A.data, B.data, size, rank, d_stride_A,
                                      d_stride_B, d_dims);
  cudaDeviceSynchronize();

  cudaFree(d_stride_A);
  cudaFree(d_stride_B);
  cudaFree(d_dims);
}

void matmul_cuda(const Tensor &A, const Tensor &B, Tensor &C) {
  // Check if batched
  int rank = A.shape.size();
  if (rank > 2) {
    // Batched
    int M = A.shape[rank - 2];
    int K = A.shape[rank - 1];
    int N = B.shape[rank - 1];

    int batch_size = 1;
    for (int i = 0; i < rank - 2; ++i)
      batch_size *= A.shape[i];

    int stride_A = M * K;
    int stride_B = K * N;
    int stride_C = M * N;

    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid((N + BLOCK_SIZE - 1) / BLOCK_SIZE,
              (M + BLOCK_SIZE - 1) / BLOCK_SIZE, batch_size);

    matmul_batched_kernel<<<grid, block>>>(A.data, B.data, C.data, M, K, N,
                                           stride_A, stride_B, stride_C);
  } else {
    // Standard 2D
    int M = A.shape[0];
    int K = A.shape[1];
    int N = B.shape[1];

    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid((N + BLOCK_SIZE - 1) / BLOCK_SIZE,
              (M + BLOCK_SIZE - 1) / BLOCK_SIZE);
    matmul_kernel<<<grid, block>>>(A.data, B.data, C.data, M, K, N);
  }
  cudaDeviceSynchronize();
}

void triu_cuda(const Tensor &A, Tensor &B, int k) {
  int rank = A.shape.size();
  int N = A.shape[rank - 1];
  int M = A.shape[rank - 2];

  int threads = 256;
  int blocks = (A.size + threads - 1) / threads;
  triu_kernel<<<blocks, threads>>>(A.data, B.data, A.size, M, N, k);
  cudaDeviceSynchronize();
}

void masked_fill_cuda(Tensor &A, const Tensor &mask, float value) {
  int threads = 256;
  int blocks = (A.size + threads - 1) / threads;
  masked_fill_kernel<<<blocks, threads>>>(A.data, mask.data, value, A.size);
  cudaDeviceSynchronize();
}

void embedding_cuda(const Tensor &input, const Tensor &weight, Tensor &output) {
  int vocab_size = weight.shape[0];
  int embed_dim = weight.shape[1];
  int num_indices = input.size;

  int threads = 256;
  int blocks = (num_indices + threads - 1) / threads;
  embedding_kernel<<<blocks, threads>>>(input.data, weight.data, output.data,
                                        num_indices, embed_dim, vocab_size);
  cudaDeviceSynchronize();
}

void embedding_backward_cuda(const Tensor &input, const Tensor &dvalues,
                             Tensor &dweight) {
  int embed_dim = dweight.shape[1];
  int num_indices = input.size;

  // Zero out dweight first
  cudaMemset(dweight.data, 0, dweight.size * sizeof(float));

  int threads = 256;
  int blocks = (num_indices + threads - 1) / threads;
  embedding_backward_kernel<<<blocks, threads>>>(
      input.data, dvalues.data, dweight.data, num_indices, embed_dim);
  cudaDeviceSynchronize();
}

void layer_norm_cuda(const Tensor &input, const Tensor &gamma,
                     const Tensor &beta, Tensor &output, float eps) {
  int dim = input.shape.back();
  int num_samples = input.size / dim;

  int threads = 256;
  int blocks = (num_samples + threads - 1) / threads;
  layer_norm_kernel<<<blocks, threads>>>(input.data, gamma.data, beta.data,
                                         output.data, dim, num_samples, eps);
  cudaDeviceSynchronize();
}

void layer_norm_backward_cuda(const Tensor &dvalues, const Tensor &input,
                              const Tensor &gamma, const Tensor &beta,
                              Tensor &dinput, Tensor &dgamma, Tensor &dbeta,
                              float eps) {
  int dim = input.shape.back();
  int num_samples = input.size / dim;

  // Zero out dgamma/dbeta
  cudaMemset(dgamma.data, 0, dgamma.size * sizeof(float));
  cudaMemset(dbeta.data, 0, dbeta.size * sizeof(float));

  int threads = 256;
  int blocks = (num_samples + threads - 1) / threads;
  layer_norm_backward_kernel<<<blocks, threads>>>(
      dvalues.data, input.data, gamma.data, beta.data, dinput.data, dgamma.data,
      dbeta.data, dim, num_samples, eps);
  cudaDeviceSynchronize();
}

void gelu_cuda(const Tensor &input, Tensor &output) {
  int threads = 256;
  int blocks = (input.size + threads - 1) / threads;
  gelu_kernel<<<blocks, threads>>>(input.data, output.data, input.size);
  cudaDeviceSynchronize();
}

void gelu_backward_cuda(const Tensor &input, const Tensor &dvalues,
                        Tensor &dinputs) {
  int threads = 256;
  int blocks = (input.size + threads - 1) / threads;
  gelu_backward_kernel<<<blocks, threads>>>(input.data, dvalues.data,
                                            dinputs.data, input.size);
  cudaDeviceSynchronize();
}

void add_cuda(const Tensor &A, const Tensor &B, Tensor &C) {
  int threads = 256;
  int blocks = (A.size + threads - 1) / threads;
  add_kernel<<<blocks, threads>>>(A.data, B.data, C.data, A.size);
  cudaDeviceSynchronize();
}

void add_bias_cuda(const Tensor &A, const Tensor &b, Tensor &C) {
  int threads = 256;
  int blocks = (A.size + threads - 1) / threads;
  add_bias_kernel<<<blocks, threads>>>(A.data, b.data, C.data, A.shape[0],
                                       A.shape[1]);
  cudaDeviceSynchronize();
}

void sub_cuda(const Tensor &A, const Tensor &B, Tensor &C) {
  int threads = 256;
  int blocks = (A.size + threads - 1) / threads;
  sub_kernel<<<blocks, threads>>>(A.data, B.data, C.data, A.size);
  cudaDeviceSynchronize();
}

void mul_cuda(const Tensor &A, const Tensor &B, Tensor &C) {
  int threads = 256;
  int blocks = (A.size + threads - 1) / threads;
  mul_kernel<<<blocks, threads>>>(A.data, B.data, C.data, A.size);
  cudaDeviceSynchronize();
}

void mul_scalar_cuda(const Tensor &A, float scalar, Tensor &C) {
  int threads = 256;
  int blocks = (A.size + threads - 1) / threads;
  mul_scalar_kernel<<<blocks, threads>>>(A.data, scalar, C.data, A.size);
  cudaDeviceSynchronize();
}

void transpose_cuda(const Tensor &A, Tensor &B) {
  int M = A.shape[0];
  int N = A.shape[1];
  dim3 block(BLOCK_SIZE, BLOCK_SIZE);
  dim3 grid((N + BLOCK_SIZE - 1) / BLOCK_SIZE,
            (M + BLOCK_SIZE - 1) / BLOCK_SIZE);
  transpose_kernel<<<grid, block>>>(A.data, B.data, M, N);
  cudaDeviceSynchronize();
}

void relu_cuda(const Tensor &input, Tensor &output) {
  int threads = 256;
  int blocks = (input.size + threads - 1) / threads;
  relu_kernel<<<blocks, threads>>>(input.data, output.data, input.size);
  cudaDeviceSynchronize();
}

void relu_backward_cuda(const Tensor &input, const Tensor &dvalues,
                        Tensor &dinputs) {
  int threads = 256;
  int blocks = (input.size + threads - 1) / threads;
  relu_backward_kernel<<<blocks, threads>>>(input.data, dvalues.data,
                                            dinputs.data, input.size);
  cudaDeviceSynchronize();
}

void softmax_cuda(const Tensor &input, Tensor &output) {
  int batch_size = input.shape[0];
  int classes = input.shape[1];
  int threads = 256;
  int blocks = (batch_size + threads - 1) / threads;
  softmax_kernel_simple<<<blocks, threads>>>(input.data, output.data, classes,
                                             batch_size);
  cudaDeviceSynchronize();
}

float cross_entropy_loss_cuda(const Tensor &y_pred, const Tensor &y_true) {
  // Calculate on CPU for simplicity (copying small data back is fine for loss
  // scalar) Or implement reduction kernel. For this project, let's copy to CPU
  // to reuse the logic, as it's just one scalar calculation per epoch usually,
  // but wait, we need it for every batch.
  // Copying the whole batch predictions to CPU is slow.
  // Let's implement a simple kernel to compute loss per sample, then reduce on
  // CPU? Or just copy everything to CPU. Given the constraints, copying to CPU
  // is the safest "correct" implementation without complex reduction kernels.

  Tensor y_pred_cpu(y_pred); // Copy to CPU
  Tensor y_true_cpu(y_true); // Copy to CPU
  y_pred_cpu.to(Device::CPU);
  y_true_cpu.to(Device::CPU);

  return Ops::cross_entropy_loss(y_pred_cpu, y_true_cpu);
}

void softmax_cross_entropy_backward_cuda(const Tensor &y_pred,
                                         const Tensor &y_true,
                                         Tensor &dinputs) {
  int batch_size = y_pred.shape[0];
  int classes = y_pred.shape[1];
  int threads = 256;
  int blocks = (y_pred.size + threads - 1) / threads;
  softmax_cross_entropy_backward_kernel<<<blocks, threads>>>(
      y_pred.data, y_true.data, dinputs.data, classes, batch_size);
  cudaDeviceSynchronize();
}

std::vector<int> argmax_cuda(const Tensor &input, int axis) {
  // Copy to CPU
  Tensor cpu_input(input);
  cpu_input.to(Device::CPU);
  return Ops::argmax(cpu_input, axis);
}

} // namespace Ops
