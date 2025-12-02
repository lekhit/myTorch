#include "layers.h"
#include "ops.h"
#include <cmath>
#include <iostream>
#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif

// --- Layer_Dense ---

Layer_Dense::Layer_Dense(int n_inputs, int n_neurons, Device device) {
  weights = Tensor({n_inputs, n_neurons}, device);
  bias = Tensor({n_neurons}, device);

  // Initialize weights (randn * 0.01)
  weights.random(-0.1, 0.1);               // Simplified initialization
  Ops::mul_scalar(weights, 0.1f, weights); // Scale down

  bias.fill(0.0f);
}

void Layer_Dense::forward(const Tensor &input) {
  this->inputs = input; // Store for backward
  // output = input * weights + bias
  std::vector<int> out_shape = input.shape;
  out_shape.back() = weights.shape[1];
  Tensor dot_product(out_shape, input.device);
  Ops::matmul(input, weights, dot_product);

  output = Tensor(dot_product.shape, input.device);
  Ops::add_bias(dot_product, bias, output);
}

void Layer_Dense::backward(const Tensor &dvalues) {
  // dweights = inputs.T * dvalues
  // Handle n-dim inputs by flattening batch dims
  int input_dim = inputs.shape.back();
  int output_dim = dvalues.shape.back();
  int num_samples = inputs.size / input_dim;

  // Flatten inputs to [N, input_dim]
  Tensor inputs_flat({num_samples, input_dim}, inputs.device);
  Ops::reshape(inputs, {num_samples, input_dim}, inputs_flat);

  // Flatten dvalues to [N, output_dim]
  Tensor dvalues_flat({num_samples, output_dim}, dvalues.device);
  Ops::reshape(dvalues, {num_samples, output_dim}, dvalues_flat);

  Tensor inputs_T({input_dim, num_samples}, inputs.device);
  Ops::transpose(inputs_flat, inputs_T);

  dweights = Tensor({input_dim, output_dim}, inputs.device);
  Ops::matmul(inputs_T, dvalues_flat, dweights);

  // dbias = sum(dvalues, axis=0..rank-2)
  // Flattening to [N, output_dim] makes it sum over axis 0
  Tensor dvalues_cpu(dvalues_flat);
  dvalues_cpu.to(Device::CPU);
  dbias = Tensor(bias.shape, Device::CPU);
  dbias.fill(0.0f);

  for (int i = 0; i < num_samples; ++i) {
    for (int j = 0; j < output_dim; ++j) {
      dbias.data[j] += dvalues_cpu.data[i * output_dim + j];
    }
  }
  if (bias.device == Device::GPU)
    dbias.to(Device::GPU);

  // dinputs = dvalues * weights.T
  // dvalues is [..., output_dim], weights.T is [output_dim, input_dim]
  // Result is [..., input_dim]
  Tensor weights_T({weights.shape[1], weights.shape[0]}, weights.device);
  Ops::transpose(weights, weights_T);

  dinputs = Tensor(inputs.shape, inputs.device);
  Ops::matmul(dvalues, weights_T, dinputs);
}

// --- Layer_ReLU ---

void Layer_ReLU::forward(const Tensor &input) {
  this->inputs = input;
  output = Tensor(input.shape, input.device);
  Ops::relu(input, output);
}

void Layer_ReLU::backward(const Tensor &dvalues) {
  dinputs = Tensor(dvalues.shape, dvalues.device);
  Ops::relu_backward(inputs, dvalues, dinputs);
}

// --- Layer_Softmax ---

void Layer_Softmax::forward(const Tensor &input) {
  output = Tensor(input.shape, input.device);
  Ops::softmax(input, output);
}

void Layer_Softmax::backward(const Tensor &dvalues) {
  // Not used when combined with CrossEntropy
}

// --- Layer_Embedding ---

Layer_Embedding::Layer_Embedding(int vocab_size, int embed_dim, Device device) {
  weights = Tensor({vocab_size, embed_dim}, device);
  // Initialize weights (randn * 0.02)
  weights.random(-0.1, 0.1);
  Ops::mul_scalar(weights, 0.2f, weights); // Scale down
}

void Layer_Embedding::forward(const Tensor &input) {
  this->inputs = input;
  // Output shape: [Batch, SeqLen, EmbedDim]
  // Input shape: [Batch, SeqLen]
  int batch = input.shape[0];
  int seq_len = input.shape[1];
  int embed_dim = weights.shape[1];

  output = Tensor({batch, seq_len, embed_dim}, input.device);
  Ops::embedding(input, weights, output);
}

void Layer_Embedding::backward(const Tensor &dvalues) {
  dweights = Tensor(weights.shape, weights.device);
  dweights.fill(0.0f); // Initialize to 0 for accumulation
  Ops::embedding_backward(inputs, dvalues, dweights);
  // No dinputs for embedding layer (input is indices)
}

// --- Layer_LayerNorm ---

Layer_LayerNorm::Layer_LayerNorm(int features, float eps, Device device)
    : eps(eps) {
  gamma = Tensor({features}, device);
  beta = Tensor({features}, device);
  gamma.fill(1.0f);
  beta.fill(0.0f);
}

void Layer_LayerNorm::forward(const Tensor &input) {
  this->inputs = input;
  output = Tensor(input.shape, input.device);
  Ops::layer_norm(input, gamma, beta, output, eps);
}

void Layer_LayerNorm::backward(const Tensor &dvalues) {
  dinputs = Tensor(dvalues.shape, dvalues.device);
  dgamma = Tensor(gamma.shape, gamma.device);
  dbeta = Tensor(beta.shape, beta.device);
  dgamma.fill(0.0f); // Initialize to 0 for accumulation
  dbeta.fill(0.0f);  // Initialize to 0 for accumulation
  Ops::layer_norm_backward(dvalues, inputs, gamma, beta, dinputs, dgamma, dbeta,
                           eps);
}

// --- Activation_GELU ---

void Activation_GELU::forward(const Tensor &input) {
  this->inputs = input;
  output = Tensor(input.shape, input.device);
  Ops::gelu(input, output);
}

void Activation_GELU::backward(const Tensor &dvalues) {
  dinputs = Tensor(dvalues.shape, dvalues.device);
  Ops::gelu_backward(inputs, dvalues, dinputs);
}

// --- Loss_CategoricalCrossEntropy ---

float Loss_CategoricalCrossEntropy::forward(const Tensor &y_pred,
                                            const Tensor &y_true) {
  return Ops::cross_entropy_loss(y_pred, y_true);
}

// --- Activation_Softmax_Loss_CategoricalCrossEntropy ---

float Activation_Softmax_Loss_CategoricalCrossEntropy::forward(
    const Tensor &inputs, const Tensor &y_true) {
  activation.forward(inputs);
  output = activation.output;
  return loss.forward(output, y_true);
}

void Activation_Softmax_Loss_CategoricalCrossEntropy::backward(
    const Tensor &dvalues, const Tensor &y_true) {
  dinputs = Tensor(dvalues.shape, dvalues.device);
  Ops::softmax_cross_entropy_backward(dvalues, y_true, dinputs);
}

// --- Optimizer_SGD ---

Optimizer_SGD::Optimizer_SGD(float learning_rate, float decay)
    : learning_rate(learning_rate), decay(decay), iterations(0) {}

void Optimizer_SGD::pre_update_params() {
  if (decay > 0.0f) {
    learning_rate = learning_rate * (1.0f / (1.0f + decay * iterations));
  }
}

void Optimizer_SGD::update_params(Layer_Dense &layer) {
  // weights += -lr * dweights
  Tensor neg_lr_dweights(layer.dweights.shape, layer.dweights.device);
  Ops::mul_scalar(layer.dweights, -learning_rate, neg_lr_dweights);
  Ops::add(layer.weights, neg_lr_dweights, layer.weights);

  // bias += -lr * dbias
  Tensor neg_lr_dbias(layer.dbias.shape, layer.dbias.device);
  Ops::mul_scalar(layer.dbias, -learning_rate, neg_lr_dbias);
  Ops::add(layer.bias, neg_lr_dbias, layer.bias);
}

void Optimizer_SGD::update_params(Layer_Embedding &layer) {
  Tensor neg_lr_dweights(layer.dweights.shape, layer.dweights.device);
  Ops::mul_scalar(layer.dweights, -learning_rate, neg_lr_dweights);
  Ops::add(layer.weights, neg_lr_dweights, layer.weights);
}

void Optimizer_SGD::update_params(Layer_LayerNorm &layer) {
  Tensor neg_lr_dgamma(layer.dgamma.shape, layer.dgamma.device);
  Ops::mul_scalar(layer.dgamma, -learning_rate, neg_lr_dgamma);
  Ops::add(layer.gamma, neg_lr_dgamma, layer.gamma);

  Tensor neg_lr_dbeta(layer.dbeta.shape, layer.dbeta.device);
  Ops::mul_scalar(layer.dbeta, -learning_rate, neg_lr_dbeta);
  Ops::add(layer.beta, neg_lr_dbeta, layer.beta);
}

void Optimizer_SGD::post_update_params() { iterations++; }

// --- Layer_Dense Save/Load ---

void Layer_Dense::save(std::ostream &file) const {
  weights.save(file);
  bias.save(file);
}

void Layer_Dense::load(std::istream &file) {
  weights.load(file);
  bias.load(file);
}

// --- Layer_Embedding Save/Load ---

void Layer_Embedding::save(std::ostream &file) const { weights.save(file); }

void Layer_Embedding::load(std::istream &file) { weights.load(file); }

// --- Layer_LayerNorm Save/Load ---

void Layer_LayerNorm::save(std::ostream &file) const {
  gamma.save(file);
  beta.save(file);
}

void Layer_LayerNorm::load(std::istream &file) {
  gamma.load(file);
  beta.load(file);
}

// --- Optimizer_Adam ---

Optimizer_Adam::Optimizer_Adam(float learning_rate, float beta1, float beta2,
                               float epsilon)
    : learning_rate(learning_rate), beta1(beta1), beta2(beta2),
      epsilon(epsilon), t(0) {}

void Optimizer_Adam::pre_update_params() { t++; }

void Optimizer_Adam::update(Tensor &params, const Tensor &grads) {
  // Initialize moments if not exists
  if (m.find(params.data) == m.end()) {
    m[params.data] = Tensor(params.shape, params.device);
    m[params.data].fill(0.0f);
    v[params.data] = Tensor(params.shape, params.device);
    v[params.data].fill(0.0f);
  }

  Tensor &m_t = m[params.data];
  Tensor &v_t = v[params.data];

  if (params.device == Device::CPU) {
    for (int i = 0; i < params.size; ++i) {
      float g = grads.data[i];
      m_t.data[i] = beta1 * m_t.data[i] + (1.0f - beta1) * g;
      v_t.data[i] = beta2 * v_t.data[i] + (1.0f - beta2) * g * g;

      float m_hat = m_t.data[i] / (1.0f - std::pow(beta1, t));
      float v_hat = v_t.data[i] / (1.0f - std::pow(beta2, t));

      params.data[i] -= learning_rate * m_hat / (std::sqrt(v_hat) + epsilon);
    }
  }
#ifdef USE_CUDA
  else if (params.device == Device::GPU) {
    Tensor p_cpu(params);
    p_cpu.to(Device::CPU);
    Tensor g_cpu(grads);
    g_cpu.to(Device::CPU);
    Tensor m_cpu(m_t);
    m_cpu.to(Device::CPU);
    Tensor v_cpu(v_t);
    v_cpu.to(Device::CPU);

    for (int i = 0; i < p_cpu.size; ++i) {
      float g = g_cpu.data[i];
      m_cpu.data[i] = beta1 * m_cpu.data[i] + (1.0f - beta1) * g;
      v_cpu.data[i] = beta2 * v_cpu.data[i] + (1.0f - beta2) * g * g;

      float m_hat = m_cpu.data[i] / (1.0f - std::pow(beta1, t));
      float v_hat = v_cpu.data[i] / (1.0f - std::pow(beta2, t));

      p_cpu.data[i] -= learning_rate * m_hat / (std::sqrt(v_hat) + epsilon);
    }

    params.copy_from(p_cpu);
    m_t.copy_from(m_cpu);
    v_t.copy_from(v_cpu);
  }
#endif
}

void Optimizer_Adam::update_params(Layer_Dense &layer) {
  update(layer.weights, layer.dweights);
  update(layer.bias, layer.dbias);
}

void Optimizer_Adam::update_params(Layer_Embedding &layer) {
  update(layer.weights, layer.dweights);
}

void Optimizer_Adam::update_params(Layer_LayerNorm &layer) {
  update(layer.gamma, layer.dgamma);
  update(layer.beta, layer.dbeta);
}

void Optimizer_Adam::post_update_params() {}
