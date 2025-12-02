#pragma once
#include "tensor.h"
#include <iostream>
#include <map>
#include <vector>

class Layer {
public:
  virtual void forward(const Tensor &input) = 0;
  virtual void backward(const Tensor &dvalues) = 0;
  virtual ~Layer() = default;

  Tensor output;
  Tensor dinputs;
};

class Layer_Dense : public Layer {
public:
  Tensor weights;
  Tensor bias;
  Tensor dweights;
  Tensor dbias;
  Tensor inputs;

  Layer_Dense(int n_inputs, int n_neurons, Device device = Device::CPU);
  void forward(const Tensor &input) override;
  void backward(const Tensor &dvalues) override;
  void save(std::ostream &file) const;
  void load(std::istream &file);
};

class Layer_ReLU : public Layer {
public:
  Tensor inputs;
  void forward(const Tensor &input) override;
  void backward(const Tensor &dvalues) override;
};

class Layer_Softmax : public Layer {
public:
  void forward(const Tensor &input) override;
  void backward(const Tensor &dvalues) override;
};

class Layer_Embedding : public Layer {
public:
  Tensor weights;
  Tensor dweights;
  Tensor inputs;

  Layer_Embedding(int vocab_size, int embed_dim, Device device = Device::CPU);
  void forward(const Tensor &input) override;
  void backward(const Tensor &dvalues) override;
  void save(std::ostream &file) const;
  void load(std::istream &file);
};

class Layer_LayerNorm : public Layer {
public:
  Tensor gamma;
  Tensor beta;
  Tensor dgamma;
  Tensor dbeta;
  Tensor inputs;
  float eps;

  Layer_LayerNorm(int features, float eps = 1e-5, Device device = Device::CPU);
  void forward(const Tensor &input) override;
  void backward(const Tensor &dvalues) override;
  void save(std::ostream &file) const;
  void load(std::istream &file);
};

class Activation_GELU : public Layer {
public:
  Tensor inputs;
  void forward(const Tensor &input) override;
  void backward(const Tensor &dvalues) override;
};

class Loss_CategoricalCrossEntropy {
public:
  float forward(const Tensor &y_pred, const Tensor &y_true);
};

class Activation_Softmax_Loss_CategoricalCrossEntropy {
public:
  Layer_Softmax activation;
  Loss_CategoricalCrossEntropy loss;
  Tensor output;
  Tensor dinputs;

  float forward(const Tensor &inputs, const Tensor &y_true);
  void backward(const Tensor &dvalues, const Tensor &y_true);
};

class Optimizer_SGD {
public:
  float learning_rate;
  float decay;
  int iterations;

  Optimizer_SGD(float learning_rate = 1.0, float decay = 0.0);
  void pre_update_params();
  void update_params(Layer_Dense &layer);
  void update_params(Layer_Embedding &layer);
  void update_params(Layer_LayerNorm &layer);
  void post_update_params();
};

class Optimizer_Adam {
public:
  float learning_rate;
  float beta1;
  float beta2;
  float epsilon;
  int t; // Timestep

  // Maps to store 1st (m) and 2nd (v) moments for each parameter tensor
  // Key is the pointer to the parameter's data
  std::map<float *, Tensor> m;
  std::map<float *, Tensor> v;

  Optimizer_Adam(float learning_rate = 0.001, float beta1 = 0.9,
                 float beta2 = 0.999, float epsilon = 1e-8);

  // Helper to update a single tensor
  void update(Tensor &params, const Tensor &grads);

  void pre_update_params();
  void update_params(Layer_Dense &layer);
  void update_params(Layer_Embedding &layer);
  void update_params(Layer_LayerNorm &layer);
  void post_update_params();
};
