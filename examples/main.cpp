#include "layers.h"
#include "mytorch.h"
#include "ops.h"
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

// Generate Spiral Data
// Returns X [samples*classes, 2], y [samples*classes]
void create_data(int samples, int classes, Tensor &X, Tensor &y) {
  int total_samples = samples * classes;
  X = Tensor({total_samples, 2}, Device::CPU);
  y = Tensor({total_samples}, Device::CPU);

  std::default_random_engine generator;
  std::normal_distribution<float> distribution(0.0, 1.0);

  for (int class_number = 0; class_number < classes; ++class_number) {
    for (int sample_number = 0; sample_number < samples; ++sample_number) {
      int i = class_number * samples + sample_number;
      float r = float(sample_number) / float(samples);
      float t = class_number * 4.0 + r * 4.0 + distribution(generator) * 0.2;

      X.data[i * 2 + 0] = r * sin(t * 2.5);
      X.data[i * 2 + 1] = r * cos(t * 2.5);
      y.data[i] = class_number;
    }
  }
}

int main(int argc, char **argv) {
  Device device = Device::CPU;
  if (argc > 1 && std::string(argv[1]) == "gpu") {
    device = Device::GPU;
    std::cout << "Using GPU" << std::endl;
  } else {
    std::cout << "Using CPU" << std::endl;
  }

  // 1. Create Data
  Tensor X, y;
  create_data(100, 3, X, y);

  if (device == Device::GPU) {
    X.to(Device::GPU);
    y.to(Device::GPU);
  }

  // 2. Define Model
  Layer_Dense dense1(2, 64, device);
  Layer_ReLU activation1;
  Layer_Dense dense2(64, 3, device);
  Activation_Softmax_Loss_CategoricalCrossEntropy loss_activation;

  Optimizer_SGD optimizer(1.0, 1e-3); // lr=1.0, decay=1e-3

  // 3. Train
  for (int epoch = 0; epoch <= 10001; ++epoch) {
    // Forward
    dense1.forward(X);
    activation1.forward(dense1.output);
    dense2.forward(activation1.output);

    float loss = loss_activation.forward(dense2.output, y);

    // Accuracy
    std::vector<int> predictions = Ops::argmax(loss_activation.output, 1);

    // Calculate accuracy on CPU
    Tensor y_cpu = y;
    y_cpu.to(Device::CPU);
    int correct = 0;
    for (size_t i = 0; i < predictions.size(); ++i) {
      if (predictions[i] == (int)y_cpu.data[i])
        correct++;
    }
    float accuracy = (float)correct / predictions.size();

    if (epoch % 1000 == 0) {
      std::cout << "epoch: " << epoch << " accuracy: " << accuracy
                << " loss: " << loss << std::endl;
    }

    // Backward
    loss_activation.backward(loss_activation.output, y);
    dense2.backward(loss_activation.dinputs);
    activation1.backward(dense2.dinputs);
    dense1.backward(activation1.dinputs);

    // Update
    optimizer.pre_update_params();
    optimizer.update_params(dense1);
    optimizer.update_params(dense2);
    optimizer.post_update_params();
  }

  // Save Model
  std::cout << "Saving model..." << std::endl;
  dense1.weights.save("dense1_weights.bin");
  dense1.bias.save("dense1_bias.bin");
  dense2.weights.save("dense2_weights.bin");
  dense2.bias.save("dense2_bias.bin");
  std::cout << "Model saved." << std::endl;

  return 0;
}
