#pragma once
#include <iostream>
#include <memory>
#include <string>
#include <vector>

enum class Device { CPU, GPU };

class Tensor {
public:
  float *data;
  std::vector<int> shape;
  Device device;
  int size;

  // Constructors
  Tensor();
  Tensor(std::vector<int> shape, Device device = Device::CPU);
  ~Tensor();

  // Copy and Move (Rule of 5)
  Tensor(const Tensor &other);
  Tensor &operator=(const Tensor &other);
  Tensor(Tensor &&other) noexcept;
  Tensor &operator=(Tensor &&other) noexcept;

  // Data movement
  void to(Device new_device);
  void copy_from(const Tensor &other);

  // Initialization
  void fill(float value);
  void random(float min, float max);

  // Utils
  void print() const;

  // Serialization
  void save(const std::string &filename) const;
  void save(std::ostream &stream) const;
  void load(const std::string &filename);
  void load(std::istream &stream);
};
