#include "tensor.h"
#include <cstring>
#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif
#include <fstream>
#include <random>
#include <stdexcept>

// Helper for error checking
// Helper for error checking
#ifdef USE_CUDA
#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err = call;                                                    \
    if (err != cudaSuccess) {                                                  \
      std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__             \
                << " code=" << err << " \"" << cudaGetErrorString(err) << "\"" \
                << std::endl;                                                  \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
#else
#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    std::cerr << "CUDA not enabled" << std::endl;                              \
    exit(1);                                                                   \
  } while (0)
#endif

Tensor::Tensor() : data(nullptr), device(Device::CPU), size(0) {}

Tensor::Tensor(std::vector<int> shape, Device device)
    : shape(shape), device(device) {
  size = 1;
  for (int s : shape)
    size *= s;

  if (device == Device::CPU) {
    data = new float[size];
  } else {
#ifdef USE_CUDA
    CUDA_CHECK(cudaMalloc(&data, size * sizeof(float)));
#else
    throw std::runtime_error("CUDA not enabled");
#endif
  }
}

Tensor::~Tensor() {
  if (data) {
    if (device == Device::CPU) {
      delete[] data;
    } else {
#ifdef USE_CUDA
      CUDA_CHECK(cudaFree(data));
#endif
    }
  }
}

// Copy Constructor
Tensor::Tensor(const Tensor &other)
    : shape(other.shape), device(other.device), size(other.size) {
  if (device == Device::CPU) {
    data = new float[size];
    std::memcpy(data, other.data, size * sizeof(float));
  } else {
#ifdef USE_CUDA
    CUDA_CHECK(cudaMalloc(&data, size * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(data, other.data, size * sizeof(float),
                          cudaMemcpyDeviceToDevice));
#else
    throw std::runtime_error("CUDA not enabled");
#endif
  }
}

// Copy Assignment
Tensor &Tensor::operator=(const Tensor &other) {
  if (this != &other) {
    // Free existing
    if (data) {
      if (device == Device::CPU)
        delete[] data;
      else
        CUDA_CHECK(cudaFree(data));
    }

    shape = other.shape;
    device = other.device;
    size = other.size;

    if (device == Device::CPU) {
      data = new float[size];
      std::memcpy(data, other.data, size * sizeof(float));
    } else {
#ifdef USE_CUDA
      CUDA_CHECK(cudaMalloc(&data, size * sizeof(float)));
      CUDA_CHECK(cudaMemcpy(data, other.data, size * sizeof(float),
                            cudaMemcpyDeviceToDevice));
#else
      throw std::runtime_error("CUDA not enabled");
#endif
    }
  }
  return *this;
}

// Move Constructor
Tensor::Tensor(Tensor &&other) noexcept
    : data(other.data), shape(std::move(other.shape)), device(other.device),
      size(other.size) {
  other.data = nullptr;
  other.size = 0;
}

// Move Assignment
Tensor &Tensor::operator=(Tensor &&other) noexcept {
  if (this != &other) {
    if (data) {
      if (device == Device::CPU)
        delete[] data;
      else {
#ifdef USE_CUDA
        CUDA_CHECK(cudaFree(data));
#endif
      }
    }

    data = other.data;
    shape = std::move(other.shape);
    device = other.device;
    size = other.size;

    other.data = nullptr;
    other.size = 0;
  }
  return *this;
}

void Tensor::to(Device new_device) {
  if (device == new_device)
    return;

  float *new_data;
  if (new_device == Device::CPU) {
    new_data = new float[size];
#ifdef USE_CUDA
    CUDA_CHECK(cudaMemcpy(new_data, data, size * sizeof(float),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(data));
#else
    throw std::runtime_error("CUDA not enabled");
#endif
  } else {
#ifdef USE_CUDA
    CUDA_CHECK(cudaMalloc(&new_data, size * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(new_data, data, size * sizeof(float),
                          cudaMemcpyHostToDevice));
    delete[] data;
#else
    throw std::runtime_error("CUDA not enabled");
#endif
  }
  data = new_data;
  device = new_device;
}

void Tensor::copy_from(const Tensor &other) {
  if (size != other.size) {
    throw std::runtime_error("Tensor size mismatch in copy_from");
  }

  if (device == Device::CPU && other.device == Device::CPU) {
    std::memcpy(data, other.data, size * sizeof(float));
  } else if (device == Device::CPU && other.device == Device::GPU) {
#ifdef USE_CUDA
    CUDA_CHECK(cudaMemcpy(data, other.data, size * sizeof(float),
                          cudaMemcpyDeviceToHost));
#else
    throw std::runtime_error("CUDA not enabled");
#endif
  } else if (device == Device::GPU && other.device == Device::CPU) {
#ifdef USE_CUDA
    CUDA_CHECK(cudaMemcpy(data, other.data, size * sizeof(float),
                          cudaMemcpyHostToDevice));
#else
    throw std::runtime_error("CUDA not enabled");
#endif
  } else if (device == Device::GPU && other.device == Device::GPU) {
#ifdef USE_CUDA
    CUDA_CHECK(cudaMemcpy(data, other.data, size * sizeof(float),
                          cudaMemcpyDeviceToDevice));
#else
    throw std::runtime_error("CUDA not enabled");
#endif
  }
}

void Tensor::fill(float value) {
  if (device == Device::CPU) {
    for (int i = 0; i < size; ++i)
      data[i] = value;
  } else {
    // Simple fill kernel or just copy from host
    float *host_data = new float[size];
    for (int i = 0; i < size; ++i)
      host_data[i] = value;
#ifdef USE_CUDA
    CUDA_CHECK(cudaMemcpy(data, host_data, size * sizeof(float),
                          cudaMemcpyHostToDevice));
#else
    throw std::runtime_error("CUDA not enabled");
#endif
    delete[] host_data;
  }
}

void Tensor::random(float min, float max) {
  // Always generate on CPU then copy if needed, for simplicity
  float *host_data = (device == Device::CPU) ? data : new float[size];

  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_real_distribution<> dis(min, max);

  for (int i = 0; i < size; ++i) {
    host_data[i] = static_cast<float>(dis(gen));
  }

  if (device == Device::GPU) {
#ifdef USE_CUDA
    CUDA_CHECK(cudaMemcpy(data, host_data, size * sizeof(float),
                          cudaMemcpyHostToDevice));
#else
    throw std::runtime_error("CUDA not enabled");
#endif
    delete[] host_data;
  }
}

void Tensor::print() const {
  float *host_data = (device == Device::CPU) ? data : new float[size];
  if (device == Device::GPU) {
#ifdef USE_CUDA
    CUDA_CHECK(cudaMemcpy(host_data, data, size * sizeof(float),
                          cudaMemcpyDeviceToHost));
#else
    throw std::runtime_error("CUDA not enabled");
#endif
  }

  std::cout << "Tensor shape=[";
  for (size_t i = 0; i < shape.size(); ++i)
    std::cout << shape[i] << (i < shape.size() - 1 ? "," : "");
  std::cout << "] device=" << (device == Device::CPU ? "CPU" : "GPU") << "\n";

  // Print first few elements
  int limit = std::min(size, 10);
  std::cout << "[";
  for (int i = 0; i < limit; ++i) {
    std::cout << host_data[i] << (i < limit - 1 ? ", " : "");
  }
  if (size > limit)
    std::cout << "...";
  std::cout << "]\n";

  if (device == Device::GPU) {
    delete[] host_data;
  }
}

void Tensor::save(const std::string &filename) const {
  std::ofstream file(filename, std::ios::binary);
  if (!file.is_open()) {
    throw std::runtime_error("Could not open file for writing: " + filename);
  }
  save(file);
  file.close();
  std::cout << "Saved tensor to " << filename << std::endl;
}

void Tensor::save(std::ostream &file) const {
  // Move data to host if needed
  float *host_data = (device == Device::CPU) ? data : new float[size];
  if (device == Device::GPU) {
#ifdef USE_CUDA
    CUDA_CHECK(cudaMemcpy(host_data, data, size * sizeof(float),
                          cudaMemcpyDeviceToHost));
#else
    throw std::runtime_error("CUDA not enabled");
#endif
  }

  // Write rank (number of dimensions)
  int rank = shape.size();
  file.write(reinterpret_cast<const char *>(&rank), sizeof(int));

  // Write shape
  file.write(reinterpret_cast<const char *>(shape.data()), rank * sizeof(int));

  // Write data
  file.write(reinterpret_cast<const char *>(host_data), size * sizeof(float));

  if (device == Device::GPU) {
    delete[] host_data;
  }
}

void Tensor::load(const std::string &filename) {
  std::ifstream file(filename, std::ios::binary);
  if (!file.is_open()) {
    throw std::runtime_error("Could not open file for reading: " + filename);
  }
  load(file);
  file.close();
  std::cout << "Loaded tensor from " << filename << std::endl;
}

void Tensor::load(std::istream &file) {
  // Read rank
  int rank;
  file.read(reinterpret_cast<char *>(&rank), sizeof(int));

  // Read shape
  std::vector<int> new_shape(rank);
  file.read(reinterpret_cast<char *>(new_shape.data()), rank * sizeof(int));

  // Calculate new size
  int new_size = 1;
  for (int s : new_shape)
    new_size *= s;

  // Reallocate if size changed
  if (new_size != size) {
    if (data) {
      if (device == Device::CPU)
        delete[] data;
      else {
#ifdef USE_CUDA
        CUDA_CHECK(cudaFree(data));
#endif
      }
    }
    size = new_size;
    if (device == Device::CPU) {
      data = new float[size];
    } else {
#ifdef USE_CUDA
      CUDA_CHECK(cudaMalloc(&data, size * sizeof(float)));
#else
      throw std::runtime_error("CUDA not enabled");
#endif
    }
  }
  shape = new_shape;

  // Read data
  float *host_data = new float[size];
  file.read(reinterpret_cast<char *>(host_data), size * sizeof(float));

  // Copy to device
  if (device == Device::CPU) {
    std::memcpy(data, host_data, size * sizeof(float));
  } else {
#ifdef USE_CUDA
    CUDA_CHECK(cudaMemcpy(data, host_data, size * sizeof(float),
                          cudaMemcpyHostToDevice));
#else
    throw std::runtime_error("CUDA not enabled");
#endif
  }

  delete[] host_data;
}
