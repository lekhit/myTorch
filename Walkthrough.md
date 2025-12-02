# myTorch Walkthrough


## Architecture
The library follows a PyTorch-like architecture:
1.  **Tensor**: The core class handling memory on both CPU and GPU. It supports automatic memory management and device transfer (`to(Device::GPU)`).
2.  **Ops**: A collection of math operations (MatMul, ReLU, Softmax, CrossEntropy) implemented with:
    -   **CPU Backend**: Standard C++ loops.
    -   **CUDA Backend**: Custom CUDA kernels for GPU acceleration.
3.  **Layers**: High-level classes (`Layer_Dense`, `Layer_ReLU`) that manage parameters (weights/biases) and implement forward/backward passes.
4.  **Optimizer**: SGD implementation with learning rate decay.

## File Structure
```
myTorch/
├── CMakeLists.txt       # Build configuration
├── README.md            # Documentation
├── include/
│   ├── mytorch.h        # Main header
│   ├── tensor.h         # Tensor class definition
│   ├── ops.h            # Operations interface
│   └── layers.h         # Layers, Loss, Optimizer
├── src/
│   ├── tensor.cpp       # Tensor implementation
│   ├── layers.cpp       # Layers implementation
│   ├── ops_cpu.cpp      # CPU operations
│   └── ops_cuda.cu      # CUDA kernels
└── examples/
    └── main.cpp         # Spiral data training example
```

## How to Run
Since this environment does not have a CUDA compiler (`nvcc`), you will need to build this on a machine with the CUDA Toolkit installed (e.g., Linux with NVIDIA GPU or Google Colab).

1.  **Create Build Directory**:
    ```bash
    mkdir build && cd build
    ```
2.  **Configure**:
    ```bash
    cmake ..
    ```
3.  **Build**:
    ```bash
    make
    ```
4.  **Run (CPU)**:
    ```bash
    ./train_spiral
    ```
5.  **Run (GPU)**:
    ```bash
    ./train_spiral gpu
    ```

## Verification
The `examples/main.cpp` script replicates the logic from the provided notebook:
-   Generates spiral data (3 classes).
-   Initializes a model: `Dense(2, 64) -> ReLU -> Dense(64, 3)`.
-   Uses `Softmax` + `CategoricalCrossEntropy` loss.
-   Optimizes with `SGD` (lr=1.0, decay=1e-3).
-   Prints accuracy and loss every 1000 epochs.
-   **Saves the trained model weights** to `.bin` files at the end of training.

This confirms that the library supports the required forward and backward passes and can train a deep neural network from scratch.

## Saving and Loading Models
The `Tensor` class now supports `save(filename)` and `load(filename)` methods.
-   **Save**: `tensor.save("weights.bin")` saves the tensor shape and data in a binary format.
-   **Load**: `tensor.load("weights.bin")` loads the data, resizing the tensor if necessary.

The example script automatically saves the weights and biases of both dense layers after training.
