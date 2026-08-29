# MY_NN

一个使用 **C11** 从零实现的轻量级神经网络学习项目。项目不依赖现成的深度学习框架，包含矩阵运算、全连接层、激活函数、前向/反向传播和小批量训练，并提供 XOR 与 MNIST 示例。

> 本项目以理解神经网络底层实现为目标，目前仍处于开发阶段，不建议直接用于生产环境。

## 已实现功能

- 动态矩阵创建、复制、切片、转置及矩阵乘法
- 全连接层（Dense Layer）
- ReLU、Sigmoid、Tanh 和线性激活函数
- MSE 与交叉熵损失
- Softmax 分类输出
- 前向传播与反向传播
- 随机梯度下降（SGD）参数更新
- 全批量训练与 Mini-batch 训练
- MNIST 二进制数据加载与 Windows 图像查看器
- XOR 和 MNIST 示例代码

## 项目结构

```text
MY_NN/
├─ main.c              # 矩阵、XOR 和 MNIST 示例入口
├─ mat.c / mat.h       # 矩阵数据结构与基础运算
├─ layer.c / layer.h   # 全连接层、激活函数与损失函数
├─ nn.c / nn.h         # 神经网络构建、前向/反向传播与训练
├─ dataset.c / .h      # MNIST 二进制数据读取
├─ mnist_viewer.c / .h # 基于 Win32 API 的 MNIST 图像查看器
├─ export_mnist.py     # 下载并导出 MNIST 数据
└─ CMakeLists.txt      # CMake 构建配置
```

## 环境要求

- Windows（`mnist_viewer.c` 使用 Win32 API）
- 支持 C11 的编译器，例如 MSVC 或 MinGW
- CMake 4.0 或更高版本
- 如需运行 MNIST 示例：Python 3、NumPy、TensorFlow

## 快速开始

### 1. 克隆项目

```bash
git clone https://github.com/hugo601/MY_NN.git
cd MY_NN
```

### 2. 准备 MNIST 数据

由于 `main.c` 会包含脚本生成的 `mnist_c/mnist_meta.h`，首次构建前请先生成 MNIST 数据：

```bash
python -m pip install numpy tensorflow
python export_mnist.py
```

脚本会在 `mnist_c/` 中生成归一化图像、One-hot 标签、原始标签和数据规模头文件。该目录由 `.gitignore` 排除，不会提交到仓库。

### 3. 构建

```bash
cmake -S . -B build
cmake --build build --config Release
```

构建完成后，可执行文件通常位于 `build/Release/NN.exe`；使用单配置生成器时可能位于 `build/NN.exe`。

## 运行示例

当前 `main()` 默认运行一个 3×3 矩阵乘法示例。项目还在 `main.c` 中提供了以下函数：

- `XOR_Test()`：训练一个 `2 → 16 → 1` 的全连接网络拟合 XOR。
- `MnistTest()`：训练一个 `784 → 128 → 64 → 10` 的分类网络，并输出前 10 个样本的预测结果。

要运行对应示例，请在 `main()` 中调用目标函数并重新构建。

MNIST 示例当前使用作者电脑上的绝对数据路径。运行前请将 `MnistTest()` 中的三个路径改为你本机的路径，例如：

```c
"mnist_c/train_x.bin"
"mnist_c/train_y.bin"
"mnist_c/train_labels_u8.bin"
```

使用相对路径时，请从项目根目录启动可执行文件。

## 基本用法

```c
size_t shape[] = {2, 16, 1};
ActivationFunctionsType acts[] = {RELU, SIGMOID};

NN *network = NN_new(3, shape, acts);
NN_train(network, X, Y, 10000, 0.1);

Mat *prediction = NN_forward(network, X);
Mat_print(prediction);

NN_destroy(network);
```

`shape` 描述每一层的神经元数量；`acts` 为每个相邻层之间的全连接层指定激活函数，因此其元素数量应为 `shape_len - 1`。

## 当前限制

- MNIST 图像查看器依赖 Windows，尚未提供跨平台实现。
- `NN_Save()` 目前仍是占位函数，模型持久化尚未完成。
- 训练流程尚未实现数据随机打乱、验证集评估和模型加载。
- 代码主要用于学习与实验，API 仍可能调整。

## 后续计划

- 完成模型保存与加载
- 增加更多优化器和层类型
- 增加测试与训练指标
- 改进跨平台支持

欢迎提交 Issue 或 Pull Request，一起完善这个项目。
