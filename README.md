# MNIST 手写数字识别项目

一个基于 PyTorch 的深度学习项目，使用全连接神经网络实现 MNIST 手写数字分类任务。

## 📋 项目概述

该项目实现了一个从数据集准备、模型训练、到模型推理的完整深度学习工作流程。

**核心功能：**
- ✅ 自定义数据集加载（MNISTImageDataset）
- ✅ 多层全连接神经网络（QYnet）
- ✅ 模型训练与验证，保存最佳模型
- ✅ 损失曲线和准确率曲线可视化
- ✅ 单张图像推理与置信度输出

## 📁 项目结构

```
learn_DL/
├── README.md                          # 项目说明文档
├── SETUP.md                           # 环境配置指南
├── train.py                           # 训练脚本
├── inference.py                       # 推理脚本
├── models.py                          # 神经网络模型定义
├── my_dataset.py                      # 自定义数据集类
├── best_mnist_model.pth               # 训练好的模型权重
├── loss_and_accuracy_curves.png       # 训练曲线（训练后生成）
└── mnist_images/                      # 数据集文件夹
    ├── train/                         # 训练集
    │   ├── 0/ ... 9/                  # 按数字分类的图像
    └── test/                          # 测试集
        └── 0/ ... 9/                  # 按数字分类的图像
```

## 🧠 模型架构

### QYnet（全连接神经网络）

```
输入层: 784 (28×28 灰度图)
  ↓
fc1: 784 → 256 + ReLU
  ↓
fc2: 256 → 128 + ReLU
  ↓
fc3: 128 → 64 + ReLU
  ↓
fc4: 64 → 10 (数字类别)
  ↓
输出层: Softmax (10个概率值)
```

**关键特性：**
- 4层全连接层
- ReLU激活函数
- 使用CrossEntropyLoss损失函数
- Adam优化器 (学习率 0.001)

## 🚀 快速开始

### 1. 环境配置
详见 [SETUP.md](SETUP.md)

### 2. 训练模型
```bash
python train.py
```

**输出：**
- 每个epoch的训练损失和准确率
- 每个epoch的测试准确率
- 保存最佳模型到 `best_mnist_model.pth`
- 生成训练曲线图 `loss_and_accuracy_curves.png`

### 3. 模型推理
```bash
python inference.py
```

**交互式使用：**
```
请输入图片路径：mnist_images/test/3/xxx.png
```

**输出：**
- 预测的数字（0-9）
- 预测置信度
- 图像可视化

## 📊 训练参数

| 参数 | 值 |
|------|-----|
| 批次大小 (Batch Size) | 64 |
| 训练轮数 (Epochs) | 10 |
| 学习率 (Learning Rate) | 0.001 |
| 优化器 | Adam |
| 损失函数 | CrossEntropyLoss |
| 图像尺寸 | 28×28 (灰度) |
| 标准化参数 | μ=0.5, σ=0.5 |

## 📈 数据预处理

使用 torchvision.transforms 进行以下预处理：

1. **灰度化** → 转换为单通道图像
2. **张量化** → 像素值转换到 [0, 1]
3. **标准化** → 像素值转换到 [-1, 1]
   ```
   normalized_pixel = (pixel - 0.5) / 0.5
   ```

## 🔧 依赖项

- **PyTorch** ≥ 1.9.0 - 深度学习框架
- **torchvision** ≥ 0.10.0 - 计算机视觉工具库
- **Pillow** ≥ 8.0.0 - 图像处理
- **Matplotlib** ≥ 3.3.0 - 数据可视化
- **tqdm** ≥ 4.50.0 - 进度条显示
- **CUDA Toolkit** (可选) - GPU加速训练

详见 [requirements.txt](requirements.txt)

## 🎯 主要类和函数

### models.py
- `QYnet` - 自定义神经网络模型类

### my_dataset.py
- `MNISTImageDataset` - 自定义数据集类，支持自动标签提取

### train.py
- 模型初始化与GPU/CPU设置
- 完整的训练循环（梯度清零、前向传播、反向传播、参数更新）
- 验证集评估与最佳模型保存
- 训练曲线可视化

### inference.py
- `predict_image(image_path)` - 预测函数，支持任意图像输入
- 自动灰度转换、缩放、预处理
- 返回预测类别与置信度

## 💾 模型文件

- **best_mnist_model.pth** - 在测试集上准确率最高的模型权重
- 文件格式：PyTorch 状态字典 (state_dict)
- 大小：约 200 KB

## 🐍 Python 版本

- Python 3.8+

## 📝 使用建议

1. **首次使用** → 先运行 `train.py` 训练模型
2. **调试数据** → 可取消 train.py 中第26-36行的注释查看样本图像
3. **验证模型** → 可取消 train.py 中第38-41行的注释验证模型结构
4. **批量推理** → 修改 inference.py 支持输入图像文件夹
5. **GPU加速** → 支持CUDA自动检测，无需手动配置

## ⚠️ 常见问题

**Q: 推理时报错 "No such file or directory: best_mnist_model.pth"**
- A: 先运行 train.py 生成模型文件

**Q: 训练速度慢**
- A: 检查是否使用GPU。运行前添加：
  ```python
  import torch
  print(torch.cuda.is_available())  # 应输出 True
  ```

**Q: 图像加载错误**
- A: 确保图像为有效的PNG格式，且路径正确

## 📄 许可证

本项目用于学习目的。

## 👨‍💻 作者

学习项目 - MNIST 手写数字识别

---

**最后更新**: 2026年6月

有任何问题，欢迎反馈！
