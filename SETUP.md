# 环境配置指南

本文档详细说明如何配置运行 MNIST 项目所需的开发环境。

## 📋 前置要求

- **操作系统**: Windows 10/11, macOS, Linux
- **Python 版本**: 3.8 或更高
- **包管理器**: Conda 或 Pip
- **可选**: NVIDIA GPU + CUDA Toolkit (用于GPU加速)

---

## 🔧 方案 A: 使用 Conda（推荐）

### 步骤1: 检查 Conda 安装

打开命令行或PowerShell，运行：
```bash
conda --version
```

如果未安装，请下载 [Miniconda](https://docs.conda.io/en/latest/miniconda.html) 或 [Anaconda](https://www.anaconda.com/download/)

### 步骤2: 创建虚拟环境

```bash
# 创建一个名为 'mnist' 的Python 3.10环境
conda create -n mnist python=3.10 -y

# 激活环境
conda activate mnist
```

### 步骤3: 安装核心依赖

```bash
# 方式1: 安装CPU版本（推荐初学者）
conda install pytorch torchvision torchaudio cpuonly -c pytorch -y

# 方式2: 安装GPU版本（NVIDIA CUDA 11.8）
# conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y

# 方式3: 安装GPU版本（NVIDIA CUDA 12.1）
# conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y
```

### 步骤4: 安装其他依赖

```bash
conda install pillow matplotlib tqdm -y
```

### 步骤5: 验证安装

```bash
python -c "import torch; print('PyTorch版本:', torch.__version__); print('CUDA可用:', torch.cuda.is_available())"
```

---

## 🔧 方案 B: 使用 Pip（或虚拟环境）

### 步骤1: 创建虚拟环境（Windows）

```bash
# 创建虚拟环境
python -m venv mnist_env

# 激活虚拟环境
mnist_env\Scripts\activate
```

**macOS/Linux:**
```bash
python3 -m venv mnist_env
source mnist_env/bin/activate
```

### 步骤2: 升级 Pip

```bash
python -m pip install --upgrade pip
```

### 步骤3: 安装依赖

创建 `requirements.txt` 文件（已位于项目目录）：

```bash
# 直接安装
pip install -r requirements.txt

# 或手动安装（CPU版本）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install pillow matplotlib tqdm
```

**GPU版本（CUDA 11.8）：**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install pillow matplotlib tqdm
```

### 步骤4: 验证安装

```bash
python -c "import torch; print('PyTorch版本:', torch.__version__); print('CUDA可用:', torch.cuda.is_available())"
```

---

## 🎮 GPU 加速配置（可选）

### 前置要求
- NVIDIA GPU (例如: RTX 3090, RTX 4090, etc.)
- NVIDIA 驱动程序（最新版本）
- CUDA Toolkit 和 cuDNN

### Windows GPU 环境配置

#### 1. 检查 GPU
```bash
# 查看NVIDIA GPU信息
nvidia-smi
```

应该输出类似：
```
+-----------------------------------------------------------------------------+
| NVIDIA-SMI 527.XX.XX    Driver Version: 527.XX.XX   CUDA Version: 12.1     |
+-----------------------------------------------------------------------------+
| GPU  Name                 Persistence-M| Bus-Id        Disp.A | Volatile Uncorr. ECC |
| Fan  Temp  Perf  Pwr:Usage/Cap|         Memory-Usage | GPU-Util  Compute M. |
|   0  NVIDIA RTX 4090       On       | 00:1F.0     On  |      N/A              |
+-----------------------------------------------------------------------------+
```

#### 2. 安装 CUDA Toolkit 和 cuDNN

- [CUDA Toolkit 下载](https://developer.nvidia.com/cuda-downloads)
- [cuDNN 下载](https://developer.nvidia.com/cudnn)

#### 3. 配置环境变量（Windows）

1. 按 `Win + X` 打开系统菜单，选择 "系统"
2. 点击 "高级系统设置"
3. 点击 "环境变量"
4. 新建用户变量：
   ```
   变量名: CUDA_PATH
   变量值: C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1
   ```
5. 在 `Path` 中添加：
   ```
   C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1\bin
   ```

#### 4. 安装 PyTorch GPU 版本

```bash
# Conda
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y

# 或 Pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

#### 5. 验证 GPU 支持

```bash
python -c "
import torch
print('PyTorch版本:', torch.__version__)
print('CUDA可用:', torch.cuda.is_available())
print('GPU数量:', torch.cuda.device_count())
if torch.cuda.is_available():
    print('GPU名称:', torch.cuda.get_device_name(0))
"
```

---

## 📦 依赖项详细说明

| 包名 | 版本 | 用途 |
|------|------|------|
| torch | ≥1.9.0 | PyTorch核心框架 |
| torchvision | ≥0.10.0 | 计算机视觉工具库（transforms、datasets等） |
| pillow | ≥8.0.0 | 图像处理（Image.open、convert等） |
| matplotlib | ≥3.3.0 | 数据可视化（绘制训练曲线） |
| tqdm | ≥4.50.0 | 进度条显示 |

---

## 🚀 启动项目

### 1. 进入项目目录

```bash
cd d:\learn_DL
```

或在Windows PowerShell中：
```powershell
cd D:\learn_DL
```

### 2. 确认环境激活

```bash
# Conda
conda activate mnist

# Pip虚拟环境
mnist_env\Scripts\activate
```

### 3. 运行训练脚本

```bash
python train.py
```

**预期输出：**
```
Using device: cuda (如果有GPU) 或 cpu
Epoch 1/10 - Training: 100%|███████| 938/938 [00:45<00:00, 21.02it/s]
Epoch 1/10 - Testing: 100%|███████| 157/157 [00:05<00:00, 31.24it/s]
Epoch 1/10, Loss: 2.3210, Train Accuracy: 10.25%
Epoch 1/10, Test Accuracy: 11.35%
Best model saved with accuracy: 11.35%
...
```

### 4. 运行推理脚本

```bash
python inference.py
```

**交互式输入：**
```
请输入图片路径：mnist_images/test/3/image_name.png
```

---

## ⚠️ 常见问题排查

### 问题1: "ModuleNotFoundError: No module named 'torch'"

**解决方案：**
```bash
# 确认环境已激活
conda activate mnist  # 或虚拟环境激活命令

# 重新安装PyTorch
conda install pytorch torchvision torchaudio cpuonly -c pytorch -y
```

### 问题2: "CUDA out of memory"

**解决方案：**
- 减小 batch_size（train.py 第26行）：`batch_size=32` 或 `batch_size=16`
- 或使用CPU版本：更改device设置

### 问题3: "nvidia-smi 不是内部或外部命令"

**解决方案：**
- 检查 NVIDIA 驱动是否安装：[下载驱动](https://www.nvidia.com/Download/driverDetails.aspx)
- 重启计算机后重试

### 问题4: Python版本过低

**解决方案：**
```bash
# 创建新环境指定Python版本
conda create -n mnist python=3.10 -y
conda activate mnist
conda install pytorch torchvision torchaudio cpuonly -c pytorch -y
```

### 问题5: "ImportError: cannot import name 'Resampling' from 'PIL.Image'"

**解决方案：**
```bash
# 升级Pillow
pip install --upgrade pillow
```

---

## 🔄 切换 Python 环境

### 如果创建了多个环境

```bash
# 查看所有环境
conda env list

# 删除环境
conda env remove -n mnist

# 修改环境名称
conda create --name mnist_backup --clone mnist
```

---

## 💾 保存环境配置

### 导出当前环境

```bash
# 导出为YAML文件
conda env export > environment.yml

# 从YAML文件创建环境
conda env create -f environment.yml
```

### 生成 requirements.txt

```bash
pip freeze > requirements.txt
```

---

## 📚 相关资源

- [PyTorch 官方文档](https://pytorch.org/docs/stable/index.html)
- [PyTorch 安装指南](https://pytorch.org/get-started/locally/)
- [Conda 用户指南](https://docs.conda.io/projects/conda/en/latest/user-guide.html)
- [CUDA Toolkit 文档](https://docs.nvidia.com/cuda/cuda-toolkit-archive/)

---

## ✅ 验证清单

在开始训练前，确保以下各项都通过：

- [ ] Python版本 ≥ 3.8：`python --version`
- [ ] PyTorch已安装：`python -c "import torch; print(torch.__version__)"`
- [ ] torchvision已安装：`python -c "import torchvision; print(torchvision.__version__)"`
- [ ] Pillow已安装：`python -c "import PIL; print(PIL.__version__)"`
- [ ] Matplotlib已安装：`python -c "import matplotlib; print(matplotlib.__version__)"`
- [ ] 数据集文件存在：`ls mnist_images/train/` 能正常列出文件夹
- [ ] 项目文件完整：所有 `.py` 文件都在项目目录中
- [ ] 虚拟环境已激活：命令行提示符前缀显示环境名称

---

**完成上述配置后，你就可以开始训练和推理了！** 🎉

有问题请参考本文档的"常见问题排查"部分，或查阅官方文档。
