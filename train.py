from torchvision import datasets, transforms#数据加载类，图形数据变换类
from torch.utils.data import DataLoader#数据加载器
import matplotlib.pyplot as plt#绘图
from my_dataset import MNISTImageDataset
import sys
sys.path.append(r"D:\learn_DL")#r表示原始字符串，路径中的反斜杠不需要转义，直接使用\即可
from models import QYnet
import torch

# 定义数据预处理
transform = transforms.Compose([ # 定义一个图像预处理的组合操作
    transforms.Grayscale(num_output_channels=1), # 转为灰度图
    transforms.ToTensor(),  # 将图像转换为张量，像素值变为0-1
    transforms.Normalize([0.5], [0.5])  # 标准化图像数据，对于灰度图像，只需要一个通道的标准化-均值/标准差，均值为0.5，标准差为0.5，使得像素值范围变为[-1, 1]
])

# 使用torchvision里面的的ImageFolder加载自定义格式的MNIST训练数据集
train_dataset = MNISTImageDataset(root='./mnist_images/train', transform=transform)
test_dataset = MNISTImageDataset(root='./mnist_images/test', transform=transform)

# 创建数据加载器
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)  # 对训练集进行打包，指定批次为64
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)  # 对测试集进行打包，不打乱顺序避免随机性

# # 从train_dataset中取一张图像和对应标签
# image, label = train_dataset[0]

# # 因为image是Tensor，灰度图shape是 (1, H, W)，用squeeze()去掉通道维
# plt.imshow(image.squeeze(), cmap='gray') # 显示图像
# plt.title(f"Label: {label}") # 设置图像的标题为标签值，例如：Label: 0
# plt.axis('off') # 关闭图像的坐标轴，让图像显示得更清晰，不显示x和y轴刻度
# plt.show()  # 弹出图像窗口并显示图像
#验证模型是否能够正确处理输入数据
# model = QYnet()
# input = torch.randn(1,1,28,28)#batch_size=1,channel=1,height=28,width=28
# output = model(input)
# print("output的值:",output)
# print("output的形状:",output.shape)

import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm#进度条库，用于显示训练和测试过程中的进度
# 检查是否有可用的 GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 初始化模型，并将模型移动到GPU上
model = QYnet().to(device)

# 定义损失函数和优化器
criterion = nn.CrossEntropyLoss()  # 交叉熵做分类任务，如果回归预测则使用MSELoss等其他损失函数
optimizer = optim.Adam(model.parameters(), lr=0.001)  # 使用Adam优化器，学习率为0.001或者SGD

# 用于保存训练过程中的损失和准确率
train_losses = []
train_accuracies = []
test_accuracies = []

# 训练模型
epochs = 10  #轮数
best_accuracy = 0.0  # 记录最佳验证集准确率
best_model_path = 'best_mnist_model.pth'  # 保存最佳模型的路径 最佳权重文件路径

for epoch in range(epochs):  # 训练10个epoch
    running_loss = 0.0
    correct_train = 0  # 正确预测的数量
    total_train = 0  # 样本总数

    # 训练过程
    model.train()  # 设定模型为训练模式
    for inputs, labels in tqdm(train_loader,desc=f"Epoch {epoch+1}/{epochs} - Training"): # desc参数用来设置进度条前缀，显示当前是第几轮(epoch)的训练过程
        inputs, labels = inputs.to(device), labels.to(device)  # 将数据移动到GPU上
        optimizer.zero_grad()  # 梯度清零
        outputs = model(inputs)  # 前向传播
        loss = criterion(outputs, labels)  # 计算损失
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数
        running_loss += loss.item()  # 累加损失

        # 计算训练集上的准确率
        # torch.max(outputs, 1) 模型输出的一个二维张量，形状是 [batch_size, num_classes],取1代表类别维度
        _, predicted = torch.max(outputs, 1)  # 获取预测结果 【0，0.1，0.2，0，0，0，0.5，0.2，0，0】  0.5是最大值，索引是6，代表预测为类别6
        total_train += labels.size(0)  # 累加样本数量
        correct_train += (predicted == labels).sum().item()  # 累加正确预测的数量

    # 计算训练集上的准确率
    train_accuracy = correct_train / total_train
    train_losses.append(running_loss / len(train_loader))  # 记录每个epoch的平均损失,len(train_loader)为批次数，一个epoch结束后，running_loss包含了这个epoch中所有批次的总损失
    train_accuracies.append(train_accuracy)  # 记录每个epoch的训练集准确率
    print(f"Epoch {epoch+1}/{epochs}, Loss: {running_loss/len(train_loader):.4f}, Train Accuracy: {train_accuracy:.2%}")

    # 在测试集上评估模型
    model.eval()  # 设定模型为评估模式
    correct = 0  # 正确的预测数量
    total = 0  # 样本总数
    with torch.no_grad():  # 关闭梯度计算
        for inputs, labels in tqdm(test_loader,desc=f"Epoch {epoch+1}/{epochs} - Testing"): # desc参数用来设置进度条前缀，显示当前是第几轮(epoch)的测试过程
            inputs, labels = inputs.to(device), labels.to(device)  # 将数据移动到GPU上
            outputs = model(inputs)  # 前向传播
            _, predicted = torch.max(outputs, 1)  # 获取预测结果
            total += labels.size(0)  # 累加样本数量
            correct += (predicted == labels).sum().item()  # 累加正确预测的数量

    # 计算测试集上的准确率
    test_accuracy = correct / total
    test_accuracies.append(test_accuracy)  # 记录每个 epoch 的测试集准确率
    print(f"Epoch {epoch+1}/{epochs}, Test Accuracy: {test_accuracy:.2%}")

    # 如果测试集准确率提高，保存当前模型的权重
    if test_accuracy > best_accuracy:
        best_accuracy = test_accuracy
        torch.save(model.state_dict(), best_model_path)#把权重保存到后面那个
        print(f"Best model saved with accuracy: {best_accuracy:.2%}")

print(f"Best Accuracy on test set: {best_accuracy:.2%}")

# 绘制并保存损失和准确率曲线
plt.figure(figsize=(12, 5))

# 绘制损失曲线
plt.subplot(1, 2, 1) # 选择第一个子图
plt.plot(train_losses, label='Training Loss') # 传入数据、设置标签为Training Loss
plt.xlabel('Epoch') # x轴数据
plt.ylabel('Loss')
plt.title('Training Loss over Epochs')  # 设置标签
plt.legend() # 添加图例
plt.grid(True) # 添加网格

# 绘制训练集和测试集准确率曲线
plt.subplot(1, 2, 2)
plt.plot(train_accuracies, label='Train Accuracy')
plt.plot(test_accuracies, label='Test Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Train and Test Accuracy over Epochs')
plt.legend()
plt.grid(True)

# 保存图像
plt.tight_layout()
plt.savefig('loss_and_accuracy_curves.png')
plt.show()
