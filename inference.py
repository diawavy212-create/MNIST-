import torch
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
from models import QYnet

# ======================
# 1. 设备 & 模型加载（和训练完全一致）
# ======================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = QYnet().to(device)
model.load_state_dict(torch.load("best_mnist_model.pth", map_location=device))
model.eval()  # 评估模式
print("✅ 模型加载成功！当前使用设备:", device)

# ======================
# 2. 预处理【100% 和训练代码一样】
# ======================
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])  # 完全对齐你训练的归一化
])

# ======================
# 3. 推理函数（万能通用）
# ======================
def predict_image(image_path):
    """
    输入一张图片路径，输出数字 + 置信度 + 画图
    """
    # 读取图片 + 灰度
    image = Image.open(image_path).convert("L")
    # 缩放成 28x28
    image = image.resize((28, 28), Image.Resampling.LANCZOS)
    # 预处理
    x = transform(image).unsqueeze(0).to(device)

    # 推理
    with torch.no_grad():
        outputs = model(x)
        prob = torch.softmax(outputs, dim=1)
        pred = torch.argmax(prob, dim=1).item()
        confidence = prob[0][pred].item()

    # 输出结果
    print("=" * 40)
    print(f"🔢 预测数字：{pred}")
    print(f"✅ 置信度：{confidence:.2%}")
    print("=" * 40)

    # 显示图片
    plt.figure(figsize=(4,4))
    plt.imshow(image, cmap="gray")
    plt.title(f"Pred: {pred} | Conf: {confidence:.1%}")
    plt.axis("off")
    plt.show()

    return pred, confidence

# ======================
# 4. 运行
# ======================
if __name__ == "__main__":
    img_path = input("请输入图片路径：").strip().strip('"')
    predict_image(img_path)