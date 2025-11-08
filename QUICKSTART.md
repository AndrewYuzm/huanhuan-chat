# 🚀 快速开始指南

10 分钟上手 Stable Diffusion 3.5 LoRA 微调！

---

## ⚡ 最快路径（3 步）

### 1️⃣ 打开 Colab

访问 [Google Colab](https://colab.research.google.com/)

上传 `SD35_LoRA_Training_Colab.ipynb`

### 2️⃣ 设置 GPU

```
运行时 → 更改运行时类型 → T4 GPU + 高 RAM
```

### 3️⃣ 运行所有单元格

```
运行时 → 全部运行
```

等待训练完成（约 60-90 分钟）✅

---

## 📝 详细步骤

### 步骤 1: 环境准备（2 分钟）

#### 1.1 打开 Notebook

- 访问 https://colab.research.google.com/
- 点击 "文件" → "上传笔记本"
- 选择 `SD35_LoRA_Training_Colab.ipynb`

#### 1.2 设置 GPU

- 点击 "运行时" → "更改运行时类型"
- 硬件加速器: **T4 GPU**
- 运行时规格: **高 RAM**（如果可用）
- 点击 "保存"

#### 1.3 验证 GPU

运行第一个单元格检查 GPU：

```python
!nvidia-smi
```

期望输出：
```
Tesla T4
显存: 14.75 GB
```

---

### 步骤 2: 安装依赖（5 分钟）

运行第二个单元格安装所有依赖：

```python
!pip install diffusers transformers accelerate peft ...
```

等待安装完成（约 3-5 分钟）

---

### 步骤 3: Hugging Face 认证（1 分钟）

#### 3.1 获取 Token

1. 访问 https://huggingface.co/settings/tokens
2. 点击 "New token"
3. Name: `colab-sd35`
4. Type: **Write**
5. 复制 Token

#### 3.2 接受模型许可

访问并接受许可：
- https://huggingface.co/stabilityai/stable-diffusion-3.5-medium

#### 3.3 登录

运行单元格并粘贴 Token：

```python
from huggingface_hub import notebook_login
notebook_login()
```

---

### 步骤 4: 配置训练（1 分钟）

运行配置单元格。默认配置已优化，**无需修改**。

如需自定义：

```python
# 修改这些参数
INSTANCE_PROMPT = "a photo of sks person"  # 训练提示词
MAX_TRAIN_STEPS = 500  # 训练步数
LORA_RANK = 16  # LoRA 秩
```

---

### 步骤 5: 准备训练数据（5 分钟）

#### 方法 A: 上传图片（推荐）

运行上传单元格：

```python
from google.colab import files
uploaded = files.upload()
```

点击 "选择文件"，选择 3-20 张图片。

**图片要求**:
- ✅ 格式: JPG/PNG
- ✅ 分辨率: ≥512x512
- ✅ 数量: 3-20 张
- ✅ 内容: 同一主题的不同角度

#### 方法 B: 从 URL 下载（可选）

修改 URL 列表：

```python
IMAGE_URLS = [
    "https://example.com/image1.jpg",
    "https://example.com/image2.jpg",
    # 添加更多...
]
```

---

### 步骤 6: 生成类别图片（10 分钟）

运行类别图片生成单元格。

这会自动使用基础模型生成 50 张类别图片，用于防止过拟合。

**注意**: 首次运行会下载模型（~16GB），需要 5-10 分钟。

---

### 步骤 7: 开始训练（30-60 分钟）

运行训练单元格：

```python
!accelerate launch train_dreambooth_lora_sd3.py ...
```

训练过程中会显示：
```
Step 10/500 | Loss: 6.12
Step 20/500 | Loss: 5.64
Step 30/500 | Loss: 5.17
...
Step 500/500 | Loss: 3.43
✓ 训练完成！
```

**重要**:
- ⏱️ 不要关闭浏览器
- 🔋 保持 Colab 会话活跃
- 📊 可以在其他单元格查看进度

---

### 步骤 8: 测试模型（5 分钟）

运行测试单元格生成图片：

```python
pipe.load_lora_weights("./sd35-lora-output")
image = pipe("sks person wearing a hat").images[0]
```

查看生成的测试图片。如果效果不理想，可以调整提示词重新生成。

---

### 步骤 9: 下载模型（2 分钟）

运行下载单元格：

```python
# 打包模型
!zip -r sd35_lora_weights.zip ./sd35-lora-output

# 下载
from google.colab import files
files.download('sd35_lora_weights.zip')
```

模型权重（约 50 MB）会下载到本地。

---

### 步骤 10: 本地使用（可选）

在本地环境中使用训练好的模型：

```python
from diffusers import StableDiffusion3Pipeline
from peft import PeftModel
import torch

# 加载基础模型
pipe = StableDiffusion3Pipeline.from_pretrained(
    "stabilityai/stable-diffusion-3.5-medium",
    torch_dtype=torch.float16
)

# 加载 LoRA 权重
pipe.load_lora_weights("./sd35-lora-output")
pipe.to("cuda")

# 生成图片
image = pipe(
    "sks person in a garden",
    num_inference_steps=28,
    guidance_scale=7.0
).images[0]

image.save("output.png")
```

---

## ⚙️ 配置参考

### 基础配置（T4 GPU）

```python
MODEL_NAME = "stabilityai/stable-diffusion-3.5-medium"
MAX_TRAIN_STEPS = 500
LEARNING_RATE = 1e-4
TRAIN_BATCH_SIZE = 1
RESOLUTION = 512
LORA_RANK = 16
```

### 高级配置（V100/A100）

```python
MODEL_NAME = "stabilityai/stable-diffusion-3.5-large"
MAX_TRAIN_STEPS = 800
LEARNING_RATE = 1e-4
TRAIN_BATCH_SIZE = 2
RESOLUTION = 1024
LORA_RANK = 32
```

---

## 📊 时间估算

| 步骤 | 时间 |
|------|------|
| 环境准备 | 2 分钟 |
| 安装依赖 | 5 分钟 |
| HF 认证 | 1 分钟 |
| 配置训练 | 1 分钟 |
| 准备数据 | 5 分钟 |
| 生成类别图片 | 10 分钟 |
| **训练** | **30-60 分钟** |
| 测试模型 | 5 分钟 |
| 下载模型 | 2 分钟 |
| **总计** | **~60-90 分钟** |

---

## 💡 提示词示例

### 人物肖像

```
训练提示词: "a photo of sks person"

生成提示词:
- "sks person wearing glasses"
- "sks person in professional attire"
- "portrait of sks person, studio lighting"
- "sks person smiling, outdoor photo"
```

### 宠物

```
训练提示词: "a photo of sks dog"

生成提示词:
- "sks dog playing with ball"
- "sks dog in snow"
- "sks dog wearing a bandana"
```

### 产品

```
训练提示词: "a photo of sks product"

生成提示词:
- "sks product on white background"
- "sks product in modern interior"
- "advertisement photo of sks product"
```

---

## 🐛 问题排查

### 显存不足

```python
# 减小分辨率
RESOLUTION = 256

# 或使用 Medium 模型
MODEL_NAME = "stabilityai/stable-diffusion-3.5-medium"
```

### Token 无效

1. 重新生成 Token（确保选择 Write 权限）
2. 接受模型许可
3. 重新登录

### 图片上传失败

1. 检查图片格式（仅 JPG/PNG）
2. 检查文件大小（<5MB/张）
3. 使用 URL 下载方式

### 训练中断

1. 检查 Colab 会话状态
2. 查看 `./sd35-lora-output` 目录
3. 从最新检查点继续训练

---

## 🎯 优化技巧

### 提升质量

1. **增加训练图片**（15-20 张）
2. **增加训练步数**（800-1000）
3. **提高分辨率**（1024）
4. **使用高质量图片**

### 节省时间

1. **减少训练步数**（300-400）
2. **减小分辨率**（256-384）
3. **减少类别图片**（20-30 张）

### 节省显存

1. **启用梯度检查点**
2. **使用 8-bit Adam**
3. **减小批次大小**
4. **降低分辨率**

---

## 🎓 进阶教程

完成基础训练后，您可以：

- 📖 [远程控制训练](REMOTE_CONTROL_GUIDE.md)
- 🎨 [提示词工程](docs/PROMPT_ENGINEERING.md)
- 🔧 [参数调优](docs/TRAINING_PARAMS.md)
- 💡 [最佳实践](BEST_PRACTICES.md)

---

**现在开始您的第一次训练吧！** 🚀✨
