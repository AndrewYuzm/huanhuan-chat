# 🎨 Stable Diffusion 3.5 LoRA 微调项目

基于 Google Colab 的 Stable Diffusion 3.5 图像生成模型微调完整解决方案，支持远程云服务器控制。

---

## ✨ 项目特性

- 🚀 **Google Colab 免费 GPU** - 使用免费 T4 GPU 训练
- 🎯 **LoRA 高效微调** - 低显存需求，快速训练
- 🔮 **DreamBooth 少样本学习** - 仅需 3-10 张图片
- 📡 **远程控制支持** - 从云服务器远程控制训练
- 📊 **实时监控** - 训练进度和状态实时查看
- 💾 **自动保存** - Google Drive 自动同步
- 🎨 **高质量输出** - SD 3.5 Medium/Large 支持

---

## 📊 性能指标

| 指标 | SD 3.5 Medium (T4) | SD 3.5 Large (V100) |
|------|-------------------|---------------------|
| **显存需求** | ~14 GB | ~20 GB |
| **训练时间** | ~30-40 分钟 (500 steps) | ~25-35 分钟 |
| **LoRA 权重** | ~50 MB | ~100 MB |
| **最小图片数** | 3-5 张 | 3-5 张 |
| **推荐图片数** | 10-20 张 | 10-20 张 |

---

## 🚀 快速开始

### 方法一: 直接使用 Colab Notebook（推荐）

1. **打开 Notebook**
   - 访问 Google Colab
   - 上传 `SD35_LoRA_Training_Colab.ipynb`

2. **设置 GPU**
   - 运行时 → 更改运行时类型 → T4 GPU

3. **运行训练**
   - 按顺序运行所有单元格
   - 上传训练图片（3-20 张）
   - 等待训练完成（~60 分钟）

4. **下载模型**
   - 训练完成后自动打包
   - 下载 LoRA 权重

### 方法二: 远程控制训练

详见 [远程控制指南](REMOTE_CONTROL_GUIDE.md)

---

## 📁 项目结构

```
.
├── SD35_LoRA_Training_Colab.ipynb   # 主训练 Notebook
├── REMOTE_CONTROL_GUIDE.md          # 远程控制完全指南
├── README.md                         # 本文件
├── QUICKSTART.md                     # 快速开始教程
└── examples/                         # 示例脚本
    ├── remote_controller.py          # 远程控制脚本
    ├── drive_monitor.py              # Drive 文件监控
    └── webhook_server.py             # Webhook 服务器
```

---

## 🎯 使用场景

### 场景一: 个人肖像训练

**需求**: 训练一个能生成自己肖像的 AI 模型

**步骤**:
1. 准备 10-15 张自己不同角度的照片
2. 上传到 Colab Notebook
3. 设置提示词: `"a photo of sks person"`
4. 开始训练
5. 使用: `"sks person wearing a suit"` 生成正装照

### 场景二: 艺术风格学习

**需求**: 学习特定艺术家的风格

**步骤**:
1. 收集该艺术家的 20-30 幅作品
2. 上传训练数据
3. 设置提示词: `"artwork in the style of sks artist"`
4. 训练并生成新作品

### 场景三: 产品设计

**需求**: 生成特定产品的设计图

**步骤**:
1. 准备产品多角度照片
2. 训练 LoRA 模型
3. 使用提示词生成不同场景下的产品图
4. 用于电商、广告等

---

## 📚 详细文档

### 核心文档

- 📖 **[远程控制指南](REMOTE_CONTROL_GUIDE.md)** - 5 种远程控制方案详解
- 🚀 **[快速开始教程](QUICKSTART.md)** - 10 分钟上手指南
- 💡 **[最佳实践](BEST_PRACTICES.md)** - 训练技巧和优化

### 技术文档

- 🔧 **[训练参数说明](docs/TRAINING_PARAMS.md)** - 所有参数详解
- 🎨 **[提示词工程](docs/PROMPT_ENGINEERING.md)** - 提示词编写技巧
- 🐛 **[常见问题](docs/FAQ.md)** - 问题排查指南

---

## 🛠️ 训练配置

### 基础配置

```python
# 模型选择
MODEL_NAME = "stabilityai/stable-diffusion-3.5-medium"

# 训练参数
MAX_TRAIN_STEPS = 500
LEARNING_RATE = 1e-4
TRAIN_BATCH_SIZE = 1
RESOLUTION = 512

# LoRA 配置
LORA_RANK = 16
LORA_ALPHA = 16
```

### 优化配置（高级）

```python
# 显存优化
USE_8BIT_ADAM = True
GRADIENT_CHECKPOINTING = True
MIXED_PRECISION = "fp16"

# 质量优化
WITH_PRIOR_PRESERVATION = True
NUM_CLASS_IMAGES = 50
PRIOR_LOSS_WEIGHT = 1.0
```

---

## 🔬 技术栈

### 核心库

- **diffusers** 0.30.0 - Stable Diffusion 训练
- **transformers** 4.44.0 - 模型基础
- **accelerate** 0.33.0 - 分布式训练
- **peft** 0.12.0 - LoRA 实现
- **bitsandbytes** - 量化优化

### 远程控制

- **Flask** - API 服务器
- **pyngrok** - 端口暴露（可选）
- **google-api-python-client** - Drive API
- **watchdog** - 文件监控

---

## 📡 远程控制方案

### 方案对比

| 方案 | 难度 | 安全性 | 实时性 | 推荐度 |
|------|------|--------|--------|--------|
| **Drive 文件监控** | ⭐ | ✅ 最高 | 中 | ⭐⭐⭐⭐⭐ |
| **Webhook 通知** | ⭐⭐ | ✅ 高 | 高 | ⭐⭐⭐⭐ |
| **Jupyter Kernel** | ⭐⭐⭐ | ✅ 中 | 高 | ⭐⭐⭐ |
| **REST API** | ⭐⭐⭐⭐ | ✅ 中 | 高 | ⭐⭐⭐⭐ |

### 推荐方案: Drive 文件监控

**优势**:
- ✅ 完全合规，无风险
- ✅ 实现简单，易于维护
- ✅ 支持离线控制
- ✅ 自动保存训练结果

**架构图**:

```
远程服务器                    Google Drive                  Colab
   │                              │                            │
   ├─ 写入命令文件 ──────────>    命令.json    ────────────>  读取命令
   │                              │                            │
   │                              │                            ├─ 执行训练
   │                              │                            │
   ├─ 监控状态文件 <──────────    状态.json    <────────────  更新状态
   │                              │                            │
   └─ 读取日志文件 <──────────    日志.txt     <────────────  写入日志
```

---

## 🎨 训练示例

### 示例 1: 人物肖像

```python
# 配置
INSTANCE_PROMPT = "a photo of sks person"
CLASS_PROMPT = "a photo of person"

# 上传 10-15 张个人照片

# 训练后使用
prompts = [
    "sks person wearing glasses",
    "sks person in a suit",
    "sks person smiling",
    "portrait of sks person, professional photo"
]
```

### 示例 2: 宠物照片

```python
# 配置
INSTANCE_PROMPT = "a photo of sks dog"
CLASS_PROMPT = "a photo of dog"

# 上传宠物照片

# 训练后使用
prompts = [
    "sks dog playing in park",
    "sks dog wearing a hat",
    "sks dog in snow"
]
```

### 示例 3: 产品设计

```python
# 配置
INSTANCE_PROMPT = "a photo of sks product"
CLASS_PROMPT = "a photo of product"

# 上传产品多角度照片

# 训练后使用
prompts = [
    "sks product on white background",
    "sks product in modern interior",
    "advertisement photo of sks product"
]
```

---

## 📊 训练质量优化

### 数据准备

1. **图片数量**
   - 最少: 3-5 张（可用，效果一般）
   - 推荐: 10-20 张（效果好）
   - 最佳: 20-50 张（效果最佳）

2. **图片质量**
   - ✅ 高分辨率（≥512x512）
   - ✅ 清晰无模糊
   - ✅ 光线良好
   - ✅ 多样化角度和场景

3. **图片多样性**
   - 不同角度（正面、侧面、背面）
   - 不同场景（室内、室外）
   - 不同光线（自然光、人造光）
   - 不同表情/姿态

### 超参数调优

| 参数 | 默认值 | 调优建议 |
|------|--------|----------|
| `MAX_TRAIN_STEPS` | 500 | 图片多增加到 800-1000 |
| `LEARNING_RATE` | 1e-4 | 过拟合降到 5e-5 |
| `LORA_RANK` | 16 | 需要更多细节增加到 32 |
| `RESOLUTION` | 512 | 高质量输出增加到 1024 |

---

## 🐛 常见问题

### Q1: 显存不足 (OOM)

**症状**: `CUDA out of memory`

**解决方案**:
```python
# 方法 1: 减小分辨率
RESOLUTION = 256  # 从 512 降到 256

# 方法 2: 减小批次
TRAIN_BATCH_SIZE = 1

# 方法 3: 启用梯度检查点
GRADIENT_CHECKPOINTING = True

# 方法 4: 使用 SD 3.5 Medium（而非 Large）
MODEL_NAME = "stabilityai/stable-diffusion-3.5-medium"
```

### Q2: 训练结果不理想

**症状**: 生成图片不像训练对象

**解决方案**:
1. **增加训练图片数量**（10-20 张）
2. **增加训练步数**（800-1000 steps）
3. **确保图片质量和多样性**
4. **调整提示词**（使用更具体的描述）
5. **启用 Prior Preservation**

### Q3: 训练太慢

**症状**: 每步训练时间过长

**检查**:
```python
# 确认使用了混合精度
MIXED_PRECISION = "fp16"

# 确认使用了 8-bit Adam
USE_8BIT_ADAM = True

# 检查 GPU 利用率
!nvidia-smi
```

### Q4: Colab 会话断开

**解决方案**:
1. **使用 Google Drive 自动保存**
2. **设置检查点保存**（`save_steps=100`）
3. **使用远程监控**（Webhook）
4. **升级到 Colab Pro**（更长会话时间）

---

## 🔐 安全和隐私

### 数据安全

- ✅ **私密训练**: Colab 训练环境是隔离的
- ✅ **数据保护**: 训练图片只在您的 Drive 中
- ✅ **模型私有**: LoRA 权重归您所有
- ⚠️ **不要上传敏感信息**: 避免训练包含敏感内容的图片

### API 安全

- ✅ 使用 OAuth 2.0 认证
- ✅ Token 加密存储
- ⚠️ 不要分享 HuggingFace Token
- ⚠️ 不要在公开 Notebook 中硬编码密钥

---

## 🤝 贡献指南

欢迎贡献！可以通过以下方式参与：

1. **报告 Bug** - 提交 Issue
2. **提出建议** - 功能请求
3. **改进文档** - Pull Request
4. **分享经验** - 讨论区

---

## 📄 许可证

本项目采用 MIT 许可证。详见 [LICENSE](LICENSE) 文件。

---

## 🙏 致谢

- **Stability AI** - Stable Diffusion 3.5 模型
- **Hugging Face** - Diffusers 库和训练脚本
- **Google** - Colab 免费 GPU 资源
- **社区贡献者** - 所有帮助改进项目的人

---

## 📞 联系方式

- 💬 **GitHub Issues**: [提交问题](https://github.com/your-repo/issues)
- 💬 **Discussions**: [讨论区](https://github.com/your-repo/discussions)
- 📧 **Email**: your-email@example.com

---

## 🌟 Star History

如果这个项目对您有帮助，请给个 Star ⭐

[![Star History Chart](https://api.star-history.com/svg?repos=your-repo&type=Date)](https://star-history.com/#your-repo&Date)

---

**开始您的 AI 图像创作之旅！** 🎨✨

最后更新: 2025-01-09
