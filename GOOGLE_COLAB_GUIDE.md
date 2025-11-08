# Google Colab 训练指南

本指南详细介绍如何在 Google Colab 免费 GPU 上训练 Chat-嬛嬛模型。

---

## 📋 目录

1. [Google Colab 简介](#google-colab-简介)
2. [免费 GPU 资源](#免费-gpu-资源)
3. [快速开始](#快速开始)
4. [详细步骤](#详细步骤)
5. [优化技巧](#优化技巧)
6. [常见问题](#常见问题)
7. [注意事项](#注意事项)

---

## 🌟 Google Colab 简介

**Google Colab** (Colaboratory) 是 Google 提供的免费 Jupyter Notebook 环境，最大优势：

- 🎁 **完全免费**：提供免费 GPU 访问
- ☁️ **无需配置**：预装常用机器学习库
- 💾 **云端运行**：无需本地硬件
- 🔗 **集成 Google Drive**：方便文件存储
- 🤝 **易于分享**：直接分享 Notebook 链接

---

## 💻 免费 GPU 资源

### Colab 免费版提供的 GPU

| GPU 型号 | 显存 | 性能 | 可用性 |
|---------|------|------|--------|
| **Tesla T4** | 15 GB | 中等 | 最常见 |
| Tesla K80 | 12 GB | 较低 | 较少 |
| Tesla P100 | 16 GB | 较高 | 偶尔 |

**注意**：
- GPU 类型由 Google 自动分配，无法选择
- T4 是目前最常分配的 GPU
- 15GB 显存对 LLaMA 3.1 8B + LoRA 微调足够

### 使用限制

#### 免费版限制

- ⏱️ **会话时长**：最长 12 小时（闲置 90 分钟自动断开）
- 🔄 **每日限额**：约 12 小时 GPU 使用时间（非固定）
- 💾 **内存**：标准 RAM ~13GB，高 RAM ~26GB
- 📦 **存储**：临时存储，会话结束后清空

#### Colab Pro/Pro+ (付费版)

| 特性 | 免费版 | Pro ($9.99/月) | Pro+ ($49.99/月) |
|------|-------|---------------|-----------------|
| GPU 类型 | T4 | T4/V100 | V100/A100 |
| 会话时长 | 12 小时 | 24 小时 | 24 小时 |
| 后台执行 | ❌ | ✅ | ✅ |
| 优先 GPU | ❌ | ✅ | ✅ |
| RAM | 标准 | 高 | 超高 |

**对于 Chat-嬛嬛训练**：免费版完全够用！

---

## 🚀 快速开始

### 方法一：使用预制 Notebook（最简单）

1. **打开 Notebook**：
   - 访问：[Chat_Huanhuan_Google_Colab_Training.ipynb](https://colab.research.google.com/)
   - 或从 GitHub 导入：`文件` → `打开 Notebook` → `GitHub` → 输入仓库 URL

2. **设置 GPU**：
   - 点击 `运行时` → `更改运行时类型`
   - 硬件加速器：选择 `T4 GPU`
   - 运行时规格：选择 `高 RAM`（如果可用）

3. **按顺序运行所有单元格**：
   - 点击 `运行时` → `全部运行`
   - 或者逐个运行每个单元格（推荐，便于理解）

4. **等待训练完成**：
   - 预计总时间：30-40 分钟
   - 包括环境配置（~10 分钟）+ 训练（~20-30 分钟）

### 方法二：从零开始（学习用）

参见下面的[详细步骤](#详细步骤)。

---

## 📝 详细步骤

### 步骤 1: 创建新 Notebook

1. 访问 [Google Colab](https://colab.research.google.com/)
2. 点击 `文件` → `新建笔记本`
3. 重命名为 `Chat_Huanhuan_Training`

### 步骤 2: 设置 GPU

```python
# 在第一个单元格中运行
!nvidia-smi
```

如果看不到 GPU 信息：
1. 点击 `运行时` → `更改运行时类型`
2. 硬件加速器：选择 `T4 GPU`
3. 保存

### 步骤 3: 检查环境

```python
import torch

print(f"PyTorch 版本: {torch.__version__}")
print(f"CUDA 可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA 版本: {torch.version.cuda}")
    print(f"GPU 设备: {torch.cuda.get_device_name(0)}")
    print(f"GPU 显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
```

期望输出：
```
PyTorch 版本: 2.x.x
CUDA 可用: True
CUDA 版本: 12.x
GPU 设备: Tesla T4
GPU 显存: 14.75 GB
```

### 步骤 4: 安装依赖

```python
# 安装核心库
!pip install -q transformers==4.43.1
!pip install -q accelerate==0.32.1
!pip install -q peft==0.11.1
!pip install -q datasets==2.20.0
!pip install -q bitsandbytes  # 用于量化

print("✓ 依赖安装完成！")
```

### 步骤 5: 克隆项目

```python
# 克隆 GitHub 仓库
!git clone https://github.com/KMnO4-zx/huanhuan-chat.git
%cd huanhuan-chat

# 查看项目结构
!ls -lh
```

### 步骤 6: 下载基础模型

```python
from huggingface_hub import snapshot_download

# 创建模型目录
!mkdir -p ./LLM-Research

print("开始下载 LLaMA 3.1 8B Instruct 模型...")
print("预计需要 5-10 分钟，请耐心等待...\\n")

model_path = snapshot_download(
    repo_id="meta-llama/Meta-Llama-3.1-8B-Instruct",
    cache_dir="./LLM-Research",
    local_dir="./LLM-Research/Meta-Llama-3___1-8B-Instruct",
    local_dir_use_symlinks=False
)

print(f"\\n✓ 模型下载完成！路径: {model_path}")
```

**提示**：
- 如果下载速度慢，可以使用镜像站点
- 首次下载约 16 GB，需要时间
- Colab 会缓存模型，下次运行会快很多

### 步骤 7: 检查训练数据

```python
import json

data_path = './dataset/train/lora/huanhuan.json'

with open(data_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

print(f"✓ 训练数据样本数: {len(data)}")
print(f"\\n示例数据:")
print(json.dumps(data[0], ensure_ascii=False, indent=2))
```

### 步骤 8: 配置训练参数

```python
# 针对 T4 GPU 优化的配置
CONFIG = {
    'model_path': './LLM-Research/Meta-Llama-3___1-8B-Instruct',
    'data_path': './dataset/train/lora/huanhuan.json',
    'output_dir': './output/llama3_1_instruct_lora_colab',

    # LoRA 配置
    'lora_r': 8,
    'lora_alpha': 32,
    'lora_dropout': 0.1,

    # 训练参数
    'per_device_train_batch_size': 4,
    'gradient_accumulation_steps': 4,
    'num_train_epochs': 3,
    'learning_rate': 1e-4,
    'max_length': 384,

    # 优化
    'bf16': True,
    'gradient_checkpointing': True,
}
```

### 步骤 9: 运行训练

```python
from datasets import Dataset
import pandas as pd
import torch
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    DataCollatorForSeq2Seq, TrainingArguments, Trainer
)
from peft import LoraConfig, TaskType, get_peft_model

print("="*60)
print("开始 LoRA 微调训练")
print("="*60)

# 加载模型和 tokenizer
tokenizer = AutoTokenizer.from_pretrained(CONFIG['model_path'])
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    CONFIG['model_path'],
    device_map="auto",
    torch_dtype=torch.bfloat16
)
model.enable_input_require_grads()

# 加载数据
df = pd.read_json(CONFIG['data_path'])
ds = Dataset.from_pandas(df)

# 数据处理函数
def process_func(example):
    MAX_LENGTH = CONFIG['max_length']
    instruction = tokenizer(
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\\n\\n"
        f"现在你要扮演皇帝身边的女人--甄嬛<|eot_id|><|start_header_id|>user<|end_header_id|>\\n\\n"
        f"{example['instruction'] + example['input']}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\\n\\n",
        add_special_tokens=False
    )
    response = tokenizer(f"{example['output']}<|eot_id|>", add_special_tokens=False)
    input_ids = instruction["input_ids"] + response["input_ids"] + [tokenizer.pad_token_id]
    attention_mask = instruction["attention_mask"] + response["attention_mask"] + [1]
    labels = [-100] * len(instruction["input_ids"]) + response["input_ids"] + [tokenizer.pad_token_id]

    if len(input_ids) > MAX_LENGTH:
        input_ids = input_ids[:MAX_LENGTH]
        attention_mask = attention_mask[:MAX_LENGTH]
        labels = labels[:MAX_LENGTH]

    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

tokenized_id = ds.map(process_func, remove_columns=ds.column_names)

# 配置 LoRA
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    r=CONFIG['lora_r'],
    lora_alpha=CONFIG['lora_alpha'],
    lora_dropout=CONFIG['lora_dropout']
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# 训练参数
training_args = TrainingArguments(
    output_dir=CONFIG['output_dir'],
    per_device_train_batch_size=CONFIG['per_device_train_batch_size'],
    gradient_accumulation_steps=CONFIG['gradient_accumulation_steps'],
    num_train_epochs=CONFIG['num_train_epochs'],
    learning_rate=CONFIG['learning_rate'],
    bf16=CONFIG['bf16'],
    gradient_checkpointing=CONFIG['gradient_checkpointing'],
    logging_steps=10,
    save_steps=100,
    report_to='none'
)

# 开始训练
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_id,
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True)
)

trainer.train()

print("\\n训练完成！")
```

### 步骤 10: 查看结果

```python
import json

# 查看训练结果
!ls -lh {CONFIG['output_dir']}

# 读取训练指标
with open(f"{CONFIG['output_dir']}/train_results.json", 'r') as f:
    results = json.load(f)

print("\\n训练结果:")
print(json.dumps(results, indent=2))
```

### 步骤 11: 测试推理

```python
from peft import PeftModel

# 加载训练好的模型
base_model = AutoModelForCausalLM.from_pretrained(
    CONFIG['model_path'],
    device_map="auto",
    torch_dtype=torch.bfloat16
).eval()

model = PeftModel.from_pretrained(base_model, CONFIG['output_dir'])

# 测试对话
def chat(prompt):
    messages = [
        {"role": "system", "content": "假设你是皇帝身边的女人--甄嬛。"},
        {"role": "user", "content": prompt}
    ]

    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=256, temperature=0.7, top_p=0.9)

    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# 测试
test_prompts = ["你是谁？", "最近宫里可有什么新鲜事？"]
for prompt in test_prompts:
    print(f"\\n问: {prompt}")
    print(f"答: {chat(prompt)}")
```

### 步骤 12: 下载模型

```python
# 打包模型文件
!zip -r huanhuan_lora_weights.zip {CONFIG['output_dir']}

# 下载到本地
from google.colab import files
files.download('huanhuan_lora_weights.zip')
```

---

## ⚡ 优化技巧

### 1. 防止会话断开

Colab 闲置 90 分钟会自动断开。解决方案：

#### 方法一：定期交互

```python
# 在训练单元格后添加
from IPython.display import Javascript
display(Javascript('''
  setInterval(() => {
    document.querySelector('colab-toolbar-button#connect').click();
  }, 60000);  // 每分钟点击一次
'''))
```

#### 方法二：播放音频

```python
from IPython.display import Audio, display
import numpy as np

# 每小时播放无声音频
rate = 16000
data = np.random.uniform(-1, 1, rate)
display(Audio(data, rate=rate, autoplay=True))
```

### 2. 使用 Google Drive 持久化

```python
# 挂载 Google Drive
from google.colab import drive
drive.mount('/content/drive')

# 将输出保存到 Drive
output_dir = '/content/drive/MyDrive/huanhuan_output'
```

### 3. 显存优化

如果遇到 OOM (Out of Memory)：

```python
# 方案1：使用 4-bit 量化
from transformers import BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    quantization_config=bnb_config,
    device_map="auto"
)

# 方案2：减小批次
per_device_train_batch_size = 2
gradient_accumulation_steps = 8

# 方案3：减小序列长度
max_length = 256
```

### 4. 加速训练

```python
# 使用混合精度
bf16 = True  # 或 fp16=True

# 增加数据加载速度
dataloader_num_workers = 2

# 使用梯度累积保持大批次
per_device_train_batch_size = 4
gradient_accumulation_steps = 4  # 有效批次 = 16
```

### 5. 检查点保存

```python
# 更频繁保存（防止会话断开）
save_steps = 50

# 保存到 Google Drive
output_dir = '/content/drive/MyDrive/checkpoints'
```

---

## 🐛 常见问题

### Q1: GPU 不可用

**问题**：`torch.cuda.is_available()` 返回 `False`

**解决方案**：
1. 检查运行时设置：`运行时` → `更改运行时类型` → `T4 GPU`
2. 重启运行时：`运行时` → `重新启动运行时`
3. 如果还不行，可能是 GPU 配额用完，等待几小时后重试

### Q2: 会话断开

**问题**：训练到一半会话断开

**解决方案**：
1. 使用上面的防断开技巧
2. 保存检查点到 Google Drive
3. 使用 `save_steps=50` 更频繁保存
4. 考虑升级到 Colab Pro

### Q3: 下载模型失败

**问题**：`snapshot_download` 失败或超时

**解决方案**：

```python
# 方法1：使用代理
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# 方法2：直接从 Drive 加载（如果已下载）
model_path = '/content/drive/MyDrive/models/Meta-Llama-3___1-8B-Instruct'

# 方法3：分步下载
!wget https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct/resolve/main/config.json
# ... 逐个下载文件
```

### Q4: 显存不足

**问题**：`CUDA out of memory`

**解决方案**：

```python
# 清理显存
import gc
torch.cuda.empty_cache()
gc.collect()

# 使用量化
use_4bit = True

# 减小批次
per_device_train_batch_size = 1
gradient_accumulation_steps = 16
```

### Q5: 训练太慢

**问题**：训练速度很慢

**检查**：

```python
# 确认使用了 GPU
print(model.device)  # 应该是 cuda:0

# 确认使用了混合精度
print(training_args.bf16)  # 应该是 True

# 检查批次大小
print(f"有效批次: {per_device_train_batch_size * gradient_accumulation_steps}")
```

**优化**：

```python
# 确保使用 bf16
bf16 = True

# 增加批次（如果显存允许）
per_device_train_batch_size = 6

# 启用梯度检查点
gradient_checkpointing = True
```

---

## ⚠️ 注意事项

### 使用限制

1. **会话时长**：
   - 最长 12 小时
   - 闲置 90 分钟自动断开
   - 建议在训练前关闭其他标签页

2. **每日配额**：
   - 免费版约 12 小时 GPU/天
   - 用完后需等待第二天
   - 不要滥用资源

3. **数据安全**：
   - 会话结束后临时文件会被删除
   - 重要文件务必保存到 Google Drive
   - 定期备份训练检查点

### 最佳实践

1. **使用 Google Drive**：
   ```python
   # 挂载 Drive
   from google.colab import drive
   drive.mount('/content/drive')

   # 输出保存到 Drive
   output_dir = '/content/drive/MyDrive/huanhuan_output'
   ```

2. **定期保存检查点**：
   ```python
   save_steps = 50  # 每 50 步保存一次
   ```

3. **监控资源使用**：
   ```python
   # 查看显存使用
   !nvidia-smi

   # 查看 RAM 使用
   !free -h
   ```

4. **保持会话活跃**：
   - 定期查看训练进度
   - 或使用防断开脚本

5. **合理使用资源**：
   - 不要开多个 Notebook 同时训练
   - 训练完成后释放资源
   - 尊重 Google 的资源限制

---

## 📊 性能参考

### T4 GPU 训练时间

基于 LLaMA 3.1 8B + LoRA 微调：

| 配置 | 批次大小 | 训练时间 | 显存使用 |
|------|---------|---------|---------|
| 标准 | 4 × 4 = 16 | ~25 分钟 | ~14 GB |
| 优化 | 6 × 3 = 18 | ~22 分钟 | ~14.5 GB |
| 4-bit | 8 × 2 = 16 | ~30 分钟 | ~8 GB |

### 与其他平台对比

| 平台 | GPU | 显存 | 训练时间 | 成本 |
|------|-----|------|---------|------|
| **Colab 免费** | T4 | 15 GB | ~25 分钟 | 免费 |
| Colab Pro | V100 | 16 GB | ~18 分钟 | $10/月 |
| Kaggle 免费 | P100 | 16 GB | ~20 分钟 | 免费 |
| 本地 RTX 3090 | 3090 | 24 GB | ~20 分钟 | $1,500 |
| AWS p3.2xlarge | V100 | 16 GB | ~18 分钟 | $3/小时 |

**结论**：Colab 免费版性价比极高！

---

## 🎓 总结

### Colab 优势

✅ **完全免费**：无需任何费用
✅ **无需配置**：开箱即用
✅ **云端运行**：不占用本地资源
✅ **易于分享**：直接分享 Notebook
✅ **足够性能**：T4 GPU 满足大部分需求

### 适用场景

✅ **学习和实验**：最佳选择
✅ **小规模训练**：≤13B 模型
✅ **原型开发**：快速验证想法
✅ **教学演示**：方便分享和展示
✅ **预算有限**：免费获得 GPU

### 快速开始清单

- [ ] 创建/打开 Notebook
- [ ] 设置 GPU 运行时
- [ ] 安装依赖包
- [ ] 下载模型和数据
- [ ] 配置训练参数
- [ ] 开始训练
- [ ] 保存结果到 Drive
- [ ] 下载训练好的模型

---

**开始您的 Colab 训练之旅吧！** 🚀

**Notebook 直达**: [Chat_Huanhuan_Google_Colab_Training.ipynb](https://github.com/KMnO4-zx/huanhuan-chat/blob/master/Chat_Huanhuan_Google_Colab_Training.ipynb)
