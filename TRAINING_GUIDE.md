# Chat-嬛嬛 LoRA 微调训练完全指南

本指南提供了详细的步骤来执行 Chat-嬛嬛项目的 LoRA 微调训练。

## 目录

1. [环境要求](#环境要求)
2. [快速开始](#快速开始)
3. [详细步骤](#详细步骤)
4. [训练配置说明](#训练配置说明)
5. [训练结果分析](#训练结果分析)
6. [常见问题](#常见问题)

---

## 环境要求

### 硬件要求

- **GPU**: NVIDIA GPU，显存 ≥ 12GB（推荐 RTX 3060 12GB 或更高）
- **内存**: ≥ 16GB RAM
- **存储**: ≥ 50GB 可用空间

### 软件要求

```
操作系统: Ubuntu 22.04 (推荐) 或其他 Linux 发行版
Python: 3.11+ (推荐 3.12)
CUDA: 12.1+
PyTorch: 2.3.0+
```

### 依赖包

所有依赖已列在 `requirements.txt` 中：

```bash
pip install -r requirements.txt
```

核心依赖包括：
- `transformers==4.43.1` - Hugging Face Transformers
- `peft==0.11.1` - Parameter-Efficient Fine-Tuning (LoRA)
- `torch>=2.3.0` - PyTorch 深度学习框架
- `datasets==2.20.0` - 数据集处理
- `accelerate==0.32.1` - 分布式训练加速
- `modelscope==1.16.1` - 模型下载和管理

---

## 快速开始

### 方法一：使用自动化脚本（推荐）

```bash
# 1. 克隆仓库（如果还没有）
git clone https://github.com/KMnO4-zx/huanhuan-chat.git
cd huanhuan-chat

# 2. 运行自动化训练脚本
bash run_training.sh
```

脚本会自动完成：
- ✓ 环境检查（Python、GPU、CUDA）
- ✓ 依赖安装确认
- ✓ 模型和数据验证
- ✓ 训练执行
- ✓ 结果保存和总结

### 方法二：手动执行

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 下载基础模型（如果还没有）
python download_model.py  # 见下方"模型下载"部分

# 3. 确认训练数据存在
ls -lh ./dataset/train/lora/huanhuan.json

# 4. 开始训练
python train.py
```

---

## 详细步骤

### 步骤 1: 环境准备

#### 1.1 安装 Python 环境

```bash
# 检查 Python 版本
python3 --version  # 应该 >= 3.11

# 如果需要安装 Python 3.12
sudo apt update
sudo apt install python3.12 python3.12-venv python3.12-dev
```

#### 1.2 安装 PyTorch (CUDA 版本)

```bash
# 对于 CUDA 12.1
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

#### 1.3 验证 GPU 可用性

```bash
# 检查 NVIDIA 驱动
nvidia-smi

# 检查 PyTorch 是否能识别 GPU
python3 -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU count: {torch.cuda.device_count()}')"
```

期望输出：
```
CUDA available: True
GPU count: 1
```

### 步骤 2: 下载基础模型

#### 方法一：使用 ModelScope（推荐，国内用户）

创建 `download_model.py` 文件：

```python
from modelscope import snapshot_download

# 下载 LLaMA 3.1 8B Instruct 模型
model_dir = snapshot_download(
    'LLM-Research/Meta-Llama-3.1-8B-Instruct',
    cache_dir='./LLM-Research',
    revision='master'
)

print(f"模型已下载到: {model_dir}")
```

运行：
```bash
python download_model.py
```

#### 方法二：使用 Hugging Face

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "meta-llama/Meta-Llama-3.1-8B-Instruct"
save_dir = "./LLM-Research/Meta-Llama-3___1-8B-Instruct"

# 下载模型
model = AutoModelForCausalLM.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# 保存到本地
model.save_pretrained(save_dir)
tokenizer.save_pretrained(save_dir)

print(f"模型已保存到: {save_dir}")
```

### 步骤 3: 准备训练数据

训练数据应该已经存在于 `./dataset/train/lora/huanhuan.json`。

#### 数据格式

```json
[
    {
        "instruction": "对话上下文或问题",
        "input": "",
        "output": "甄嬛的回答"
    },
    {
        "instruction": "小姐，别的秀女都在求中选，唯有咱们小姐想被撂牌子...",
        "input": "",
        "output": "嘘——都说许愿说破是不灵的。"
    }
]
```

#### 数据统计

```bash
# 查看数据文件大小
du -h ./dataset/train/lora/huanhuan.json

# 统计数据条数
python3 -c "import json; data=json.load(open('./dataset/train/lora/huanhuan.json')); print(f'训练样本数: {len(data)}')"
```

期望输出：`训练样本数: 5930`

### 步骤 4: 修改训练配置（可选）

编辑 `train.py` 来调整训练超参数：

```python
# LoRA 配置
config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    inference_mode=False,
    r=8,           # LoRA 秩 (越大训练参数越多)
    lora_alpha=32, # LoRA alpha
    lora_dropout=0.1  # Dropout 比例
)

# 训练参数
args = TrainingArguments(
    output_dir="./output/llama3_1_instruct_lora",
    per_device_train_batch_size=4,      # 批次大小
    gradient_accumulation_steps=4,      # 梯度累积步数
    logging_steps=10,                   # 日志记录间隔
    num_train_epochs=3,                 # 训练轮数
    save_steps=100,                     # 保存检查点间隔
    learning_rate=1e-4,                 # 学习率
    save_on_each_node=True,
    gradient_checkpointing=True         # 梯度检查点（节省显存）
)
```

### 步骤 5: 开始训练

```bash
# 方法一：使用自动化脚本
bash run_training.sh

# 方法二：直接运行训练脚本
python3 train.py
```

#### 训练过程监控

训练过程中，您会看到类似以下的输出：

```
trainable params: 20,971,520 || all params: 8,050,740,224 || trainable%: 0.2604
{'loss': 6.1213, 'learning_rate': 4.998e-05, 'epoch': 0.04}
{'loss': 5.6448, 'learning_rate': 4.994e-05, 'epoch': 0.09}
{'loss': 5.1674, 'learning_rate': 4.988e-05, 'epoch': 0.13}
...
{'loss': 3.4308, 'learning_rate': 1.278e-09, 'epoch': 3.99}
{'train_runtime': 1151.8989, 'train_samples_per_second': 12.949}
```

**关键指标：**
- `trainable params`: LoRA 可训练参数数量
- `trainable%`: 可训练参数占比（LoRA 的优势是参数量小）
- `loss`: 损失值（应该逐渐下降）
- `epoch`: 当前训练轮次

### 步骤 6: 训练结果

训练完成后，输出文件会保存在 `./output/llama3_1_instruct_lora/` 目录：

```
./output/llama3_1_instruct_lora/
├── adapter_config.json      # LoRA 适配器配置
├── adapter_model.bin        # LoRA 权重 (~7.5 MB)
├── trainer_state.json       # 训练状态
├── train_results.json       # 训练结果总结
├── trainer_log.jsonl        # 详细训练日志
└── training_args.bin        # 训练参数
```

#### 查看训练结果

```bash
# 查看最终训练结果
cat ./output/llama3_1_instruct_lora/train_results.json

# 查看训练日志
tail -50 ./output/llama3_1_instruct_lora/trainer_log.jsonl
```

---

## 训练配置说明

### LoRA 配置参数

| 参数 | 值 | 说明 |
|------|-----|------|
| `r` (rank) | 8 | LoRA 秩，控制低秩矩阵的维度。越大表示模型容量越大，但训练参数也越多。推荐值：4-16 |
| `lora_alpha` | 32 | LoRA 缩放因子，通常设置为 r 的 2-4 倍 |
| `lora_dropout` | 0.1 | Dropout 比例，用于防止过拟合 |
| `target_modules` | q_proj, k_proj, v_proj, ... | 应用 LoRA 的目标模块（注意力层的投影矩阵） |

### 训练超参数

| 参数 | 值 | 说明 |
|------|-----|------|
| `per_device_train_batch_size` | 4 | 每个 GPU 的批次大小。根据显存调整 |
| `gradient_accumulation_steps` | 4 | 梯度累积步数。有效批次大小 = batch_size × accumulation_steps |
| `num_train_epochs` | 3 | 训练轮数 |
| `learning_rate` | 1e-4 | 学习率。LoRA 微调通常使用较大的学习率 |
| `max_length` | 384 | 最大序列长度 |
| `save_steps` | 100 | 每多少步保存一次检查点 |
| `logging_steps` | 10 | 每多少步记录一次日志 |

### 显存优化技巧

如果遇到 CUDA Out of Memory 错误，可以尝试：

1. **减小批次大小**：
   ```python
   per_device_train_batch_size=2  # 或 1
   ```

2. **增加梯度累积步数**（保持有效批次大小不变）：
   ```python
   gradient_accumulation_steps=8  # 或 16
   ```

3. **启用梯度检查点**（已默认启用）：
   ```python
   gradient_checkpointing=True
   ```

4. **减小 LoRA 秩**：
   ```python
   r=4  # 从 8 减到 4
   ```

5. **使用混合精度训练**：
   ```python
   fp16=True  # 或 bf16=True
   ```

---

## 训练结果分析

### 查看训练曲线

#### 损失曲线

```python
import json
import matplotlib.pyplot as plt

# 读取训练日志
with open('./output/llama3_1_instruct_lora/trainer_log.jsonl', 'r') as f:
    logs = [json.loads(line) for line in f]

# 提取损失值
steps = [log['current_steps'] for log in logs]
losses = [log['loss'] for log in logs]

# 绘制损失曲线
plt.figure(figsize=(10, 6))
plt.plot(steps, losses)
plt.xlabel('Training Steps')
plt.ylabel('Loss')
plt.title('Training Loss Curve')
plt.grid(True)
plt.savefig('training_loss.png')
plt.show()
```

#### 学习率曲线

```python
learning_rates = [log['learning_rate'] for log in logs]

plt.figure(figsize=(10, 6))
plt.plot(steps, learning_rates)
plt.xlabel('Training Steps')
plt.ylabel('Learning Rate')
plt.title('Learning Rate Schedule')
plt.grid(True)
plt.savefig('learning_rate.png')
plt.show()
```

### 评估训练质量

好的训练应该具有以下特征：

1. **损失下降**：loss 从初始的 6+ 降到 3-4 左右
2. **平滑收敛**：损失曲线平滑下降，没有剧烈波动
3. **不过拟合**：如果有验证集，验证损失应该接近训练损失

#### 查看最终结果

```bash
cat ./output/llama3_1_instruct_lora/train_results.json
```

期望输出：
```json
{
    "epoch": 4.0,
    "train_loss": 3.6258593383265154,
    "train_runtime": 1151.8989,
    "train_samples_per_second": 12.949,
    "train_steps_per_second": 0.809
}
```

**关键指标解读：**
- `train_loss`: 最终训练损失（3.62 表示良好收敛）
- `train_runtime`: 训练总时长（1151 秒 ≈ 19 分钟）
- `train_samples_per_second`: 训练速度（12.9 样本/秒）

---

## 使用训练好的模型

### 推理示例

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# 1. 加载基础模型
base_model_path = './LLM-Research/Meta-Llama-3___1-8B-Instruct'
model = AutoModelForCausalLM.from_pretrained(
    base_model_path,
    device_map="auto",
    torch_dtype=torch.bfloat16
).eval()

# 2. 加载 LoRA 适配器
lora_path = './output/llama3_1_instruct_lora'
model = PeftModel.from_pretrained(model, lora_path)

# 3. 加载 tokenizer
tokenizer = AutoTokenizer.from_pretrained(base_model_path)

# 4. 构建对话
messages = [
    {"role": "system", "content": "假设你是皇帝身边的女人--甄嬛。"},
    {"role": "user", "content": "你是谁？"}
]

# 5. 应用聊天模板
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

# 6. 生成回复
inputs = tokenizer(text, return_tensors="pt").to(model.device)
outputs = model.generate(
    **inputs,
    max_new_tokens=256,
    temperature=0.7,
    top_p=0.9,
    do_sample=True
)

# 7. 解码输出
response = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(response)
```

### 合并 LoRA 权重（可选）

如果需要部署，可以将 LoRA 权重合并到基础模型：

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

# 加载基础模型和 LoRA
base_model = AutoModelForCausalLM.from_pretrained('./LLM-Research/Meta-Llama-3___1-8B-Instruct')
lora_model = PeftModel.from_pretrained(base_model, './output/llama3_1_instruct_lora')

# 合并权重
merged_model = lora_model.merge_and_unload()

# 保存完整模型
merged_model.save_pretrained('./output/merged_model')
```

---

## 常见问题

### Q1: CUDA Out of Memory 错误

**问题**：训练时出现 `RuntimeError: CUDA out of memory`

**解决方案**：
```python
# 方法1：减小批次大小
per_device_train_batch_size=1

# 方法2：增加梯度累积
gradient_accumulation_steps=16

# 方法3：减小序列长度
MAX_LENGTH = 256  # 从 384 减到 256

# 方法4：减小 LoRA 秩
r=4  # 从 8 减到 4
```

### Q2: 训练速度慢

**问题**：训练速度很慢，每步需要很长时间

**解决方案**：
1. 确保使用 GPU：`nvidia-smi` 查看 GPU 利用率
2. 启用混合精度训练：`fp16=True` 或 `bf16=True`
3. 检查数据预处理：确保数据已经预处理好，不是在训练时处理
4. 使用更快的数据加载：`dataloader_num_workers=4`

### Q3: 损失不下降或不收敛

**问题**：训练时损失值一直很高或波动剧烈

**解决方案**：
1. **检查数据质量**：确保训练数据格式正确
2. **调整学习率**：尝试 `5e-5` 或 `2e-4`
3. **增加训练轮数**：从 3 增加到 5 或 10
4. **检查梯度**：添加梯度裁剪 `max_grad_norm=1.0`

### Q4: 模型输出质量不好

**问题**：训练完成但模型回答质量差

**解决方案**：
1. **增加训练数据**：5930 个样本可能不够，考虑增加到 10k+
2. **调整 prompt**：优化 system prompt 使其更符合角色设定
3. **增加训练轮数**：从 3 增加到 5-10 轮
4. **调整生成参数**：
   ```python
   temperature=0.7  # 控制随机性
   top_p=0.9        # 核采样
   repetition_penalty=1.1  # 避免重复
   ```

### Q5: 模型文件找不到

**问题**：`FileNotFoundError: ./LLM-Research/Meta-Llama-3___1-8B-Instruct`

**解决方案**：
确保模型目录结构正确：
```
./LLM-Research/Meta-Llama-3___1-8B-Instruct/
├── config.json
├── tokenizer_config.json
├── tokenizer.json
├── special_tokens_map.json
├── pytorch_model.bin (或 model.safetensors)
└── ...
```

如果模型路径不同，修改 `train.py` 中的路径。

### Q6: 依赖包版本冲突

**问题**：安装依赖时出现版本冲突

**解决方案**：
```bash
# 创建新的虚拟环境
python3 -m venv venv
source venv/bin/activate

# 升级 pip
pip install --upgrade pip

# 按顺序安装
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers==4.43.1
pip install peft==0.11.1
pip install datasets==2.20.0
pip install accelerate==0.32.1
pip install modelscope==1.16.1
```

---

## 进阶内容

### 使用不同的基础模型

项目支持切换到其他 LLaMA 系列或兼容的模型：

```python
# 在 train.py 中修改模型路径
model = AutoModelForCausalLM.from_pretrained(
    './path/to/your/model',  # 改为你的模型路径
    device_map="auto",
    torch_dtype=torch.bfloat16
)
```

支持的模型：
- LLaMA 3.1 系列（8B, 70B）
- LLaMA 2 系列
- Qwen 系列
- ChatGLM 系列（需要调整 target_modules）

### 多 GPU 训练

如果有多个 GPU，可以使用 accelerate 进行分布式训练：

```bash
# 配置 accelerate
accelerate config

# 使用 accelerate 启动训练
accelerate launch train.py
```

### 使用自定义数据集

替换训练数据：

1. 准备 JSON 格式数据：
   ```json
   [
       {"instruction": "问题1", "input": "", "output": "回答1"},
       {"instruction": "问题2", "input": "", "output": "回答2"}
   ]
   ```

2. 修改 `train.py` 中的数据路径：
   ```python
   df = pd.read_json('./path/to/your/data.json')
   ```

3. 调整 system prompt（如果需要）：
   ```python
   instruction = tokenizer(f"<|begin_of_text|>...\n\n你的角色设定<|eot_id|>...")
   ```

---

## 资源链接

- **项目 GitHub**: https://github.com/KMnO4-zx/huanhuan-chat
- **模型下载 (ModelScope)**: https://modelscope.cn/models/LLM-Research/Meta-Llama-3.1-8B-Instruct
- **Hugging Face Transformers 文档**: https://huggingface.co/docs/transformers
- **PEFT (LoRA) 文档**: https://huggingface.co/docs/peft
- **LoRA 论文**: https://arxiv.org/abs/2106.09685

---

## 总结

本指南涵盖了从环境准备到模型推理的完整 LoRA 微调流程。关键步骤：

1. ✅ 准备 GPU 环境和依赖
2. ✅ 下载 LLaMA 3.1 8B Instruct 基础模型
3. ✅ 准备训练数据（JSON 格式）
4. ✅ 配置 LoRA 和训练参数
5. ✅ 执行训练（~20 分钟）
6. ✅ 加载训练好的模型进行推理

**快速启动命令**：
```bash
bash run_training.sh
```

祝训练顺利！🎉
