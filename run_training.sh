#!/bin/bash

# Chat-嬛嬛 LoRA 微调训练脚本
# 此脚本用于自动化设置环境并执行训练

set -e  # 遇到错误立即退出

echo "================================================"
echo "Chat-嬛嬛 LoRA 微调训练启动脚本"
echo "================================================"
echo ""

# 检查 Python 版本
echo "检查 Python 版本..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "当前 Python 版本: $python_version"

# 检查 CUDA 是否可用
echo ""
echo "检查 GPU 和 CUDA..."
if command -v nvidia-smi &> /dev/null; then
    echo "GPU 信息:"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    echo ""
    nvidia-smi --query-gpu=driver_version,cuda_version --format=csv
else
    echo "警告: 未检测到 NVIDIA GPU 或 nvidia-smi 命令不可用"
    echo "LoRA 微调需要 GPU 支持，请确保在有 GPU 的环境中运行此脚本"
    read -p "是否继续? (y/N): " continue_choice
    if [[ ! $continue_choice =~ ^[Yy]$ ]]; then
        echo "训练已取消"
        exit 1
    fi
fi

# 检查是否已安装依赖
echo ""
echo "检查依赖包..."
if python3 -c "import transformers, torch, peft, datasets" 2>/dev/null; then
    echo "✓ 核心依赖已安装"
    echo "  - transformers: $(python3 -c 'import transformers; print(transformers.__version__)')"
    echo "  - torch: $(python3 -c 'import torch; print(torch.__version__)')"
    echo "  - peft: $(python3 -c 'import peft; print(peft.__version__)')"
    echo "  - datasets: $(python3 -c 'import datasets; print(datasets.__version__)')"
else
    echo "依赖包未安装或不完整"
    read -p "是否现在安装依赖? (Y/n): " install_choice
    if [[ ! $install_choice =~ ^[Nn]$ ]]; then
        echo "正在安装依赖..."
        pip install -r requirements.txt
        echo "✓ 依赖安装完成"
    else
        echo "错误: 缺少必要的依赖包，无法继续训练"
        exit 1
    fi
fi

# 检查模型是否存在
echo ""
echo "检查基础模型..."
if [ -d "./LLM-Research/Meta-Llama-3___1-8B-Instruct" ]; then
    echo "✓ 找到 LLaMA 3.1 8B Instruct 模型"
else
    echo "错误: 未找到基础模型 LLaMA 3.1 8B Instruct"
    echo "请将模型下载到: ./LLM-Research/Meta-Llama-3___1-8B-Instruct"
    echo ""
    echo "模型下载方法:"
    echo "1. 从 Hugging Face: https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct"
    echo "2. 从 ModelScope: https://modelscope.cn/models/LLM-Research/Meta-Llama-3.1-8B-Instruct"
    echo ""
    echo "使用 ModelScope 下载示例:"
    echo "  from modelscope import snapshot_download"
    echo "  snapshot_download('LLM-Research/Meta-Llama-3.1-8B-Instruct', cache_dir='./LLM-Research')"
    exit 1
fi

# 检查训练数据
echo ""
echo "检查训练数据..."
if [ -f "./dataset/train/lora/huanhuan.json" ]; then
    data_size=$(du -h "./dataset/train/lora/huanhuan.json" | cut -f1)
    data_lines=$(wc -l < "./dataset/train/lora/huanhuan.json")
    echo "✓ 找到训练数据文件"
    echo "  - 文件大小: $data_size"
    echo "  - 行数: $data_lines"
else
    echo "错误: 未找到训练数据 ./dataset/train/lora/huanhuan.json"
    echo "请确保数据文件存在"
    exit 1
fi

# 创建输出目录
echo ""
echo "准备输出目录..."
output_dir="./output/llama3_1_instruct_lora_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$output_dir"
echo "✓ 输出目录: $output_dir"

# 备份旧的训练输出（如果存在）
if [ -d "./output/llama3_1_instruct_lora" ]; then
    backup_dir="./output/llama3_1_instruct_lora_backup_$(date +%Y%m%d_%H%M%S)"
    echo "备份旧的训练输出到: $backup_dir"
    mv "./output/llama3_1_instruct_lora" "$backup_dir"
fi

# 显示训练配置
echo ""
echo "================================================"
echo "训练配置概览:"
echo "================================================"
echo "模型: LLaMA 3.1 8B Instruct"
echo "微调方法: LoRA"
echo "LoRA Rank: 8"
echo "LoRA Alpha: 32"
echo "Dropout: 0.1"
echo "训练轮数: 3 epochs"
echo "批次大小: 4"
echo "梯度累积步数: 4"
echo "学习率: 1e-4"
echo "最大序列长度: 384"
echo "输出目录: $output_dir"
echo "================================================"
echo ""

read -p "是否开始训练? (Y/n): " start_choice
if [[ $start_choice =~ ^[Nn]$ ]]; then
    echo "训练已取消"
    exit 0
fi

# 开始训练
echo ""
echo "================================================"
echo "开始 LoRA 微调训练..."
echo "================================================"
echo "开始时间: $(date)"
echo ""

# 记录开始时间
start_time=$(date +%s)

# 执行训练脚本
python3 train.py

# 记录结束时间
end_time=$(date +%s)
duration=$((end_time - start_time))
hours=$((duration / 3600))
minutes=$(((duration % 3600) / 60))
seconds=$((duration % 60))

echo ""
echo "================================================"
echo "训练完成!"
echo "================================================"
echo "结束时间: $(date)"
echo "总耗时: ${hours}小时 ${minutes}分钟 ${seconds}秒"
echo ""

# 显示输出文件
echo "训练输出文件:"
if [ -d "./output/llama3_1_instruct_lora" ]; then
    ls -lh ./output/llama3_1_instruct_lora/
    echo ""
    echo "适配器权重: ./output/llama3_1_instruct_lora/adapter_model.bin"
    echo "训练日志: ./output/llama3_1_instruct_lora/trainer_log.jsonl"
    echo "训练结果: ./output/llama3_1_instruct_lora/train_results.json"
fi

echo ""
echo "训练完成! 您现在可以使用训练好的模型进行推理。"
echo "================================================"
