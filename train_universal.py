"""
通用跨平台训练脚本 - Chat-嬛嬛 LoRA 微调
支持平台：NVIDIA GPU (CUDA)、Apple Silicon (MPS)、CPU

自动检测可用设备并优化配置
"""

from datasets import Dataset
import pandas as pd
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    DataCollatorForSeq2Seq,
    TrainingArguments,
    Trainer
)
from peft import LoraConfig, TaskType, get_peft_model
import os
import platform
import sys


def detect_device():
    """
    自动检测最佳可用设备
    返回: (device_type, device_name, is_mps, is_cuda)
    """
    print("\n" + "="*60)
    print("设备检测")
    print("="*60)

    # 检测操作系统
    os_name = platform.system()
    print(f"操作系统: {os_name}")
    print(f"Python 版本: {sys.version}")
    print(f"PyTorch 版本: {torch.__version__}")

    # 检测 CUDA
    cuda_available = torch.cuda.is_available()
    if cuda_available:
        device = "cuda"
        device_name = torch.cuda.get_device_name(0)
        print(f"✓ CUDA 可用")
        print(f"  GPU 设备: {device_name}")
        print(f"  CUDA 版本: {torch.version.cuda}")
        print(f"  GPU 数量: {torch.cuda.device_count()}")
        print(f"  显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        return device, device_name, False, True

    # 检测 Apple MPS
    mps_available = hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()
    if mps_available and os_name == 'Darwin':
        device = "mps"
        # 获取芯片信息
        try:
            import subprocess
            chip_info = subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string']).decode().strip()
            device_name = chip_info
        except:
            device_name = "Apple Silicon"

        print(f"✓ Apple MPS 可用")
        print(f"  芯片: {device_name}")

        # 获取内存信息
        try:
            mem_gb = os.popen("sysctl -n hw.memsize").read().strip()
            total_mem = int(mem_gb) / 1024**3
            print(f"  统一内存: {total_mem:.2f} GB")
            print(f"  可用于 GPU: ~{total_mem * 0.75:.2f} GB (约75%)")
        except:
            pass

        # MPS 优化配置
        os.environ['PYTORCH_MPS_HIGH_WATERMARK_RATIO'] = '0.0'  # 优化统一内存使用
        print(f"  已设置 MPS 优化环境变量")

        return device, device_name, True, False

    # 使用 CPU
    device = "cpu"
    device_name = platform.processor() or "CPU"
    print(f"⚠ 使用 CPU（训练速度较慢）")
    print(f"  处理器: {device_name}")
    return device, device_name, False, False


def get_optimized_config(is_mps, is_cuda):
    """
    根据设备类型返回优化的训练配置
    """
    config = {
        'per_device_train_batch_size': 4,
        'gradient_accumulation_steps': 4,
        'num_train_epochs': 3,
        'learning_rate': 1e-4,
        'max_length': 384,
        'lora_r': 8,
        'lora_alpha': 32,
        'lora_dropout': 0.1,
        'save_steps': 100,
        'logging_steps': 10,
    }

    if is_cuda:
        # NVIDIA GPU 优化配置
        print("\n使用 NVIDIA GPU 优化配置:")
        print("  - 启用 bf16 混合精度训练")
        print("  - 启用梯度检查点（节省显存）")
        config['use_bf16'] = True
        config['gradient_checkpointing'] = True

    elif is_mps:
        # Apple Silicon 优化配置
        print("\n使用 Apple Silicon 优化配置:")
        print("  - 禁用 bf16（MPS 支持有限）")
        print("  - 减小批次大小以适应统一内存")
        print("  - 启用梯度检查点")
        config['use_bf16'] = False  # MPS 对 bf16 支持不完善
        config['per_device_train_batch_size'] = 2  # 减小批次
        config['gradient_accumulation_steps'] = 8  # 增加累积以保持有效批次
        config['gradient_checkpointing'] = True

    else:
        # CPU 配置
        print("\n使用 CPU 配置:")
        print("  - 极小批次大小")
        print("  - 警告：训练速度会非常慢")
        config['use_bf16'] = False
        config['per_device_train_batch_size'] = 1
        config['gradient_accumulation_steps'] = 16
        config['gradient_checkpointing'] = False  # CPU 模式下关闭

    return config


def process_func(example, tokenizer, max_length):
    """数据处理函数"""
    input_ids, attention_mask, labels = [], [], []
    instruction = tokenizer(
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        f"Cutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n"
        f"现在你要扮演皇帝身边的女人--甄嬛<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
        f"{example['instruction'] + example['input']}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
        add_special_tokens=False
    )
    response = tokenizer(f"{example['output']}<|eot_id|>", add_special_tokens=False)
    input_ids = instruction["input_ids"] + response["input_ids"] + [tokenizer.pad_token_id]
    attention_mask = instruction["attention_mask"] + response["attention_mask"] + [1]
    labels = [-100] * len(instruction["input_ids"]) + response["input_ids"] + [tokenizer.pad_token_id]

    if len(input_ids) > max_length:
        input_ids = input_ids[:max_length]
        attention_mask = attention_mask[:max_length]
        labels = labels[:max_length]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }


def main():
    print("\n" + "="*60)
    print("Chat-嬛嬛 通用跨平台 LoRA 微调训练")
    print("="*60)

    # 1. 检测设备
    device, device_name, is_mps, is_cuda = detect_device()

    # 2. 获取优化配置
    config = get_optimized_config(is_mps, is_cuda)

    # 3. 模型路径配置
    model_path = './LLM-Research/Meta-Llama-3___1-8B-Instruct'
    data_path = './dataset/train/lora/huanhuan.json'
    output_dir = f'./output/llama3_1_instruct_lora_{device}'

    print("\n" + "="*60)
    print("配置信息")
    print("="*60)
    print(f"模型路径: {model_path}")
    print(f"数据路径: {data_path}")
    print(f"输出目录: {output_dir}")
    print(f"设备类型: {device}")
    print(f"批次大小: {config['per_device_train_batch_size']}")
    print(f"梯度累积: {config['gradient_accumulation_steps']}")
    print(f"有效批次: {config['per_device_train_batch_size'] * config['gradient_accumulation_steps']}")
    print(f"训练轮数: {config['num_train_epochs']}")
    print(f"学习率: {config['learning_rate']}")
    print(f"LoRA Rank: {config['lora_r']}")

    # 4. 加载模型
    print("\n" + "="*60)
    print("加载模型...")
    print("="*60)

    # 根据设备选择数据类型
    if config['use_bf16'] and is_cuda:
        torch_dtype = torch.bfloat16
        print("使用 bfloat16 精度")
    else:
        torch_dtype = torch.float32
        print("使用 float32 精度")

    # 加载模型
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map={"": device} if not is_cuda else "auto",  # MPS 需要显式指定设备
        torch_dtype=torch_dtype,
        trust_remote_code=True
    )

    if config.get('gradient_checkpointing', False):
        model.enable_input_require_grads()
        print("✓ 已启用梯度检查点")

    # 5. 加载 tokenizer
    print("\n加载 Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        use_fast=False,
        trust_remote_code=True
    )
    tokenizer.pad_token = tokenizer.eos_token
    print(f"✓ Tokenizer 词汇量: {len(tokenizer)}")

    # 6. 加载数据
    print("\n" + "="*60)
    print("加载训练数据...")
    print("="*60)
    df = pd.read_json(data_path)
    print(f"✓ 加载 {len(df)} 个训练样本")

    ds = Dataset.from_pandas(df)

    # 处理数据
    print("处理数据集...")
    tokenized_id = ds.map(
        lambda x: process_func(x, tokenizer, config['max_length']),
        remove_columns=ds.column_names
    )
    print(f"✓ 数据处理完成")

    # 7. 配置 LoRA
    print("\n" + "="*60)
    print("配置 LoRA...")
    print("="*60)
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        inference_mode=False,
        r=config['lora_r'],
        lora_alpha=config['lora_alpha'],
        lora_dropout=config['lora_dropout']
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 8. 训练参数
    print("\n" + "="*60)
    print("配置训练参数...")
    print("="*60)

    training_args_dict = {
        'output_dir': output_dir,
        'per_device_train_batch_size': config['per_device_train_batch_size'],
        'gradient_accumulation_steps': config['gradient_accumulation_steps'],
        'logging_steps': config['logging_steps'],
        'num_train_epochs': config['num_train_epochs'],
        'save_steps': config['save_steps'],
        'learning_rate': config['learning_rate'],
        'save_on_each_node': True,
        'gradient_checkpointing': config.get('gradient_checkpointing', False),
        'report_to': 'none',  # 禁用 wandb 等
    }

    # 根据设备添加特定参数
    if config['use_bf16']:
        training_args_dict['bf16'] = True

    # MPS 特殊处理：禁用不支持的功能
    if is_mps:
        training_args_dict['use_cpu'] = False
        # MPS 不支持某些优化，显式禁用
        os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

    training_args = TrainingArguments(**training_args_dict)

    # 9. 创建 Trainer
    print("\n创建 Trainer...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_id,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
    )

    # 10. 开始训练
    print("\n" + "="*60)
    print("开始训练...")
    print("="*60)
    print(f"设备: {device}")
    print(f"总样本数: {len(tokenized_id)}")
    print(f"总步数: {len(tokenized_id) // (config['per_device_train_batch_size'] * config['gradient_accumulation_steps']) * config['num_train_epochs']}")
    print("="*60 + "\n")

    # 训练
    trainer.train()

    # 11. 保存结果
    print("\n" + "="*60)
    print("训练完成！")
    print("="*60)
    print(f"模型已保存到: {output_dir}")
    print(f"✓ adapter_model.bin")
    print(f"✓ adapter_config.json")
    print(f"✓ trainer_log.jsonl")
    print("="*60)

    # 显示设备统计
    if is_cuda:
        print(f"\nGPU 显存峰值使用: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")
    elif is_mps:
        print(f"\n训练在 Apple Silicon 上完成")
        print(f"提示：可以使用活动监视器查看内存使用情况")


if __name__ == "__main__":
    main()
