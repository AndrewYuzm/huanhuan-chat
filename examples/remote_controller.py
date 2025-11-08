#!/usr/bin/env python3
"""
远程控制器 - 从远程服务器控制 Google Colab 训练

使用方法:
    python remote_controller.py --drive-path ~/gdrive/MyDrive/colab_control

要求:
    - Google Drive 已挂载（使用 rclone 或其他工具）
    - Colab 端运行监控脚本
"""

import json
import time
import argparse
import uuid
from pathlib import Path
from datetime import datetime


class RemoteColabController:
    def __init__(self, drive_path):
        """
        初始化远程控制器

        Args:
            drive_path: Google Drive 控制目录路径
        """
        self.control_dir = Path(drive_path).expanduser()
        self.command_file = self.control_dir / 'commands.json'
        self.status_file = self.control_dir / 'status.json'
        self.log_file = self.control_dir / 'training.log'

        # 确保目录存在
        self.control_dir.mkdir(parents=True, exist_ok=True)

        print(f"✓ 控制器已初始化")
        print(f"  控制目录: {self.control_dir}")

    def send_command(self, action, **params):
        """
        发送命令到 Colab

        Args:
            action: 命令类型 (start_training, stop_training, download_model)
            **params: 命令参数
        """
        cmd_id = str(uuid.uuid4())

        # 读取现有命令
        commands = {}
        if self.command_file.exists():
            try:
                with open(self.command_file, 'r') as f:
                    commands = json.load(f)
            except json.JSONDecodeError:
                commands = {}

        # 添加新命令
        commands[cmd_id] = {
            'action': action,
            'params': params,
            'executed': False,
            'created_at': datetime.now().isoformat()
        }

        # 保存命令
        with open(self.command_file, 'w') as f:
            json.dump(commands, f, indent=2)

        print(f"\n✓ 命令已发送")
        print(f"  动作: {action}")
        print(f"  参数: {params}")
        print(f"  ID: {cmd_id}")

        return cmd_id

    def get_status(self):
        """获取 Colab 训练状态"""
        if self.status_file.exists():
            try:
                with open(self.status_file, 'r') as f:
                    return json.load(f)
            except json.JSONDecodeError:
                return {}
        return {}

    def get_logs(self, tail_lines=50):
        """获取训练日志"""
        if self.log_file.exists():
            with open(self.log_file, 'r') as f:
                lines = f.readlines()
                return ''.join(lines[-tail_lines:])
        return "No logs available"

    def wait_for_completion(self, timeout=3600, check_interval=10):
        """
        等待训练完成

        Args:
            timeout: 超时时间（秒）
            check_interval: 检查间隔（秒）
        """
        start_time = time.time()

        print(f"\n等待训练完成（最长 {timeout // 60} 分钟）...")
        print("=" * 60)

        last_progress = -1

        while time.time() - start_time < timeout:
            status = self.get_status()

            current_status = status.get('status', 'unknown')
            progress = status.get('progress', 0)
            message = status.get('message', '')

            # 仅在进度变化时打印
            if progress != last_progress:
                timestamp = datetime.now().strftime('%H:%M:%S')
                print(f"[{timestamp}] 状态: {current_status} | "
                      f"进度: {progress:.1f}% | {message}")
                last_progress = progress

            # 检查完成状态
            if current_status == 'completed':
                print("=" * 60)
                print("✓ 训练完成！")
                return True
            elif current_status == 'error':
                print("=" * 60)
                print(f"✗ 错误: {message}")
                return False

            time.sleep(check_interval)

        print("=" * 60)
        print("✗ 超时")
        return False

    def monitor_logs(self, interval=5):
        """实时监控日志"""
        print("\n开始监控日志（Ctrl+C 退出）...")
        print("=" * 60)

        last_position = 0

        try:
            while True:
                if self.log_file.exists():
                    with open(self.log_file, 'r') as f:
                        f.seek(last_position)
                        new_logs = f.read()
                        last_position = f.tell()

                    if new_logs:
                        print(new_logs, end='')

                time.sleep(interval)

        except KeyboardInterrupt:
            print("\n\n监控已停止")


def main():
    parser = argparse.ArgumentParser(description='远程控制 Google Colab 训练')

    parser.add_argument(
        '--drive-path',
        required=True,
        help='Google Drive 控制目录路径'
    )

    parser.add_argument(
        '--action',
        choices=['train', 'stop', 'status', 'logs', 'download'],
        default='train',
        help='执行的操作'
    )

    parser.add_argument(
        '--steps',
        type=int,
        default=500,
        help='训练步数'
    )

    parser.add_argument(
        '--lr',
        type=float,
        default=1e-4,
        help='学习率'
    )

    parser.add_argument(
        '--batch-size',
        type=int,
        default=1,
        help='批次大小'
    )

    parser.add_argument(
        '--monitor',
        action='store_true',
        help='实时监控日志'
    )

    args = parser.parse_args()

    # 创建控制器
    controller = RemoteColabController(args.drive_path)

    # 执行操作
    if args.action == 'train':
        # 发送训练命令
        controller.send_command(
            'start_training',
            steps=args.steps,
            learning_rate=args.lr,
            batch_size=args.batch_size
        )

        # 等待完成
        if controller.wait_for_completion():
            # 显示日志
            print("\n最近的训练日志:")
            print("=" * 60)
            print(controller.get_logs())

    elif args.action == 'stop':
        controller.send_command('stop_training')
        print("✓ 停止命令已发送")

    elif args.action == 'status':
        status = controller.get_status()
        print("\n当前状态:")
        print("=" * 60)
        print(json.dumps(status, indent=2))

    elif args.action == 'logs':
        if args.monitor:
            controller.monitor_logs()
        else:
            logs = controller.get_logs()
            print("\n训练日志:")
            print("=" * 60)
            print(logs)

    elif args.action == 'download':
        controller.send_command('download_model')
        print("✓ 下载命令已发送")


if __name__ == '__main__':
    main()
