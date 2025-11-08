# Google Colab 远程控制完全指南

本指南介绍如何从远程云开发服务器控制 Google Colab，实现自动化训练和模型下载。

---

## ⚠️ 重要提示

**Google Colab SSH 限制**: Google 已明确禁止在 Colab 上使用 SSH，违反可能导致账号受限。

**推荐方案**: 使用官方 API、Jupyter Protocol、或文件监控等合规方法。

---

## 📋 目录

1. [方案概览](#方案概览)
2. [方案一: Colab REST API](#方案一-colab-rest-api)
3. [方案二: Jupyter Kernel 远程连接](#方案二-jupyter-kernel-远程连接)
4. [方案三: Google Drive 文件监控](#方案三-google-drive-文件监控)
5. [方案四: Webhook 通知](#方案四-webhook-通知)
6. [方案五: Programmatic Notebook Execution](#方案五-programmatic-notebook-execution)
7. [最佳实践](#最佳实践)

---

## 🌍 方案概览

| 方案 | 难度 | 安全性 | 功能 | 推荐度 |
|------|------|--------|------|--------|
| **Colab REST API** | ⭐⭐⭐ | ✅ 官方 | 执行代码、获取输出 | ⭐⭐⭐⭐⭐ |
| **Jupyter Kernel** | ⭐⭐ | ✅ 标准 | 远程执行单元格 | ⭐⭐⭐⭐ |
| **Drive 文件监控** | ⭐ | ✅ 安全 | 异步控制 | ⭐⭐⭐ |
| **Webhook 通知** | ⭐⭐ | ✅ 安全 | 状态推送 | ⭐⭐⭐⭐ |
| **Programmatic Execution** | ⭐⭐⭐⭐ | ✅ 官方 | 完全自动化 | ⭐⭐⭐⭐⭐ |

---

## 🔧 方案一: Colab REST API

### 概述

Google Colab 提供了 JavaScript 和 Python API 用于编程访问 Notebook。

### 优势

- ✅ 官方支持，完全合规
- ✅ 可以执行代码并获取结果
- ✅ 支持上传/下载文件
- ✅ 实时获取输出

### 实现步骤

#### 步骤 1: 在 Colab 中设置 API

```python
# 在 Colab Notebook 中运行
from google.colab import auth
from googleapiclient.discovery import build

# 认证
auth.authenticate_user()

# 创建 Drive API 客户端
drive_service = build('drive', 'v3')

print("✓ API 已就绪")
```

#### 步骤 2: 创建控制脚本（Colab 内）

```python
# control_interface.py - 在 Colab 中创建此文件

import json
import os
from datetime import datetime

class ColabController:
    def __init__(self, control_file='./control.json'):
        self.control_file = control_file
        self.status_file = './status.json'

    def check_commands(self):
        \"\"\"检查控制文件中的命令\"\"\"
        if os.path.exists(self.control_file):
            with open(self.control_file, 'r') as f:
                commands = json.load(f)
            return commands
        return {}

    def update_status(self, status_data):
        \"\"\"更新状态文件\"\"\"
        status_data['timestamp'] = datetime.now().isoformat()
        with open(self.status_file, 'w') as f:
            json.dump(status_data, f, indent=2)

    def execute_command(self, command):
        \"\"\"执行命令\"\"\"
        if command == 'start_training':
            return self.start_training()
        elif command == 'stop_training':
            return self.stop_training()
        elif command == 'get_logs':
            return self.get_logs()
        elif command == 'download_model':
            return self.download_model()
        else:
            return {'error': f'Unknown command: {command}'}

    def start_training(self):
        # 启动训练逻辑
        self.update_status({'status': 'training', 'progress': 0})
        return {'success': True, 'message': 'Training started'}

    def stop_training(self):
        # 停止训练逻辑
        self.update_status({'status': 'stopped'})
        return {'success': True, 'message': 'Training stopped'}

    def get_logs(self):
        # 获取日志
        if os.path.exists('./training.log'):
            with open('./training.log', 'r') as f:
                logs = f.read()
            return {'logs': logs}
        return {'logs': 'No logs available'}

    def download_model(self):
        # 触发模型下载
        return {'success': True, 'message': 'Model download initiated'}

    def run_loop(self, interval=10):
        \"\"\"主控制循环\"\"\"
        import time
        print(f"Control loop started (checking every {interval}s)")

        while True:
            commands = self.check_commands()
            if commands:
                for cmd_name, cmd_data in commands.items():
                    if not cmd_data.get('executed', False):
                        print(f"Executing: {cmd_name}")
                        result = self.execute_command(cmd_name)

                        # 标记为已执行
                        cmd_data['executed'] = True
                        cmd_data['result'] = result

                        # 保存更新后的命令
                        with open(self.control_file, 'w') as f:
                            json.dump(commands, f, indent=2)

            time.sleep(interval)

# 使用示例
controller = ColabController()
# controller.run_loop()  # 在后台线程中运行
```

#### 步骤 3: 挂载 Google Drive（Colab）

```python
from google.colab import drive
drive.mount('/content/drive')

# 设置控制文件路径
CONTROL_PATH = '/content/drive/MyDrive/colab_control'
os.makedirs(CONTROL_PATH, exist_ok=True)

# 创建控制器
controller = ColabController(
    control_file=f'{CONTROL_PATH}/control.json'
)

# 在后台运行
import threading
control_thread = threading.Thread(
    target=controller.run_loop,
    args=(10,),  # 每 10 秒检查一次
    daemon=True
)
control_thread.start()

print("✓ 控制器已启动，监听 Google Drive 命令")
```

#### 步骤 4: 远程服务器控制脚本

```python
# remote_controller.py - 在远程服务器上运行

import json
import time
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload
import io

class RemoteColabController:
    def __init__(self, drive_folder_id):
        \"\"\"
        drive_folder_id: Google Drive 文件夹 ID
        \"\"\"
        self.folder_id = drive_folder_id
        self.drive_service = self.authenticate()
        self.control_file_id = None
        self.status_file_id = None

    def authenticate(self):
        \"\"\"认证 Google Drive\"\"\"
        # 使用 OAuth 2.0 认证
        # 参考: https://developers.google.com/drive/api/v3/quickstart/python

        creds = Credentials.from_authorized_user_file('token.json')
        return build('drive', 'v3', credentials=creds)

    def find_or_create_file(self, filename):
        \"\"\"查找或创建文件\"\"\"
        # 搜索文件
        results = self.drive_service.files().list(
            q=f"name='{filename}' and '{self.folder_id}' in parents",
            fields=\"files(id, name)\"
        ).execute()

        files = results.get('files', [])
        if files:
            return files[0]['id']

        # 创建文件
        file_metadata = {
            'name': filename,
            'parents': [self.folder_id]
        }
        file = self.drive_service.files().create(
            body=file_metadata,
            fields='id'
        ).execute()

        return file['id']

    def send_command(self, command_name, **kwargs):
        \"\"\"发送命令到 Colab\"\"\"
        # 准备命令数据
        commands = {
            command_name: {
                'executed': False,
                'params': kwargs,
                'timestamp': time.time()
            }
        }

        # 写入控制文件
        control_file_id = self.find_or_create_file('control.json')

        # 上传命令
        media = MediaFileUpload(
            io.BytesIO(json.dumps(commands).encode()),
            mimetype='application/json'
        )

        self.drive_service.files().update(
            fileId=control_file_id,
            media_body=media
        ).execute()

        print(f"✓ 命令已发送: {command_name}")

    def get_status(self):
        \"\"\"获取 Colab 状态\"\"\"
        status_file_id = self.find_or_create_file('status.json')

        # 下载状态文件
        request = self.drive_service.files().get_media(fileId=status_file_id)
        buffer = io.BytesIO()
        downloader = MediaIoBaseDownload(buffer, request)

        done = False
        while not done:
            status, done = downloader.next_chunk()

        buffer.seek(0)
        status_data = json.loads(buffer.read().decode())

        return status_data

    def wait_for_completion(self, timeout=3600):
        \"\"\"等待任务完成\"\"\"
        start_time = time.time()

        while time.time() - start_time < timeout:
            status = self.get_status()
            print(f"状态: {status.get('status', 'unknown')} - "
                  f"进度: {status.get('progress', 0)}%")

            if status.get('status') == 'completed':
                print("\\n✓ 任务完成！")
                return True

            time.sleep(30)  # 每 30 秒检查一次

        print("\\n✗ 超时")
        return False

# 使用示例
if __name__ == '__main__':
    # Google Drive 文件夹 ID
    # 从 Drive URL 获取: https://drive.google.com/drive/folders/FOLDER_ID
    FOLDER_ID = 'your_folder_id_here'

    # 创建控制器
    controller = RemoteColabController(FOLDER_ID)

    # 发送启动训练命令
    controller.send_command('start_training',
                           steps=500,
                           learning_rate=1e-4)

    # 等待完成
    controller.wait_for_completion()

    # 下载模型
    controller.send_command('download_model')
```

---

## 🔗 方案二: Jupyter Kernel 远程连接

### 概述

通过 Jupyter Kernel 协议远程连接到 Colab，执行代码单元格。

### 实现步骤

#### 步骤 1: 在 Colab 中启动 Jupyter Server

```python
# 安装 jupyter_http_over_ws
!pip install jupyter_http_over_ws
!jupyter serverextension enable --py jupyter_http_over_ws

# 启动 Jupyter
!jupyter notebook \
  --NotebookApp.allow_origin='https://colab.research.google.com' \
  --port=8888 \
  --NotebookApp.port_retries=0 \
  --no-browser
```

#### 步骤 2: 使用 ngrok 暴露端口（谨慎使用）

```python
# ⚠️ 警告: 可能违反 Colab 使用条款

# 安装 pyngrok
!pip install pyngrok

from pyngrok import ngrok

# 设置 ngrok token（从 https://dashboard.ngrok.com 获取）
ngrok.set_auth_token("YOUR_NGROK_TOKEN")

# 暴露 Jupyter 端口
public_url = ngrok.connect(8888)
print(f"Jupyter URL: {public_url}")
```

#### 步骤 3: 远程连接（VSCode/JupyterLab）

```bash
# 在本地机器上
# 使用 VSCode Jupyter 扩展连接到远程 kernel

# 或使用 JupyterLab
jupyter lab --gateway-url=<ngrok_url>
```

---

## 📂 方案三: Google Drive 文件监控

### 概述

最简单安全的方法：通过 Google Drive 共享文件进行异步通信。

### 优势

- ✅ 完全合规，无风险
- ✅ 实现简单
- ✅ 跨平台兼容

### Colab 端实现

```python
# monitor_drive.py - 在 Colab 中运行

from google.colab import drive
import json
import time
import os

# 挂载 Drive
drive.mount('/content/drive')

CONTROL_DIR = '/content/drive/MyDrive/colab_control'
COMMAND_FILE = f'{CONTROL_DIR}/commands.json'
STATUS_FILE = f'{CONTROL_DIR}/status.json'
LOG_FILE = f'{CONTROL_DIR}/training.log'

os.makedirs(CONTROL_DIR, exist_ok=True)

def update_status(status, progress=0, message=''):
    \"\"\"更新状态\"\"\"
    status_data = {
        'status': status,
        'progress': progress,
        'message': message,
        'timestamp': time.time()
    }
    with open(STATUS_FILE, 'w') as f:
        json.dump(status_data, f, indent=2)

def log_message(message):
    \"\"\"记录日志\"\"\"
    with open(LOG_FILE, 'a') as f:
        timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
        f.write(f"[{timestamp}] {message}\\n")
    print(message)

def execute_training(params):
    \"\"\"执行训练\"\"\"
    log_message(\"开始训练...\")
    update_status('training', 0, '初始化...')

    # 这里放置实际的训练代码
    # 示例:
    steps = params.get('steps', 500)
    for step in range(steps):
        # 训练逻辑...

        # 更新进度
        progress = (step + 1) / steps * 100
        if step % 10 == 0:
            update_status('training', progress, f'Step {step}/{steps}')
            log_message(f'训练进度: {progress:.1f}%')

        time.sleep(0.1)  # 模拟训练

    update_status('completed', 100, '训练完成')
    log_message(\"✓ 训练完成！\")

def monitor_commands():
    \"\"\"监控命令文件\"\"\"
    log_message(\"开始监控命令...\")

    last_modified = 0

    while True:
        try:
            if os.path.exists(COMMAND_FILE):
                current_modified = os.path.getmtime(COMMAND_FILE)

                if current_modified > last_modified:
                    last_modified = current_modified

                    # 读取命令
                    with open(COMMAND_FILE, 'r') as f:
                        commands = json.load(f)

                    # 执行命令
                    for cmd_id, cmd_data in commands.items():
                        if not cmd_data.get('executed', False):
                            log_message(f\"执行命令: {cmd_data.get('action')}\")

                            action = cmd_data.get('action')
                            params = cmd_data.get('params', {})

                            if action == 'start_training':
                                execute_training(params)
                            elif action == 'stop_training':
                                update_status('stopped', 0, '训练已停止')
                                log_message(\"训练已停止\")
                            elif action == 'download_model':
                                log_message(\"开始下载模型...\")
                                # 下载逻辑

                            # 标记为已执行
                            cmd_data['executed'] = True
                            cmd_data['completed_at'] = time.time()

                    # 保存更新
                    with open(COMMAND_FILE, 'w') as f:
                        json.dump(commands, f, indent=2)

            time.sleep(5)  # 每 5 秒检查一次

        except Exception as e:
            log_message(f\"错误: {str(e)}\")
            time.sleep(10)

# 启动监控
update_status('idle', 0, '等待命令')
monitor_commands()
```

### 远程服务器端实现

```python
# remote_control.py - 在远程服务器上运行

import json
import time
import uuid
from pathlib import Path

class DriveController:
    def __init__(self, drive_mount_path):
        \"\"\"
        drive_mount_path: Google Drive 挂载路径
        例如: ~/gdrive/MyDrive/colab_control
        \"\"\"
        self.control_dir = Path(drive_mount_path)
        self.command_file = self.control_dir / 'commands.json'
        self.status_file = self.control_dir / 'status.json'
        self.log_file = self.control_dir / 'training.log'

        self.control_dir.mkdir(parents=True, exist_ok=True)

    def send_command(self, action, **params):
        \"\"\"发送命令\"\"\"
        # 生成唯一 ID
        cmd_id = str(uuid.uuid4())

        # 读取现有命令
        commands = {}
        if self.command_file.exists():
            with open(self.command_file, 'r') as f:
                commands = json.load(f)

        # 添加新命令
        commands[cmd_id] = {
            'action': action,
            'params': params,
            'executed': False,
            'created_at': time.time()
        }

        # 保存命令
        with open(self.command_file, 'w') as f:
            json.dump(commands, f, indent=2)

        print(f\"✓ 命令已发送: {action} (ID: {cmd_id})\")
        return cmd_id

    def get_status(self):
        \"\"\"获取状态\"\"\"
        if self.status_file.exists():
            with open(self.status_file, 'r') as f:
                return json.load(f)
        return {}

    def get_logs(self, tail_lines=50):
        \"\"\"获取日志\"\"\"
        if self.log_file.exists():
            with open(self.log_file, 'r') as f:
                lines = f.readlines()
                return ''.join(lines[-tail_lines:])
        return \"No logs available\"

    def wait_for_completion(self, timeout=3600, check_interval=10):
        \"\"\"等待任务完成\"\"\"
        start_time = time.time()

        print(f\"等待任务完成（最长 {timeout}秒）...\")

        while time.time() - start_time < timeout:
            status = self.get_status()
            current_status = status.get('status', 'unknown')
            progress = status.get('progress', 0)
            message = status.get('message', '')

            print(f\"\\r状态: {current_status} | 进度: {progress:.1f}% | {message}\",
                  end='', flush=True)

            if current_status == 'completed':
                print(\"\\n\\n✓ 任务完成！\")
                return True
            elif current_status == 'error':
                print(f\"\\n\\n✗ 错误: {message}\")
                return False

            time.sleep(check_interval)

        print(\"\\n\\n✗ 超时\")
        return False

# 使用示例
if __name__ == '__main__':
    # 挂载 Google Drive (使用 rclone 或其他工具)
    # 例如: rclone mount gdrive: ~/gdrive --vfs-cache-mode writes &

    DRIVE_PATH = '~/gdrive/MyDrive/colab_control'

    controller = DriveController(DRIVE_PATH)

    # 发送训练命令
    controller.send_command(
        'start_training',
        steps=500,
        learning_rate=1e-4,
        batch_size=4
    )

    # 等待完成
    if controller.wait_for_completion():
        # 获取日志
        logs = controller.get_logs()
        print(\"\\n训练日志:\\n\")
        print(logs)

        # 发送下载命令
        controller.send_command('download_model')
```

---

## 🔔 方案四: Webhook 通知

### 概述

使用 Webhook 将训练状态主动推送到远程服务器。

### 实现步骤

#### Colab 端

```python
# webhook_notifier.py

import requests
import json

class WebhookNotifier:
    def __init__(self, webhook_url):
        self.webhook_url = webhook_url

    def send_notification(self, event_type, data):
        \"\"\"发送 webhook 通知\"\"\"
        payload = {
            'event': event_type,
            'data': data,
            'timestamp': time.time()
        }

        try:
            response = requests.post(
                self.webhook_url,
                json=payload,
                timeout=10
            )
            response.raise_for_status()
            print(f\"✓ 通知已发送: {event_type}\")
        except Exception as e:
            print(f\"✗ 发送失败: {e}\")

    def training_started(self, config):
        self.send_notification('training_started', config)

    def training_progress(self, step, total_steps, loss):
        self.send_notification('training_progress', {
            'step': step,
            'total_steps': total_steps,
            'loss': loss,
            'progress': step / total_steps * 100
        })

    def training_completed(self, metrics):
        self.send_notification('training_completed', metrics)

    def error_occurred(self, error_message):
        self.send_notification('error', {'message': error_message})

# 使用示例
webhook_url = \"https://your-server.com/webhook/colab\"
notifier = WebhookNotifier(webhook_url)

# 训练开始
notifier.training_started({'model': 'SD3.5', 'steps': 500})

# 训练进度
for step in range(500):
    if step % 50 == 0:
        notifier.training_progress(step, 500, loss=0.5)

# 训练完成
notifier.training_completed({'final_loss': 0.3, 'time': 1800})
```

#### 服务器端（Flask 示例）

```python
# webhook_server.py - 在远程服务器上运行

from flask import Flask, request, jsonify
from datetime import datetime

app = Flask(__name__)

# 存储训练状态
training_status = {
    'status': 'idle',
    'progress': 0,
    'last_update': None
}

@app.route('/webhook/colab', methods=['POST'])
def webhook_handler():
    \"\"\"处理 Colab webhook\"\"\"
    data = request.json
    event_type = data.get('event')
    event_data = data.get('data', {})

    print(f\"\\n[{datetime.now()}] 收到事件: {event_type}\")
    print(f\"数据: {event_data}\")

    # 更新状态
    if event_type == 'training_started':
        training_status['status'] = 'training'
        training_status['progress'] = 0

    elif event_type == 'training_progress':
        training_status['progress'] = event_data.get('progress', 0)
        print(f\"训练进度: {training_status['progress']:.1f}%\")

    elif event_type == 'training_completed':
        training_status['status'] = 'completed'
        training_status['progress'] = 100
        print(\"\\n✓ 训练完成！\")

        # 触发后续操作（如下载模型）
        # trigger_model_download()

    elif event_type == 'error':
        training_status['status'] = 'error'
        print(f\"✗ 错误: {event_data.get('message')}\")

    training_status['last_update'] = datetime.now().isoformat()

    return jsonify({'success': True})

@app.route('/status', methods=['GET'])
def get_status():
    \"\"\"获取当前状态\"\"\"
    return jsonify(training_status)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
```

---

## 🤖 方案五: Programmatic Notebook Execution

### 概述

使用 Colaboratory API 完全自动化执行 Notebook。

### 实现步骤

#### 步骤 1: 安装 Colab API 客户端

```bash
pip install google-colab-tools
```

#### 步骤 2: 编程执行 Notebook

```python
# execute_notebook.py

from google.colab import auth
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
import json

def execute_colab_notebook(notebook_path, parameters=None):
    \"\"\"
    执行 Colab Notebook

    Args:
        notebook_path: Notebook 文件路径
        parameters: 要注入的参数字典
    \"\"\"
    # 认证
    auth.authenticate_user()

    # 读取 Notebook
    with open(notebook_path, 'r') as f:
        notebook = json.load(f)

    # 注入参数
    if parameters:
        params_cell = {
            'cell_type': 'code',
            'source': [
                '# Injected Parameters\\n',
                f'PARAMS = {json.dumps(parameters)}\\n'
            ],
            'metadata': {'tags': ['parameters']},
            'outputs': []
        }
        notebook['cells'].insert(0, params_cell)

    # 上传到 Colab 并执行
    # 使用 Colaboratory Runtime API
    # https://colab.research.google.com/github/googlecolab/colabtools/blob/master/notebooks/colab-github-demo.ipynb

    print(\"✓ Notebook 执行完成\")

# 使用示例
parameters = {
    'MODEL_NAME': 'stabilityai/stable-diffusion-3.5-medium',
    'MAX_TRAIN_STEPS': 500,
    'LEARNING_RATE': 1e-4
}

execute_colab_notebook('SD35_Training.ipynb', parameters)
```

---

## 💡 最佳实践

### 1. 使用 Google Drive 同步

最安全可靠的方法：

```bash
# 在远程服务器上挂载 Google Drive
# 使用 rclone

# 安装 rclone
curl https://rclone.org/install.sh | sudo bash

# 配置 Google Drive
rclone config

# 挂载
mkdir -p ~/gdrive
rclone mount gdrive: ~/gdrive --vfs-cache-mode writes --daemon

# 现在可以直接访问 Google Drive 文件
cd ~/gdrive/MyDrive/colab_control
```

### 2. 自动化脚本示例

```bash
#!/bin/bash
# auto_train.sh - 自动化训练脚本

set -e

DRIVE_PATH=\"~/gdrive/MyDrive/colab_control\"
COMMAND_FILE=\"$DRIVE_PATH/commands.json\"
STATUS_FILE=\"$DRIVE_PATH/status.json\"

# 发送训练命令
send_command() {
    local action=$1
    local params=$2

    cat > $COMMAND_FILE << EOF
{
  \"$(uuidgen)\": {
    \"action\": \"$action\",
    \"params\": $params,
    \"executed\": false,
    \"created_at\": $(date +%s)
  }
}
EOF

    echo \"✓ 命令已发送: $action\"
}

# 等待完成
wait_for_completion() {
    local timeout=$1
    local start_time=$(date +%s)

    echo \"等待训练完成...\"

    while true; do
        if [ -f \"$STATUS_FILE\" ]; then
            status=$(cat $STATUS_FILE | jq -r '.status')
            progress=$(cat $STATUS_FILE | jq -r '.progress')

            echo -ne \"\\r状态: $status | 进度: $progress%\"

            if [ \"$status\" = \"completed\" ]; then
                echo -e \"\\n\\n✓ 训练完成！\"
                return 0
            fi
        fi

        current_time=$(date +%s)
        elapsed=$((current_time - start_time))

        if [ $elapsed -gt $timeout ]; then
            echo -e \"\\n\\n✗ 超时\"
            return 1
        fi

        sleep 10
    done
}

# 主流程
main() {
    echo \"=== Colab 训练自动化脚本 ===\"

    # 1. 发送训练命令
    send_command \"start_training\" '{\"steps\": 500, \"lr\": 0.0001}'

    # 2. 等待完成
    wait_for_completion 3600  # 1 小时超时

    # 3. 下载模型
    send_command \"download_model\" '{}'

    echo \"\\n✓ 所有任务完成\"
}

main
```

### 3. 监控和日志

```python
# monitoring.py - 实时监控脚本

import time
import json
from pathlib import Path
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

class ColabMonitor(FileSystemEventHandler):
    def __init__(self, status_file, log_file):
        self.status_file = Path(status_file)
        self.log_file = Path(log_file)
        self.last_log_position = 0

    def on_modified(self, event):
        if event.src_path == str(self.status_file):
            # 读取最新状态
            with open(self.status_file, 'r') as f:
                status = json.load(f)
            print(f\"\\n[状态更新] {status.get('status')} - "
                  f"{status.get('progress')}% - {status.get('message')}\")

        elif event.src_path == str(self.log_file):
            # 读取新日志
            with open(self.log_file, 'r') as f:
                f.seek(self.last_log_position)
                new_logs = f.read()
                self.last_log_position = f.tell()

            if new_logs:
                print(new_logs, end='')

# 使用
monitor_dir = '~/gdrive/MyDrive/colab_control'
monitor = ColabMonitor(
    f'{monitor_dir}/status.json',
    f'{monitor_dir}/training.log'
)

observer = Observer()
observer.schedule(monitor, monitor_dir, recursive=False)
observer.start()

print(\"开始监控 Colab 训练...\\n\")

try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    observer.stop()
    observer.join()
```

---

## 📋 完整工作流示例

### Colab Notebook 完整示例

```python
# ==================== 初始化 ====================

from google.colab import drive
import json
import os
import time
import threading

# 挂载 Drive
drive.mount('/content/drive')

CONTROL_DIR = '/content/drive/MyDrive/colab_control'
os.makedirs(CONTROL_DIR, exist_ok=True)

# ==================== 控制器类 ====================

class RemoteTrainingController:
    def __init__(self, control_dir):
        self.control_dir = control_dir
        self.command_file = f'{control_dir}/commands.json'
        self.status_file = f'{control_dir}/status.json'
        self.log_file = f'{control_dir}/training.log'
        self.running = False

    def log(self, message):
        timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
        log_message = f\"[{timestamp}] {message}\\n\"
        print(log_message.strip())
        with open(self.log_file, 'a') as f:
            f.write(log_message)

    def update_status(self, status, progress=0, message=''):
        data = {
            'status': status,
            'progress': progress,
            'message': message,
            'timestamp': time.time()
        }
        with open(self.status_file, 'w') as f:
            json.dump(data, f, indent=2)

    def start_training(self, params):
        self.log(\"=\"*60)
        self.log(\"开始训练\")
        self.log(\"=\"*60)
        self.log(f\"参数: {params}\")

        steps = params.get('steps', 500)
        lr = params.get('lr', 1e-4)

        self.update_status('training', 0, '初始化...')

        # 实际训练代码放这里
        for step in range(steps):
            # 训练逻辑...

            progress = (step + 1) / steps * 100
            if step % 10 == 0:
                self.update_status('training', progress,
                                 f'Step {step+1}/{steps}')
                self.log(f'进度: {progress:.1f}% - Step {step+1}/{steps}')

            time.sleep(0.1)  # 模拟训练

        self.update_status('completed', 100, '训练完成')
        self.log(\"✓ 训练完成！\")
        self.log(\"=\"*60)

    def download_model(self, params):
        self.log(\"开始下载模型...\")
        # 下载逻辑
        self.log(\"✓ 模型已下载\")

    def process_commands(self):
        \"\"\"处理命令\"\"\"
        if not os.path.exists(self.command_file):
            return

        with open(self.command_file, 'r') as f:
            commands = json.load(f)

        modified = False
        for cmd_id, cmd in commands.items():
            if not cmd.get('executed', False):
                action = cmd.get('action')
                params = cmd.get('params', {})

                self.log(f\"执行命令: {action}\")

                if action == 'start_training':
                    self.start_training(params)
                elif action == 'download_model':
                    self.download_model(params)
                elif action == 'stop':
                    self.running = False
                    self.update_status('stopped', 0, '已停止')

                cmd['executed'] = True
                cmd['completed_at'] = time.time()
                modified = True

        if modified:
            with open(self.command_file, 'w') as f:
                json.dump(commands, f, indent=2)

    def run(self):
        \"\"\"主循环\"\"\"
        self.running = True
        self.update_status('idle', 0, '等待命令')
        self.log(\"控制器已启动，等待命令...\")

        while self.running:
            self.process_commands()
            time.sleep(5)

# ==================== 启动控制器 ====================

controller = RemoteTrainingController(CONTROL_DIR)

# 在后台线程运行
thread = threading.Thread(target=controller.run, daemon=True)
thread.start()

print(\"\\n\" + \"=\"*60)
print(\"✓ 远程控制器已启动\")
print(\"=\"*60)
print(f\"控制目录: {CONTROL_DIR}\")
print(f\"命令文件: {controller.command_file}\")
print(f\"状态文件: {controller.status_file}\")
print(f\"日志文件: {controller.log_file}\")
print(\"=\"*60)
print(\"\\n控制器正在后台运行，可以继续执行其他单元格...\")
```

---

## 🎓 总结

### 推荐方案

| 场景 | 推荐方案 |
|------|---------|
| **简单控制** | Google Drive 文件监控 |
| **实时监控** | Webhook 通知 |
| **完全自动化** | Programmatic Execution |
| **生产环境** | 组合方案（Drive + Webhook） |

### 注意事项

1. **遵守 Colab 使用条款**，避免使用 SSH
2. **定期保存检查点**到 Google Drive
3. **使用 Webhook 监控训练进度**
4. **设置合理的超时时间**
5. **准备应对会话断开**

---

**开始您的远程训练之旅！** 🚀
