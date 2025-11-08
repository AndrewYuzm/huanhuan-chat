#!/usr/bin/env python3
"""
Webhook 服务器 - 接收 Colab 训练通知

使用方法:
    python webhook_server.py --port 5000

然后将服务器 URL 配置到 Colab Notebook 中
"""

from flask import Flask, request, jsonify
from datetime import datetime
import argparse
import json


app = Flask(__name__)

# 全局状态存储
training_status = {
    'status': 'idle',
    'progress': 0,
    'current_step': 0,
    'total_steps': 0,
    'loss': 0.0,
    'last_update': None
}

# 事件历史
event_history = []


@app.route('/webhook/colab', methods=['POST'])
def webhook_handler():
    """处理 Colab webhook 回调"""
    data = request.json
    event_type = data.get('event')
    event_data = data.get('data', {})
    timestamp = data.get('timestamp', datetime.now().timestamp())

    # 记录事件
    event_record = {
        'event': event_type,
        'data': event_data,
        'timestamp': datetime.fromtimestamp(timestamp).isoformat()
    }
    event_history.append(event_record)

    # 限制历史记录数量
    if len(event_history) > 100:
        event_history.pop(0)

    # 打印事件
    print(f"\n[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
          f"收到事件: {event_type}")

    # 处理不同类型的事件
    if event_type == 'training_started':
        training_status.update({
            'status': 'training',
            'progress': 0,
            'current_step': 0,
            'total_steps': event_data.get('total_steps', 0),
            'last_update': datetime.now().isoformat()
        })
        print(f"  开始训练: {event_data.get('total_steps')} steps")

    elif event_type == 'training_progress':
        step = event_data.get('step', 0)
        total = event_data.get('total_steps', 1)
        loss = event_data.get('loss', 0.0)

        training_status.update({
            'progress': event_data.get('progress', 0),
            'current_step': step,
            'loss': loss,
            'last_update': datetime.now().isoformat()
        })

        print(f"  进度: {step}/{total} ({training_status['progress']:.1f}%) "
              f"| Loss: {loss:.4f}")

    elif event_type == 'training_completed':
        training_status.update({
            'status': 'completed',
            'progress': 100,
            'last_update': datetime.now().isoformat()
        })
        metrics = event_data.get('metrics', {})
        print(f"  训练完成!")
        print(f"  最终指标: {metrics}")

        # 可以在这里触发后续操作
        # 例如: 发送邮件通知、下载模型等

    elif event_type == 'error':
        training_status.update({
            'status': 'error',
            'last_update': datetime.now().isoformat()
        })
        error_msg = event_data.get('message', 'Unknown error')
        print(f"  错误: {error_msg}")

    elif event_type == 'checkpoint_saved':
        checkpoint_path = event_data.get('path', '')
        step = event_data.get('step', 0)
        print(f"  检查点已保存: {checkpoint_path} (Step {step})")

    return jsonify({'success': True, 'message': 'Event received'})


@app.route('/status', methods=['GET'])
def get_status():
    """获取当前训练状态"""
    return jsonify(training_status)


@app.route('/history', methods=['GET'])
def get_history():
    """获取事件历史"""
    limit = request.args.get('limit', 50, type=int)
    return jsonify({
        'events': event_history[-limit:],
        'total': len(event_history)
    })


@app.route('/reset', methods=['POST'])
def reset_status():
    """重置状态"""
    global training_status, event_history

    training_status = {
        'status': 'idle',
        'progress': 0,
        'current_step': 0,
        'total_steps': 0,
        'loss': 0.0,
        'last_update': None
    }

    event_history.clear()

    print("\n状态已重置")
    return jsonify({'success': True})


@app.route('/', methods=['GET'])
def index():
    """首页"""
    return '''
    <html>
    <head>
        <title>Colab Webhook 服务器</title>
        <style>
            body { font-family: Arial; margin: 40px; }
            .status { padding: 20px; background: #f5f5f5; border-radius: 5px; }
            .event { margin: 10px 0; padding: 10px; background: #fff; border-left: 3px solid #007bff; }
            h1 { color: #333; }
            .progress { width: 100%; height: 20px; background: #ddd; border-radius: 10px; }
            .progress-bar { height: 100%; background: #28a745; border-radius: 10px; transition: width 0.3s; }
        </style>
        <script>
            function updateStatus() {
                fetch('/status')
                    .then(r => r.json())
                    .then(data => {
                        document.getElementById('status').textContent = data.status;
                        document.getElementById('progress').textContent = data.progress.toFixed(1) + '%';
                        document.getElementById('progress-bar').style.width = data.progress + '%';
                        document.getElementById('step').textContent = data.current_step + ' / ' + data.total_steps;
                        document.getElementById('loss').textContent = data.loss.toFixed(4);
                    });

                fetch('/history?limit=10')
                    .then(r => r.json())
                    .then(data => {
                        const eventsHtml = data.events.reverse().map(e =>
                            `<div class="event"><strong>${e.event}</strong> - ${e.timestamp}</div>`
                        ).join('');
                        document.getElementById('events').innerHTML = eventsHtml;
                    });
            }

            setInterval(updateStatus, 2000);
            updateStatus();
        </script>
    </head>
    <body>
        <h1>🎨 Colab Webhook 监控</h1>

        <div class="status">
            <h2>训练状态</h2>
            <p>状态: <strong id="status">-</strong></p>
            <p>步数: <span id="step">-</span></p>
            <p>Loss: <span id="loss">-</span></p>
            <p>进度: <span id="progress">0%</span></p>
            <div class="progress">
                <div id="progress-bar" class="progress-bar" style="width: 0%"></div>
            </div>
        </div>

        <h2>最近事件</h2>
        <div id="events"></div>

        <hr>
        <p><small>端点: <code>POST /webhook/colab</code></small></p>
    </body>
    </html>
    '''


def main():
    parser = argparse.ArgumentParser(description='Webhook 服务器')

    parser.add_argument(
        '--host',
        default='0.0.0.0',
        help='监听地址'
    )

    parser.add_argument(
        '--port',
        type=int,
        default=5000,
        help='监听端口'
    )

    args = parser.parse_args()

    print("=" * 60)
    print("Colab Webhook 服务器")
    print("=" * 60)
    print(f"监听: http://{args.host}:{args.port}")
    print(f"Webhook URL: http://<your-server>:{args.port}/webhook/colab")
    print("=" * 60)
    print("\n等待事件...\n")

    app.run(host=args.host, port=args.port)


if __name__ == '__main__':
    main()
