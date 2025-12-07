#!/usr/bin/env python3
"""
完整修复app.py中的stream_ai_response函数
"""

def complete_fix():
    """完整修复app.py文件"""
    
    # 读取当前文件
    with open('app.py', 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # 找到stream_ai_response函数的开始位置
    stream_start = -1
    for i, line in enumerate(lines):
        if "@app.route('/api/ai_models/<int:model_id>/stream', methods=['POST'])" in line:
            stream_start = i
            break
    
    if stream_start == -1:
        print("未找到stream API路由")
        return False
    
    # 找到下一个路由或函数定义的位置
    stream_end = len(lines)
    for i in range(stream_start + 1, len(lines)):
        line = lines[i].strip()
        if line.startswith('@app.route') or line.startswith('def ') or line.startswith('if __name__'):
            stream_end = i
            break
    
    # 新的完整stream_ai_response函数
    new_function_lines = [
        "@app.route('/api/ai_models/<int:model_id>/stream', methods=['POST'])\n",
        "def stream_ai_response(model_id):\n",
        '    """流式AI模型响应（SSE）"""\n',
        "    if 'user_id' not in session:\n",
        "        return jsonify({'error': '未登录'}), 401\n",
        "    \n",
        "    data = request.json\n",
        "    prompt = data.get('prompt', '')\n",
        "    \n",
        "    if not prompt:\n",
        "        return jsonify({'error': '请提供测试提示'}), 400\n",
        "    \n",
        "    def generate():\n",
        "        conn = None\n",
        "        response = None\n",
        "        try:\n",
        "            conn = get_db_connection()\n",
        "            model = conn.execute('SELECT * FROM ai_models WHERE id = ?', (model_id,)).fetchone()\n",
        "            \n",
        "            if not model:\n",
        "                if conn:\n",
        "                    conn.close()\n",
        "                yield \"data: \" + json.dumps({'error': '模型不存在'}) + \"\\n\\n\"\n",
        "                return\n",
        "            \n",
        "            # 验证模型配置\n",
        "            if not model['api_endpoint'] or not model['api_key'] or not model['model_name']:\n",
        "                if conn:\n",
        "                    conn.close()\n",
        "                yield \"data: \" + json.dumps({'error': '模型配置不完整，请检查API端点、API密钥和模型名称'}) + \"\\n\\n\"\n",
        "                return\n",
        "            \n",
        "            # 验证API密钥是否有效（不是占位符）\n",
        "            if model['api_key'] == 'your-api-key-here':\n",
        "                if conn:\n",
        "                    conn.close()\n",
        "                yield \"data: \" + json.dumps({'error': '请先配置有效的API密钥'}) + \"\\n\\n\"\n",
        "                return\n",
        "            \n",
        "            # 验证API端点格式\n",
        "            api_endpoint = model['api_endpoint']\n",
        "            \n",
        "            # 确保API端点包含协议（http/https）\n",
        "