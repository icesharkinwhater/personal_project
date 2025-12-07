#!/usr/bin/env python3
"""
完全修复app.py中的stream_ai_response函数
"""

def fix_app_complete():
    """完全修复app.py文件"""
    
    # 读取当前文件
    with open('app.py', 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 查找需要修复的部分
    start_marker = "@app.route('/api/ai_models/<int:model_id>/stream', methods=['POST'])"
    start_pos = content.find(start_marker)
    
    if start_pos == -1:
        print("未找到stream API路由")
        return False
    
    # 找到下一个路由的位置作为结束位置
    # 查找所有以@app.route开头的路由
    routes = []
    lines = content.split('\n')
    for i, line in enumerate(lines):
        if line.strip().startswith('@app.route') and 'stream' not in line:
            routes.append((i, line.strip()))
    
    # 找到第一个非stream路由的位置
    end_pos = len(content)
    for line_num, route in routes:
        if 'stream' not in route:
            # 找到这行在原始内容中的位置
            route_lines = content.split('\n')
            accumulated = 0
            for j in range(line_num):
                accumulated += len(route_lines[j]) + 1  # +1 for newline
            
            end_pos = accumulated
            break
    
    # 新的完整stream_ai_response函数
    new_function = '''@app.route('/api/ai_models/<int:model_id>/stream', methods=['POST'])
def stream_ai_response(model_id):
    """流式AI模型响应（SSE）"""
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    data = request.json
    prompt = data.get('prompt', '')
    
    if not prompt:
        return jsonify({'error': '请提供测试提示'}), 400
    
    def generate():
        conn = None
        response = None
        try:
            conn = get_db_connection()
            model = conn.execute('SELECT * FROM ai_models WHERE id = ?', (model_id,)).fetchone()
            
            if not model:
                if conn:
                    conn.close()
                yield "data: " + json.dumps({'error': '模型不存在'}) + "\\n\\n"
                return
            
            # 验证模型配置
            if not model['api_endpoint'] or not model['api_key'] or not model['model_name']:
                if conn:
                    conn.close()
                yield "data: " + json.dumps({'error': '模型配置不完整，请检查API端点、API密钥和模型名称'}) + "\\n\\n"
                return
            
            # 验证API密钥是否有效（不是占位符）
            if model['api_key'] == 'your-api-key-here':
                if conn:
                    conn.close()
                yield "data: " + json.dumps({'error': '请先配置有效的API密钥'}) + "\\n\\n"
                return
            
            # 验证API端点格式
            api_endpoint = model['api_endpoint']
            
            # 确保API端点包含协议（http/https）
           