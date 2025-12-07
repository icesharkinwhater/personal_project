#!/usr/bin/env python3
"""
修复AI模型流式API的脚本
"""

def fix_stream_api():
    """修复流式API函数"""
    with open('app.py', 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 找到需要替换的函数
    start_marker = "@app.route('/api/ai_models/<int:model_id>/stream', methods=['POST'])"
    end_marker = "@app.route('/api/ai_models/usage/summary')"
    
    start_pos = content.find(start_marker)
    end_pos = content.find(end_marker)
    
    if start_pos == -1 or end_pos == -1:
        print("未找到需要修复的函数位置")
        return
    
    # 新的完整函数
    new_function = """@app.route('/api/ai_models/<int:model_id>/stream', methods=['POST'])
def stream_ai_response(model_id):
    \"\"\"流式AI模型响应（SSE）\"\"\"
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
            api_endpoint = model['api_endpoint'].