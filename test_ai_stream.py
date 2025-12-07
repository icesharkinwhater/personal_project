import requests
import json
import time

def test_ai_stream_functionality():
    """测试AI流式响应功能"""
    
    print("🧪 测试AI流式响应功能...")
    
    # 使用session来保持会话状态
    session = requests.Session()
    base_url = 'http://localhost:5000'
    
    # 1. 先登录
    print("\n1️⃣ 登录系统...")
    login_data = {
        'username': 'admin',
        'password': 'admin'
    }
    
    try:
        login_response = session.post(f'{base_url}/login', data=login_data)
        print(f"   📝 登录状态: {login_response.status_code}")
        
        if login_response.status_code == 200:
            print("   ✅ 登录成功")
        else:
            print(f"   ❌ 登录失败: {login_response.text}")
            return False
    except Exception as e:
        print(f"   ❌ 登录测试出错: {str(e)}")
        return False
    
    # 2. 获取模型列表，找到Qwen3-Next-80B-A3B模型
    print("\n2️⃣ 获取AI模型列表...")
    try:
        models_response = session.get(f'{base_url}/api/ai_models')
        print(f"   📊 API响应状态: {models_response.status_code}")
        
        if models_response.status_code == 200:
            models_data = models_response.json()
            print("   ✅ AI模型API调用成功")
            
            if models_data.get('success') and models_data.get('models'):
                models = models_data['models']
                
                # 找到Qwen3-Next-80B-A3B模型
                qwen_model = None
                for model in models:
                    if model['name'] == 'Qwen3-Next-80B-A3B':
                        qwen_model = model
                        break
                
                if qwen_model:
                    print(f"   ✅ 找到Qwen3-Next-80B-A3B模型，ID: {qwen_model['id']}")
                    model_id = qwen_model['id']
                else:
                    print("   ❌ 未找到Qwen3-Next-80B-A3B模型")
                    return False
            else:
                print(f"   ❌ API返回错误: {models_data}")
                return False
        else:
            print(f"   ❌ API调用失败: {models_response.status_code}")
            return False
    except Exception as e:
        print(f"   ❌ API测试出错: {str(e)}")
        return False
    
    # 3. 测试流式AI响应
    print(f"\n3️⃣ 测试流式AI响应 (模型ID: {model_id})...")
    
    test_prompt = "你好，请简单介绍一下你自己。"
    
    try:
        print(f"   📝 发送测试提示: {test_prompt}")
        
        # 发送流式请求
        response = session.post(
            f'{base_url}/api/ai_models/{model_id}/stream',
            headers={'Content-Type': 'application/json'},
            json={'prompt': test_prompt},
            stream=True
        )
        
        print(f"   📡 流式响应状态: {response.status_code}")
        
        if response.status_code == 200:
            print("   ✅ 流式响应启动成功")
            print("   📥 开始接收流式数据...")
            
            full_content = ""
            chunk_count = 0
            
            # 读取流式响应
            for line in response.iter_lines():
                if line:
                    line_str = line.decode('utf-8')
                    if line_str.startswith('data: '):
                        data_str = line_str[6:]  # 移除 'data: ' 前缀
                        if data_str.strip() == '[DONE]':
                            print("   🎯 收到完成信号 [DONE]")
                            break
                        
                        try:
                            data = json.loads(data_str)
                            
                            if 'content' in data:
                                chunk_content = data['content']
                                full_content += chunk_content
                                chunk_count += 1
                                print(f"   📦 片段 {chunk_count}: {repr(chunk_content)}")
                            
                            if 'full_content' in data:
                                print(f"   📄 当前累计内容长度: {len(data['full_content'])} 字符")
                            
                            if 'error' in data:
                                print(f"   ❌ 流式响应错误: {data['error']}")
                                return False
                            
                            if data.get('done') and data.get('usage'):
                                usage = data['usage']
                                print(f"   ✅ 测试完成!")
                                print(f"   📊 Token使用量: {usage.get('total_tokens', 0)}")
                                print(f"   💰 预估成本: ${usage.get('cost', 0):.4f}")
                                print(f"   ⏱️ 响应时间: {usage.get('response_time', 0):.2f}秒")
                            
                        except json.JSONDecodeError as e:
                            print(f"   ⚠️ JSON解析错误: {e}，数据: {data_str}")
                            continue
            
            if full_content:
                print(f"\n🎉 测试成功!")
                print(f"📝 完整响应内容:")
                print("=" * 50)
                print(full_content)
                print("=" * 50)
                print(f"📏 总长度: {len(full_content)} 字符")
                print(f"📦 接收片段数: {chunk_count}")
                return True
            else:
                print("❌ 未接收到任何内容")
                return False
                
        else:
            print(f"   ❌ 流式响应失败: {response.status_code}")
            print(f"   响应内容: {response.text}")
            return False
            
    except Exception as e:
        print(f"   ❌ 流式测试出错: {str(e)}")
        return False

if __name__ == "__main__":
    success = test_ai_stream_functionality()
    if success:
        print("\n🎯 AI流式响应功能测试通过！")
    else:
        print("\n❌ AI流式响应功能测试失败！")