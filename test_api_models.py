import requests
import json

try:
    print("🔍 测试AI模型API...")
    
    # 使用session来保持会话状态
    session = requests.Session()
    
    # 首先模拟登录
    login_data = {
        'username': 'admin',
        'password': 'admin'
    }
    
    # 登录
    login_response = session.post('http://localhost:5000/login', data=login_data)
    print(f"📝 登录状态: {login_response.status_code}")
    
    # 获取模型列表
    response = session.get('http://localhost:5000/api/ai_models')
    print(f"📊 API响应状态: {response.status_code}")
    
    if response.status_code == 200:
        data = response.json()
        print(f"✅ API调用成功")
        print(f"📋 返回数据: {json.dumps(data, indent=2, ensure_ascii=False)}")
        
        if data.get('success') and data.get('models'):
            models = data['models']
            print(f"\n🤖 找到 {len(models)} 个模型:")
            for model in models:
                print(f"   - ID: {model.get('id')}, 名称: {model.get('name')}, 提供商: {model.get('provider')}")
        else:
            print(f"❌ API返回错误: {data}")
    else:
        print(f"❌ API调用失败: {response.status_code}")
        print(f"响应内容: {response.text}")
        
except Exception as e:
    print(f"❌ 测试过程中发生错误: {str(e)}")