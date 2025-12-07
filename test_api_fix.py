#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试修复后的AI模型API是否正确返回API密钥
"""

import sys
import os
import requests
import json

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_ai_models_api():
    """测试AI模型API"""
    print("=== 测试AI模型API修复 ===\n")
    
    try:
        # 启动Flask应用进行测试
        print("🚀 启动Flask应用...")
        from app import app
        from threading import Thread
        import time
        
        # 在后台线程中运行Flask应用
        def run_app():
            app.run(host='127.0.0.1', port=5000, debug=False, use_reloader=False)
        
        thread = Thread(target=run_app, daemon=True)
        thread.start()
        
        # 等待应用启动
        print("⏳ 等待应用启动...")
        time.sleep(3)
        
        # 测试登录
        print("🔐 测试登录...")
        login_data = {
            'username': 'admin',
            'password': 'admin'
        }
        
        session = requests.Session()
        login_response = session.post('http://127.0.0.1:5000/login', data=login_data)
        
        if login_response.status_code == 200:
            print("✅ 登录成功")
        else:
            print(f"❌ 登录失败: {login_response.status_code}")
            print(login_response.text)
            return False
        
        # 测试获取AI模型列表
        print("\n📋 测试获取AI模型列表...")
        response = session.get('http://127.0.0.1:5000/api/ai_models')
        
        print(f"📡 响应状态码: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ API调用成功")
            
            if result.get('success') and result.get('models'):
                models = result['models']
                print(f"📊 获取到 {len(models)} 个模型")
                
                if models:
                    model = models[0]  # 取第一个模型
                    print(f"\n📝 模型信息:")
                    print(f"   🆔 ID: {model.get('id')}")
                    print(f"   📄 名称: {model.get('name')}")
                    print(f"   🏢 提供商: {model.get('provider')}")
                    print(f"   🔗 API端点: {'已包含' if model.get('api_endpoint') else '缺失'}")
                    print(f"   🔑 API密钥: {'已包含' if model.get('api_key') else '缺失'}")
                    print(f"   🤖 模型名称: {model.get('model_name')}")
                    print(f"   📄 描述: {model.get('description')}")
                    
                    # 检查关键字段是否存在
                    has_api_endpoint = bool(model.get('api_endpoint'))
                    has_api_key = bool(model.get('api_key'))
                    
                    if has_api_endpoint and has_api_key:
                        print(f"\n✅ 修复成功！API现在正确返回API端点和API密钥")
                        return True
                    else:
                        print(f"\n❌ 修复失败！仍然缺失关键字段")
                        if not has_api_endpoint:
                            print("   - API端点缺失")
                        if not has_api_key:
                            print("   - API密钥缺失")
                        return False
                else:
                    print("⚠️ 没有找到任何模型")
                    return False
            else:
                print(f"❌ API返回错误: {result}")
                return False
        else:
            print(f"❌ API调用失败: {response.status_code}")
            print(response.text)
            return False
            
    except Exception as e:
        print(f"❌ 测试过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_ai_models_api()
    sys.exit(0 if success else 1)