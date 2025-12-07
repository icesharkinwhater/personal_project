#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试AI模型管理功能的脚本
"""

import requests
import json
import time

BASE_URL = "http://127.0.0.1:5000"

def test_login():
    """测试登录功能"""
    print("🔐 测试登录功能...")
    login_data = {
        "username": "admin",
        "password": "admin123"
    }
    
    try:
        # 允许重定向，这样可以看到是否成功登录
        response = requests.post(f"{BASE_URL}/login", data=login_data, allow_redirects=True)
        if response.status_code == 200 and '/dashboard' in response.url:
            print("✅ 登录成功")
            return True
        else:
            print(f"❌ 登录失败，状态码: {response.status_code}, URL: {response.url}")
            return False
    except Exception as e:
        print(f"❌ 登录测试出错: {e}")
        return False

def test_create_model():
    """测试创建AI模型"""
    print("🤖 测试创建AI模型...")
    model_data = {
        "name": "测试模型-OpenAI",
        "provider": "OpenAI",
        "api_endpoint": "https://api.openai.com/v1/",
        "api_key": "sk-test-key-for-testing",
        "model_name": "gpt-3.5-turbo",
        "description": "用于测试的AI模型",
        "max_tokens": 4000,
        "temperature": 0.7
    }
    
    # 首先需要登录获取session
    session = requests.Session()
    login_data = {"username": "admin", "password": "admin123"}
    session.post(f"{BASE_URL}/login", data=login_data)
    
    try:
        response = session.post(f"{BASE_URL}/api/ai_models", json=model_data)
        result = response.json()
        
        if response.status_code == 200 and result.get('success'):
            print(f"✅ 模型创建成功: {result.get('message', '')}")
            return result.get('model_id')
        else:
            print(f"❌ 模型创建失败: {result.get('error', '未知错误')}")
            return None
    except Exception as e:
        print(f"❌ 创建模型测试出错: {e}")
        return None

def test_get_models(model_id=None):
    """测试获取AI模型列表"""
    print("📋 测试获取AI模型列表...")
    
    session = requests.Session()
    login_data = {"username": "admin", "password": "admin123"}
    session.post(f"{BASE_URL}/login", data=login_data)
    
    try:
        response = session.get(f"{BASE_URL}/api/ai_models")
        result = response.json()
        
        if response.status_code == 200 and result.get('success'):
            models = result.get('models', [])
            print(f"✅ 获取模型列表成功，共 {len(models)} 个模型")
            
            for model in models:
                print(f"  - {model['name']} ({model['provider']}) - {model['status']}")
            
            return models
        else:
            print(f"❌ 获取模型列表失败: {result.get('error', '未知错误')}")
            return []
    except Exception as e:
        print(f"❌ 获取模型列表测试出错: {e}")
        return []

def test_update_model(model_id):
    """测试更新AI模型"""
    print(f"✏️ 测试更新AI模型 (ID: {model_id})...")
    
    if not model_id:
        print("❌ 没有模型ID，跳过更新测试")
        return False
    
    session = requests.Session()
    login_data = {"username": "admin", "password": "admin123"}
    session.post(f"{BASE_URL}/login", data=login_data)
    
    update_data = {
        "name": "测试模型-OpenAI-更新版",
        "description": "更新后的模型描述",
        "temperature": 0.8
    }
    
    try:
        response = session.put(f"{BASE_URL}/api/ai_models/{model_id}", json=update_data)
        result = response.json()
        
        if response.status_code == 200 and result.get('success'):
            print("✅ 模型更新成功")
            return True
        else:
            print(f"❌ 模型更新失败: {result.get('error', '未知错误')}")
            return False
    except Exception as e:
        print(f"❌ 更新模型测试出错: {e}")
        return False

def test_delete_model(model_id):
    """测试删除AI模型"""
    print(f"🗑️ 测试删除AI模型 (ID: {model_id})...")
    
    if not model_id:
        print("❌ 没有模型ID，跳过删除测试")
        return False
    
    session = requests.Session()
    login_data = {"username": "admin", "password": "admin123"}
    session.post(f"{BASE_URL}/login", data=login_data)
    
    try:
        response = session.delete(f"{BASE_URL}/api/ai_models/{model_id}")
        result = response.json()
        
        if response.status_code == 200 and result.get('success'):
            print("✅ 模型删除成功")
            return True
        else:
            print(f"❌ 模型删除失败: {result.get('error', '未知错误')}")
            return False
    except Exception as e:
        print(f"❌ 删除模型测试出错: {e}")
        return False

def test_usage_stats():
    """测试使用统计"""
    print("📊 测试使用统计...")
    
    session = requests.Session()
    login_data = {"username": "admin", "password": "admin123"}
    session.post(f"{BASE_URL}/login", data=login_data)
    
    try:
        response = session.get(f"{BASE_URL}/api/ai_models/usage/summary")
        result = response.json()
        
        if response.status_code == 200 and result.get('success'):
            data = result.get('data', {})
            print("✅ 获取使用统计成功:")
            for key, value in data.items():
                print(f"  - {key}: {value}")
            return True
        else:
            print(f"❌ 获取使用统计失败: {result.get('error', '未知错误')}")
            return False
    except Exception as e:
        print(f"❌ 使用统计测试出错: {e}")
        return False

def test_frontend_access():
    """测试前端页面访问"""
    print("🌐 测试前端页面访问...")
    
    try:
        response = requests.get(f"{BASE_URL}/ai_models")
        if response.status_code == 200:
            print("✅ AI模型管理页面访问成功")
            return True
        else:
            print(f"❌ AI模型管理页面访问失败，状态码: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ 前端页面访问测试出错: {e}")
        return False

def main():
    """主测试函数"""
    print("🚀 开始AI模型引擎管理功能测试")
    print("=" * 50)
    
    # 测试登录
    if not test_login():
        print("❌ 登录失败，无法继续测试")
        return
    
    print("\n" + "-" * 50 + "\n")
    
    # 测试前端页面访问
    test_frontend_access()
    print("\n" + "-" * 50 + "\n")
    
    # 测试创建模型
    model_id = test_create_model()
    print("\n" + "-" * 50 + "\n")
    
    # 测试获取模型列表
    models = test_get_models()
    print("\n" + "-" * 50 + "\n")
    
    # 测试更新模型
    if model_id:
        test_update_model(model_id)
        print("\n" + "-" * 50 + "\n")
    
    # 测试使用统计
    test_usage_stats()
    print("\n" + "-" * 50 + "\n")
    
    # 测试删除模型
    if model_id:
        test_delete_model(model_id)
        print("\n" + "-" * 50 + "\n")
    
    print("🎉 AI模型引擎管理功能测试完成")

if __name__ == "__main__":
    main()