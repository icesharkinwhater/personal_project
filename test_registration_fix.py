#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试注册功能修复效果
"""

import sys
import os
import sqlite3
import hashlib
from flask import Flask
from werkzeug.test import Client

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_complete_registration():
    """完整测试注册流程"""
    print("🧪 开始完整注册流程测试...")
    
    try:
        # 导入Flask应用
        from app import app
        
        # 创建测试客户端
        client = app.test_client()
        
        # 测试数据
        test_username = "testuser_fix"
        test_password = "testpass123"
        
        print(f"📝 测试注册用户: {test_username}")
        
        # 1. 测试GET注册页面
        print("1️⃣ 测试注册页面加载...")
        response = client.get('/register')
        if response.status_code == 200:
            print("✅ 注册页面加载成功")
        else:
            print(f"❌ 注册页面加载失败: {response.status_code}")
            return False
        
        # 2. 测试POST注册请求
        print("2️⃣ 测试注册请求...")
        register_data = {
            'username': test_username,
            'password': test_password,
            'confirm_password': test_password
        }
        
        response = client.post('/register', 
                             data=register_data,
                             follow_redirects=True)
        
        print(f"📊 注册响应状态: {response.status_code}")
        print(f"📄 响应内容: {response.data.decode('utf-8')[:200]}...")
        
        # 3. 验证数据库中的用户
        print("3️⃣ 验证数据库中的用户...")
        
        # 直接查询数据库验证
        conn = sqlite3.connect('data/liaowang.db')
        conn.row_factory = sqlite3.Row
        
        user = conn.execute(
            'SELECT * FROM users WHERE username = ?', 
            (test_username,)
        ).fetchone()
        
        if user:
            print(f"✅ 用户注册成功！")
            print(f"   用户ID: {user['id']}")
            print(f"   用户名: {user['username']}")
            print(f"   角色: {user['role']}")
            print(f"   创建时间: {user['created_at']}")
        else:
            print(f"❌ 用户未在数据库中找到")
            conn.close()
            return False
        
        conn.close()
        
        # 4. 测试登录验证
        print("4️⃣ 测试用户登录...")
        login_data = {
            'username': test_username,
            'password': test_password
        }
        
        response = client.post('/login', 
                             data=login_data,
                             follow_redirects=False)
        
        if response.status_code == 302:  # 重定向到dashboard
            print("✅ 用户登录成功（重定向响应）")
            return True
        else:
            print(f"❌ 用户登录失败: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"❌ 测试过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        return False

def verify_registration_form():
    """验证注册表单配置"""
    print("🔍 验证注册表单配置...")
    
    try:
        # 读取注册页面HTML
        with open('templates/register.html', 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 检查关键配置
        checks = [
            ('method="POST"', 'POST方法'),
            ('action="{{ url_for(\'register\') }}"', '表单动作'),
            ('name="username"', '用户名输入框'),
            ('name="password"', '密码输入框'),
            ('name="confirm_password"', '确认密码输入框')
        ]
        
        for check, description in checks:
            if check in content:
                print(f"✅ {description}: 已正确配置")
            else:
                print(f"❌ {description}: 配置缺失")
                return False
        
        return True
        
    except Exception as e:
        print(f"❌ 验证表单时发生错误: {e}")
        return False

if __name__ == "__main__":
    print("🔧 注册功能修复验证")
    print("=" * 50)
    
    # 1. 验证表单配置
    form_ok = verify_registration_form()
    
    if not form_ok:
        print("\n❌ 表单配置有问题，请检查!")
        sys.exit(1)
    
    # 2. 测试完整注册流程
    registration_ok = test_complete_registration()
    
    print("\n" + "=" * 50)
    print("📋 测试结果总结:")
    print(f"表单配置: {'✅ 正常' if form_ok else '❌ 异常'}")
    print(f"注册流程: {'✅ 正常' if registration_ok else '❌ 异常'}")
    
    if form_ok and registration_ok:
        print("\n🎉 注册功能修复成功!")
        print("用户现在可以正常注册并登录了!")
    else:
        print("\n⚠️ 注册功能仍有问题，需要进一步检查!")