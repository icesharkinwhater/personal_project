#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
调试注册功能
"""

import sqlite3
import hashlib
import sys
import os

def get_db_connection():
    """数据库连接函数"""
    conn = sqlite3.connect('data/liaowang.db')
    conn.row_factory = sqlite3.Row
    return conn

def create_user(username, password, role='user'):
    """创建新用户"""
    try:
        print(f"🔄 正在创建用户: {username}")
        hashed_password = hashlib.md5(password.encode()).hexdigest()
        print(f"🔐 密码哈希值: {hashed_password}")
        
        conn = get_db_connection()
        print(f"✅ 数据库连接成功")
        
        # 插入数据
        conn.execute('''
            INSERT INTO users (username, password, role)
            VALUES (?, ?, ?)
        ''', (username, hashed_password, role))
        
        print(f"💾 SQL插入语句执行成功")
        
        conn.commit()
        print(f"✅ 事务提交成功")
        
        # 验证插入结果
        user = conn.execute('SELECT * FROM users WHERE username = ?', (username,)).fetchone()
        if user:
            print(f"✅ 用户创建验证成功: ID={user['id']}, 用户名={user['username']}")
        else:
            print(f"❌ 用户创建验证失败: 未找到用户")
        
        conn.close()
        return True
        
    except sqlite3.IntegrityError as e:
        print(f"❌ 数据库完整性错误: {e}")
        return False
    except sqlite3.Error as e:
        print(f"❌ 数据库错误: {e}")
        return False
    except Exception as e:
        print(f"❌ 未知错误: {e}")
        return False

def check_database():
    """检查数据库状态"""
    print("🔍 检查数据库状态...")
    
    try:
        conn = get_db_connection()
        
        # 检查表结构
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='users'")
        table_exists = cursor.fetchone()
        
        if not table_exists:
            print("❌ users表不存在!")
            return False
        
        print("✅ users表存在")
        
        # 检查表结构
        cursor.execute('PRAGMA table_info(users)')
        columns = cursor.fetchall()
        print("📋 表结构:")
        for col in columns:
            print(f"   {col[1]} ({col[2]})")
        
        # 统计现有用户
        cursor.execute('SELECT COUNT(*) FROM users')
        count = cursor.fetchone()[0]
        print(f"👥 现有用户数: {count}")
        
        conn.close()
        return True
        
    except Exception as e:
        print(f"❌ 检查数据库时出错: {e}")
        return False

def test_registration():
    """测试注册功能"""
    print("🧪 测试注册功能...")
    
    # 先检查数据库
    if not check_database():
        return False
    
    # 测试创建用户
    test_username = "testdebug"
    test_password = "testpass123"
    
    print(f"\n📝 尝试注册用户: {test_username}")
    
    success = create_user(test_username, test_password)
    
    if success:
        print(f"✅ 用户注册测试成功!")
        
        # 再次检查数据库确认
        print("\n🔍 验证注册结果...")
        conn = get_db_connection()
        user = conn.execute('SELECT * FROM users WHERE username = ?', (test_username,)).fetchone()
        conn.close()
        
        if user:
            print(f"✅ 验证成功: 用户 {test_username} 已存在于数据库中")
            return True
        else:
            print(f"❌ 验证失败: 用户 {test_username} 不在数据库中")
            return False
    else:
        print(f"❌ 用户注册测试失败!")
        return False

if __name__ == "__main__":
    print("🔧 注册功能调试工具")
    print("=" * 50)
    
    success = test_registration()
    
    if success:
        print("\n🎉 注册功能正常工作!")
    else:
        print("\n⚠️ 注册功能存在问题，需要修复!")