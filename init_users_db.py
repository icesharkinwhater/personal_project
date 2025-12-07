#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
用户数据库初始化脚本
"""
import sqlite3
import hashlib
import os

def init_user_database():
    """初始化用户数据库"""
    # 确保data目录存在
    os.makedirs('data', exist_ok=True)
    
    # 连接数据库
    conn = sqlite3.connect('data/liaowang.db')
    cursor = conn.cursor()
    
    # 创建用户表
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            role TEXT DEFAULT 'user',
            avatar TEXT DEFAULT 'default.png',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # 检查是否已存在默认管理员用户
    cursor.execute('SELECT COUNT(*) FROM users WHERE username = ?', ('admin',))
    count = cursor.fetchone()[0]
    
    if count == 0:
        # 创建默认管理员用户：admin / admin888
        admin_password = hashlib.md5('admin888'.encode()).hexdigest()
        cursor.execute('''
            INSERT INTO users (username, password, role, avatar)
            VALUES (?, ?, ?, ?)
        ''', ('admin', admin_password, 'admin', 'default.png'))
        print("✅ 创建默认管理员用户: admin / admin888")
    else:
        print("ℹ️  管理员用户已存在")
    
    conn.commit()
    conn.close()
    print("✅ 用户数据库初始化完成")

if __name__ == "__main__":
    init_user_database()