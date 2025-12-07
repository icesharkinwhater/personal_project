#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
创建测试用户的脚本
"""

import sqlite3
import hashlib

def create_test_user():
    """创建测试用户"""
    conn = sqlite3.connect('data/liaowang.db')
    cursor = conn.cursor()
    
    # 检查users表是否存在
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='users'")
    table_exists = cursor.fetchone()
    
    if not table_exists:
        print("创建users表...")
        cursor.execute('''
            CREATE TABLE users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL,
                email TEXT,
                role TEXT DEFAULT 'user',
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
    
    # 检查是否已有admin用户
    cursor.execute("SELECT id FROM users WHERE username = 'admin'")
    admin_exists = cursor.fetchone()
    
    if admin_exists:
        print("admin用户已存在")
    else:
        # 创建admin用户，密码为admin123的MD5哈希
        password_hash = hashlib.md5('admin123'.encode()).hexdigest()
        cursor.execute('''
            INSERT INTO users (username, password, email, role)
            VALUES (?, ?, ?, ?)
        ''', ('admin', password_hash, 'admin@example.com', 'admin'))
        print("创建admin用户成功")
    
    conn.commit()
    conn.close()

if __name__ == "__main__":
    create_test_user()