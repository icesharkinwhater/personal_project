#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
显示数据库中的用户信息
"""

import sqlite3
import hashlib

def get_db_connection():
    conn = sqlite3.connect('data/liaowang.db')
    conn.row_factory = sqlite3.Row
    return conn

def decode_password_hash(hashed_password):
    """尝试解码常见密码的哈希值"""
    common_passwords = [
        'admin888', 'admin', 'password', '123456', '123456789', 
        'password123', 'mypassword', '12345678', 'qwerty',
        '111111', '1234567890', 'abc123', 'password1'
    ]
    
    for pwd in common_passwords:
        if hashlib.md5(pwd.encode()).hexdigest() == hashed_password:
            return pwd
    return "未知密码"

def display_users():
    print("🔍 当前数据库中的用户信息:")
    print("=" * 80)
    
    conn = get_db_connection()
    users = conn.execute('SELECT * FROM users ORDER BY id').fetchall()
    conn.close()
    
    if not users:
        print("❌ 数据库中没有找到任何用户记录")
        return
    
    print(f"📊 共找到 {len(users)} 个用户记录:")
    print()
    
    # 表头
    print(f"{'ID':<3} | {'用户名':<15} | {'密码哈希':<35} | {'密码原文':<15} | {'角色':<6} | {'创建时间':<20}")
    print("-" * 100)
    
    # 遍历每个用户
    for user in users:
        user_id = user['id']
        username = user['username']
        password_hash = user['password']
        role = user['role']
        created_at = user['created_at'] if user['created_at'] else "N/A"
        
        # 解码密码
        plain_password = decode_password_hash(password_hash)
        
        print(f"{user_id:<3} | {username:<15} | {password_hash:<35} | {plain_password:<15} | {role:<6} | {created_at}")
    
    print()
    print("🔒 密码存储方式:")
    print("- 密码使用MD5哈希算法存储")
    print("- 显示的密码原文是基于常见密码的猜测")
    print("- 实际登录时请使用正确的密码")
    print()
    
    # 统计信息
    roles = {}
    for user in users:
        role = user['role']
        roles[role] = roles.get(role, 0) + 1
    
    print("📈 用户角色统计:")
    for role, count in roles.items():
        print(f"   {role} 用户: {count} 个")

if __name__ == "__main__":
    display_users()