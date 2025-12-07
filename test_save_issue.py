#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试AI模型配置保存问题
"""

import sys
import os
import sqlite3
import requests
import json
import time

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def get_db_connection():
    """获取数据库连接"""
    # 检查两个数据库文件
    gin2_db = os.path.join(os.path.dirname(__file__), 'gin2.db')
    app_db = os.path.join(os.path.dirname(__file__), 'app.db')
    
    # 如果gin2.db为空或不存在，使用app.db
    if not os.path.exists(gin2_db) or os.path.getsize(gin2_db) == 0:
        if os.path.exists(app_db) and os.path.getsize(app_db) > 0:
            print(f"📂 使用数据库文件: {app_db}")
            return sqlite3.connect(app_db)
        else:
            raise Exception("找不到有效的数据库文件")
    else:
        print(f"📂 使用数据库文件: {gin2_db}")
        return sqlite3.connect(gin2_db)

def test_ai_model_save():
    """测试AI模型保存功能"""
    print("=== 测试AI模型配置保存功能 ===\n")
    
    try:
        # 1. 检查数据库连接和表结构
        print("1. 检查数据库连接和表结构...")
        conn = get_db_connection()
        cursor = conn.cursor()
        
        # 检查ai_models表是否存在
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='ai_models';")
        table_exists = cursor.fetchone()
        
        if not table_exists:
            print("❌ ai_models表不存在")
            return False
            
        print("✅ ai_models表存在")
        
        # 检查表结构
        cursor.execute("PRAGMA table_info(ai_models);")
        columns = cursor.fetchall()
        print(f"📋 表结构: {len(columns)}个字段")
        for col in columns:
            print(f"   - {col[1]} ({col[2]})")
        
        # 2. 检查现有数据
        print("\n2. 检查现有数据...")
        cursor.execute("SELECT COUNT(*) FROM ai_models;")
        count = cursor.fetchone()[0]
        print(f"📊 当前有 {count} 个AI模型")
        
        if count == 0:
            print("ℹ️ 没有现有模型，创建一个测试模型...")
            # 创建一个测试模型
            cursor.execute("""
                INSERT INTO ai_models (name, provider, api_endpoint, api_key, model_name, description, max_tokens, temperature, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
            """, (
                "测试模型",
                "OpenAI", 
                "https://api.openai.com/v1",
                "test-key-12345",
                "gpt-3.5-turbo",
                "用于测试的模型",
                4000,
                0.7
            ))
            conn.commit()
            print("✅ 创建测试模型成功")
            
            # 获取新创建的模型ID
            cursor.execute("SELECT id FROM ai_models WHERE name = '测试模型';")
            model_id = cursor.fetchone()[0]
        else:
            # 获取第一个模型进行测试
            cursor.execute("SELECT id, name, api_key FROM ai_models LIMIT 1;")
            result = cursor.fetchone()
            model_id, name, current_api_key = result
            print(f"📝 使用现有模型: {name} (ID: {model_id})")
        
        # 3. 显示当前配置
        print("\n3. 当前模型配置:")
        cursor.execute("SELECT * FROM ai_models WHERE id = ?;", (model_id,))
        model = cursor.fetchone()
        
        column_names = [description[0] for description in cursor.description]
        for i, value in enumerate(model):
            if column_names[i] == 'api_key':
                print(f"   🔑 {column_names[i]}: {'*' * len(str(value)) if value else 'None'}")
            else:
                print(f"   📄 {column_names[i]}: {value}")
        
        # 4. 测试更新操作
        print("\n4. 测试更新操作...")
        new_api_key = f"test-key-updated-{int(time.time())}"
        new_description = f"更新于 {time.strftime('%Y-%m-%d %H:%M:%S')}"
        
        cursor.execute("""
            UPDATE ai_models 
            SET api_key = ?, description = ?, updated_at = CURRENT_TIMESTAMP 
            WHERE id = ?
        """, (new_api_key, new_description, model_id))
        
        conn.commit()
        print("✅ 更新操作完成")
        
        # 5. 验证更新结果
        print("\n5. 验证更新结果...")
        cursor.execute("SELECT api_key, description, updated_at FROM ai_models WHERE id = ?;", (model_id,))
        result = cursor.fetchone()
        updated_api_key, updated_description, updated_at = result
        
        print(f"   🔑 新API密钥: {'*' * len(str(updated_api_key))}")
        print(f"   📄 新描述: {updated_description}")
        print(f"   🕒 更新时间: {updated_at}")
        
        # 验证API密钥是否正确更新
        if updated_api_key == new_api_key:
            print("✅ API密钥更新成功")
            success = True
        else:
            print("❌ API密钥更新失败")
            success = False
            
        conn.close()
        
        # 6. 模拟前端更新流程
        print("\n6. 模拟前端更新流程...")
        
        # 构建更新数据（模拟前端发送的数据）
        update_data = {
            "name": "测试模型",
            "provider": "OpenAI", 
            "api_endpoint": "https://api.openai.com/v1",
            "api_key": f"frontend-test-key-{int(time.time())}",
            "model_name": "gpt-3.5-turbo",
            "description": "前端测试更新",
            "max_tokens": 4000,
            "temperature": 0.7
        }
        
        print("📤 发送的更新数据:")
        for key, value in update_data.items():
            if key == "api_key":
                print(f"   🔑 {key}: {'*' * len(str(value))}")
            else:
                print(f"   📄 {key}: {value}")
        
        # 模拟后端处理（直接操作数据库来模拟）
        conn = get_db_connection()
        cursor = conn.cursor()
        
        # 构建动态更新SQL
        update_fields = []
        update_values = []
        
        for field in ['name', 'provider', 'api_endpoint', 'api_key', 'model_name', 'description', 'max_tokens', 'temperature']:
            if field in update_data:
                if field == 'api_endpoint':
                    update_fields.append(f'{field} = ?')
                else:
                    update_fields.append(f'{field} = ?')
                update_values.append(update_data[field])
        
        if update_fields:
            update_values.append(model_id)
            sql = f"UPDATE ai_models SET {', '.join(update_fields)}, updated_at = CURRENT_TIMESTAMP WHERE id = ?"
            cursor.execute(sql, update_values)
            conn.commit()
            
        # 验证结果
        cursor.execute("SELECT api_key, description FROM ai_models WHERE id = ?;", (model_id,))
        final_result = cursor.fetchone()
        final_api_key, final_description = final_result
        
        print("📥 模拟前端更新后的结果:")
        print(f"   🔑 API密钥: {'*' * len(str(final_api_key))}")
        print(f"   📄 描述: {final_description}")
        
        conn.close()
        
        print(f"\n=== 测试结果 ===")
        if success and final_api_key == update_data['api_key']:
            print("✅ 数据库更新功能正常工作")
            print("💡 问题可能在于前端显示或API调用")
            return True
        else:
            print("❌ 数据库更新功能存在问题")
            return False
            
    except Exception as e:
        print(f"❌ 测试过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_ai_model_save()
    sys.exit(0 if success else 1)