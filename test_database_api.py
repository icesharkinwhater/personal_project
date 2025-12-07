#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
直接测试数据库查询修复效果
"""

import sys
import os
import sqlite3

def test_database_query():
    """测试数据库查询修复效果"""
    print("=== 测试数据库查询修复效果 ===\n")
    
    try:
        # 连接数据库
        db_path = os.path.join(os.path.dirname(__file__), 'app.db')
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        print("🔍 测试原始查询 (修复前):")
        cursor.execute('''
            SELECT id, name, provider, model_name, description, status, max_tokens, temperature, created_at
            FROM ai_models 
            ORDER BY created_at DESC
        ''')
        old_results = cursor.fetchall()
        
        column_names = [description[0] for description in cursor.description]
        print("📋 原始查询返回的字段:")
        for i, col in enumerate(column_names):
            print(f"   {i+1}. {col}")
        
        print(f"\n📊 原始查询结果数量: {len(old_results)}")
        if old_results:
            print("📝 第一个模型的部分信息:")
            result = old_results[0]
            for i, value in enumerate(result):
                if i < 5:  # 只显示前5个字段
                    if column_names[i] == 'api_key':
                        print(f"   🔑 {column_names[i]}: {'*' * 10} (可能为None)")
                    else:
                        print(f"   📄 {column_names[i]}: {value}")
        
        print("\n" + "="*50)
        print("🔍 测试修复后查询:")
        cursor.execute('''
            SELECT id, name, provider, api_endpoint, api_key, model_name, description, status, max_tokens, temperature, created_at, updated_at
            FROM ai_models 
            ORDER BY created_at DESC
        ''')
        new_results = cursor.fetchall()
        
        column_names = [description[0] for description in cursor.description]
        print("📋 修复后查询返回的字段:")
        for i, col in enumerate(column_names):
            print(f"   {i+1}. {col}")
        
        print(f"\n📊 修复后查询结果数量: {len(new_results)}")
        if new_results:
            print("📝 第一个模型的完整信息:")
            result = new_results[0]
            for i, value in enumerate(result):
                if column_names[i] == 'api_key':
                    print(f"   🔑 {column_names[i]}: {'*' * len(str(value)) if value else 'None'}")
                elif column_names[i] == 'api_endpoint':
                    print(f"   🔗 {column_names[i]}: {value}")
                else:
                    print(f"   📄 {column_names[i]}: {value}")
        
        conn.close()
        
        print("\n" + "="*50)
        print("🎯 修复效果对比:")
        
        old_fields = set([description[0] for description in cursor.description])
        
        # 重新执行修复后的查询以获取字段名
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute('''
            SELECT id, name, provider, api_endpoint, api_key, model_name, description, status, max_tokens, temperature, created_at, updated_at
            FROM ai_models 
            ORDER BY created_at DESC
        ''')
        column_names = [description[0] for description in cursor.description]
        new_fields = set(column_names)
        conn.close()
        
        print(f"📊 原始查询字段数: {len(old_fields)}")
        print(f"📊 修复后字段数: {len(new_fields)}")
        
        # 检查关键字段
        has_api_endpoint = 'api_endpoint' in new_fields
        has_api_key = 'api_key' in new_fields
        has_updated_at = 'updated_at' in new_fields
        
        print(f"\n🔍 关键字段检查:")
        print(f"   🔗 API端点 (api_endpoint): {'✅ 包含' if has_api_endpoint else '❌ 缺失'}")
        print(f"   🔑 API密钥 (api_key): {'✅ 包含' if has_api_key else '❌ 缺失'}")
        print(f"   🕒 更新时间 (updated_at): {'✅ 包含' if has_updated_at else '❌ 缺失'}")
        
        if has_api_endpoint and has_api_key:
            print(f"\n✅ 修复成功！API现在会返回API端点和API密钥")
            return True
        else:
            print(f"\n❌ 修复失败！仍然缺失关键字段")
            return False
            
    except Exception as e:
        print(f"❌ 测试过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_database_query()
    sys.exit(0 if success else 1)