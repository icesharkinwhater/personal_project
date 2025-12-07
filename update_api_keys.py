#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
更新AI模型的API密钥
"""

import sys
import os
import sqlite3

def update_api_keys():
    """更新所有AI模型的API密钥"""
    print("=== 更新AI模型API密钥 ===\n")
    
    try:
        # 新的API密钥
        new_api_key = "sk-qfrzyjqdudifwtzqqfrpilargwrglufqvzlxznpbnnoetckk"
        
        # 连接数据库
        db_path = os.path.join(os.path.dirname(__file__), 'app.db')
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        print("🔍 更新前的模型状态:")
        cursor.execute("SELECT id, name, provider, api_endpoint, api_key FROM ai_models ORDER BY id;")
        models = cursor.fetchall()
        
        if not models:
            print("❌ 没有找到任何AI模型")
            return False
        
        print(f"📊 找到 {len(models)} 个模型:")
        for model in models:
            model_id, name, provider, api_endpoint, current_api_key = model
            print(f"   📝 模型 {model_id}: {name}")
            print(f"      🏢 提供商: {provider}")
            print(f"      🔗 API端点: {api_endpoint}")
            print(f"      🔑 当前API密钥: {'*' * 20}...")
        
        print(f"\n🔄 开始更新API密钥...")
        print(f"🆕 新API密钥: sk-qfrzyjqdudifwtzqqfrpilargwrglufqvzlxznpbnnoetckk")
        
        # 更新所有模型的API密钥
        cursor.execute("""
            UPDATE ai_models 
            SET api_key = ?, updated_at = CURRENT_TIMESTAMP
        """, (new_api_key,))
        
        rows_affected = cursor.rowcount
        conn.commit()
        
        print(f"✅ 成功更新了 {rows_affected} 个模型的API密钥")
        
        print(f"\n🔍 更新后的模型状态:")
        cursor.execute("SELECT id, name, provider, api_endpoint, api_key, updated_at FROM ai_models ORDER BY id;")
        updated_models = cursor.fetchall()
        
        for model in updated_models:
            model_id, name, provider, api_endpoint, api_key, updated_at = model
            print(f"   📝 模型 {model_id}: {name}")
            print(f"      🏢 提供商: {provider}")
            print(f"      🔗 API端点: {api_endpoint}")
            print(f"      🔑 新API密钥: {api_key[:20]}...")
            print(f"      🕒 更新时间: {updated_at}")
        
        conn.close()
        
        print(f"\n{'='*60}")
        print("✅ API密钥更新完成！")
        print("💡 现在所有AI模型都使用相同的API密钥")
        print("🎯 可以开始测试AI模型功能了")
        
        return True
        
    except Exception as e:
        print(f"❌ 更新过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = update_api_keys()
    sys.exit(0 if success else 1)