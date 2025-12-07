#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
调试模型配置问题
"""

import sys
import os
import sqlite3

def debug_model_config():
    """调试模型配置问题"""
    print("=== 调试模型配置问题 ===\n")
    
    try:
        # 连接数据库
        db_path = os.path.join(os.path.dirname(__file__), 'app.db')
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        print("📋 检查所有AI模型配置:")
        cursor.execute("SELECT * FROM ai_models ORDER BY id;")
        models = cursor.fetchall()
        
        if not models:
            print("❌ 没有找到任何AI模型")
            return
        
        column_names = [description[0] for description in cursor.description]
        
        print(f"📊 找到 {len(models)} 个模型:")
        for i, model in enumerate(models):
            print(f"\n--- 模型 {i+1} ---")
            for j, value in enumerate(model):
                col_name = column_names[j]
                if col_name == 'api_key':
                    print(f"🔑 {col_name}: {'*' * len(str(value)) if value else 'None/空'}")
                elif col_name in ['api_endpoint', 'model_name']:
                    print(f"🔗 {col_name}: {value}")
                else:
                    print(f"📄 {col_name}: {value}")
        
        # 检查每个模型的配置完整性
        print(f"\n{'='*60}")
        print("🔍 配置完整性检查:")
        
        required_fields = ['api_endpoint', 'api_key', 'model_name']
        
        for i, model in enumerate(models):
            model_id = model[0]  # ID在第一列
            model_name = model[1] if len(model) > 1 else f"模型{i+1}"
            
            print(f"\n📝 模型 {model_id} ({model_name}):")
            
            config_complete = True
            for j, value in enumerate(model):
                col_name = column_names[j]
                if col_name in required_fields:
                    if not value or str(value).strip() == '':
                        print(f"   ❌ {col_name}: 空值")
                        config_complete = False
                    elif str(value).strip() == 'your-api-key-here':
                        print(f"   ⚠️ {col_name}: 占位符值")
                        config_complete = False
                    else:
                        print(f"   ✅ {col_name}: 已配置")
            
            if config_complete:
                print(f"   🎯 状态: 配置完整")
            else:
                print(f"   ⚠️ 状态: 配置不完整")
        
        conn.close()
        
        print(f"\n{'='*60}")
        print("💡 建议:")
        print("1. 确保所有模型的API端点、API密钥和模型名称都已正确配置")
        print("2. 检查API密钥不是占位符'your-api-key-here'")
        print("3. 确保API端点包含正确的协议(http://或https://)")
        
        return True
        
    except Exception as e:
        print(f"❌ 调试过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    debug_model_config()