#!/usr/bin/env python3
import sqlite3

def check_ai_models_data():
    """检查AI模型数据"""
    try:
        conn = sqlite3.connect('app.db')
        cursor = conn.cursor()
        
        print("=== AI模型数据检查 ===")
        cursor.execute("SELECT * FROM ai_models")
        models = cursor.fetchall()
        
        print(f"总共 {len(models)} 个AI模型:")
        for model in models:
            print(f"\n模型ID: {model[0]}")
            print(f"  名称: {model[1]}")
            print(f"  提供商: {model[2]}")
            print(f"  API端点: '{model[3]}'")
            print(f"  API密钥: '{model[4]}'")
            print(f"  模型名: {model[5]}")
            print(f"  描述: {model[6]}")
            print(f"  最大Token: {model[7]}")
            print(f"  温度: {model[8]}")
            print(f"  状态: {model[9]}")
            print(f"  创建时间: {model[10]}")
            print(f"  更新时间: {model[11]}")
            
            # 检查字段是否为空
            if not model[3]:  # api_endpoint为空
                print(f"  ❌ 警告: API端点为空!")
            if not model[4]:  # api_key为空
                print(f"  ❌ 警告: API密钥为空!")
            if not model[5]:  # model_name为空
                print(f"  ❌ 警告: 模型名为空!")
        
        conn.close()
        
    except Exception as e:
        print(f"检查错误: {e}")

if __name__ == "__main__":
    check_ai_models_data()