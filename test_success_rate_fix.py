#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试success_rate字段修复的脚本
"""

import sqlite3
import sys
import os

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from database_tools import DatabaseQueryTool

def test_domain_analysis():
    """测试域名分析功能"""
    print("🧪 开始测试域名分析功能...")
    
    try:
        # 初始化数据库查询工具
        db_tool = DatabaseQueryTool()
        
        # 测试域名分析查询
        print("📊 执行域名分析查询...")
        result = db_tool.get_domain_analysis()
        
        if result.get('success'):
            domain_analysis = result['domain_analysis']
            
            # 验证success_rate字段的有效性
            for domain_data in domain_analysis:
                if 'success_rate' in domain_data and domain_data['success_rate'] is not None:
                    if domain_data['success_rate'] < 0 or domain_data['success_rate'] > 100:
                        print(f"⚠️  警告: 域名 {domain_data['domain']} 的成功率 {domain_data['success_rate']}% 超出正常范围 (0-100%)")
                        domain_data['success_rate'] = None  # 将无效的成功率设为None
            
            print("✅ 域名分析查询成功!")
            print(f"📈 找到 {len(domain_analysis)} 个域名的数据")
            
            # 显示前3个域名的详细信息
            for i, domain_data in enumerate(domain_analysis[:3], 1):
                print(f"\n🏷️  域名 {i}: {domain_data['domain']}")
                print(f"   📝 内容数量: {domain_data['total_content']}")
                print(f"   📏 平均长度: {round(domain_data['avg_content_length'], 0) if domain_data['avg_content_length'] else 0} 字符")
                print(f"   📊 成功率: {domain_data['success_rate']:.1f}%" if domain_data['success_rate'] else "   📊 成功率: 无数据")
                print(f"   🏢 独特仓库: {domain_data['unique_repositories']}")
                print(f"   📅 首次爬取: {domain_data['first_crawl']}")
                print(f"   📅 最后爬取: {domain_data['last_crawl']}")
            
            # 验证success_rate字段是否存在且有效
            success_count = 0
            for domain_data in domain_analysis:
                if 'success_rate' in domain_data and domain_data['success_rate'] is not None:
                    success_count += 1
                    if domain_data['success_rate'] < 0 or domain_data['success_rate'] > 100:
                        print(f"⚠️  警告: 域名 {domain_data['domain']} 的成功率 {domain_data['success_rate']}% 超出正常范围 (0-100%)")
            
            print(f"\n✅ 测试结果: {success_count}/{len(domain_analysis)} 个域名的成功率数据正常")
            
            if success_count == len(domain_analysis):
                print("🎉 success_rate字段修复成功!")
                return True
            else:
                print("❌ 部分域名的success_rate字段仍有问题")
                return False
        else:
            print("❌ 未找到域名数据")
            return False
            
    except Exception as e:
        print(f"❌ 测试失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def test_ai_report_generation():
    """测试AI报告生成功能"""
    print("\n🤖 开始测试AI报告生成功能...")
    
    try:
        from app import app
        
        with app.test_client() as client:
            # 模拟POST请求
            response = client.post('/api/ai_analysis/generate_report', 
                                 json={'report_type': 'domain', 'params': {}},
                                 content_type='application/json')
            
            print(f"📡 API响应状态码: {response.status_code}")
            
            if response.status_code == 200:
                try:
                    data = response.get_json()
                    if 'success' in data and data['success']:
                        print("✅ AI报告生成API调用成功!")
                        print("📄 报告长度:", len(data.get('report', '')))
                        return True
                    else:
                        print("❌ API返回错误:", data.get('error', '未知错误'))
                        return False
                except Exception as e:
                    print(f"❌ 解析API响应失败: {str(e)}")
                    return False
            else:
                print(f"❌ API调用失败，状态码: {response.status_code}")
                return False
                
    except Exception as e:
        print(f"❌ 测试AI报告生成失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主测试函数"""
    print("=" * 60)
    print("🚀 测试success_rate字段修复")
    print("=" * 60)
    
    # 测试1: 域名分析查询
    test1_result = test_domain_analysis()
    
    # 测试2: AI报告生成
    test2_result = test_ai_report_generation()
    
    print("\n" + "=" * 60)
    print("📋 测试总结")
    print("=" * 60)
    print(f"域名分析查询测试: {'✅ 通过' if test1_result else '❌ 失败'}")
    print(f"AI报告生成测试: {'✅ 通过' if test2_result else '❌ 失败'}")
    
    if test1_result and test2_result:
        print("\n🎉 所有测试通过! success_rate字段修复成功!")
        return 0
    else:
        print("\n❌ 部分测试失败，请检查修复效果")
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)