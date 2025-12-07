#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
在liaowang.db中创建数智大屏所需的数据表
"""

import sqlite3
import hashlib

def create_liaowang_tables():
    conn = sqlite3.connect('data/liaowang.db')
    cursor = conn.cursor()
    
    # 修改data_repository表结构，添加缺少的字段
    try:
        # 添加新字段到现有的data_repository表
        cursor.execute('ALTER TABLE data_repository ADD COLUMN city TEXT')
        cursor.execute('ALTER TABLE data_repository ADD COLUMN title TEXT')
        cursor.execute('ALTER TABLE data_repository ADD COLUMN domain TEXT')
        cursor.execute('ALTER TABLE data_repository ADD COLUMN risk_level TEXT DEFAULT "low"')
        cursor.execute('ALTER TABLE data_repository ADD COLUMN keywords TEXT')
        print("已成功添加字段到data_repository表")
    except sqlite3.OperationalError as e:
        if "duplicate column name" in str(e):
            print("字段已存在，跳过添加")
        else:
            raise e
    
    # 插入测试数据
    sample_data = [
        ('网络安全', '详细分析了北京市当前网络安全威胁情况', 'security.beijing.gov.cn', '北京', '2025-12-07 10:00:00', 'high', '网络安全,威胁,北京', '网络安全威胁分析报告'),
        ('信息泄露', '上海某企业发生大规模用户信息泄露事件', 'tech.shanghai.cn', '上海', '2025-12-07 09:30:00', 'high', '信息泄露,企业,上海', '企业信息泄露事件'),
        ('恶意软件', '广州地区发现新型恶意软件传播', 'tech.guangzhou.cn', '广州', '2025-12-07 08:45:00', 'medium', '恶意软件,传播,广州', '恶意软件传播案例'),
        ('数据安全', '深圳市举办企业数据安全培训', 'security.shenzhen.gov.cn', '深圳', '2025-12-07 07:20:00', 'low', '数据安全,培训,深圳', '企业安全培训活动'),
        ('钓鱼网站', '帮助用户识别和防范钓鱼网站', 'security.hangzhou.cn', '杭州', '2025-12-06 16:30:00', 'medium', '钓鱼网站,防范,杭州', '钓鱼网站识别指南'),
        ('网络诈骗', '成都市发布网络诈骗防范指南', 'security.chengdu.cn', '成都', '2025-12-06 15:15:00', 'high', '网络诈骗,防范,成都', '网络诈骗防范措施'),
        ('恶意攻击', '武汉地区网络恶意攻击事件频发', 'tech.wuhan.cn', '武汉', '2025-12-06 14:00:00', 'high', '恶意攻击,事件,武汉', '恶意攻击事件分析'),
        ('数据泄露', '南京地区数据泄露案例统计分析', 'security.nanjing.cn', '南京', '2025-12-06 13:30:00', 'medium', '数据泄露,案例,南京', '数据泄露案例研究'),
        ('网络安全', '重庆部署新一代网络安全监控', 'security.chongqing.cn', '重庆', '2025-12-06 12:45:00', 'low', '网络安全,监控,重庆', '网络安全监控系统'),
        ('恶意软件', '西安地区恶意软件清除技术指南', 'tech.xian.cn', '西安', '2025-12-06 11:20:00', 'medium', '恶意软件,清除,西安', '恶意软件清除指南'),
        ('网络威胁', '天津网络威胁情报季度报告', 'security.tianjin.cn', '天津', '2025-12-06 10:10:00', 'high', '网络威胁,情报,天津', '网络威胁情报报告'),
        ('企业安全', '苏州地区企业安全培训计划', 'security.suzhou.cn', '苏州', '2025-12-06 09:00:00', 'low', '企业安全,培训,苏州', '企业安全培训计划'),
        ('数据安全法', '青岛数据安全法实施指南发布', 'security.qingdao.cn', '青岛', '2025-12-05 18:30:00', 'medium', '数据安全法,实施,青岛', '数据安全法实施指南'),
        ('恶意代码', '长沙地区恶意代码深度分析', 'tech.changsha.cn', '长沙', '2025-12-05 17:15:00', 'high', '恶意代码,分析,长沙', '恶意代码分析报告'),
        ('网络攻击', '郑州网络攻击防护技术研讨会', 'security.zhengzhou.cn', '郑州', '2025-12-05 16:00:00', 'medium', '网络攻击,防护,郑州', '网络攻击防护技术'),
        ('信息安全', '济南地区信息安全认证体系建设', 'security.jinan.cn', '济南', '2025-12-05 15:30:00', 'low', '信息安全,认证,济南', '信息安全认证'),
        ('恶意程序', '昆明恶意程序检测新方法发布', 'tech.kunming.cn', '昆明', '2025-12-05 14:45:00', 'medium', '恶意程序,检测,昆明', '恶意程序检测方法'),
        ('网络安全', '哈尔滨网络安全应急响应演练', 'security.harbin.cn', '哈尔滨', '2025-12-05 13:20:00', 'high', '网络安全,应急响应,哈尔滨', '网络安全应急响应'),
        ('数据备份', '石家庄数据备份解决方案推广', 'security.shijiazhuang.cn', '石家庄', '2025-12-05 12:10:00', 'low', '数据备份,解决方案,石家庄', '数据备份解决方案'),
        ('网络安全', '太原地区网络安全设备全面升级', 'security.taiyuan.cn', '太原', '2025-12-05 11:00:00', 'medium', '网络安全,设备升级,太原', '网络安全设备升级')
    ]
    
    for item in sample_data:
        cursor.execute('''
            INSERT INTO data_repository (keyword, content, source, city, created_at, risk_level, keywords, title)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', item)
    
    conn.commit()
    conn.close()
    print("liaowang.db数据表修改成功！")
    print("- 已添加缺少的字段到data_repository表")
    print("- 已插入20条示例数据")

if __name__ == '__main__':
    create_liaowang_tables()