#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
创建数智大屏所需的数据表
"""

import sqlite3
import hashlib

def create_tables():
    conn = sqlite3.connect('app.db')
    cursor = conn.cursor()
    
    # 创建用户表
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            role TEXT DEFAULT 'user',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # 创建数据仓库表
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS data_repository (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT,
            content TEXT,
            domain TEXT,
            city TEXT,
            crawled_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            risk_level TEXT DEFAULT 'low',
            keywords TEXT,
            status TEXT DEFAULT 'active'
        )
    ''')
    
    # 插入默认管理员账户
    admin_password = hashlib.md5('admin'.encode()).hexdigest()
    cursor.execute('''
        INSERT OR IGNORE INTO users (username, password, role) 
        VALUES (?, ?, ?)
    ''', ('admin', admin_password, 'admin'))
    
    # 插入示例数据用于测试
    sample_data = [
        ('北京网络安全威胁分析报告', '详细分析了北京市当前网络安全威胁情况', 'security.beijing.gov.cn', '北京', '2025-12-07 10:00:00', 'high', '网络安全,威胁,北京'),
        ('上海企业信息泄露事件', '上海某企业发生大规模用户信息泄露事件', 'tech.shanghai.cn', '上海', '2025-12-07 09:30:00', 'high', '信息泄露,企业,上海'),
        ('广州恶意软件传播案例', '广州地区发现新型恶意软件传播', 'tech.guangzhou.cn', '广州', '2025-12-07 08:45:00', 'medium', '恶意软件,传播,广州'),
        ('深圳数据安全培训活动', '深圳市举办企业数据安全培训', 'security.shenzhen.gov.cn', '深圳', '2025-12-07 07:20:00', 'low', '数据安全,培训,深圳'),
        ('杭州钓鱼网站识别指南', '帮助用户识别和防范钓鱼网站', 'security.hangzhou.cn', '杭州', '2025-12-06 16:30:00', 'medium', '钓鱼网站,防范,杭州'),
        ('成都网络诈骗防范措施', '成都市发布网络诈骗防范指南', 'security.chengdu.cn', '成都', '2025-12-06 15:15:00', 'high', '网络诈骗,防范,成都'),
        ('武汉恶意攻击事件分析', '武汉地区网络恶意攻击事件频发', 'tech.wuhan.cn', '武汉', '2025-12-06 14:00:00', 'high', '恶意攻击,事件,武汉'),
        ('南京数据泄露案例研究', '南京地区数据泄露案例统计分析', 'security.nanjing.cn', '南京', '2025-12-06 13:30:00', 'medium', '数据泄露,案例,南京'),
        ('重庆网络安全监控系统', '重庆部署新一代网络安全监控', 'security.chongqing.cn', '重庆', '2025-12-06 12:45:00', 'low', '网络安全,监控,重庆'),
        ('西安恶意软件清除指南', '西安地区恶意软件清除技术指南', 'tech.xian.cn', '西安', '2025-12-06 11:20:00', 'medium', '恶意软件,清除,西安'),
        ('天津网络威胁情报报告', '天津网络威胁情报季度报告', 'security.tianjin.cn', '天津', '2025-12-06 10:10:00', 'high', '网络威胁,情报,天津'),
        ('苏州企业安全培训计划', '苏州地区企业安全培训计划', 'security.suzhou.cn', '苏州', '2025-12-06 09:00:00', 'low', '企业安全,培训,苏州'),
        ('青岛数据安全法实施指南', '青岛数据安全法实施指南发布', 'security.qingdao.cn', '青岛', '2025-12-05 18:30:00', 'medium', '数据安全法,实施,青岛'),
        ('长沙恶意代码分析报告', '长沙地区恶意代码深度分析', 'tech.changsha.cn', '长沙', '2025-12-05 17:15:00', 'high', '恶意代码,分析,长沙'),
        ('郑州网络攻击防护技术', '郑州网络攻击防护技术研讨会', 'security.zhengzhou.cn', '郑州', '2025-12-05 16:00:00', 'medium', '网络攻击,防护,郑州'),
        ('济南信息安全认证', '济南地区信息安全认证体系建设', 'security.jinan.cn', '济南', '2025-12-05 15:30:00', 'low', '信息安全,认证,济南'),
        ('昆明恶意程序检测方法', '昆明恶意程序检测新方法发布', 'tech.kunming.cn', '昆明', '2025-12-05 14:45:00', 'medium', '恶意程序,检测,昆明'),
        ('哈尔滨网络安全应急响应', '哈尔滨网络安全应急响应演练', 'security.harbin.cn', '哈尔滨', '2025-12-05 13:20:00', 'high', '网络安全,应急响应,哈尔滨'),
        ('石家庄数据备份解决方案', '石家庄数据备份解决方案推广', 'security.shijiazhuang.cn', '石家庄', '2025-12-05 12:10:00', 'low', '数据备份,解决方案,石家庄'),
        ('太原网络安全设备升级', '太原地区网络安全设备全面升级', 'security.taiyuan.cn', '太原', '2025-12-05 11:00:00', 'medium', '网络安全,设备升级,太原')
    ]
    
    for item in sample_data:
        cursor.execute('''
            INSERT INTO data_repository (title, content, domain, city, crawled_at, risk_level, keywords)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', item)
    
    conn.commit()
    conn.close()
    print("数据表创建成功！")
    print("- 用户表 (users)")
    print("- 数据仓库表 (data_repository)")
    print("- 已插入默认管理员账户: admin/admin")
    print("- 已插入20条示例数据")

if __name__ == '__main__':
    create_tables()