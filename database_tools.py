
import sqlite3
import json
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import re

class DatabaseQueryTool:
    """数据库查询工具类，为AI模型提供数据库访问能力"""
    
    def __init__(self, db_path: str = "data/liaowang.db"):
        self.db_path = db_path
    
    def _get_connection(self):
        """获取数据库连接"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn
    
    def get_table_info(self, table_name: str = "crawl_content") -> Dict[str, Any]:
        """获取表结构信息"""
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            # 获取表结构
            cursor.execute(f"PRAGMA table_info({table_name})")
            columns = cursor.fetchall()
            
            column_info = []
            for col in columns:
                column_info.append({
                    'id': col[0],
                    'name': col[1],
                    'type': col[2],
                    'not_null': bool(col[3]),
                    'default': col[4],
                    'primary_key': bool(col[5])
                })
            
            # 获取记录数
            cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
            count = cursor.fetchone()[0]
            
            # 获取样本数据
            cursor.execute(f"SELECT * FROM {table_name} LIMIT 3")
            samples = [dict(row) for row in cursor.fetchall()]
            
            conn.close()
            
            return {
                'success': True,
                'table_name': table_name,
                'columns': column_info,
                'record_count': count,
                'samples': samples
            }
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def execute_query(self, sql: str, params: Optional[List] = None) -> Dict[str, Any]:
        """执行SQL查询"""
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            if params:
                cursor.execute(sql, params)
            else:
                cursor.execute(sql)
            
            # 判断是查询还是更新操作
            sql_upper = sql.strip().upper()
            if sql_upper.startswith('SELECT') or sql_upper.startswith('WITH'):
                # 查询操作
                rows = cursor.fetchall()
                columns = [description[0] for description in cursor.description]
                
                result_data = []
                for row in rows:
                    row_dict = {}
                    for i, col in enumerate(columns):
                        row_dict[col] = row[i]
                    result_data.append(row_dict)
                
                result = {
                    'success': True,
                    'type': 'select',
                    'columns': columns,
                    'data': result_data,
                    'row_count': len(result_data)
                }
            else:
                # 更新操作
                conn.commit()
                result = {
                    'success': True,
                    'type': 'modify',
                    'affected_rows': cursor.rowcount
                }
            
            conn.close()
            return result
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'type': 'error'
            }
    
    def get_crawl_content_summary(self) -> Dict[str, Any]:
        """获取爬取内容摘要统计"""
        try:
            conn = self._get_connection()
            
            # 总体统计
            total_content = conn.execute("SELECT COUNT(*) as count FROM crawl_content").fetchone()[0]
            
            # 按域名统计
            domain_stats = conn.execute("""
                SELECT domain, COUNT(*) as count 
                FROM crawl_content 
                GROUP BY domain 
                ORDER BY count DESC
            """).fetchall()
            
            # 按状态统计
            status_stats = conn.execute("""
                SELECT status, COUNT(*) as count 
                FROM crawl_content 
                GROUP BY status
            """).fetchall()
            
            # 最近7天的数据
            recent_data = conn.execute("""
                SELECT DATE(crawled_at) as date, COUNT(*) as count
                FROM crawl_content 
                WHERE crawled_at >= datetime('now', '-7 days')
                GROUP BY DATE(crawled_at)
                ORDER BY date
            """).fetchall()
            
            # 内容长度统计
            content_stats = conn.execute("""
                SELECT 
                    AVG(LENGTH(content)) as avg_length,
                    MIN(LENGTH(content)) as min_length,
                    MAX(LENGTH(content)) as max_length,
                    COUNT(*) as total_with_content
                FROM crawl_content 
                WHERE LENGTH(content) > 0
            """).fetchone()
            
            conn.close()
            
            return {
                'success': True,
                'summary': {
                    'total_content': total_content,
                    'domain_stats': [dict(row) for row in domain_stats],
                    'status_stats': [dict(row) for row in status_stats],
                    'recent_data': [dict(row) for row in recent_data],
                    'content_stats': dict(content_stats) if content_stats else None
                }
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def search_content(self, keyword: str, domain: Optional[str] = None, 
                      limit: int = 50) -> Dict[str, Any]:
        """搜索爬取内容"""
        try:
            conn = self._get_connection()
            
            sql = """
                SELECT id, title, content, url, domain, crawled_at, status
                FROM crawl_content 
                WHERE (title LIKE ? OR content LIKE ?)
            """
            params = [f'%{keyword}%', f'%{keyword}%']
            
            if domain:
                sql += " AND domain = ?"
                params.append(domain)
            
            sql += " ORDER BY crawled_at DESC LIMIT ?"
            params.append(limit)
            
            cursor = conn.execute(sql, params)
            results = [dict(row) for row in cursor.fetchall()]
            
            conn.close()
            
            return {
                'success': True,
                'keyword': keyword,
                'domain': domain,
                'results': results,
                'count': len(results)
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def get_domain_analysis(self) -> Dict[str, Any]:
        """获取域名分析报告"""
        try:
            conn = self._get_connection()
            
            # 域名详细统计
            domain_analysis = conn.execute("""
                SELECT 
                    domain,
                    COUNT(*) as total_content,
                    AVG(LENGTH(content)) as avg_content_length,
                    MIN(crawled_at) as first_crawl,
                    MAX(crawled_at) as last_crawl,
                    COUNT(DISTINCT repository_id) as unique_repositories,
                    ROUND(
                        CASE 
                            WHEN COUNT(*) > 0 THEN 
                                (SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END) * 100.0 / COUNT(*))
                            ELSE 0 
                        END, 2
                    ) as success_rate
                FROM crawl_content 
                GROUP BY domain
                ORDER BY total_content DESC
            """).fetchall()
            
            # 活跃域名（最近7天有更新的）
            active_domains = conn.execute("""
                SELECT domain, COUNT(*) as recent_count
                FROM crawl_content 
                WHERE crawled_at >= datetime('now', '-7 days')
                GROUP BY domain
                ORDER BY recent_count DESC
            """).fetchall()
            
            conn.close()
            
            return {
                'success': True,
                'domain_analysis': [dict(row) for row in domain_analysis],
                'active_domains': [dict(row) for row in active_domains]
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def get_content_trends(self, days: int = 30) -> Dict[str, Any]:
        """获取内容趋势分析"""
        try:
            conn = self._get_connection()
            
            # 每日采集量趋势
            daily_trends = conn.execute("""
                SELECT 
                    DATE(crawled_at) as date,
                    COUNT(*) as count,
                    COUNT(DISTINCT domain) as unique_domains
                FROM crawl_content 
                WHERE crawled_at >= datetime('now', '-{} days')
                GROUP BY DATE(crawled_at)
                ORDER BY date
            """.format(days)).fetchall()
            
            # 内容质量趋势（基于内容长度）
            quality_trends = conn.execute("""
                SELECT 
                    DATE(crawled_at) as date,
                    AVG(LENGTH(content)) as avg_content_length,
                    COUNT(*) as total_content,
                    COUNT(CASE WHEN LENGTH(content) > 100 THEN 1 END) as quality_content
                FROM crawl_content 
                WHERE crawled_at >= datetime('now', '-{} days')
                GROUP BY DATE(crawled_at)
                ORDER BY date
            """.format(days)).fetchall()
            
            conn.close()
            
            return {
                'success': True,
                'period_days': days,
                'daily_trends': [dict(row) for row in daily_trends],
                'quality_trends': [dict(row) for row in quality_trends]
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def generate_report(self, report_type: str = "summary", **kwargs) -> Dict[str, Any]:
        """生成分析报告"""
        try:
            if report_type == "summary":
                return self.get_crawl_content_summary()
            elif report_type == "domain_analysis":
                return self.get_domain_analysis()
            elif report_type == "trends":
                days = kwargs.get('days', 30)
                return self.get_content_trends(days)
            elif report_type == "search":
                keyword = kwargs.get('keyword', '')
                domain = kwargs.get('domain')
                limit = kwargs.get('limit', 50)
                return self.search_content(keyword, domain, limit)
            else:
                return {
                    'success': False,
                    'error': f"Unknown report type: {report_type}"
                }
                
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }

# 创建全局工具实例
db_tool = DatabaseQueryTool()

def get_database_tool():
    """获取数据库工具实例"""
    return db_tool