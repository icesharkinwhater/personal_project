<<<<<<< HEAD
from flask import Flask, render_template, request, redirect, url_for, session, jsonify, Response, stream_with_context
import sqlite3
import hashlib
from datetime import datetime, timedelta
import sys
import os
import requests
from html.parser import HTMLParser
import json
from bs4 import BeautifulSoup
from urllib.parse import urlparse, urljoin
import re
import time
import threading
from typing import Dict, List, Any, Optional

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 导入百度爬虫模块
from baidu_spider import baidu_search

# 导入数据库工具模块
from database_tools import get_database_tool

app = Flask(__name__)
app.secret_key = 'your_secret_key_here'  # 用于session加密
app.config['SESSION_TYPE'] = 'filesystem'  # 确保会话存储在文件系统中
app.config['SESSION_PERMANENT'] = True
app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(minutes=30)

# 数据库连接函数
def get_db_connection():
    conn = sqlite3.connect('data/liaowang.db')
    conn.row_factory = sqlite3.Row
    return conn

# 登录页面
@app.route('/')
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        # 对密码进行MD5加密
        hashed_password = hashlib.md5(password.encode()).hexdigest()
        
        # 连接数据库
        conn = get_db_connection()
        user = conn.execute('SELECT * FROM users WHERE username = ? AND password = ?', 
                          (username, hashed_password)).fetchone()
        conn.close()
        
        if user:
            # 将用户信息存入session
            session['user_id'] = user['id']
            session['username'] = user['username']
            session['role'] = user['role']
            return redirect(url_for('dashboard'))
        else:
            return render_template('login.html', error='用户名或密码错误')
    
    return render_template('login.html')

# 注销功能
@app.route('/logout')
def logout():
    session.pop('user_id', None)
    session.pop('username', None)
    session.pop('role', None)
    return redirect(url_for('login'))

# 用户管理相关函数
def get_user_by_username(username):
    """根据用户名获取用户信息"""
    conn = get_db_connection()
    user = conn.execute('SELECT * FROM users WHERE username = ?', (username,)).fetchone()
    conn.close()
    return user

def create_user(username, password, role='user'):
    """创建新用户"""
    try:
        hashed_password = hashlib.md5(password.encode()).hexdigest()
        conn = get_db_connection()
        conn.execute('''
            INSERT INTO users (username, password, role)
            VALUES (?, ?, ?)
        ''', (username, hashed_password, role))
        conn.commit()
        conn.close()
        return True
    except sqlite3.IntegrityError:
        return False
    except Exception as e:
        print(f"创建用户时出错: {e}")
        return False

def update_user_password(user_id, new_password):
    """更新用户密码"""
    try:
        hashed_password = hashlib.md5(new_password.encode()).hexdigest()
        conn = get_db_connection()
        conn.execute('''
            UPDATE users SET password = ?, updated_at = CURRENT_TIMESTAMP 
            WHERE id = ?
        ''', (hashed_password, user_id))
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        print(f"更新密码时出错: {e}")
        return False

def update_user_avatar(user_id, avatar_filename):
    """更新用户头像"""
    try:
        conn = get_db_connection()
        conn.execute('''
            UPDATE users SET avatar = ?, updated_at = CURRENT_TIMESTAMP 
            WHERE id = ?
        ''', (avatar_filename, user_id))
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        print(f"更新头像时出错: {e}")
        return False

# 注册页面
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        confirm_password = request.form['confirm_password']
        
        # 验证输入
        if not username or not password:
            return render_template('register.html', error='用户名和密码不能为空')
        
        if len(username) < 3:
            return render_template('register.html', error='用户名至少需要3个字符')
        
        if len(password) < 6:
            return render_template('register.html', error='密码至少需要6个字符')
        
        if password != confirm_password:
            return render_template('register.html', error='两次输入的密码不一致')
        
        # 检查用户名是否已存在
        if get_user_by_username(username):
            return render_template('register.html', error='用户名已存在')
        
        # 创建新用户
        if create_user(username, password):
            return redirect(url_for('login'))
        else:
            return render_template('register.html', error='注册失败，请重试')
    
    return render_template('register.html')

# 设置页面
@app.route('/settings')
def settings():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    # 获取当前用户信息
    conn = get_db_connection()
    user = conn.execute('SELECT * FROM users WHERE id = ?', (session['user_id'],)).fetchone()
    conn.close()
    
    if not user:
        return redirect(url_for('login'))
    
    return render_template('settings.html', user=user)

# 设置页面API - 修改密码
@app.route('/api/settings/change_password', methods=['POST'])
def change_password():
    if 'user_id' not in session:
        return jsonify({'success': False, 'message': '未登录'}), 401
    
    data = request.json
    current_password = data.get('current_password', '')
    new_password = data.get('new_password', '')
    confirm_password = data.get('confirm_password', '')
    
    # 验证输入
    if not current_password or not new_password:
        return jsonify({'success': False, 'message': '当前密码和新密码不能为空'}), 400
    
    if len(new_password) < 6:
        return jsonify({'success': False, 'message': '新密码至少需要6个字符'}), 400
    
    if new_password != confirm_password:
        return jsonify({'success': False, 'message': '两次输入的新密码不一致'}), 400
    
    # 验证当前密码
    current_hashed = hashlib.md5(current_password.encode()).hexdigest()
    conn = get_db_connection()
    user = conn.execute('SELECT * FROM users WHERE id = ? AND password = ?', 
                       (session['user_id'], current_hashed)).fetchone()
    
    if not user:
        conn.close()
        return jsonify({'success': False, 'message': '当前密码错误'}), 400
    
    # 更新密码
    if update_user_password(session['user_id'], new_password):
        conn.close()
        return jsonify({'success': True, 'message': '密码修改成功'})
    else:
        conn.close()
        return jsonify({'success': False, 'message': '密码修改失败'}), 500

# 后台主页
@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    return render_template('dashboard.html', username=session['username'])

# 深度采集内容管理页面
@app.route('/crawl_content')
def crawl_content_management():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    return render_template('crawl_content.html', username=session['username'])

# AI模型引擎管理页面
@app.route('/ai_models')
def ai_models_management():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    return render_template('ai_models.html', username=session['username'])

# AI分析与报告页面
@app.route('/ai_analysis')
def ai_analysis():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    return render_template('ai_analysis.html', username=session['username'])

# 爬虫控制面板
@app.route('/spider_control')
def spider_control():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    return render_template('spider_control.html', username=session['username'])

# 百度爬虫API
@app.route('/api/crawl', methods=['POST'])
def crawl():
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    keyword = request.json.get('keyword', '')
    if not keyword:
        return jsonify({'error': '请提供搜索关键词'}), 400
    
    # 获取爬虫配置
    spider_config = request.json.get('spider_config', {})
    if not spider_config:
        # 默认使用百度爬虫
        spider_config = {'baidu': True}
    
    try:
        results = []
        
        # 根据配置使用适当的爬虫
        if spider_config.get('baidu', True):
            # 调用百度爬虫
            baidu_results = baidu_search(keyword)
            if baidu_results:
                # 为每个结果添加爬虫名称
                for item in baidu_results:
                    item['spider'] = '百度搜索爬虫'
                results.extend(baidu_results)
        
        # 可以添加更多爬虫的逻辑
        
        if results:
            return jsonify({'success': True, 'data': results, 'keyword': keyword})
        else:
            return jsonify({'error': '没有可用的爬虫或爬虫获取数据失败'}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# 保存数据到数据库API
@app.route('/api/save_data', methods=['POST'])
def save_data():
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    data = request.json.get('data', [])
    if not data:
        return jsonify({'error': '请提供要保存的数据'}), 400
    
    conn = get_db_connection()
    try:
        domains = set()
        for item in data:
            conn.execute(
                'INSERT INTO data_repository (keyword, content, source) VALUES (?, ?, ?)',
                (item['keyword'], item['content'], item.get('source', 'baidu'))
            )
            
            # 提取域名以便后续自动绑定规则
            source = item.get('source', '')
            if source:
                try:
                    from urllib.parse import urlparse
                    parsed_url = urlparse(source)
                    if parsed_url.netloc:
                        domains.add(parsed_url.netloc)
                except:
                    pass
        conn.commit()
        
        # 为每个域名执行自动规则绑定
        for domain in domains:
            auto_bind_rules(domain)
        
        return jsonify({'success': True, 'message': '数据保存成功'})
    except Exception as e:
        conn.rollback()
        return jsonify({'error': str(e)}), 500
    finally:
        conn.close()

# 获取数据仓库API
@app.route('/api/data_repository', methods=['GET'])
def get_data_repository():
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    keyword = request.args.get('keyword', '')
    date = request.args.get('date', '')
    
    conn = get_db_connection()
    query = '''
        SELECT dr.*, cr.rule_name, cr.id as rule_id
        FROM data_repository dr
        LEFT JOIN crawl_rules cr ON dr.rule_id = cr.id
        WHERE 1=1
    '''
    params = []
    
    if keyword:
        query += ' AND dr.keyword LIKE ?'
        params.append(f'%{keyword}%')
    
    if date:
        query += ' AND DATE(dr.created_at) = ?'
        params.append(date)
    
    query += ' ORDER BY dr.created_at DESC'
    
    data = conn.execute(query, params).fetchall()
    conn.close()
    
    # 转换为JSON格式
    result = []
    for item in data:
        result.append({
            'id': item['id'],
            'keyword': item['keyword'],
            'content': item['content'],
            'source': item['source'],
            'created_at': item['created_at'],
            'status': item['status'],
            'rule_id': item['rule_id'],
            'rule_name': item['rule_name']
        })
    
    return jsonify({'success': True, 'data': result})

# 采集单条数据API
@app.route('/api/crawl_single', methods=['POST'])
def crawl_single():
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    data_id = request.json.get('id')
    if not data_id:
        return jsonify({'error': '请提供数据ID'}), 400
    
    try:
        conn = get_db_connection()
        
        # 获取要采集的数据
        data_item = conn.execute('SELECT * FROM data_repository WHERE id = ?', (data_id,)).fetchone()
        if not data_item:
            conn.close()
            return jsonify({'error': '数据不存在'}), 404
        
        # 从内容中提取URL
        import re
        url_match = re.search(r'链接: (https?://[^\n]+)', data_item['content'])
        if not url_match:
            conn.close()
            return jsonify({'error': '无法从内容中提取URL'}), 400
        
        url = url_match.group(1)
        domain = None
        try:
            from urllib.parse import urlparse
            parsed_url = urlparse(url)
            domain = parsed_url.hostname
        except:
            conn.close()
            return jsonify({'error': 'URL格式无效'}), 400
        
        # 执行采集
        import requests
        from bs4 import BeautifulSoup
        
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Referer': 'https://www.baidu.com/',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7',
            'Accept-Language': 'zh-CN,zh;q=0.9',
            'Cache-Control': 'no-cache',
            'Connection': 'keep-alive',
            'Pragma': 'no-cache'
        }
        
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        # 处理编码问题
        if response.encoding == 'ISO-8859-1':
            # 尝试自动检测编码
            response.encoding = response.apparent_encoding
        
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # 查找匹配的采集规则
        rules = conn.execute('SELECT * FROM crawl_rules WHERE domain = ?', (domain,)).fetchall()
        
        title = ''
        content = ''
        
        if rules:
            # 使用第一个匹配的规则进行采集
            rule = rules[0]
            
            # 提取标题
            if rule['title_xpath'].startswith('//'):
                # 使用XPath提取
                try:
                    from lxml import etree
                    tree = etree.HTML(response.text.encode(response.encoding))
                    title_elements = tree.xpath(rule['title_xpath'])
                    if title_elements:
                        title = title_elements[0].text_content().strip()
                except ImportError:
                    # lxml模块不可用，跳过XPath提取
                    pass
                except Exception:
                    # 其他XPath提取错误，跳过
                    pass
            else:
                # 使用CSS选择器提取
                try:
                    title_element = soup.select_one(rule['title_xpath'])
                    if title_element:
                        title = title_element.get_text(strip=True)
                except Exception:
                    # CSS选择器提取错误，跳过
                    pass
            
            # 提取内容
            if rule['content_xpath'].startswith('//'):
                # 使用XPath提取
                try:
                    from lxml import etree
                    tree = etree.HTML(response.text.encode(response.encoding))
                    content_elements = tree.xpath(rule['content_xpath'])
                    if content_elements:
                        content = content_elements[0].text_content().strip()
                except ImportError:
                    # lxml模块不可用，跳过XPath提取
                    pass
                except Exception:
                    # 其他XPath提取错误，跳过
                    pass
            else:
                # 使用CSS选择器提取
                try:
                    content_element = soup.select_one(rule['content_xpath'])
                    if content_element:
                        content = content_element.get_text(separator='\n', strip=True)
                except Exception:
                    # CSS选择器提取错误，跳过
                    pass
        else:
            # 没有找到规则，使用智能解析器
            parser = SmartContentParser(response.text, url)
            title = parser.title
            content = parser.content
        
        if not title:
            title = data_item['keyword']
        
        # 保存采集结果
        cursor = conn.execute(
            'INSERT INTO crawl_content (repository_id, title, content, url, domain, crawled_at, status) VALUES (?, ?, ?, ?, ?, datetime(), ?)',
            (data_id, title, content, url, domain, 'success')
        )
        crawl_id = cursor.lastrowid
        
        # 更新data_repository的状态
        conn.execute('UPDATE data_repository SET status = ? WHERE id = ?', ('crawled', data_id))
        
        conn.commit()
        conn.close()
        
        return jsonify({'success': True, 'data': {
            'id': crawl_id,
            'title': title,
            'content': content,
            'url': url,
            'domain': domain,
            'status': 'success'
        }})
        
    except Exception as e:
        try:
            conn.close()
        except:
            pass
        return jsonify({'error': str(e)}), 500

# 采集多条数据API
@app.route('/api/crawl_batch', methods=['POST'])
def crawl_batch():
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    data_ids = request.json.get('ids', [])
    if not data_ids or not isinstance(data_ids, list):
        return jsonify({'error': '请提供有效的数据ID列表'}), 400
    
    results = {
        'success_count': 0,
        'failed_count': 0,
        'details': []
    }
    
    conn = get_db_connection()
    
    for data_id in data_ids:
        try:
            # 获取要采集的数据
            data_item = conn.execute('SELECT * FROM data_repository WHERE id = ?', (data_id,)).fetchone()
            if not data_item:
                results['failed_count'] += 1
                results['details'].append({
                    'id': data_id,
                    'status': 'failed',
                    'error': '数据不存在'
                })
                continue
            
            # 从内容中提取URL
            import re
            url_match = re.search(r'链接: (https?://[^\n]+)', data_item['content'])
            if not url_match:
                results['failed_count'] += 1
                results['details'].append({
                    'id': data_id,
                    'status': 'failed',
                    'error': '无法从内容中提取URL'
                })
                continue
            
            url = url_match.group(1)
            domain = None
            try:
                from urllib.parse import urlparse
                parsed_url = urlparse(url)
                domain = parsed_url.hostname
            except:
                results['failed_count'] += 1
                results['details'].append({
                    'id': data_id,
                    'status': 'failed',
                    'error': 'URL格式无效'
                })
                continue
            
            # 执行采集
            import requests
            from bs4 import BeautifulSoup
            
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()
            
            # 处理编码问题
            if response.encoding == 'ISO-8859-1':
                # 尝试自动检测编码
                response.encoding = response.apparent_encoding
            
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # 查找匹配的采集规则
            rules = conn.execute('SELECT * FROM crawl_rules WHERE domain = ?', (domain,)).fetchall()
            
            title = ''
            content = ''
            
            if rules:
                # 使用第一个匹配的规则进行采集
                rule = rules[0]
                
                # 提取标题
                if rule['title_xpath'].startswith('//'):
                    # 使用XPath提取
                    try:
                        from lxml import etree
                        tree = etree.HTML(response.text.encode(response.encoding))
                        title_elements = tree.xpath(rule['title_xpath'])
                        if title_elements:
                            title = title_elements[0].text_content().strip()
                    except ImportError:
                        # lxml模块不可用，跳过XPath提取
                        pass
                    except Exception:
                        # 其他XPath提取错误，跳过
                        pass
                else:
                    # 使用CSS选择器提取
                    try:
                        title_element = soup.select_one(rule['title_xpath'])
                        if title_element:
                            title = title_element.get_text(strip=True)
                    except Exception:
                        # CSS选择器提取错误，跳过
                        pass
                
                # 提取内容
                if rule['content_xpath'].startswith('//'):
                    # 使用XPath提取
                    try:
                        from lxml import etree
                        tree = etree.HTML(response.text.encode(response.encoding))
                        content_elements = tree.xpath(rule['content_xpath'])
                        if content_elements:
                            content = content_elements[0].text_content().strip()
                    except ImportError:
                        # lxml模块不可用，跳过XPath提取
                        pass
                    except Exception:
                        # 其他XPath提取错误，跳过
                        pass
                else:
                    # 使用CSS选择器提取
                    try:
                        content_element = soup.select_one(rule['content_xpath'])
                        if content_element:
                            content = content_element.get_text(separator='\n', strip=True)
                    except Exception:
                        # CSS选择器提取错误，跳过
                        pass
            else:
                # 没有找到规则，使用智能解析器
                parser = SmartContentParser(response.text, url)
                title = parser.title
                content = parser.content
            
            if not title:
                title = data_item['keyword']
            
            # 保存采集结果
            conn.execute(
                'INSERT INTO crawl_content (repository_id, title, content, url, domain, crawled_at, status) VALUES (?, ?, ?, ?, ?, datetime(), ?)',
                (data_id, title, content, url, domain, 'success')
            )
            
            # 更新data_repository的状态
            conn.execute('UPDATE data_repository SET status = ? WHERE id = ?', ('crawled', data_id))
            
            results['success_count'] += 1
            results['details'].append({
                'id': data_id,
                'status': 'success',
                'title': title,
                'url': url
            })
            
        except Exception as e:
            results['failed_count'] += 1
            results['details'].append({
                'id': data_id,
                'status': 'failed',
                'error': str(e)
            })
    
    conn.commit()
    conn.close()
    
    return jsonify({'success': True, 'results': results})

# 获取采集结果API
@app.route('/api/crawl_results', methods=['GET'])
def get_crawl_results():
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    conn = get_db_connection()
    data = conn.execute('SELECT * FROM crawl_content ORDER BY crawled_at DESC').fetchall()
    conn.close()
    
    # 转换为JSON格式
    result = []
    for item in data:
        result.append({
            'id': item['id'],
            'repository_id': item['repository_id'],
            'title': item['title'],
            'content': item['content'],
            'url': item['url'],
            'domain': item['domain'],
            'crawled_at': item['crawled_at'],
            'status': item['status']
        })
    
    return jsonify({'success': True, 'data': result})

# 获取单条数据API
@app.route('/api/data_repository/<int:id>', methods=['GET'])
def get_single_data(id):
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    conn = get_db_connection()
    data = conn.execute('SELECT * FROM data_repository WHERE id = ?', (id,)).fetchone()
    conn.close()
    
    if data:
        return jsonify({'success': True, 'data': {
            'id': data['id'],
            'keyword': data['keyword'],
            'content': data['content'],
            'source': data['source'],
            'created_at': data['created_at'],
            'status': data['status']
        }})
    else:
        return jsonify({'error': '数据不存在'}), 404

# 智能内容解析器
class SmartContentParser:
    def __init__(self, html, url):
        self.soup = BeautifulSoup(html, 'html.parser')
        self.url = url
        self.domain = urlparse(url).netloc
        self.title = self.extract_title()
        self.content = self.extract_content()
        self.title_xpath = self.guess_title_xpath()
        self.content_xpath = self.guess_content_xpath()
    
    # 提取标题（优先级规则）
    def extract_title(self):
        title_candidates = []
        
        # 1. 优先从meta标签提取（Open Graph和Twitter Card）
        meta_tags = [
            # 社交分享标签
            ('meta', {'property': 'og:title'}),
            ('meta', {'property': 'twitter:title'}),
            ('meta', {'property': 'article:title'}),
            ('meta', {'name': 'title'}),
            # 中文网站特定标签
            ('meta', {'name': 'weibo:title'}),
            ('meta', {'name': 'sogou_title'}),
            ('meta', {'name': 'baiduspider'}),
            ('meta', {'name': 'msapplication-TileImage'}),
            # 其他常见meta标签
            ('meta', {'name': 'dc.title'}),
            ('meta', {'name': 'keywords'}),
            ('meta', {'name': 'description'}),
            # 特殊网站标签
            ('meta', {'name': '360-title'}),
            ('meta', {'name': 'bingbot'})
        ]
        
        for tag_name, attrs in meta_tags:
            meta_tag = self.soup.find(tag_name, attrs)
            if meta_tag and meta_tag.get('content'):
                title_candidates.append(meta_tag.get('content').strip())
        
        # 2. 网站特定规则
        site_specific_rules = {
            # 知乎
            'zhihu.com': lambda: self.soup.find('h1', class_='Post-Title') or self.soup.find('div', class_='QuestionHeader-title'),
            # 微博
            'weibo.com': lambda: self.soup.find('h1', class_='title') or self.soup.find('div', class_='name'),
            # 百度贴吧
            'tieba.baidu.com': lambda: self.soup.find('h1', class_='core_title_txt') or self.soup.find('div', class_='core_title_wrap'),
            # 今日头条
            'toutiao.com': lambda: self.soup.find('h1', class_='article-title') or self.soup.find('div', class_='title'),
            # 新浪新闻
            'sina.com.cn': lambda: self.soup.find('h1', class_='main-title') or self.soup.find('div', class_='art_tit_h1'),
            # 网易新闻
            '163.com': lambda: self.soup.find('h1', class_='post_title') or self.soup.find('div', class_='h1title'),
            # 腾讯新闻
            'qq.com': lambda: self.soup.find('h1', class_='article-title') or self.soup.find('div', class_='hd'),
            # 搜狐新闻
            'sohu.com': lambda: self.soup.find('h1', class_='text-title') or self.soup.find('div', class_='title'),
            # CSDN
            'csdn.net': lambda: self.soup.find('h1', class_='title-article') or self.soup.find('div', class_='title'),
            # 简书
            'jianshu.com': lambda: self.soup.find('h1', class_='title') or self.soup.find('div', class_='article-title')
        }
        
        for domain, selector_func in site_specific_rules.items():
            if domain in self.domain:
                try:
                    element = selector_func()
                    if element and element.text.strip():
                        title_candidates.append(element.text.strip())
                except Exception:
                    continue
        
        # 2. 从h1-h3标签提取
        for tag in ['h1', 'h2', 'h3']:
            # 查找所有h1-h3标签
            headings = self.soup.find_all(tag)
            for heading in headings:
                if heading and heading.text.strip():
                    # 排除具有特定class的heading（通常不是主标题）
                    class_attr = heading.get('class', [])
                    class_text = ' '.join(class_attr).lower()
                    if not any(kw in class_text for kw in ['sidebar', 'footer', 'header', 'breadcrumb', 'navigation']):
                        title_candidates.append(heading.text.strip())
        
        # 3. 从传统title标签提取
        title_tag = self.soup.find('title')
        if title_tag and title_tag.text.strip():
            title_candidates.append(title_tag.text.strip())
        
        # 4. 从常见标题容器提取
        common_title_selectors = [
            re.compile(r'title|headline|article-title|post-title|entry-title|page-title|content-title|main-title', re.IGNORECASE),
            re.compile(r'h\d|heading', re.IGNORECASE)
        ]
        
        for pattern in common_title_selectors:
            elements = self.soup.find_all(class_=pattern) + self.soup.find_all(id=pattern)
            for element in elements:
                if element and element.text.strip():
                    title_candidates.append(element.text.strip())
        
        # 5. 从特定标签组合中提取
        # 查找包含h1的article或main标签
        article_tag = self.soup.find('article')
        if article_tag:
            article_h1 = article_tag.find('h1')
            if article_h1 and article_h1.text.strip():
                title_candidates.append(article_h1.text.strip())
        
        main_tag = self.soup.find('main')
        if main_tag:
            main_h1 = main_tag.find('h1')
            if main_h1 and main_h1.text.strip():
                title_candidates.append(main_h1.text.strip())
        
        # 过滤空字符串并评估标题质量
        valid_titles = [t for t in title_candidates if t and len(t) > 1]
        
        if not valid_titles:
            return '无标题'
        
        # 标题质量评估（基于长度、关键词、位置和语义完整性）
        def evaluate_title(title):
            # 1. 长度评分（理想标题长度在10-100个字符之间）
            length_score = min(1, max(0, (len(title) - 10) / 90))
            
            # 2. 关键词密度评分（包含中文或英文关键词）
            # 计算中文字符比例
            chinese_chars = sum(1 for c in title if '\u4e00' <= c <= '\u9fff')
            english_words = sum(1 for w in re.findall(r'[a-zA-Z]+', title))
            has_keywords = chinese_chars > 2 or english_words > 1
            keyword_score = 1 if has_keywords else 0.3
            
            # 3. 关键词位置评分（关键词在开头更好）
            first_half = title[:len(title)//2]
            first_chars = title[:10]
            # 检查前半部分或前10个字符是否包含关键词
            has_front_keywords = (sum(1 for c in first_half if '\u4e00' <= c <= '\u9fff') > 1 or 
                                sum(1 for w in re.findall(r'[a-zA-Z]+', first_half)) > 0)
            has_start_keywords = (sum(1 for c in first_chars if '\u4e00' <= c <= '\u9fff') > 0 or 
                                sum(1 for w in re.findall(r'[a-zA-Z]+', first_chars)) > 0)
            position_score = 1 if has_start_keywords else 0.7 if has_front_keywords else 0.3
            
            # 4. 特殊字符评分（不包含过多特殊字符）
            special_char_ratio = len([c for c in title if not c.isalnum() and not c.isspace()]) / len(title)
            special_score = max(0, 1 - special_char_ratio)
            
            # 5. 语义完整性评分（避免包含垃圾关键词）
            garbage_keywords = ['广告', '推广', '赞助商', '下载', '注册', '登录', '点击']
            has_garbage = any(kw in title for kw in garbage_keywords)
            semantic_score = 0.2 if has_garbage else 1
            
            # 6. 与网站域名相关性评分
            domain_keywords = re.findall(r'[a-zA-Z]+', self.domain)
            has_domain_relation = any(kw.lower() in title.lower() for kw in domain_keywords)
            domain_score = 1 if has_domain_relation else 0.7
            
            # 7. 避免过多数字评分
            digit_ratio = len([c for c in title if c.isdigit()]) / len(title)
            digit_score = 1 if digit_ratio < 0.3 else max(0, 1 - (digit_ratio - 0.3) / 0.7)
            
            # 综合评分
            total_score = (length_score * 0.2 + 
                        keyword_score * 0.25 + 
                        position_score * 0.2 + 
                        special_score * 0.1 + 
                        semantic_score * 0.1 + 
                        domain_score * 0.05 + 
                        digit_score * 0.1)
            
            return total_score
        
        # 对标题进行质量排序
        valid_titles.sort(key=evaluate_title, reverse=True)
        
        # 对最佳标题进行净化
        best_title = valid_titles[0]
        
        # 去除可能的站点名称后缀（如 " - 网站名称"）
        separators = [
            ' - ', ' | ', ' _ ', ' · ', ' / ', ' \\ ',  # 英文分隔符
            ' | ', ' · ', ' — ', ' － ', ' _ '  # 中文分隔符
        ]
        
        # 去重分隔符
        separators = list(set(separators))
        
        for sep in separators:
            if sep in best_title:
                parts = best_title.split(sep)
                if len(parts) > 1:
                    # 检查各部分是否可能是主标题
                    for i, part in enumerate(parts):
                        # 主标题通常长度适中（5-100个字符）
                        if 5 <= len(part.strip()) <= 100:
                            # 检查其他部分是否可能是站点名称
                            other_parts = parts[:i] + parts[i+1:]
                            site_candidate = sep.join(other_parts)
                            
                            # 站点名称通常较短或包含常见网站标识词
                            common_site_words = ['新闻', '资讯', '博客', '论坛', '网', '网站', '门户', '在线', '官方', '首页', 'index']
                            is_site_name = (len(site_candidate) < len(part.strip()) or 
                                           any(word in site_candidate for word in common_site_words) or
                                           domain in site_candidate)
                            
                            if is_site_name:
                                return part.strip()
        
        return best_title.strip()
    
    # 提取主要内容（优先级规则）
    def extract_content(self):
        # 内容区域候选标签
        content_candidates = []
        
        # 1. 优先从meta标签提取描述
        meta_og_desc = self.soup.find('meta', property='og:description')
        if meta_og_desc and meta_og_desc.get('content'):
            content_candidates.append(meta_og_desc.get('content').strip())
        
        meta_twitter_desc = self.soup.find('meta', property='twitter:description')
        if meta_twitter_desc and meta_twitter_desc.get('content'):
            content_candidates.append(meta_twitter_desc.get('content').strip())
        
        meta_desc = self.soup.find('meta', attrs={'name': 'description'})
        if meta_desc and meta_desc.get('content'):
            content_candidates.append(meta_desc.get('content').strip())
        
        # 2. 从语义化标签提取
        for tag in ['article', 'main', 'content']:
            element = self.soup.find(tag)
            if element:
                content_candidates.append(self.clean_content(element))
        
        # 3. 从常见内容容器提取
        common_content_patterns = [
            # 英文常见内容容器
            r'article|content|main|post|entry|body|article-body|post-content|page-content|content-body|main-content|article-content',
            r'content-area|primary-content|body-content|full-content|inner-content|main-body|main-area',
            r'entry-content|single-content|post-body|article-text|article-body-text|article-body-content',
            r'content-wrapper|content-container|content-inner|content-main|content-full',
            r'blog|news|story|feature|column|section|post-entry|post-main|post-text',
            r'page|article-content|article-main|article-container|post-article',
            # 中文常见内容容器
            r'content|article|body|post|entry|main|正文|文章|内容|主体|文章内容|正文内容|文章正文|主体内容',
            r'content_text|article_text|body_text|content_main|content_body|content_inner',
            r'post_content|entry_content|main_content|article_content|body_content',
            r'正文内容|文章内容|主体内容|核心内容|新闻内容|资讯内容|博客内容',
            r'content_article|article_body|post_body|content_post|entry_body',
            r'content_detail|detail_content|article_detail|detail_article|post_detail',
            r'article-container|content-container|main-container|body-container',
            r'container-content|container-main|container-body|container-article'
        ]
        
        # 查找具有常见内容class的div元素
        content_divs = []
        for pattern_str in common_content_patterns:
            pattern = re.compile(pattern_str, re.IGNORECASE)
            content_divs += self.soup.find_all('div', class_=pattern) + self.soup.find_all('div', id=pattern)
        
        # 去重
        content_divs = list(set(content_divs))
        
        for element in content_divs:
            content = self.clean_content(element)
            if len(content) > 100:  # 确保内容足够长
                content_candidates.append(content)
        
        # 4. 网站特定内容提取规则
        site_specific_content_rules = {
            # 知乎
            'zhihu.com': lambda: self.soup.find('div', class_='Post-RichTextContainer') or self.soup.find('div', class_='RichContent-inner'),
            # 微博
            'weibo.com': lambda: self.soup.find('div', class_='WB_text') or self.soup.find('div', class_='detail_wbtext_4CRf9'),
            # 百度贴吧
            'tieba.baidu.com': lambda: self.soup.find('div', class_='d_post_content') or self.soup.find('div', class_='p_content'),
            # 今日头条
            'toutiao.com': lambda: self.soup.find('div', class_='article-content') or self.soup.find('div', class_='content'),
            # 新浪新闻
            'sina.com.cn': lambda: self.soup.find('div', class_='article-body') or self.soup.find('div', class_='art_content'),
            # 网易新闻
            '163.com': lambda: self.soup.find('div', class_='post_body') or self.soup.find('div', class_='art_content'),
            # 腾讯新闻
            'qq.com': lambda: self.soup.find('div', class_='article-content') or self.soup.find('div', class_='content'),
            # 搜狐新闻
            'sohu.com': lambda: self.soup.find('div', class_='article-text') or self.soup.find('div', class_='content'),
            # CSDN
            'csdn.net': lambda: self.soup.find('div', class_='article_content') or self.soup.find('div', class_='content'),
            # 简书
            'jianshu.com': lambda: self.soup.find('div', class_='show-content') or self.soup.find('div', class_='content'),
            # 掘金
            'juejin.cn': lambda: self.soup.find('div', class_='article-content') or self.soup.find('div', class_='markdown-body'),
            # 微信公众号
            'mp.weixin.qq.com': lambda: self.soup.find('div', class_='rich_media_content') or self.soup.find('div', class_='content')
        }
        
        for domain, selector_func in site_specific_content_rules.items():
            if domain in self.domain:
                try:
                    element = selector_func()
                    if element:
                        content = self.clean_content(element)
                        if len(content) > 100:  # 确保内容足够长
                            content_candidates.append(content)
                except Exception:
                    continue
        
        # 4. 查找p标签集中的区域（通常是文章主体）
        p_tags = self.soup.find_all('p')
        if p_tags and len(p_tags) > 5:
            # 过滤掉太短的p标签（可能是垃圾内容）
            valid_p_tags = []
            for p in p_tags:
                text = p.get_text(strip=True)
                if len(text) > 5:  # 只保留内容长度大于5的p标签
                    valid_p_tags.append(p)
            
            if valid_p_tags:
                # 找到包含最多p标签的父元素（考虑不同层级）
                parent_elements = {}
                parent_details = {}
                
                for p in valid_p_tags:
                    # 检查当前p标签的多个层级父元素（最多5层）
                    current_parent = p.find_parent()
                    for level in range(5):  # 检查5层父元素
                        if current_parent:
                            parent_key = str(current_parent)
                            parent_elements[parent_key] = parent_elements.get(parent_key, 0) + 1
                            
                            # 保存父元素的详细信息
                            if parent_key not in parent_details:
                                parent_details[parent_key] = {
                                    'element': current_parent,
                                    'tag_name': current_parent.name,
                                    'p_count': 0,
                                    'total_tags': len(current_parent.find_all())
                                }
                            parent_details[parent_key]['p_count'] += 1
                            
                            # 继续向上查找
                            current_parent = current_parent.find_parent()
                        else:
                            break
                
                if parent_elements:
                    # 计算每个父元素的p标签密度（p标签数量/总标签数量）
                    for parent_key, p_count in parent_elements.items():
                        details = parent_details[parent_key]
                        details['p_density'] = p_count / max(details['total_tags'], 1)
                        
                    # 按p标签数量和密度综合排序
                    def parent_score(item):
                        parent_key, p_count = item
                        details = parent_details[parent_key]
                        # 语义化标签加分
                        semantic_bonus = 1.5 if details['tag_name'] in ['article', 'main', 'section', 'div'] else 1.0
                        # p标签密度加分
                        density_bonus = (details['p_density'] + 1)  # 密度越高，加分越多
                        return p_count * semantic_bonus * density_bonus
                    
                    sorted_parents = sorted(parent_elements.items(), key=parent_score, reverse=True)
                    
                    # 考虑前5个最有可能的父元素
                    for parent_str, p_count in sorted_parents[:5]:
                        details = parent_details[parent_str]
                        content = self.clean_content(details['element'])
                        # 检查内容质量：长度、p标签比例
                        if len(content) > 150 and len(content.split('\n')) > 3:
                            content_candidates.append(content)
                            break  # 找到第一个合适的就返回
        
        # 5. 检测网页类型并应用相应的提取策略
        page_type = self.detect_page_type()
        page_specific_content = self.extract_by_page_type(page_type)
        if page_specific_content:
            content_candidates.append(page_specific_content)
        
        # 6. 从body标签提取（最后手段）
        body = self.soup.find('body')
        if body:
            content_candidates.append(self.clean_content(body))
        
        # 返回最长的有效内容
        valid_contents = [c for c in content_candidates if c and len(c) > 20]
        if valid_contents:
            # 根据网页类型调整排序策略
            def content_score(content):
                # 基础分数是内容长度
                base_score = len(content)
                # 不同网页类型的内容质量权重
                type_weights = {
                    'news': 1.2,
                    'blog': 1.1,
                    'forum': 1.0,
                    'article': 1.3,
                    'wiki': 1.4,
                    'general': 1.0
                }
                # 去除空行后的有效内容比例
                non_empty_lines = [line for line in content.split('\n') if line.strip()]
                content_density = len(non_empty_lines) / max(len(content.split('\n')), 1)
                # 综合分数
                return base_score * type_weights.get(page_type, 1.0) * content_density
            
            # 按综合分数排序，返回最高分数的内容
            valid_contents.sort(key=content_score, reverse=True)
            return valid_contents[0]
        
        # 如果所有方法都失败，尝试直接从html提取基本文本
        basic_text = self.soup.get_text(separator='\n', strip=True)
        if basic_text and len(basic_text) > 20:
            return basic_text[:1000]  # 返回前1000个字符
        
        return '无内容'
    
    # 检测网页类型
    def detect_page_type(self):
        # 1. 根据域名判断
        domain_types = {
            # 新闻网站
            r'news\.|\.news': 'news',
            r'sina\.com\.cn|sohu\.com|163\.com|qq\.com|toutiao\.com|ifeng\.com|cntv\.cn|xinhuanet\.com|people\.com\.cn|cctv\.com|china\.com\.cn|chinanews\.com|ce\.cn|caixin\.com|thepaper\.cn|guokr\.com|huanqiu\.com|news\.baidu\.com|news\.sina\.com\.cn|news\.sohu\.com|news\.163\.com|news\.qq\.com|news\.ifeng\.com|news\.xinhuanet\.com|www\.xinhuanet\.com|www\.people\.com\.cn|world\.people\.com\.cn|finance\.people\.com\.cn|politics\.people\.com\.cn|opinion\.people\.com\.cn': 'news',
            # 博客平台
            r'blog\.|\.blog': 'blog',
            r'csdn\.net|jianshu\.com|segmentfault\.com|blog\.csdn\.net|cnblogs\.com|51cto\.com|itpub\.net|wordpress\.com|blogspot\.com|medium\.com|tumblr\.com|lofter\.com|blog\.sina\.com\.cn|blog\.qq\.com|hexo\.io|blog\.163\.com|blog\.csdn\.net|blog\.sohu\.com|blog\.sina\.com\.cn|blog\.qq\.com|blog\.china\.com|blog\.ifeng\.com|blog\.xinhuanet\.com': 'blog',
            # 论坛
            r'bbs\.|forum\.|\.bbs|\.forum': 'forum',
            r'tieba\.baidu\.com|zhihu\.com|v2ex\.com|segmentfault\.com|csdn\.net\/bbs|bbs\.csdn\.net|bbs\.zhihu\.com|bbs\.tencent\.com|discuz\.net|bbs\.people\.com\.cn|mops\.twse\.com\.tw|board\.stocknews\.com\.tw|forum\.csdn\.net|bbs\.sina\.com\.cn|bbs\.sohu\.com|bbs\.163\.com|bbs\.qq\.com|bbs\.ifeng\.com|bbs\.xinhuanet\.com|bbs\.china\.com|bbs\.tom\.com': 'forum',
            # 百科
            r'wiki\.|\.wiki|baike\.baidu\.com|baike\.sogou\.com|baike\.bing\.com|wikipedia\.org|zh\.wikipedia\.org|en\.wikipedia\.org|baike\.so\.com|baike\.360\.cn|baike\.haosou\.com|baike\.sina\.com\.cn|baike\.163\.com|baike\.qq\.com': 'wiki',
            # 电商
            r'taobao\.com|tmall\.com|jd\.com|amazon\.com|amazon\.cn|suning\.com|gome\.com\.cn|pinduoduo\.com|tmall\.hk|考拉海购\.com|ysg\.mail\.taobao\.com|vip\.com|jd\.hk|jd\.id|jd\.th|shopee\.com|lazada\.com|alibaba\.com|1688\.com|dangdang\.com|joybuy\.com|yhd\.com|suning\.com|gome\.com\.cn|vancl\.com|shangpin\.com|luxury\.com|agoda\.com|ctrip\.com|elong\.com|fliggy\.com|mafengwo\.cn': 'ecommerce',
            # 视频
            r'youku\.com|iqiyi\.com|tudou\.com|v\.qq\.com|bilibili\.com|acfun\.cn|mgtv\.com|pptv\.com|le\.com|sohu\.tv|wasu\.com|xigua\.com|ixigua\.com|douyin\.com|kuaishou\.com|youtube\.com|vimeo\.com|videohub\.bing\.com|tv\.sohu\.com|tv\.163\.com|tv\.qq\.com|tv\.cntv\.com|tv\.cctv\.com|tv\.mgtv\.com|tv\.pptv\.com|tv\.youku\.com|tv\.iqiyi\.com|tv\.tudou\.com': 'video',
            # 社交媒体
            r'weibo\.com|weixin\.qq\.com|twitter\.com|facebook\.com|instagram\.com|linkedin\.com|tiktok\.com|snapchat\.com|pinterest\.com|reddit\.com|tumblr\.com|dribbble\.com|behance\.net|quora\.com|meme\.com|medium\.com|qq\.com|qq\.com\/qq\.com|qq\.com\/qq\.com|qq\.com\/qq\.com|qq\.com\/qq\.com|qq\.com\/qq\.com|qq\.com\/qq\.com|qq\.com\/qq\.com|qq\.com\/qq\.com|qq\.com\/qq\.com': 'social',
            # 文档分享
            r'docs\.google\.com|slideshare\.net|scribd\.com|docin\.com|wenku\.baidu\.com|ishare\.iask\.sina\.com\.cn|pdfdrive\.com|issuu\.com|slides\.docs\.google\.com|d.wanfangdata.com.cn|cnki.net|vip.qikan.com|wanfangdata.com.cn|cnki.net|vip.qikan.com|cnki.net|vip.qikan.com|cnki.net|vip.qikan.com': 'document',
            # 在线教育
            r'coursera\.org|edx\.org|udemy\.com|khanacademy\.org|mooc\.cn|icourse163\.org|study\.163\.com|xuetangx\.com|zhihuishu\.com|chaoxing\.com|moodle\.org|canvas\.instructure\.com|xuexi\.cn|xuexi\.com|mooc\.org|icourse163\.com|study\.163\.com|xuetangx\.com|zhihuishu\.com|chaoxing\.com|moodle\.org|canvas\.instructure\.com|zhihu\.com|zhihu\.com\/question|zhihu\.com\/answer': 'education',
            # 图片分享
            r'flickr\.com|instagram\.com|500px\.com|pinterest\.com|unsplash\.com|pixabay\.com|pexels\.com|soogif\.com|giphy\.com|imgur\.com|photobucket\.com|image\.baidu\.com|pic\.baidu\.com|photo\.baidu\.com|image\.sogou\.com|image\.sohu\.com|image\.163\.com|image\.qq\.com|image\.ifeng\.com|image\.xinhuanet\.com|image\.china\.com': 'image',
            # 音乐网站
            r'qqmusic\.com|kugou\.com|kuwo\.cn|xiami\.com|netease\.com|music\.163\.com|spotify\.com|apple\.com\/music|soundcloud\.com|bandcamp\.com|youtube\.com\/music|music\.google\.com|music\.baidu\.com|music\.sogou\.com|music\.sohu\.com|music\.163\.com|music\.qq\.com|music\.ifeng\.com|music\.xinhuanet\.com|music\.china\.com': 'music'
        }
        
        for pattern, page_type in domain_types.items():
            if re.search(pattern, self.domain, re.IGNORECASE):
                return page_type
        
        # 2. 根据内容结构判断
        # 检查是否有新闻特征
        if (self.soup.find('div', class_=re.compile(r'news|article|press|story|headline|headline-wrap|news-content|article-body|article-main|news-article|新闻|资讯', re.IGNORECASE)) or 
            self.soup.find('time') or 
            self.soup.find('span', class_=re.compile(r'date|time|publish|source|origin|release|update|post-time|日期|时间|发布|来源|更新', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'byline|author-line|reporter|correspondent|journalist|记者|作者|编辑|责编', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'news-source|article-source|info-source|source-info|新闻来源|文章来源|信息来源', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'news-container|article-container|news-main|main-news|新闻容器|文章容器', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'content|main|article|新闻内容|文章内容', re.IGNORECASE))):
            return 'news'
        
        # 检查是否有博客特征
        if (self.soup.find('div', class_=re.compile(r'blog|post|entry|blog-post|blog-entry|post-main|博客|日志|博文', re.IGNORECASE)) or 
            self.soup.find('div', class_=re.compile(r'author|writer|poster|blogger|contributor|作者|博主|发布者', re.IGNORECASE)) or 
            self.soup.find('div', class_=re.compile(r'post-meta|entry-meta|blog-meta|meta-info|post-info|文章元数据|博客元数据', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'blog-content|post-content|entry-content|content-main|post-body|博客内容|文章内容|正文', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'comments-section|post-comments|blog-comments|comment-list|评论区|留言区', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'blog-header|post-header|entry-header|博客头部|文章头部', re.IGNORECASE))):
            return 'blog'
        
        # 检查是否有论坛特征
        if (self.soup.find('div', class_=re.compile(r'bbs|forum|thread|post|topic|discussion|thread-main|论坛|社区|帖子|主题', re.IGNORECASE)) or 
            self.soup.find('div', class_=re.compile(r'thread-title|topic-title|post-title|discussion-title|帖子标题|主题标题', re.IGNORECASE)) or 
            self.soup.find('div', class_=re.compile(r'post-content|reply-content|thread-content|topic-content|帖子内容|回复内容|主题内容', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'forum-post|thread-post|topic-post|post-entry|论坛帖子|主题帖子', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'post-meta|thread-meta|topic-meta|post-info|帖子元数据|主题元数据', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'reply-list|post-replies|thread-replies|reply-container|回复列表|帖子回复', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'forum-topic|thread-list|topic-list|post-list|论坛主题|帖子列表', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'forum-container|thread-container|topic-container|论坛容器', re.IGNORECASE))):
            return 'forum'
        
        # 检查是否有百科特征
        if (self.soup.find('div', class_=re.compile(r'wiki|encyclopedia|baike|wiki-content|encyclopedia-content|百科', re.IGNORECASE)) or 
            self.soup.find('div', class_=re.compile(r'toc|table-of-contents|contents|toc-container|目录|索引', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'entry-content|section-content|article-content|content-section|条目内容|章节内容', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'wiki-infobox|info-box|infobox|sidebar|信息框|侧边栏', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'references|citations|notes|sources|reflist|参考资料|引用|注释', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'wiki-section|section-wiki|content-section|section-content|百科章节|章节内容', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'baike-content|百科内容', re.IGNORECASE))):
            return 'wiki'
        
        # 检查是否有文章特征
        if (self.soup.find('div', class_=re.compile(r'article|content|main|article-main|article-body|文章|内容|主体', re.IGNORECASE)) or 
            self.soup.find('div', class_=re.compile(r'article-content|content-article|article-text|text-content|文章内容|内容文章', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'main-content|content-main|primary-content|content-primary|主要内容|核心内容', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'content-body|body-content|content-full|full-content|内容主体|主体内容', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'article-container|content-container|main-container|body-container|文章容器|内容容器', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'body|正文|文本|文字', re.IGNORECASE))):
            return 'article'
        
        # 检查是否有电商特征
        if (self.soup.find('div', class_=re.compile(r'product|goods|item|product-main|goods-main|产品|商品|物品', re.IGNORECASE)) or 
            self.soup.find('div', class_=re.compile(r'price|cost|value|price-info|price-wrap|价格|售价|价值', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'add-to-cart|buy-now|purchase|order|cart|加入购物车|立即购买|购买|下单|购物车', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'product-info|item-info|product-details|item-details|产品信息|商品详情', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'product-description|item-description|desc|description|产品描述|商品描述', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'stock|inventory|availability|sold-out|库存|现货|售罄', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'rating|review|feedback|score|评价|评分|反馈', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'sku|variation|option|size|color|规格|颜色|尺码|变体', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'shop|store|seller|商家|店铺|卖家', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'product-image|item-image|商品图片|产品图片', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'cart|shopping-cart|购物车', re.IGNORECASE))):
            return 'ecommerce'
        
        # 检查是否有视频特征
        if (self.soup.find('video') or 
            self.soup.find('iframe', class_=re.compile(r'video|player', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'video-player|player-container|player-wrapper|video-wrapper|视频播放器|播放器容器', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'video-content|content-video|video-main|main-video|视频内容|内容视频', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'video-info|info-video|video-title|video-description|视频信息|视频标题|视频描述', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'play-button|play-btn|video-play|play-video|播放|播放按钮', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'video-container|player-container|video-wrapper|player-wrapper|视频容器', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'video|视频|影视|电影|电视剧', re.IGNORECASE))):
            return 'video'
        
        # 检查是否有社交媒体特征
        if (self.soup.find('div', class_=re.compile(r'post|tweet|status|feed|social-post|social-status|帖子|动态|状态|微博|朋友圈', re.IGNORECASE)) or 
            self.soup.find('div', class_=re.compile(r'user-info|profile|user-profile|account-info|用户信息|个人资料|账号信息', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'like|favorite|share|retweet|repost|forward|点赞|收藏|分享|转发|转帖', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'comment|reply|conversation|discuss|评论|回复|讨论', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'follow|subscribe|add-friend|connect|关注|订阅|加好友|连接', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'timeline|activity|feed-stream|stream|时间线|动态|信息流', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'social-actions|post-actions|status-actions|社交操作|帖子操作', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'weibo|微博|weixin|微信|朋友圈|qq空间|qqzone', re.IGNORECASE))):
            return 'social'
        
        # 检查是否有文档特征
        if (self.soup.find('div', class_=re.compile(r'document|doc|pdf|slide|presentation|spreadsheet|文档|文件|文档|幻灯片|演示文稿', re.IGNORECASE)) or 
            self.soup.find('div', class_=re.compile(r'doc-content|content-doc|document-content|file-content|文档内容|文件内容', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'slide-container|slide-show|presentation-slide|幻灯片容器|幻灯片展示', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'download|view|open|read-online|下载|查看|打开|在线阅读', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'document-viewer|pdf-viewer|doc-viewer|文档阅读器|pdf阅读器', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'page-container|slide-page|document-page|页面容器|文档页面', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'pdf|word|excel|ppt|document|文档|文件', re.IGNORECASE))):
            return 'document'
        
        # 检查是否有教育特征
        if (self.soup.find('div', class_=re.compile(r'course|lesson|lecture|tutorial|education|课程|课时|讲座|教程|教育', re.IGNORECASE)) or 
            self.soup.find('div', class_=re.compile(r'course-content|lesson-content|lecture-content|tutorial-content|课程内容|课时内容', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'syllabus|outline|curriculum|schedule|课程大纲|课程表|教学大纲', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'quiz|test|assignment|homework|exercise|测验|作业|练习|考试', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'certificate|credential|diploma|qualification|证书|资格|文凭|学历', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'course-info|lesson-info|lecture-info|教程信息|课程信息', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'instructor|teacher|professor|导师|讲师|教师|教授', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'education-container|课程容器|教育容器', re.IGNORECASE))):
            return 'education'
        
        # 检查是否有图片特征
        if (self.soup.find('div', class_=re.compile(r'gallery|album|photo|image|picture|相册|画廊|照片|图片', re.IGNORECASE)) or 
            self.soup.find_all('img', limit=10) and len(self.soup.find_all('img')) > 10 or
            self.soup.find('div', class_=re.compile(r'photo-gallery|image-gallery|picture-gallery|gallery-view|照片画廊|图片画廊', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'photo-view|image-view|picture-view|full-size|大图|照片查看|图片查看', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'image-container|photo-container|picture-container|图片容器|照片容器', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'album-view|gallery-grid|photo-grid|相册视图|画廊网格', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'image|picture|photo|图片|照片', re.IGNORECASE))):
            return 'image'
        
        # 检查是否有音乐特征
        if (self.soup.find('audio') or 
            self.soup.find('div', class_=re.compile(r'music|song|track|album|playlist|音乐|歌曲|专辑|播放列表', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'music-player|player-music|audio-player|player-audio|音乐播放器|播放器', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'play-button|play-btn|music-play|play-music|播放|播放按钮', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'music-info|song-info|track-info|album-info|音乐信息|歌曲信息', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'lyrics|歌词', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'music-controls|player-controls|audio-controls|音乐控制|播放控制', re.IGNORECASE)) or
            self.soup.find('div', class_=re.compile(r'music|audio|sound|音乐|音频|声音', re.IGNORECASE))):
            return 'music'
        
        # 默认类型
        return 'general'
    
    # 根据网页类型提取内容
    def extract_by_page_type(self, page_type):
        try:
            if page_type == 'news':
                # 新闻页面：通常有清晰的标题和正文结构
                # 尝试找到article标签或包含正文的div
                article = self.soup.find('article')
                if article:
                    return self.clean_content(article)
                # 尝试找到包含新闻内容的div（英文和中文模式）
                news_div = self.soup.find('div', class_=re.compile(r'news|article|content|story|新闻|资讯|正文', re.IGNORECASE))
                if news_div:
                    return self.clean_content(news_div)
                # 尝试找到包含正文的其他常见标签
                content_tags = ['section', 'main', 'div']
                for tag in content_tags:
                    content_el = self.soup.find(tag)
                    if content_el:
                        # 检查是否包含足够的p标签
                        p_count = len(content_el.find_all('p', text=lambda t: t and len(t.strip()) > 20))
                        if p_count > 5:
                            return self.clean_content(content_el)
                # 尝试找到包含新闻内容的其他常见class模式
                content_patterns = [
                    r'article-body|post-content|content-body|main-content|article-content|news-content|story-content|content-main',
                    r'正文内容|文章内容|主体内容|核心内容|新闻内容|资讯内容|文章正文|新闻正文'
                ]
                for pattern in content_patterns:
                    content_el = self.soup.find('div', class_=re.compile(pattern, re.IGNORECASE))
                    if content_el:
                        return self.clean_content(content_el)
                # 尝试找到包含新闻内容的其他常见id模式
                id_patterns = [
                    r'content|article|body|main|news',
                    r'正文|内容|文章|新闻'
                ]
                for pattern in id_patterns:
                    content_el = self.soup.find('div', id=re.compile(pattern, re.IGNORECASE))
                    if content_el:
                        return self.clean_content(content_el)
                # 尝试找到所有p标签并组合内容
                p_tags = self.soup.find_all('p', text=lambda t: t and len(t.strip()) > 15)
                if len(p_tags) > 10:
                    return '\n\n'.join([p.get_text(strip=True) for p in p_tags])
            elif page_type == 'blog':
                # 博客页面：通常有明确的文章内容区域
                # 尝试找到文章内容区域
                blog_content = self.soup.find('div', class_=re.compile(r'blog|post|content|entry|博客|日志|博文', re.IGNORECASE))
                if blog_content:
                    return self.clean_content(blog_content)
                # 尝试找到article标签
                article = self.soup.find('article')
                if article:
                    return self.clean_content(article)
                # 尝试找到main标签
                main = self.soup.find('main')
                if main:
                    return self.clean_content(main)
                # 尝试找到常见的博客内容容器
                blog_patterns = [
                    r'blog-content|post-content|entry-content|article-content|content-main|content-body',
                    r'博客内容|文章内容|正文内容|日志内容|博文内容'
                ]
                for pattern in blog_patterns:
                    content_el = self.soup.find('div', class_=re.compile(pattern, re.IGNORECASE))
                    if content_el:
                        return self.clean_content(content_el)
                # 尝试找到博客页面的特殊规则
                blog_specific_rules = [
                    ('div', {'class': re.compile(r'RichContent|rich-content|markdown-body', re.IGNORECASE)}),  # 知乎、GitHub等
                    ('div', {'class': re.compile(r'Post-RichText|QuestionRichText', re.IGNORECASE)}),  # 知乎
                    ('div', {'class': re.compile(r'content|article-body|post-body', re.IGNORECASE)}),  # 通用
                ]
                for tag, attrs in blog_specific_rules:
                    content_el = self.soup.find(tag, attrs)
                    if content_el:
                        return self.clean_content(content_el)
            elif page_type == 'forum':
                # 论坛页面：需要找到帖子内容区域
                # 尝试找到帖子内容
                post_content = self.soup.find('div', class_=re.compile(r'post|content|thread|topic|帖子|主题|回复', re.IGNORECASE))
                if post_content:
                    return self.clean_content(post_content)
                # 尝试找到主要内容区域
                main_content = self.soup.find('div', class_=re.compile(r'main|primary|content', re.IGNORECASE))
                if main_content:
                    return self.clean_content(main_content)
                # 尝试找到论坛帖子的常见容器
                forum_patterns = [
                    r'post-content|thread-content|topic-content|reply-content|content-main|content-body',
                    r'帖子内容|主题内容|回复内容|正文内容|楼层内容'
                ]
                for pattern in forum_patterns:
                    content_el = self.soup.find('div', class_=re.compile(pattern, re.IGNORECASE))
                    if content_el:
                        return self.clean_content(content_el)
                # 论坛特定规则
                forum_specific_rules = [
                    ('div', {'class': re.compile(r'p_content|d_post_content|post_body', re.IGNORECASE)}),  # 百度贴吧
                    ('div', {'class': re.compile(r'Post-RichText|QuestionRichText', re.IGNORECASE)}),  # 知乎
                    ('div', {'class': re.compile(r'content|message|body', re.IGNORECASE)}),  # 通用
                ]
                for tag, attrs in forum_specific_rules:
                    content_el = self.soup.find(tag, attrs)
                    if content_el:
                        return self.clean_content(content_el)
            elif page_type == 'wiki':
                # 百科页面：内容通常在特定区域
                # 尝试找到百科内容
                wiki_content = self.soup.find('div', class_=re.compile(r'content|article|wiki|entry|百科|条目', re.IGNORECASE))
                if wiki_content:
                    return self.clean_content(wiki_content)
                # 尝试找到section标签
                section = self.soup.find('section')
                if section:
                    return self.clean_content(section)
                # 尝试找到main标签
                main = self.soup.find('main')
                if main:
                    return self.clean_content(main)
                # 尝试找到百科常见的内容容器
                wiki_patterns = [
                    r'wiki-content|article-content|entry-content|content-section|content-main|content-body',
                    r'百科内容|条目内容|章节内容|正文内容|内容正文'
                ]
                for pattern in wiki_patterns:
                    content_el = self.soup.find('div', class_=re.compile(pattern, re.IGNORECASE))
                    if content_el:
                        return self.clean_content(content_el)
                # 百科特定规则
                wiki_specific_rules = [
                    ('div', {'class': re.compile(r'lemma-summary|lemma-wrapper|content-wrapper', re.IGNORECASE)}),  # 百度百科
                    ('div', {'class': re.compile(r'wikibase-entitytermsview-heading|wikibase-descriptionview-text', re.IGNORECASE)}),  # 维基百科
                    ('div', {'id': re.compile(r'content|bodyContent', re.IGNORECASE)}),  # 维基百科
                ]
                for tag, attrs in wiki_specific_rules:
                    content_el = self.soup.find(tag, attrs)
                    if content_el:
                        return self.clean_content(content_el)
            elif page_type == 'article':
                # 文章页面：内容通常在特定区域
                article_content = self.soup.find('div', class_=re.compile(r'article|content|main|body|文章|内容|主体|正文', re.IGNORECASE))
                if article_content:
                    return self.clean_content(article_content)
                # 尝试找到article标签
                article = self.soup.find('article')
                if article:
                    return self.clean_content(article)
                # 尝试找到main标签
                main = self.soup.find('main')
                if main:
                    return self.clean_content(main)
                # 尝试找到常见的文章内容容器
                article_patterns = [
                    r'article-body|post-content|content-body|main-content|article-content|content-main',
                    r'正文内容|文章内容|主体内容|核心内容|内容正文|文章正文'
                ]
                for pattern in article_patterns:
                    content_el = self.soup.find('div', class_=re.compile(pattern, re.IGNORECASE))
                    if content_el:
                        return self.clean_content(content_el)
                # 文章特定规则
                article_specific_rules = [
                    ('div', {'class': re.compile(r'RichContent|rich-content|markdown-body', re.IGNORECASE)}),  # 富文本内容
                    ('div', {'class': re.compile(r'content|body|article', re.IGNORECASE)}),  # 通用
                    ('div', {'id': re.compile(r'content|article|body', re.IGNORECASE)}),  # 通用ID
                ]
                for tag, attrs in article_specific_rules:
                    content_el = self.soup.find(tag, attrs)
                    if content_el:
                        return self.clean_content(content_el)
            elif page_type == 'ecommerce':
                # 电商页面：需要提取产品信息
                product_info = self.soup.find('div', class_=re.compile(r'product|goods|item|产品|商品|物品', re.IGNORECASE))
                if product_info:
                    return self.clean_content(product_info)
                # 尝试找到包含产品描述的div
                desc_div = self.soup.find('div', class_=re.compile(r'description|info|detail|描述|详情|信息', re.IGNORECASE))
                if desc_div:
                    return self.clean_content(desc_div)
                # 尝试找到价格和产品名称的组合
                product_name = self.soup.find('h1', class_=re.compile(r'name|title|产品|商品', re.IGNORECASE))
                product_price = self.soup.find('div', class_=re.compile(r'price|cost|value|价格|售价|价值', re.IGNORECASE))
                if product_name and product_price:
                    return self.clean_content(product_name) + '\n' + self.clean_content(product_price)
                # 尝试找到产品详情区域
                detail_patterns = [
                    r'product-details|item-details|product-info|item-info|product-description|item-description',
                    r'产品详情|商品详情|产品信息|商品信息|产品描述|商品描述'
                ]
                for pattern in detail_patterns:
                    detail_el = self.soup.find('div', class_=re.compile(pattern, re.IGNORECASE))
                    if detail_el:
                        return self.clean_content(detail_el)
                # 电商特定规则
                ecommerce_specific_rules = [
                    ('div', {'class': re.compile(r'product-intro|product-detail|detail-content', re.IGNORECASE)}),  # 淘宝/天猫
                    ('div', {'class': re.compile(r'sku-name|price|p-price|price-wrapper', re.IGNORECASE)}),  # 京东
                    ('div', {'class': re.compile(r'description|specs|details', re.IGNORECASE)}),  # 通用
                ]
                for tag, attrs in ecommerce_specific_rules:
                    content_el = self.soup.find(tag, attrs)
                    if content_el:
                        return self.clean_content(content_el)
            elif page_type == 'video':
                # 视频页面：需要提取视频标题、描述和关键信息
                video_title = self.soup.find('h1', class_=re.compile(r'title|name|视频|影片', re.IGNORECASE))
                video_desc = self.soup.find('div', class_=re.compile(r'description|desc|info|简介|说明', re.IGNORECASE))
                content_parts = []
                if video_title:
                    content_parts.append(self.clean_content(video_title))
                if video_desc:
                    content_parts.append(self.clean_content(video_desc))
                # 尝试找到视频时长、播放量等关键信息
                video_meta = self.soup.find('div', class_=re.compile(r'meta|stats|info|数据|信息', re.IGNORECASE))
                if video_meta:
                    content_parts.append(self.clean_content(video_meta))
                # 尝试找到视频标签和分类
                video_tags = self.soup.find('div', class_=re.compile(r'tags|category|分类|标签', re.IGNORECASE))
                if video_tags:
                    content_parts.append(self.clean_content(video_tags))
                if content_parts:
                    return '\n'.join(content_parts)
                # 尝试找到包含视频信息的div
                video_info = self.soup.find('div', class_=re.compile(r'video|player|content|视频|播放', re.IGNORECASE))
                if video_info:
                    return self.clean_content(video_info)
                # 视频特定规则
                video_specific_rules = [
                    ('div', {'class': re.compile(r'video-info|video-description|info-panel', re.IGNORECASE)}),  # B站
                    ('div', {'class': re.compile(r'mod_desc|mod_info', re.IGNORECASE)}),  # 优酷
                    ('div', {'class': re.compile(r'video-detail|video-content', re.IGNORECASE)}),  # 通用
                ]
                for tag, attrs in video_specific_rules:
                    content_el = self.soup.find(tag, attrs)
                    if content_el:
                        return self.clean_content(content_el)
            elif page_type == 'social':
                # 社交媒体页面：需要提取帖子内容
                post_content = self.soup.find('div', class_=re.compile(r'post|tweet|status|content|帖子|动态|状态|微博|朋友圈', re.IGNORECASE))
                if post_content:
                    return self.clean_content(post_content)
                # 尝试找到包含帖子的article或div
                social_post = self.soup.find('article') or self.soup.find('div', class_=re.compile(r'main|primary|content|内容', re.IGNORECASE))
                if social_post:
                    return self.clean_content(social_post)
                # 尝试找到社交媒体帖子的常见容器
                social_patterns = [
                    r'post-content|tweet-content|status-content|social-content|content-main',
                    r'帖子内容|动态内容|状态内容|微博内容|朋友圈内容'
                ]
                for pattern in social_patterns:
                    content_el = self.soup.find('div', class_=re.compile(pattern, re.IGNORECASE))
                    if content_el:
                        return self.clean_content(content_el)
                # 社交媒体特定规则
                social_specific_rules = [
                    ('div', {'class': re.compile(r'WB_text|detail_wbtext', re.IGNORECASE)}),  # 微博
                    ('div', {'class': re.compile(r'Post-RichText|QuestionRichText', re.IGNORECASE)}),  # 知乎
                    ('div', {'class': re.compile(r'content|text|body', re.IGNORECASE)}),  # 通用
                ]
                for tag, attrs in social_specific_rules:
                    content_el = self.soup.find(tag, attrs)
                    if content_el:
                        return self.clean_content(content_el)
            elif page_type == 'document':
                # 文档页面：需要提取文档内容
                # 尝试找到文档内容区域
                doc_content = self.soup.find('div', class_=re.compile(r'document|doc|pdf|slide|文档|文件|文档|幻灯片|演示文稿', re.IGNORECASE))
                if doc_content:
                    return self.clean_content(doc_content)
                # 尝试找到文档页面容器
                page_containers = self.soup.find_all('div', class_=re.compile(r'page-container|slide-page|document-page|页面容器|文档页面', re.IGNORECASE))
                if page_containers:
                    content_parts = []
                    for page in page_containers[:10]:  # 只提取前10页
                        page_content = self.clean_content(page)
                        if page_content:
                            content_parts.append(page_content)
                    if content_parts:
                        return '\n'.join(content_parts)
                # 尝试找到幻灯片内容
                slide_content = self.soup.find_all('div', class_=re.compile(r'slide-content|slide-body|slide-text|幻灯片内容', re.IGNORECASE))
                if slide_content:
                    content_parts = []
                    for slide in slide_content[:20]:  # 只提取前20张幻灯片
                        slide_text = self.clean_content(slide)
                        if slide_text:
                            content_parts.append(slide_text)
                    if content_parts:
                        return '\n'.join(content_parts)
                # 尝试找到文档的文本内容
                text_content = self.soup.find('div', class_=re.compile(r'text|content|body|文本|内容|正文', re.IGNORECASE))
                if text_content:
                    return self.clean_content(text_content)
                # 文档特定规则
                document_specific_rules = [
                    ('div', {'class': re.compile(r'content|doc-content|pdf-content', re.IGNORECASE)}),  # 通用文档
                    ('div', {'class': re.compile(r'slide|slide-content|presentation', re.IGNORECASE)}),  # 幻灯片
                    ('div', {'id': re.compile(r'content|document|doc', re.IGNORECASE)}),  # 通用ID
                ]
                for tag, attrs in document_specific_rules:
                    content_el = self.soup.find(tag, attrs)
                    if content_el:
                        return self.clean_content(content_el)
            elif page_type == 'education':
                # 教育页面：需要提取课程内容
                # 尝试找到课程内容区域
                course_content = self.soup.find('div', class_=re.compile(r'course|lesson|lecture|tutorial|课程|课时|讲座|教程', re.IGNORECASE))
                if course_content:
                    return self.clean_content(course_content)
                # 尝试找到课程大纲
                syllabus = self.soup.find('div', class_=re.compile(r'syllabus|outline|curriculum|schedule|课程大纲|课程表|教学大纲', re.IGNORECASE))
                if syllabus:
                    return self.clean_content(syllabus)
                # 尝试找到课时内容
                lesson_content = self.soup.find('div', class_=re.compile(r'lesson-content|lecture-content|tutorial-content|课时内容|讲座内容', re.IGNORECASE))
                if lesson_content:
                    return self.clean_content(lesson_content)
                # 尝试找到课程描述
                course_desc = self.soup.find('div', class_=re.compile(r'description|info|about|描述|说明|介绍', re.IGNORECASE))
                if course_desc:
                    return self.clean_content(course_desc)
                # 尝试找到教学内容
                teaching_content = self.soup.find('div', class_=re.compile(r'content|main|body|content-body|教学内容|主要内容', re.IGNORECASE))
                if teaching_content:
                    return self.clean_content(teaching_content)
                # 教育特定规则
                education_specific_rules = [
                    ('div', {'class': re.compile(r'course-content|lesson-content|tutorial-content', re.IGNORECASE)}),  # 课程内容
                    ('div', {'class': re.compile(r'syllabus|outline|curriculum', re.IGNORECASE)}),  # 课程大纲
                    ('div', {'class': re.compile(r'content|main|body', re.IGNORECASE)}),  # 通用
                ]
                for tag, attrs in education_specific_rules:
                    content_el = self.soup.find(tag, attrs)
                    if content_el:
                        return self.clean_content(content_el)
            elif page_type == 'image':
                # 图片页面：需要提取图片描述和信息
                # 尝试找到图片描述
                image_desc = self.soup.find('div', class_=re.compile(r'description|caption|info|说明|描述|标题', re.IGNORECASE))
                if image_desc:
                    return self.clean_content(image_desc)
                # 尝试找到图片标题
                image_title = self.soup.find('h1', class_=re.compile(r'title|name|图片|照片', re.IGNORECASE))
                if image_title:
                    return self.clean_content(image_title)
                # 尝试找到图片信息
                image_info = self.soup.find('div', class_=re.compile(r'info|details|metadata|信息|详情|元数据', re.IGNORECASE))
                if image_info:
                    return self.clean_content(image_info)
                # 尝试找到相册信息
                album_info = self.soup.find('div', class_=re.compile(r'album|gallery|集合|相册|画廊', re.IGNORECASE))
                if album_info:
                    return self.clean_content(album_info)
                # 图片特定规则
                image_specific_rules = [
                    ('div', {'class': re.compile(r'image-description|photo-info|pic-info', re.IGNORECASE)}),  # 图片描述
                    ('div', {'class': re.compile(r'content|main|body', re.IGNORECASE)}),  # 通用
                    ('div', {'id': re.compile(r'description|caption|info', re.IGNORECASE)}),  # 通用ID
                ]
                for tag, attrs in image_specific_rules:
                    content_el = self.soup.find(tag, attrs)
                    if content_el:
                        return self.clean_content(content_el)
            elif page_type == 'music':
                # 音乐页面：需要提取音乐信息和歌词
                # 尝试找到音乐标题
                music_title = self.soup.find('h1', class_=re.compile(r'title|name|歌曲|音乐', re.IGNORECASE))
                # 尝试找到歌手信息
                artist_info = self.soup.find('div', class_=re.compile(r'artist|singer|musician|歌手|艺术家|音乐人', re.IGNORECASE))
                # 尝试找到歌词
                lyrics = self.soup.find('div', class_=re.compile(r'lyrics|歌词|lrc', re.IGNORECASE))
                content_parts = []
                if music_title:
                    content_parts.append(self.clean_content(music_title))
                if artist_info:
                    content_parts.append(self.clean_content(artist_info))
                if lyrics:
                    content_parts.append(self.clean_content(lyrics))
                # 尝试找到音乐描述或介绍
                music_desc = self.soup.find('div', class_=re.compile(r'description|info|about|简介|说明|介绍', re.IGNORECASE))
                if music_desc:
                    content_parts.append(self.clean_content(music_desc))
                # 尝试找到音乐专辑信息
                album_info = self.soup.find('div', class_=re.compile(r'album|专辑|唱片', re.IGNORECASE))
                if album_info:
                    content_parts.append(self.clean_content(album_info))
                if content_parts:
                    return '\n'.join(content_parts)
                # 尝试找到音乐信息容器
                music_info = self.soup.find('div', class_=re.compile(r'music|song|track|音乐|歌曲|曲目', re.IGNORECASE))
                if music_info:
                    return self.clean_content(music_info)
                # 音乐特定规则
                music_specific_rules = [
                    ('div', {'class': re.compile(r'lyric|lyrics|lrc-content', re.IGNORECASE)}),  # 歌词
                    ('div', {'class': re.compile(r'song-info|music-info|track-info', re.IGNORECASE)}),  # 音乐信息
                    ('div', {'class': re.compile(r'content|main|body', re.IGNORECASE)}),  # 通用
                ]
                for tag, attrs in music_specific_rules:
                    content_el = self.soup.find(tag, attrs)
                    if content_el:
                        return self.clean_content(content_el)
            elif page_type == 'general':
                # 通用页面：尝试各种常见的内容提取方法
                # 尝试找到语义化标签
                for tag in ['article', 'main', 'section', 'content']:
                    content_el = self.soup.find(tag)
                    if content_el:
                        # 检查是否包含足够的内容
                        content = self.clean_content(content_el)
                        if len(content) > 200:
                            return content
                # 尝试找到常见的内容容器
                content_patterns = [
                    r'article|content|main|post|entry|body|article-body|post-content|content-body|main-content|article-content',
                    r'content-area|primary-content|body-content|full-content|inner-content|main-body|main-area',
                    r'正文|文章|内容|主体|正文内容|文章内容|主体内容|核心内容'
                ]
                for pattern in content_patterns:
                    content_el = self.soup.find('div', class_=re.compile(pattern, re.IGNORECASE))
                    if content_el:
                        content = self.clean_content(content_el)
                        if len(content) > 200:
                            return content
                # 尝试找到常见的内容ID
                id_patterns = [
                    r'content|article|main|body',
                    r'正文|内容|文章'
                ]
                for pattern in id_patterns:
                    content_el = self.soup.find('div', id=re.compile(pattern, re.IGNORECASE))
                    if content_el:
                        content = self.clean_content(content_el)
                        if len(content) > 200:
                            return content
                # 尝试找到所有p标签并组合内容
                p_tags = self.soup.find_all('p', text=lambda t: t and len(t.strip()) > 15)
                if len(p_tags) > 10:
                    return '\n\n'.join([p.get_text(strip=True) for p in p_tags])
        except Exception as e:
            # 记录错误但不影响程序运行
            print(f"Error in extract_by_page_type: {str(e)}")
            return None
        return None
    
    # 清理内容（过滤无关元素）
    def clean_content(self, element):
        # 创建副本避免修改原文档
        element_copy = BeautifulSoup(str(element), 'html.parser')
        
        # 需要移除的元素类型
        remove_tags = [
            'script', 'style', 'noscript', 'iframe', 'object', 'embed',
            'header', 'footer', 'nav', 'aside', 'menu', 'form'
        ]
        
        # 移除指定标签
        for tag in remove_tags:
            for el in element_copy.find_all(tag):
                el.decompose()
        
        # 移除具有广告、侧边栏等特征的元素
        for el in element_copy.find_all(['div', 'span', 'section', 'aside']):
            try:
                class_attr = el.get('class', [])
                id_attr = el.get('id', '')
                
                # 检查class中是否包含需要移除的关键词
                class_text = ' '.join(class_attr).lower() if class_attr else ''
                
                # 广告相关关键词
                ad_keywords = ['ad', 'advertisement', 'sponsor', 'promote', '推广', '广告', '赞助商']
                # 侧边栏和导航关键词
                sidebar_keywords = ['sidebar', 'aside', 'nav', 'navigation', 'menu', 'header', 'footer', 'breadcrumb', '导航', '菜单', '侧边栏', '页脚', '头部']
                # 评论和社交关键词
                comment_keywords = ['comment', 'reply', 'share', 'social', 'comments', '回复', '评论', '分享', '社交']
                # 相关推荐关键词
                related_keywords = ['related', 'recommend', 'suggest', '相关', '推荐', '猜你喜欢']
                # 作者和信息关键词
                info_keywords = ['author', 'info', 'meta', 'tag', 'category', '来源', '作者', '责编', '编辑', '日期', '时间', '分类', '标签']
                # 操作和功能关键词
                action_keywords = ['btn', 'button', 'link', 'more', 'read', 'click', '操作', '按钮', '更多', '阅读', '点击']
                
                # 合并所有需要过滤的关键词
                all_keywords = ad_keywords + sidebar_keywords + comment_keywords + related_keywords + info_keywords + action_keywords
                
                if any(keyword in class_text for keyword in all_keywords):
                    el.decompose()
                # 检查id中是否包含需要移除的关键词
                elif id_attr and any(keyword in id_attr.lower() for keyword in all_keywords):
                    el.decompose()
            except Exception:
                # 跳过无法处理的元素
                continue
        
        # 特殊处理表格内容
        for table in element_copy.find_all('table'):
            try:
                # 获取表格内容
                table_text = []
                rows = table.find_all('tr')
                for row in rows:
                    cols = row.find_all(['th', 'td'])
                    row_text = ' | '.join([col.get_text(strip=True) for col in cols])
                    if row_text.strip():
                        table_text.append(row_text)
                
                # 将表格内容替换为格式化文本
                if table_text:
                    # 使用分隔线标记表格开始和结束
                    table_content = '\n'.join(['表格开始:', *table_text, '表格结束:', ''])
                    # 创建一个新的文本元素来替代表格
                    table.replace_with(BeautifulSoup(table_content, 'html.parser'))
            except Exception:
                # 跳过无法处理的表格
                continue
        
        # 特殊处理列表内容
        for ul in element_copy.find_all('ul'):
            try:
                # 获取列表项
                li_items = ul.find_all('li')
                if len(li_items) > 1:  # 只处理包含多个项的列表
                    list_text = []
                    for i, li in enumerate(li_items):
                        li_content = li.get_text(strip=True)
                        if li_content:
                            list_text.append(f'• {li_content}')
                    
                    # 将列表内容替换为格式化文本
                    if list_text:
                        list_content = '\n'.join(list_text) + '\n'
                        ul.replace_with(BeautifulSoup(list_content, 'html.parser'))
            except Exception:
                # 跳过无法处理的列表
                continue
        
        # 特殊处理有序列表
        for ol in element_copy.find_all('ol'):
            try:
                # 获取列表项
                li_items = ol.find_all('li')
                if len(li_items) > 1:  # 只处理包含多个项的列表
                    list_text = []
                    for i, li in enumerate(li_items):
                        li_content = li.get_text(strip=True)
                        if li_content:
                            list_text.append(f'{i+1}. {li_content}')
                    
                    # 将列表内容替换为格式化文本
                    if list_text:
                        list_content = '\n'.join(list_text) + '\n'
                        ol.replace_with(BeautifulSoup(list_content, 'html.parser'))
            except Exception:
                # 跳过无法处理的列表
                continue
        
        # 提取文本并清理
        text = element_copy.get_text(separator='\n', strip=True)
        
        # 去除多余的空行和空白字符
        text = re.sub(r'\n\s*\n', '\n\n', text)
        text = re.sub(r'\s{2,}', ' ', text)
        
        # 去除可能的垃圾内容
        text = self.remove_garbage_content(text)
        
        return text.strip()
    
    # 移除垃圾内容
    def remove_garbage_content(self, text):
        garbage_patterns = [
            # 广告相关内容
            r'广告.*\n',
            r'推广.*\n',
            r'赞助商.*\n',
            r'广告位.*\n',
            r'广告推广.*\n',
            r'广告投放.*\n',
            r'商务合作.*\n',
            r'联系我们.*\n',
            
            # 版权和免责声明
            r'免责声明.*\n',
            r'版权所有.*\n',
            r'©.*\n',
            r'著作权.*\n',
            r'版权声明.*\n',
            r'隐私政策.*\n',
            r'用户协议.*\n',
            
            # 来源和作者信息
            r'本文来源.*\n',
            r'文章来源.*\n',
            r'作者.*\n',
            r'责编.*\n',
            r'编辑.*\n',
            r'记者.*\n',
            r'来源：.*\n',
            
            # 分享和社交
            r'分享到.*\n',
            r'分享本文.*\n',
            r'微信扫一扫.*\n',
            r'二维码.*\n',
            r'关注我们.*\n',
            
            # 相关推荐
            r'相关推荐.*\n',
            r'推荐阅读.*\n',
            r'猜你喜欢.*\n',
            r'热门文章.*\n',
            r'最新文章.*\n',
            r'热门评论.*\n',
            
            # 导航和操作
            r'阅读全文.*\n',
            r'返回首页.*\n',
            r'上一篇.*\n',
            r'下一篇.*\n',
            r'首页.*\n',
            r'上一页.*\n',
            r'下一页.*\n',
            r'尾页.*\n',
            r'目录.*\n',
            r'收起.*\n',
            r'展开.*\n',
            
            # 日期和时间
            r'\d{4}-\d{2}-\d{2}.*\n',  # 年-月-日
            r'\d{4}年\d{2}月\d{2}日.*\n',  # 年月日中文格式
            r'\d{2}:\d{2}.*\n',  # 时间
            r'\d{2}/\d{2}/\d{4}.*\n',  # 月/日/年
            
            # 分隔符和其他垃圾内容
            r'\s*\|\s*',  # 分隔符
            r'\s*_\s*',  # 下划线分隔符
            r'\s*-{2,}\s*',  # 破折号分隔符
            r'\s*={2,}\s*',  # 等号分隔符
            r'\s*\*{2,}\s*',  # 星号分隔符
            r'\s*#\{2,\}\s*',  # 井号分隔符
            
            # 更多中文垃圾内容
            r'点击.*\n',
            r'下载.*\n',
            r'注册.*\n',
            r'登录.*\n',
            r'会员.*\n',
            r'积分.*\n',
            r'评论.*\n',
            r'回复.*\n',
            r'点赞.*\n',
            r'收藏.*\n',
            r'举报.*\n',
            r'打印.*\n',
            r'关闭.*\n',
        ]
        
        for pattern in garbage_patterns:
            text = re.sub(pattern, '', text, flags=re.IGNORECASE)
        
        return text
    
    # 猜测标题的XPath（简化版）
    def guess_title_xpath(self):
        # 基于提取到的标题，尝试找到对应的XPath
        if not self.title:
            return '//title'
        
        # 检查h1标签
        h1 = self.soup.find('h1')
        if h1 and h1.text.strip() == self.title:
            return '//h1'
        
        # 检查h2标签
        h2 = self.soup.find('h2')
        if h2 and h2.text.strip() == self.title:
            return '//h2'
        
        # 检查meta标签
        meta_og = self.soup.find('meta', property='og:title', content=self.title)
        if meta_og:
            return '//meta[@property="og:title"]'
        
        # 默认返回title标签
        return '//title'
    
    # 猜测内容的XPath（简化版）
    def guess_content_xpath(self):
        # 尝试找到主要内容区域的XPath
        
        # 检查article标签
        article = self.soup.find('article')
        if article:
            return '//article'
        
        # 检查main标签
        main = self.soup.find('main')
        if main:
            return '//main'
        
        # 检查常见内容容器
        common_containers = ['article', 'content', 'main', 'post', 'entry', 'body']
        for container in common_containers:
            element = self.soup.find('div', class_=re.compile(container, re.IGNORECASE))
            if element:
                return f'//div[contains(@class, "{container}")]'
        
        # 默认返回body标签
        return '//body'

# 自动规则绑定辅助函数
def auto_bind_rules(domain):
    try:
        conn = get_db_connection()
        
        # 获取该域名的所有规则
        rules = conn.execute('SELECT id, rule_name FROM crawl_rules WHERE domain = ?', (domain,)).fetchall()
        
        if rules:
            # 构造多种可能的匹配模式
            patterns = [
                f'%{domain}%',  # 包含域名的
                '%baidu%' if domain == 'baidu.com' else None,  # 特殊处理baidu
                '%google%' if domain == 'google.com' else None,  # 特殊处理google
            ]
            
            # 移除None值
            patterns = [p for p in patterns if p]
            
            # 为每个模式尝试匹配数据
            for pattern in patterns:
                conn.execute(
                    'UPDATE data_repository SET rule_id = ?, rule_name = ? WHERE rule_id IS NULL AND source LIKE ?',
                    (rules[0]['id'], rules[0]['rule_name'], pattern)
                )
            
            conn.commit()
        
        conn.close()
    except Exception as e:
        print(f"自动绑定规则失败: {e}")

# 嗅探功能API
@app.route('/api/sniff', methods=['POST'])
def sniff():
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    url = request.json.get('url', '')
    if not url:
        return jsonify({'error': '请提供要嗅探的URL'}), 400
    
    try:
        # 检查并修复URL格式
        if not url.startswith(('http://', 'https://')):
            # 添加默认的https协议
            url = 'https://' + url
        
        # 检查域名是否完整，尝试补全常见域名
        parsed_url = urlparse(url)
        
        # 如果域名不包含点，可能是省略了顶级域名
        if parsed_url.netloc and '.' not in parsed_url.netloc:
            # 尝试添加常见的顶级域名
            common_tlds = ['.com', '.cn', '.org', '.net']
            original_domain = parsed_url.netloc
            
            # 先尝试知名网站的完整域名
            known_domains = {
                'baidu': 'baidu.com',
                'google': 'google.com',
                'yahoo': 'yahoo.com',
                'bing': 'bing.com',
                'github': 'github.com',
                'stackoverflow': 'stackoverflow.com'
            }
            
            if original_domain in known_domains:
                # 使用已知的完整域名
                full_domain = known_domains[original_domain]
            else:
                # 对于未知域名，尝试添加.com
                full_domain = original_domain + '.com'
            
            # 重建URL
            url = f"{parsed_url.scheme}://{full_domain}{parsed_url.path}{parsed_url.query}{parsed_url.fragment}"
        
        # 发送请求获取网页内容
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        response = requests.get(url, headers=headers, timeout=10)
        response.encoding = response.apparent_encoding
        
        # 使用智能内容解析器
        parser = SmartContentParser(response.text, url)
        title = parser.title
        content = parser.content
        title_xpath = parser.title_xpath
        content_xpath = parser.content_xpath
        
        # 提取域名
        parsed_url = urlparse(url)
        domain = parsed_url.netloc
        
        return jsonify({
            'success': True,
            'data': {
                'url': url,
                'domain': domain,
                'title': title,
                'content': content,
                'title_xpath': title_xpath,
                'content_xpath': content_xpath,
                'headers': dict(response.headers)
            }
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/save_rule', methods=['POST'])
def save_rule():
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    data = request.json
    domain = data.get('domain', '')
    rule_name = data.get('rule_name', '')
    title_xpath = data.get('title_xpath', '')
    content_xpath = data.get('content_xpath', '')
    headers = data.get('headers', {})
    
    if not domain or not title_xpath or not content_xpath:
        return jsonify({'error': '缺少必要参数'}), 400
    
    try:
        conn = get_db_connection()
        conn.execute(
            'INSERT INTO crawl_rules (domain, rule_name, title_xpath, content_xpath, headers) VALUES (?, ?, ?, ?, ?)',
            (domain, rule_name, title_xpath, content_xpath, json.dumps(headers))
        )
        conn.commit()
        conn.close()
        
        # 自动为该域名的未绑定数据绑定规则
        auto_bind_rules(domain)
        
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# 获取规则列表API
@app.route('/api/rule_management', methods=['GET'])
def get_rules():
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    conn = get_db_connection()
    rules = conn.execute('SELECT * FROM crawl_rules ORDER BY created_at DESC').fetchall()
    conn.close()
    
    # 转换为JSON格式
    result = []
    for rule in rules:
        result.append({
            'id': rule['id'],
            'name': rule['rule_name'],  # 这里需要和前端保持一致
            'url': rule['domain'],       # 这里需要和前端保持一致
            'title_xpath': rule['title_xpath'],
            'content_xpath': rule['content_xpath'],
            'headers': json.loads(rule['headers']) if rule['headers'] else {},
            'created_at': rule['created_at'],
            'updated_at': rule['updated_at'],
            'description': '',          # 添加默认值以匹配前端期望
            'category': ''              # 添加默认值以匹配前端期望
        })
    
    return jsonify({'success': True, 'rules': result})  # 修改为'rules'以匹配前端期望

# 创建规则API
@app.route('/api/rule_management', methods=['POST'])
def create_rule():
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    data = request.json
    name = data.get('name', '')
    url = data.get('url', '')
    title_xpath = data.get('title_xpath', '')
    content_xpath = data.get('content_xpath', '')
    description = data.get('description', '')  # 前端提供但数据库未使用
    category = data.get('category', '')        # 前端提供但数据库未使用
    headers = data.get('headers', {})
    
    if not name or not url:
        return jsonify({'error': '缺少必要参数'}), 400
    
    try:
        conn = get_db_connection()
        cursor = conn.execute(
            'INSERT INTO crawl_rules (domain, rule_name, title_xpath, content_xpath, headers) VALUES (?, ?, ?, ?, ?)',
            (url, name, title_xpath, content_xpath, json.dumps(headers))
        )
        conn.commit()
        rule_id = cursor.lastrowid
        conn.close()
        
        # 自动为该域名的未绑定数据绑定规则
        auto_bind_rules(url)
        
        # 返回创建的规则
        return jsonify({
            'success': True,
            'rule': {
                'id': rule_id,
                'name': name,
                'url': url,
                'title_xpath': title_xpath,
                'content_xpath': content_xpath,
                'headers': headers,
                'created_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'updated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'description': description,
                'category': category
            }
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# 获取单个规则详情API
@app.route('/api/rule_management/<int:id>', methods=['GET'])
def get_rule(id):
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    conn = get_db_connection()
    rule = conn.execute('SELECT * FROM crawl_rules WHERE id = ?', (id,)).fetchone()
    conn.close()
    
    if not rule:
        return jsonify({'error': '规则不存在'}), 404
    
    return jsonify({
        'success': True,
        'rule': {
            'id': rule['id'],
            'name': rule['rule_name'],
            'url': rule['domain'],
            'title_xpath': rule['title_xpath'],
            'content_xpath': rule['content_xpath'],
            'headers': json.loads(rule['headers']) if rule['headers'] else {},
            'created_at': rule['created_at'],
            'updated_at': rule['updated_at'],
            'description': '',
            'category': ''
        }
    })

# 更新规则API
@app.route('/api/rule_management/<int:rule_id>', methods=['PUT'])
def update_rule(rule_id):
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    data = request.json
    # 同时支持两种参数名称（为了兼容性）
    domain = data.get('domain', '') or data.get('url', '')
    rule_name = data.get('rule_name', '') or data.get('name', '')
    title_xpath = data.get('title_xpath', '')
    content_xpath = data.get('content_xpath', '')
    headers = data.get('headers', {})
    
    if not domain or not title_xpath or not content_xpath:
        return jsonify({'error': '缺少必要参数'}), 400
    
    try:
        conn = get_db_connection()
        # 检查规则是否存在
        existing_rule = conn.execute('SELECT * FROM crawl_rules WHERE id = ?', (rule_id,)).fetchone()
        if not existing_rule:
            conn.close()
            return jsonify({'error': '规则不存在'}), 404
        
        conn.execute(
            'UPDATE crawl_rules SET domain = ?, rule_name = ?, title_xpath = ?, content_xpath = ?, headers = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?',
            (domain, rule_name, title_xpath, content_xpath, json.dumps(headers), rule_id)
        )
        conn.commit()
        conn.close()
        
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# 获取所有可用规则API（用于规则绑定）
@app.route('/api/available_rules', methods=['GET'])
def get_available_rules():
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    conn = get_db_connection()
    rules = conn.execute('SELECT id, rule_name, domain FROM crawl_rules ORDER BY created_at DESC').fetchall()
    conn.close()
    
    # 转换为JSON格式
    result = []
    for rule in rules:
        result.append({
            'id': rule['id'],
            'name': rule['rule_name'],
            'domain': rule['domain']
        })
    
    return jsonify({'success': True, 'rules': result})

# 更新数据规则绑定API
@app.route('/api/data_repository/<int:item_id>/update_rule', methods=['PUT'])
def update_data_rule(item_id):
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    data = request.json
    rule_id = data.get('rule_id')
    
    try:
        conn = get_db_connection()
        
        if rule_id:
            # 获取规则信息
            rule = conn.execute('SELECT id, rule_name FROM crawl_rules WHERE id = ?', (rule_id,)).fetchone()
            if not rule:
                conn.close()
                return jsonify({'error': '规则不存在'}), 404
            
            # 更新数据的规则绑定
            conn.execute(
                'UPDATE data_repository SET rule_id = ?, rule_name = ? WHERE id = ?',
                (rule_id, rule['rule_name'], item_id)
            )
        else:
            # 取消规则绑定
            conn.execute(
                'UPDATE data_repository SET rule_id = NULL, rule_name = NULL WHERE id = ?',
                (item_id,)
            )
        
        conn.commit()
        conn.close()
        
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# 删除规则API
@app.route('/api/rule_management/<int:rule_id>', methods=['DELETE'])
def delete_rule(rule_id):
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    try:
        conn = get_db_connection()
        # 检查规则是否存在
        existing_rule = conn.execute('SELECT * FROM crawl_rules WHERE id = ?', (rule_id,)).fetchone()
        if not existing_rule:
            conn.close()
            return jsonify({'error': '规则不存在'}), 404
        
        conn.execute('DELETE FROM crawl_rules WHERE id = ?', (rule_id,))
        conn.commit()
        conn.close()
        
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# 批量删除规则API
@app.route('/api/rule_management/batch_delete', methods=['DELETE'])
def batch_delete_rules():
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    try:
        rule_ids = request.json.get('rule_ids', [])
        if not rule_ids or not isinstance(rule_ids, list):
            return jsonify({'error': '请提供有效的规则ID列表'}), 400
        
        conn = get_db_connection()
        # 批量删除规则
        conn.execute('DELETE FROM crawl_rules WHERE id IN ({})'.format(','.join('?' for _ in rule_ids)), rule_ids)
        conn.commit()
        conn.close()
        
        return jsonify({'success': True, 'deleted_count': len(rule_ids)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# 复制规则API
@app.route('/api/rule_management/<int:rule_id>/copy', methods=['POST'])
def copy_rule(rule_id):
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    try:
        conn = get_db_connection()
        # 获取原规则
        existing_rule = conn.execute('SELECT * FROM crawl_rules WHERE id = ?', (rule_id,)).fetchone()
        if not existing_rule:
            conn.close()
            return jsonify({'error': '规则不存在'}), 404
        
        # 复制规则，添加"_copy"后缀
        new_rule_name = f"{existing_rule['rule_name']}_copy" if existing_rule['rule_name'] else f"{existing_rule['domain']}_copy"
        
        cursor = conn.execute(
            'INSERT INTO crawl_rules (domain, rule_name, title_xpath, content_xpath, headers) VALUES (?, ?, ?, ?, ?)',
            (existing_rule['domain'], new_rule_name, existing_rule['title_xpath'], existing_rule['content_xpath'], existing_rule['headers'])
        )
        conn.commit()
        new_rule_id = cursor.lastrowid
        conn.close()
        
        return jsonify({'success': True, 'rule_id': new_rule_id})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# 获取深采内容列表API
@app.route('/api/details_management', methods=['GET'])
def get_details_management():
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    try:
        conn = get_db_connection()
        query = 'SELECT * FROM crawl_content ORDER BY crawled_at DESC'
        content_list = conn.execute(query).fetchall()
        conn.close()
        
        # 转换为JSON格式
        result = []
        for item in content_list:
            result.append({
                'id': item['id'],
                'repository_id': item['repository_id'],
                'title': item['title'],
                'content': item['content'],
                'url': item['url'],
                'domain': item['domain'],
                'crawled_at': item['crawled_at'],
                'status': item['status']
            })
        
        return jsonify({'success': True, 'data': result})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# 获取深采内容详情API
@app.route('/api/details_management/<int:id>', methods=['GET'])
def get_details_by_id(id):
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    try:
        conn = get_db_connection()
        item = conn.execute('SELECT * FROM crawl_content WHERE id = ?', (id,)).fetchone()
        conn.close()
        
        if not item:
            return jsonify({'error': '内容不存在'}), 404
        
        # 转换为JSON格式
        result = {
            'id': item['id'],
            'repository_id': item['repository_id'],
            'title': item['title'],
            'content': item['content'],
            'url': item['url'],
            'domain': item['domain'],
            'crawled_at': item['crawled_at'],
            'status': item['status']
        }
        
        return jsonify({'success': True, 'data': result})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# 修改深采内容API
@app.route('/api/details_management/<int:id>', methods=['PUT'])
def update_details(id):
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    data = request.json
    title = data.get('title', '')
    content = data.get('content', '')
    status = data.get('status', '')
    
    try:
        conn = get_db_connection()
        # 检查内容是否存在
        existing_item = conn.execute('SELECT * FROM crawl_content WHERE id = ?', (id,)).fetchone()
        if not existing_item:
            conn.close()
            return jsonify({'error': '内容不存在'}), 404
        
        # 更新内容
        update_fields = []
        update_params = []
        
        if title:
            update_fields.append('title = ?')
            update_params.append(title)
        if content:
            update_fields.append('content = ?')
            update_params.append(content)
        if status:
            update_fields.append('status = ?')
            update_params.append(status)
        
        if not update_fields:
            return jsonify({'error': '没有提供要更新的字段'}), 400
        
        # 构建UPDATE查询
        query = f"UPDATE crawl_content SET {', '.join(update_fields)} WHERE id = ?"
        update_params.append(id)
        conn.execute(query, update_params)
        conn.commit()
        conn.close()
        
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# 删除深采内容API
@app.route('/api/details_management/<int:id>', methods=['DELETE'])
def delete_details(id):
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    try:
        conn = get_db_connection()
        # 检查内容是否存在
        existing_item = conn.execute('SELECT * FROM crawl_content WHERE id = ?', (id,)).fetchone()
        if not existing_item:
            conn.close()
            return jsonify({'error': '内容不存在'}), 404
        
        conn.execute('DELETE FROM crawl_content WHERE id = ?', (id,))
        conn.commit()
        conn.close()
        
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# 深度采集内容管理API - 获取内容列表（带筛选）
@app.route('/api/crawl_content', methods=['GET'])
def get_crawl_content():
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    try:
        keyword = request.args.get('keyword', '')
        domain = request.args.get('domain', '')
        status = request.args.get('status', '')
        date = request.args.get('date', '')
        
        conn = get_db_connection()
        
        # 构建查询条件
        query = 'SELECT * FROM crawl_content WHERE 1=1'
        params = []
        
        if keyword:
            query += ' AND (title LIKE ? OR content LIKE ?)'
            params.extend([f'%{keyword}%', f'%{keyword}%'])
        
        if domain:
            query += ' AND domain LIKE ?'
            params.append(f'%{domain}%')
        
        if status:
            query += ' AND status = ?'
            params.append(status)
        
        if date:
            query += ' AND DATE(crawled_at) = ?'
            params.append(date)
        
        query += ' ORDER BY crawled_at DESC'
        
        content_list = conn.execute(query, params).fetchall()
        conn.close()
        
        # 转换为JSON格式
        result = []
        for item in content_list:
            result.append({
                'id': item['id'],
                'data_repository_id': item['repository_id'],
                'title': item['title'],
                'content': item['content'],
                'url': item['url'],
                'domain': item['domain'],
                'created_at': item['crawled_at'],
                'status': item['status']
            })
        
        return jsonify({'success': True, 'data': result})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# 深度采集内容管理API - 获取单个内容详情
@app.route('/api/crawl_content/<int:id>', methods=['GET'])
def get_crawl_content_by_id(id):
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    try:
        conn = get_db_connection()
        item = conn.execute('SELECT * FROM crawl_content WHERE id = ?', (id,)).fetchone()
        conn.close()
        
        if not item:
            return jsonify({'error': '内容不存在'}), 404
        
        # 转换为JSON格式
        result = {
            'id': item['id'],
            'data_repository_id': item['repository_id'],
            'title': item['title'],
            'content': item['content'],
            'url': item['url'],
            'domain': item['domain'],
            'created_at': item['crawled_at'],
            'status': item['status']
        }
        
        return jsonify({'success': True, 'data': result})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# 深度采集内容管理API - 批量删除
@app.route('/api/crawl_content/delete', methods=['POST'])
def delete_crawl_content_batch():
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    try:
        content_ids = request.json.get('ids', [])
        if not content_ids or not isinstance(content_ids, list):
            return jsonify({'error': '请提供有效的内容ID列表'}), 400
        
        conn = get_db_connection()
        
        # 批量删除内容
        placeholders = ','.join('?' * len(content_ids))
        conn.execute(f'DELETE FROM crawl_content WHERE id IN ({placeholders})', content_ids)
        conn.commit()
        conn.close()
        
        return jsonify({'success': True, 'deleted_count': len(content_ids)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# =====================
# AI模型管理相关API
# =====================

@app.route('/api/ai_models')
def get_ai_models():
    """获取所有AI模型列表"""
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    try:
        conn = get_db_connection()
        models = conn.execute('''
            SELECT id, name, provider, api_endpoint, api_key, model_name, description, status, max_tokens, temperature, created_at, updated_at
            FROM ai_models 
            ORDER BY created_at DESC
        ''').fetchall()
        conn.close()
        
        models_list = [dict(model) for model in models]
        return jsonify({'success': True, 'models': models_list})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/ai_models', methods=['POST'])
def create_ai_model():
    """创建新的AI模型"""
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    try:
        data = request.json
        name = data.get('name')
        provider = data.get('provider')
        api_endpoint = data.get('api_endpoint')
        api_key = data.get('api_key')
        model_name = data.get('model_name')
        description = data.get('description', '')
        max_tokens = data.get('max_tokens', 4000)
        temperature = data.get('temperature', 0.7)
        
        if not all([name, provider, api_endpoint, api_key, model_name]):
            return jsonify({'error': '请填写所有必填字段'}), 400
        
        conn = get_db_connection()
        conn.execute('''
            INSERT INTO ai_models (name, provider, api_endpoint, api_key, model_name, description, max_tokens, temperature)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (name, provider, api_endpoint, api_key, model_name, description, max_tokens, temperature))
        conn.commit()
        conn.close()
        
        return jsonify({'success': True, 'message': '模型创建成功'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/ai_models/<int:model_id>', methods=['PUT'])
def update_ai_model(model_id):
    """更新AI模型信息"""
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    try:
        data = request.json
        
        conn = get_db_connection()
        # 检查模型是否存在
        existing = conn.execute('SELECT id FROM ai_models WHERE id = ?', (model_id,)).fetchone()
        if not existing:
            conn.close()
            return jsonify({'error': '模型不存在'}), 404
        
        # 更新模型信息
        update_fields = []
        update_values = []
        
        for field in ['name', 'provider', 'api_endpoint', 'api_key', 'model_name', 'description', 'max_tokens', 'temperature']:
            if field in data:
                update_fields.append(f'{field} = ?')
                update_values.append(data[field])
        
        if update_fields:
            update_values.append(model_id)
            conn.execute(f'''
                UPDATE ai_models SET {', '.join(update_fields)}, updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
            ''', update_values)
            conn.commit()
        
        conn.close()
        return jsonify({'success': True, 'message': '模型更新成功'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/ai_models/<int:model_id>', methods=['DELETE'])
def delete_ai_model(model_id):
    """删除AI模型"""
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    try:
        conn = get_db_connection()
        
        # 检查模型是否存在
        existing = conn.execute('SELECT id FROM ai_models WHERE id = ?', (model_id,)).fetchone()
        if not existing:
            conn.close()
            return jsonify({'error': '模型不存在'}), 404
        
        # 删除模型
        conn.execute('DELETE FROM ai_models WHERE id = ?', (model_id,))
        conn.commit()
        conn.close()
        
        return jsonify({'success': True, 'message': '模型删除成功'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/ai_models/<int:model_id>/usage')
def get_model_usage(model_id):
    """获取模型使用统计"""
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    try:
        conn = get_db_connection()
        
        # 获取模型基本信息
        model = conn.execute('SELECT * FROM ai_models WHERE id = ?', (model_id,)).fetchone()
        if not model:
            conn.close()
            return jsonify({'error': '模型不存在'}), 404
        
        # 获取使用统计
        usage_stats = conn.execute('''
            SELECT 
                COUNT(*) as total_requests,
                SUM(total_tokens) as total_tokens,
                SUM(prompt_tokens) as prompt_tokens,
                SUM(completion_tokens) as completion_tokens,
                SUM(cost) as total_cost,
                AVG(response_time) as avg_response_time,
                COUNT(CASE WHEN status = 'success' THEN 1 END) as success_requests,
                COUNT(CASE WHEN status = 'error' THEN 1 END) as error_requests
            FROM ai_model_usage 
            WHERE model_id = ?
        ''', (model_id,)).fetchone()
        
        # 获取最近的使用记录
        recent_usage = conn.execute('''
            SELECT * FROM ai_model_usage 
            WHERE model_id = ? 
            ORDER BY created_at DESC 
            LIMIT 10
        ''', (model_id,)).fetchall()
        
        conn.close()
        
        stats = dict(usage_stats) if usage_stats else {}
        recent = [dict(record) for record in recent_usage] if recent_usage else []
        
        return jsonify({
            'success': True, 
            'model': dict(model),
            'stats': stats,
            'recent_usage': recent
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/ai_models/test', methods=['POST'])
def test_ai_model():
    """测试AI模型"""
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    data = request.json
    model_id = data.get('model_id')
    prompt = data.get('prompt', '')
    
    if not model_id or not prompt:
        return jsonify({'error': '请提供模型ID和测试提示'}), 400
    
    try:
        conn = get_db_connection()
        model = conn.execute('SELECT * FROM ai_models WHERE id = ?', (model_id,)).fetchone()
        
        if not model:
            conn.close()
            return jsonify({'error': '模型不存在'}), 404
        
        # 记录开始时间
        start_time = time.time()
        
        # 调用AI模型API
        headers = {
            'Authorization': f'Bearer {model["api_key"]}',
            'Content-Type': 'application/json'
        }
        
        payload = {
            'model': model['model_name'],
            'messages': [{'role': 'user', 'content': prompt}],
            'max_tokens': model['max_tokens'],
            'temperature': model['temperature'],
            'stream': False
        }
        
        response = requests.post(
            f"{model['api_endpoint'].rstrip('/')}/chat/completions",
            headers=headers,
            json=payload,
            timeout=30
        )
        
        response_time = time.time() - start_time
        
        if response.status_code == 200:
            result = response.json()
            content = result['choices'][0]['message']['content']
            usage = result.get('usage', {})
            
            # 计算token使用量
            prompt_tokens = usage.get('prompt_tokens', 0)
            completion_tokens = usage.get('completion_tokens', 0)
            total_tokens = usage.get('total_tokens', 0)
            
            # 简单的成本计算（假设每1000个token 0.001美元）
            cost = total_tokens / 1000 * 0.001
            
            # 记录使用统计
            conn.execute('''
                INSERT INTO ai_model_usage (model_id, user_id, prompt_tokens, completion_tokens, total_tokens, cost, response_time, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (model_id, session['user_id'], prompt_tokens, completion_tokens, total_tokens, cost, response_time, 'success'))
            conn.commit()
            conn.close()
            
            return jsonify({
                'success': True,
                'content': content,
                'usage': {
                    'prompt_tokens': prompt_tokens,
                    'completion_tokens': completion_tokens,
                    'total_tokens': total_tokens,
                    'cost': cost,
                    'response_time': response_time
                }
            })
        else:
            # 记录失败
            conn.execute('''
                INSERT INTO ai_model_usage (model_id, user_id, response_time, status, error_message)
                VALUES (?, ?, ?, ?, ?)
            ''', (model_id, session['user_id'], response_time, 'error', f'HTTP {response.status_code}: {response.text}'))
            conn.commit()
            conn.close()
            
            return jsonify({'error': f'API调用失败: {response.status_code}'}), 500
            
    except Exception as e:
        # 记录错误
        try:
            conn.execute('''
                INSERT INTO ai_model_usage (model_id, user_id, response_time, status, error_message)
                VALUES (?, ?, ?, ?, ?)
            ''', (model_id, session.get('user_id'), time.time() - start_time if 'start_time' in locals() else 0, 'error', str(e)))
            conn.commit()
        except:
            pass
        finally:
            try:
                conn.close()
            except:
                pass
        
        return jsonify({'error': str(e)}), 500

@app.route('/api/ai_models/<int:model_id>/stream', methods=['POST'])
def stream_ai_response(model_id):
    """流式AI模型响应（SSE）"""
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    data = request.json
    prompt = data.get('prompt', '')
    
    if not prompt:
        return jsonify({'error': '请提供测试提示'}), 400
    
    def generate():
        conn = None
        response = None
        try:
            conn = get_db_connection()
            model = conn.execute('SELECT * FROM ai_models WHERE id = ?', (model_id,)).fetchone()
            
            if not model:
                if conn:
                    conn.close()
                yield "data: " + json.dumps({'error': '模型不存在'}) + "\n\n"
                return
            
            # 验证模型配置
            if not model['api_endpoint'] or not model['api_key'] or not model['model_name']:
                if conn:
                    conn.close()
                yield "data: " + json.dumps({'error': '模型配置不完整，请检查API端点、API密钥和模型名称'}) + "\n\n"
                return
            
            # 验证API密钥是否有效（不是占位符）
            if model['api_key'] == 'your-api-key-here':
                if conn:
                    conn.close()
                yield "data: " + json.dumps({'error': '请先配置有效的API密钥'}) + "\n\n"
                return
            
            # 验证API端点格式
            api_endpoint = model['api_endpoint']
            
            # 确保API端点包含协议（http/https）
            if not api_endpoint.startswith(('http://', 'https://')):
                if conn:
                    conn.close()
                yield "data: " + json.dumps({'error': 'API端点格式不正确，请包含http://或https://'}) + "\n\n"
                return
            
            # 记录开始时间
            start_time = time.time()
            
            # 调用AI模型API（流式）
            headers = {
                'Authorization': f'Bearer {model["api_key"]}',
                'Content-Type': 'application/json'
            }
            
            payload = {
                'model': model['model_name'],
                'messages': [{'role': 'user', 'content': prompt}],
                'max_tokens': model['max_tokens'],
                'temperature': model['temperature'],
                'stream': True
            }
            
            try:
                response = requests.post(
                    f"{api_endpoint.rstrip('/')}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=30,
                    stream=True
                )
                
                response_time = time.time() - start_time
                
                if response.status_code != 200:
                    yield "data: " + json.dumps({'error': f'API调用失败: {response.status_code}'}) + "\n\n"
                    return
                
                # 流式处理响应 - 转换OpenAI格式为前端期望格式
                total_tokens = 0
                full_content = ""
                
                for line in response.iter_lines():
                    if line:
                        line = line.decode('utf-8')
                        if line.startswith('data: '):
                            data = line[6:]  # 移除 'data: ' 前缀
                            if data.strip() == '[DONE]':
                                # 发送完成信号和统计数据
                                yield "data: " + json.dumps({
                                    'done': True,
                                    'usage': {
                                        'total_tokens': total_tokens,
                                        'cost': total_tokens * 0.002 / 1000,  # 简单计算成本
                                        'response_time': response_time
                                    }
                                }) + "\n\n"
                                break
                            
                            try:
                                # 解析OpenAI响应
                                openai_data = json.loads(data)
                                if 'choices' in openai_data and len(openai_data['choices']) > 0:
                                    delta = openai_data['choices'][0].get('delta', {})
                                    content = delta.get('content', '')
                                    
                                    if content:
                                        full_content += content
                                        # 转换为前端期望的格式
                                        yield "data: " + json.dumps({
                                            'content': content,
                                            'full_content': full_content
                                        }) + "\n\n"
                                    
                                    # 统计tokens（如果可用）
                                    if 'usage' in openai_data:
                                        total_tokens = openai_data['usage'].get('total_tokens', 0)
                                        
                            except json.JSONDecodeError:
                                # 跳过无法解析的行
                                continue
                
                # 记录成功使用统计
                try:
                    conn.execute('''
                        INSERT INTO ai_model_usage (model_id, user_id, response_time, status)
                        VALUES (?, ?, ?, ?)
                    ''', (model_id, session['user_id'], response_time, 'success'))
                    conn.commit()
                except:
                    pass
                    
            except requests.exceptions.RequestException as e:
                yield "data: " + json.dumps({'error': f'网络请求错误: {str(e)}'}) + "\n\n"
                return
            except Exception as e:
                yield "data: " + json.dumps({'error': f'处理响应时出错: {str(e)}'}) + "\n\n"
                return
            finally:
                if conn:
                    conn.close()
                
        except Exception as e:
            if conn:
                conn.close()
            yield "data: " + json.dumps({'error': f'生成响应时出错: {str(e)}'}) + "\n\n"
    
    return Response(generate(), mimetype='text/event-stream')


@app.route('/api/ai_models/usage/summary')
def get_usage_summary():
    """获取AI模型使用总览"""
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    try:
        conn = get_db_connection()
        
        # 获取总统计数据
        stats = conn.execute('''
            SELECT 
                COUNT(*) as total_requests,
                COALESCE(SUM(response_time), 0) as total_response_time,
                COALESCE(AVG(response_time), 0) as avg_response_time,
                COUNT(CASE WHEN status = 'success' THEN 1 END) as successful_requests,
                COUNT(CASE WHEN status = 'error' THEN 1 END) as failed_requests
            FROM ai_model_usage
            WHERE user_id = ?
        ''', (session['user_id'],)).fetchone()
        
        # 获取按模型的统计
        model_stats = conn.execute('''
            SELECT 
                m.name as model_name,
                COUNT(u.id) as request_count,
                COALESCE(AVG(u.response_time), 0) as avg_response_time,
                COUNT(CASE WHEN u.status = 'success' THEN 1 END) as success_count
            FROM ai_models m
            LEFT JOIN ai_model_usage u ON m.id = u.model_id AND u.user_id = ?
            WHERE m.status = 'active'
            GROUP BY m.id, m.name
            ORDER BY request_count DESC
        ''', (session['user_id'],)).fetchall()
        
        conn.close()
        
        total_stats = {
            'total_requests': stats['total_requests'],
            'total_response_time': round(stats['total_response_time'], 2),
            'avg_response_time': round(stats['avg_response_time'], 2),
            'successful_requests': stats['successful_requests'],
            'failed_requests': stats['failed_requests'],
            'success_rate': round((stats['successful_requests'] / max(stats['total_requests'], 1)) * 100, 2)
        }
        
        model_stats_list = [dict(row) for row in model_stats]
        
        return jsonify({
            'success': True,
            'total_stats': total_stats,
            'model_stats': model_stats_list
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# AI分析报告相关API路由

@app.route('/api/ai_analysis/chat', methods=['POST'])
def ai_analysis_chat():
    """AI分析对话接口 - 真正调用大模型API"""
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    try:
        data = request.json
        message = data.get('message', '')
        model_id = data.get('model_id', 1)
        context = data.get('context', [])
        
        if not message:
            return jsonify({'error': '请提供分析问题'}), 400
        
        # 构建提示词，包含数据库信息和分析指令
        db_tool = get_database_tool()
        db_summary = db_tool.get_crawl_content_summary()
        
        # 智能分析用户意图
        query_plan = analyze_user_intent(message)
        
        # 如果不需要数据库查询，直接调用AI模型
        if not query_plan.get('need_db_query', True):
            # 直接调用AI模型进行对话
            ai_response = call_ai_model_for_conversation(model_id, message, context, db_summary)
            return jsonify({
                'success': True,
                'response': ai_response,
                'context_updated': True,
                'intent': query_plan.get('intent', 'general')
            })
        
        # 需要数据库查询的情况：先执行查询，再调用AI模型
        else:
            # 执行数据库查询
            db_result = execute_intelligent_query(db_tool, query_plan)
            
            if db_result['success']:
                # 构建包含数据库信息的完整提示词，增加图表生成指令
                db_context = f"""
数据库查询结果：
{db_result['formatted_result']}

基于以上数据库信息，请分析用户的问题并提供专业的数据分析回答。
用户问题：{message}

请：
1. 基于数据库中的实际数据进行分析
2. 提供具体的数字和统计结果
3. 给出专业的分析结论和建议
4. 回答要准确、有洞察力

如果用户要求生成图表（如饼图、柱状图、折线图等），请使用以下格式返回图表生成请求：
<chart>
{{
    "chart_type": "pie",  // pie, bar, line, heatmap
    "title": "图表标题",
    "subtitle": "图表副标题",
    "data": [
        {{"name": "类别1", "value": 100}},
        {{"name": "类别2", "value": 200}}
    ]
}}
</chart>
                """
                
                # 调用AI模型
                ai_response = call_ai_model_for_conversation(model_id, db_context, context, db_summary)
                
                # 检查响应中是否包含图表请求
                chart_request = parse_chart_request(ai_response)
                
                if chart_request:
                    # 生成图表配置
                    chart_config = generate_chart_from_request(chart_request)
                    return jsonify({
                        'success': True,
                        'response': ai_response,
                        'context_updated': True,
                        'intent': query_plan.get('intent', 'general'),
                        'db_query_used': True,
                        'chart_generated': True,
                        'chart_config': chart_config
                    })
                else:
                    return jsonify({
                        'success': True,
                        'response': ai_response,
                        'context_updated': True,
                        'intent': query_plan.get('intent', 'general'),
                        'db_query_used': True
                    })
            else:
                # 数据库查询失败，提供AI模型的基础回答
                basic_prompt = f"""你是一个专业的数据分析师。用户询问：{message}

请基于网页爬取数据的一般性知识提供专业回答，但明确告知用户当前无法访问具体数据库内容。"""
                
                ai_response = call_ai_model_for_conversation(model_id, basic_prompt, context, db_summary)
                
                return jsonify({
                    'success': True,
                    'response': ai_response,
                    'context_updated': True,
                    'intent': query_plan.get('intent', 'general'),
                    'db_query_failed': True
                })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def parse_chart_request(response_text):
    """解析AI响应中的图表请求"""
    import re
    import json
    
    # 查找<chart>标签内容
    chart_pattern = r'<chart>(.*?)</chart>'
    matches = re.findall(chart_pattern, response_text, re.DOTALL)
    
    if matches:
        try:
            # 解析JSON内容
            chart_config = json.loads(matches[0].strip())
            # 验证必要字段
            if 'chart_type' in chart_config and 'data' in chart_config:
                return chart_config
        except json.JSONDecodeError:
            pass
    
    return None


def generate_chart_from_request(chart_request):
    """根据图表请求生成图表配置"""
    try:
        from echarts_tools import get_echarts_tool
        chart_tool = get_echarts_tool()
        
        chart_type = chart_request.get('chart_type', 'bar')
        title = chart_request.get('title', f'{chart_type}图表分析')
        subtitle = chart_request.get('subtitle', '')
        data = chart_request.get('data', [])
        
        # 生成图表配置
        if chart_type == 'pie':
            return chart_tool.generate_pie_chart(data, title, subtitle)
        elif chart_type == 'bar':
            return chart_tool.generate_bar_chart(data, title, subtitle)
        elif chart_type == 'line':
            return chart_tool.generate_line_chart(data, title, subtitle)
        elif chart_type == 'heatmap':
            return chart_tool.generate_heatmap_chart(data, title, subtitle)
        else:
            # 默认生成柱状图
            return chart_tool.generate_bar_chart(data, title, subtitle)
            
    except Exception as e:
        return {"error": str(e)}


def call_ai_model_for_conversation(model_id, prompt, context, db_summary):
    """调用AI模型进行对话"""
    try:
        conn = get_db_connection()
        model = conn.execute('SELECT * FROM ai_models WHERE id = ?', (model_id,)).fetchone()
        conn.close()
        
        if not model:
            return "❌ AI模型配置不存在，请检查模型设置。"
        
        # 验证模型配置
        if not model['api_endpoint'] or not model['api_key'] or not model['model_name']:
            return "❌ AI模型配置不完整，请检查API端点、API密钥和模型名称。"
        
        if model['api_key'] == 'your-api-key-here':
            return "❌ 请先配置有效的API密钥。"
        
        # 构建对话历史
        messages = []
        
        # 添加系统提示
        system_prompt = f"""你是一个专业的数据分析师，专门负责分析网页爬取内容，并能够根据用户需求生成数据可视化图表。

数据库概况：
- 表名：crawl_content
- 总记录数：{db_summary.get('summary', {}).get('total_content', 0)}
- 涵盖域名数：{len(db_summary.get('summary', {}).get('domain_stats', []))}

你的职责：
1. 基于数据库内容提供专业数据分析
2. 回答要准确、具体、有洞察力
3. 包含具体的数字和统计结果
4. 给出专业的分析结论和建议
5. 如果用户明确要求生成图表（如饼图、柱状图、折线图等），请使用指定格式返回图表生成请求
6. 如果用户的问题涉及数据分布、对比或趋势，建议生成适当的图表

图表生成格式说明：
当需要生成图表时，请在回答中包含<chart>标签，其中包含图表配置的JSON数据：
<chart>
{
    "chart_type": "pie",  // pie(饼图), bar(柱状图), line(折线图), heatmap(热力图)
    "title": "图表标题",  // 清晰描述图表内容
    "subtitle": "图表副标题",  // 可选
    "data": [
        {"name": "类别1", "value": 100},
        {"name": "类别2", "value": 200}
    ]
}
</chart>

请根据数据特点选择合适的图表类型：
- 数据分布/占比：使用饼图
- 数据对比：使用柱状图
- 数据趋势：使用折线图
- 数据密度/热点：使用热力图

请始终保持专业、数据驱动的回答风格。"""
        
        messages.append({'role': 'system', 'content': system_prompt})
        
        # 添加历史对话
        for msg in context:
            if isinstance(msg, dict) and 'content' in msg:
                messages.append({
                    'role': 'user' if msg.get('role', 'user') == 'user' else 'assistant',
                    'content': msg.get('content', '')
                })
        
        # 添加当前问题
        messages.append({'role': 'user', 'content': prompt})
        
        # 调用AI模型API
        headers = {
            'Authorization': f'Bearer {model["api_key"]}',
            'Content-Type': 'application/json'
        }
        
        payload = {
            'model': model['model_name'],
            'messages': messages,
            'max_tokens': model['max_tokens'],
            'temperature': model['temperature'],
            'stream': False  # 非流式响应
        }
        
        response = requests.post(
            f"{model['api_endpoint'].rstrip('/')}/chat/completions",
            headers=headers,
            json=payload,
            timeout=30
        )
        
        if response.status_code == 200:
            result = response.json()
            ai_message = result['choices'][0]['message']['content']
            return ai_message
        else:
            return f"❌ AI模型调用失败: {response.status_code} - {response.text}"
            
    except Exception as e:
        return f"❌ AI模型调用错误: {str(e)}"

@app.route('/api/ai_analysis/query_database', methods=['POST'])
def ai_analysis_query_database():
    """AI分析数据库查询接口"""
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    try:
        data = request.json
        query_type = data.get('query_type', 'summary')
        params = data.get('params', {})
        
        db_tool = get_database_tool()
        
        if query_type == 'summary':
            result = db_tool.get_crawl_content_summary()
        elif query_type == 'domain_analysis':
            result = db_tool.get_domain_analysis()
        elif query_type == 'trends':
            days = params.get('days', 30)
            result = db_tool.get_content_trends(days)
        elif query_type == 'search':
            keyword = params.get('keyword', '')
            domain = params.get('domain')
            limit = params.get('limit', 50)
            result = db_tool.search_content(keyword, domain, limit)
        elif query_type == 'custom_sql':
            sql = params.get('sql', '')
            if not sql:
                return jsonify({'error': '请提供SQL语句'}), 400
            
            # 安全检查：只允许查询操作
            sql_upper = sql.strip().upper()
            if not (sql_upper.startswith('SELECT') or sql_upper.startswith('WITH')):
                return jsonify({'error': '只允许执行查询操作'}), 400
            
            result = db_tool.execute_query(sql)
        else:
            return jsonify({'error': '未知的查询类型'}), 400
        
        return jsonify({
            'success': True,
            'query_type': query_type,
            'result': result
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/ai_analysis/generate_report', methods=['POST'])
def ai_analysis_generate_report():
    """AI分析生成报告接口"""
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    try:
        data = request.json
        report_type = data.get('report_type', 'summary')
        params = data.get('params', {})
        include_charts = data.get('include_charts', False)
        
        db_tool = get_database_tool()
        result = db_tool.generate_report(report_type, **params)
        
        if result['success']:
            # 集成ECharts图表生成
            charts_data = {}
            if include_charts and 'domain_analysis' in result.get('data', {}):
                from echarts_tools import get_echarts_tool
                chart_tool = get_echarts_tool()
                
                # 生成域名分析饼图
                domain_data = result['data']['domain_analysis'].get('domain_analysis', [])
                if domain_data:
                    pie_data = [
                        {"name": item['domain'], "value": item['total_content']} 
                        for item in domain_data[:10]
                    ]
                    charts_data['pie'] = pie_data
                    
                    # 生成成功率柱状图
                    bar_data = [
                        {"name": item['domain'], "value": item.get('success_rate', 0)} 
                        for item in domain_data[:10]
                    ]
                    charts_data['bar'] = bar_data
                
                # 生成趋势折线图（如果有时间数据）
                if 'recent_data' in result['data'].get('summary', {}):
                    recent_data = result['data']['summary']['recent_data']
                    if recent_data:
                        line_data = [
                            {
                                "date": item.get('crawled_at', f'数据{i+1}'),
                                "value": item.get('content_length', 0)
                            }
                            for i, item in enumerate(recent_data[-10:])
                        ]
                        charts_data['line'] = line_data
            
            response_data = {
                'success': True,
                'report_type': report_type,
                'data': result,
                'charts': charts_data,
                'generated_at': datetime.now().isoformat()
            }
            
            return jsonify(response_data)
        else:
            return jsonify({'error': result.get('error', '报告生成失败')}), 500
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/echarts/generate_chart', methods=['POST'])
def echarts_generate_chart():
    """ECharts图表生成接口"""
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    try:
        from echarts_tools import get_echarts_tool
        
        data = request.json
        chart_type = data.get('chart_type', 'bar')  # pie, bar, line, heatmap
        title = data.get('title', f'{chart_type}图表分析')
        subtitle = data.get('subtitle', '')
        chart_data = data.get('data', [])
        output_format = data.get('output', 'config')  # config, html, json
        
        # 验证数据类型
        if not isinstance(chart_data, list) or not chart_data:
            return jsonify({'error': '图表数据不能为空'}), 400
        
        # 获取图表工具
        chart_tool = get_echarts_tool()
        
        # 生成图表配置
        if chart_type == 'pie':
            config = chart_tool.generate_pie_chart(chart_data, title, subtitle)
        elif chart_type == 'bar':
            config = chart_tool.generate_bar_chart(chart_data, title, subtitle)
        elif chart_type == 'line':
            config = chart_tool.generate_line_chart(chart_data, title, subtitle)
        elif chart_type == 'heatmap':
            config = chart_tool.generate_heatmap_chart(chart_data, title, subtitle)
        else:
            return jsonify({'error': f'不支持的图表类型: {chart_type}'}), 400
        
        # 根据输出格式返回结果
        if output_format == 'json':
            # 保存为JSON文件
            filename = f"{chart_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            filepath = chart_tool.save_chart_config(config, filename)
            
            return jsonify({
                'success': True,
                'chart_type': chart_type,
                'config': config,
                'filepath': filepath,
                'message': f'{chart_type}图表配置已生成并保存'
            })
        
        elif output_format == 'html':
            # 生成HTML模板
            chart_id = f"chart_{chart_type}_{int(datetime.now().timestamp())}"
            html_template = chart_tool.get_chart_html_template(chart_id, 'chartConfig')
            
            return jsonify({
                'success': True,
                'chart_type': chart_type,
                'config': config,
                'html_template': html_template,
                'chart_id': chart_id,
                'message': f'{chart_type}图表HTML模板已生成'
            })
        
        else:  # config
            # 直接返回配置
            return jsonify({
                'success': True,
                'chart_type': chart_type,
                'config': config,
                'message': f'{chart_type}图表配置已生成'
            })
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/echarts/dashboard', methods=['POST'])
def echarts_dashboard():
    """ECharts仪表盘生成接口"""
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    try:
        from echarts_tools import get_echarts_tool
        
        data = request.json
        dashboard_title = data.get('title', 'AI数据分析仪表盘')
        charts_data = data.get('charts_data', {})
        
        if not charts_data:
            return jsonify({'error': '图表数据不能为空'}), 400
        
        # 获取图表工具
        chart_tool = get_echarts_tool()
        
        # 生成仪表盘配置
        dashboard_config = chart_tool.generate_dashboard_config(charts_data)
        
        # 保存仪表盘配置
        filename = f"dashboard_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        filepath = chart_tool.save_chart_config(dashboard_config, filename)
        
        return jsonify({
            'success': True,
            'dashboard_config': dashboard_config,
            'charts_config': dashboard_config.get('charts', {}),
            'filepath': filepath,
            'message': '仪表盘配置已生成并保存'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/ai_analysis/stream_chat', methods=['POST'])
def ai_analysis_stream_chat():
    """AI分析流式对话接口 - 智能工具调用版本"""
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    data = request.json
    message = data.get('message', '')
    model_id = data.get('model_id', 1)
    context = data.get('context', [])
    
    if not message:
        return jsonify({'error': '请提供分析问题'}), 400
    
    def generate():
        try:
            # 获取数据库工具和概况
            db_tool = get_database_tool()
            
            # 智能分析用户意图并生成相应的数据库查询
            query_plan = analyze_user_intent(message)
            
            # 根据分析结果执行相应的查询
            if query_plan['need_db_query']:
                # 发送状态更新
                yield "data: " + json.dumps({
                    'type': 'status',
                    'content': f'🔍 {query_plan["analysis"]}',
                    'timestamp': datetime.now().isoformat()
                }) + "\n\n"
                
                time.sleep(0.3)
                
                # 执行查询
                result = execute_intelligent_query(db_tool, query_plan)
                
                if result['success']:
                    yield "data: " + json.dumps({
                        'type': 'query_result',
                        'content': result['formatted_result'],
                        'timestamp': datetime.now().isoformat()
                    }) + "\n\n"
                    
                    # 构建包含数据库信息的完整提示词，增加图表生成指令
                    db_summary = db_tool.get_database_summary()
                    db_context = f"""
数据库查询结果：
{result['formatted_result']}

基于以上数据库信息，请分析用户的问题并提供专业的数据分析回答。
用户问题：{message}

请：
1. 基于数据库中的实际数据进行分析
2. 提供具体的数字和统计结果
3. 给出专业的分析结论和建议
4. 回答要准确、有洞察力

如果用户要求生成图表（如饼图、柱状图、折线图等），请使用以下格式返回图表生成请求：
<chart>
{
    "chart_type": "pie",  // pie, bar, line, heatmap
    "title": "图表标题",
    "subtitle": "图表副标题",
    "data": [
        {"name": "类别1", "value": 100},
        {"name": "类别2", "value": 200}
    ]
}
</chart>
                    """
                    
                    # 调用AI模型
                    ai_response = call_ai_model_for_conversation(model_id, db_context, context, db_summary)
                    
                    # 解析图表请求
                    chart_request = parse_chart_request(ai_response)
                    
                    if chart_request:
                        # 生成图表配置
                        chart_config = generate_chart_from_request(chart_request)
                        
                        # 返回图表数据
                        import re
                        content_without_chart = re.sub(r'<chart>.*?</chart>', '', ai_response, flags=re.DOTALL)
                        yield "data: " + json.dumps({
                            'type': 'chart',
                            'content': content_without_chart,
                            'chart_config': chart_config,
                            'timestamp': datetime.now().isoformat()
                        }) + "\n\n"
                    else:
                        # 返回分析结果
                        yield "data: " + json.dumps({
                            'type': 'analysis',
                            'content': ai_response,
                            'timestamp': datetime.now().isoformat()
                        }) + "\n\n"
                else:
                    yield "data: " + json.dumps({
                        'type': 'error',
                        'content': f"❌ 查询执行失败：{result.get('error', '未知错误')}",
                        'timestamp': datetime.now().isoformat()
                    }) + "\n\n"
            else:
                # 不需要数据库查询，直接返回响应
                if 'response' in query_plan:
                    yield "data: " + json.dumps({
                        'type': 'analysis',
                        'content': query_plan['response'],
                        'timestamp': datetime.now().isoformat()
                    }) + "\n\n"
                else:
                    # 通用响应
                    general_response = generate_general_response(message)
                    yield "data: " + json.dumps({
                        'type': 'analysis',
                        'content': general_response,
                        'timestamp': datetime.now().isoformat()
                    }) + "\n\n"
            
            yield "data: " + json.dumps({
                'type': 'done',
                'content': '',
                'timestamp': datetime.now().isoformat()
            }) + "\n\n"
            
        except Exception as e:
            yield "data: " + json.dumps({
                'type': 'error',
                'content': f'❌ 处理过程中出现错误：{str(e)}',
                'timestamp': datetime.now().isoformat()
            }) + "\n\n"
    
    return Response(generate(), mimetype='text/event-stream')

def analyze_user_intent(message: str) -> Dict[str, Any]:
    """智能分析用户意图并生成查询计划"""
    message_lower = message.lower().strip()
    
    # 意图分类 - 按照优先级排序
    # 1. 直接数据请求
    if any(keyword in message_lower for keyword in ['统计', '数量', '多少', '总数', '总计', '概览', '概况']):
        return {
            'intent': 'count_summary',
            'analysis': '正在分析数据统计需求...',
            'need_db_query': True,
            'query_type': 'summary'
        }
    
    # 2. 域名/网站相关
    elif any(keyword in message_lower for keyword in ['域名', '网站', '来源', 'baidu', 'baidu.com', 'www']):
        return {
            'intent': 'domain_analysis',
            'analysis': '正在分析域名分布情况...',
            'need_db_query': True,
            'query_type': 'domain_analysis'
        }
    
    # 3. 趋势分析
    elif any(keyword in message_lower for keyword in ['趋势', '增长', '变化', '时间', '日期', '最近']):
        return {
            'intent': 'trend_analysis',
            'analysis': '正在分析数据趋势...',
            'need_db_query': True,
            'query_type': 'trends',
            'params': {'days': 30}
        }
    
    # 4. 搜索相关
    elif any(keyword in message_lower for keyword in ['搜索', '查找', '包含', '关键词', '有什么', '哪些']):
        keyword = extract_keyword(message)
        return {
            'intent': 'content_search',
            'analysis': f'正在搜索包含关键词"{keyword}"的内容...',
            'need_db_query': True,
            'query_type': 'search',
            'params': {'keyword': keyword, 'limit': 20}
        }
    
    # 5. SQL查询
    elif any(keyword in message_lower for keyword in ['sql', 'select', 'from', 'where']) or 'select' in message_lower:
        sql = extract_sql_query(message)
        if sql:
            return {
                'intent': 'custom_sql',
                'analysis': '正在执行自定义SQL查询...',
                'need_db_query': True,
                'query_type': 'custom_sql',
                'params': {'sql': sql}
            }
    
    # 6. 问候和通用对话
    elif any(greeting in message_lower for greeting in ['你好', '您好', 'hello', 'hi', '在吗', '在不在']):
        return {
            'intent': 'greeting',
            'analysis': '问候交互...',
            'need_db_query': False,
            'response': '您好！我是AI数据分析助手。我可以帮您分析数据库中的爬取内容。您可以问我关于数据统计、域名分析、趋势分析、搜索特定内容等问题。'
        }
    
    # 7. 帮助和说明
    elif any(help_word in message_lower for help_word in ['帮助', '怎么用', '功能', '介绍', '说明']):
        return {
            'intent': 'help',
            'analysis': '提供帮助信息...',
            'need_db_query': False,
            'response': '''我提供以下数据分析功能：
📊 数据统计：查看总内容数量、域名分布等概况
🌐 域名分析：分析各网站的爬取情况
📈 趋势分析：查看数据采集的时间趋势
🔍 内容搜索：搜索包含特定关键词的内容
🗃️ 自定义查询：使用SQL语句进行复杂查询

请告诉我您想了解什么？'''
        }
    
    # 8. 报表和报告相关
    elif any(word in message_lower for word in ['报表', '报告', '图表', '分析']):
        return {
            'intent': 'report_generation',
            'analysis': '正在生成数据分析报告...',
            'need_db_query': True,
            'query_type': 'summary'
        }
    
    # 9. 具体的问询内容
    elif '?' in message or '？' in message:
        # 尝试从问句中提取具体信息
        if any(word in message_lower for word in ['多少', '几个', '多少个']):
            return {
                'intent': 'count_query',
                'analysis': '正在统计数量...',
                'need_db_query': True,
                'query_type': 'summary'
            }
        elif any(word in message_lower for word in ['哪个', '哪些', '什么']):
            keyword = extract_keyword(message)
            return {
                'intent': 'search_query',
                'analysis': f'正在搜索"{keyword}"相关信息...',
                'need_db_query': True,
                'query_type': 'search',
                'params': {'keyword': keyword, 'limit': 10}
            }
        else:
            return {
                'intent': 'general_query',
                'analysis': '正在理解您的具体问题...',
                'need_db_query': True,
                'query_type': 'summary'
            }
    
    # 10. 默认情况 - 不立即执行数据库查询，而是提供引导
    else:
        return {
            'intent': 'unclear',
            'analysis': '需要更多信息来理解您的需求...',
            'need_db_query': False,
            'response': '抱歉，我不太确定您想要什么。您可以尝试问我：\n• "帮我统计一下数据概况"\n• "分析一下域名分布"\n• "最近的数据趋势如何"\n• "搜索包含某个关键词的内容"\n• 或者直接描述您想了解的具体问题'
        }

def extract_keyword(message: str) -> str:
    """从消息中提取搜索关键词"""
    # 简单的关键词提取逻辑
    import re
    # 移除标点符号并分词
    words = re.findall(r'\w+', message)
    # 过滤停用词
    stop_words = {'的', '了', '在', '是', '我', '你', '他', '她', '它', '这个', '那个', '什么', '怎么', '为什么'}
    keywords = [word for word in words if word not in stop_words and len(word) > 1]
    return keywords[0] if keywords else '数据'

def extract_sql_query(message: str) -> str:
    """从消息中提取SQL查询"""
    import re
    # 查找SQL关键词
    sql_patterns = [
        r'select\s+.*?from\s+\w+',
        r'with\s+.*?as\s*\(',
        r'select\s+.*?where\s+.*'
    ]
    
    for pattern in sql_patterns:
        match = re.search(pattern, message, re.IGNORECASE | re.DOTALL)
        if match:
            return match.group(0)
    return None

def execute_intelligent_query(db_tool, query_plan: Dict[str, Any]) -> Dict[str, Any]:
    """执行智能查询"""
    try:
        query_type = query_plan['query_type']
        params = query_plan.get('params', {})
        
        if query_type == 'summary':
            result = db_tool.get_crawl_content_summary()
            if result['success']:
                summary = result['summary']
                formatted = f"""📊 数据统计概览：

• 总内容数量：{summary['total_content']} 条
• 涵盖域名数：{len(summary['domain_stats'])} 个
• 采集成功率：{get_success_rate(summary)}%
• 平均内容长度：{round(summary['content_stats']['avg_length'], 0)} 字符

📈 域名分布（前5名）：
"""
                for i, domain in enumerate(summary['domain_stats'][:5], 1):
                    formatted += f"  {i}. {domain['domain']}: {domain['count']} 条\n"
                
                return {'success': True, 'formatted_result': formatted}
        
        elif query_type == 'domain_analysis':
            result = db_tool.get_domain_analysis()
            if result['success']:
                domains = result['domain_analysis']
                formatted = f"""🌐 域名详细分析报告：

"""
                for i, domain in enumerate(domains[:5], 1):
                    formatted += f"""  {i}. {domain['domain']}
     • 内容数量：{domain['total_content']} 条
     • 平均长度：{round(domain['avg_content_length'], 0)} 字符
     • 成功率：{domain['success_rate']:.1f}%
"""
                return {'success': True, 'formatted_result': formatted}
        
        elif query_type == 'trends':
            days = params.get('days', 30)
            result = db_tool.get_content_trends(days)
            if result['success']:
                trends = result['trends']
                formatted = f"""📈 最近 {days} 天数据采集趋势：

"""
                for trend in trends[-7:]:  # 显示最近7天
                    formatted += f"  • {trend['date']}: {trend['count']} 条\n"
                
                return {'success': True, 'formatted_result': formatted}
        
        elif query_type == 'search':
            keyword = params.get('keyword', '')
            limit = params.get('limit', 20)
            result = db_tool.search_content(keyword, limit=limit)
            if result['success']:
                results = result['results']
                formatted = f"""🔍 搜索结果（关键词："{keyword}"）：

找到 {len(results)} 条相关内容：
"""
                for i, item in enumerate(results[:5], 1):
                    formatted += f"""  {i}. {item['title'][:50]}{'...' if len(item['title']) > 50 else ''}
     来源：{item['domain']}
     时间：{item['crawled_at']}
"""
                return {'success': True, 'formatted_result': formatted}
        
        elif query_type == 'custom_sql':
            sql = params.get('sql', '')
            result = db_tool.execute_query(sql)
            if result['success']:
                formatted = f"""🗃️ 自定义查询结果：

查询类型：{result.get('type', 'select')}
返回行数：{result.get('row_count', 0)} 行

"""
                if result.get('columns') and result.get('data'):
                    formatted += "查询结果：\n"
                    for row in result['data'][:10]:  # 只显示前10行
                        formatted += f"  • {dict(row)}\n"
                
                return {'success': True, 'formatted_result': formatted}
        
        return {'success': False, 'error': '查询类型不支持'}
        
    except Exception as e:
        return {'success': False, 'error': str(e)}

def get_success_rate(summary: Dict[str, Any]) -> int:
    """计算成功率"""
    total = summary['total_content']
    if total == 0:
        return 0
    
    success_count = sum([s['count'] for s in summary['status_stats'] if s['status'] == 'success'])
    return round((success_count / total) * 100)

def generate_analysis_suggestions(query_plan: Dict[str, Any], result: Dict[str, Any]) -> str:
    """生成进一步分析建议"""
    if query_plan['intent'] == 'count_summary':
        return """💡 分析建议：
• 可以进一步查看域名分布详情
• 建议分析数据采集的成功率趋势
• 可以搜索特定关键词的内容进行深入分析"""
    
    elif query_plan['intent'] == 'domain_analysis':
        return """💡 域名分析建议：
• 可以查看高活跃域名的具体内容
• 建议分析域名增长趋势
• 可以对比不同域名的内容质量"""
    
    elif query_plan['intent'] == 'content_search':
        return """💡 搜索分析建议：
• 可以扩大搜索范围查看更多结果
• 建议分析搜索结果的时间分布
• 可以进一步分析找到的内容质量"""
    
    return ""

def generate_general_response(message: str) -> str:
    """生成通用回答"""
    return f"""🤔 我理解您想了解"{message}"。

为了更好地为您分析数据，您可以尝试：
• 询问具体的数据统计问题
• 要求分析域名分布情况
• 搜索特定关键词的内容
• 查看数据采集趋势

请告诉我您具体想了解什么数据？"""

    return Response(generate(), mimetype='text/plain')

# 数智大屏路由
@app.route('/bigdata_dashboard')
def bigdata_dashboard():
    """数智大屏主页面"""
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    return render_template('bigdata_dashboard.html', username=session['username'])

# 数智大屏API端点
@app.route('/api/china-map-data')
def get_china_map_data():
    """获取中国地图热力图数据"""
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    try:
        conn = get_db_connection()
        
        # 从data_repository表获取城市统计数据
        city_data = conn.execute('''
            SELECT city, COUNT(*) as value 
            FROM data_repository 
            WHERE city IS NOT NULL AND city != ''
            GROUP BY city
            ORDER BY value DESC
        ''').fetchall()
        
        # 获取数据统计信息
        total_data = conn.execute('SELECT COUNT(*) as total FROM data_repository').fetchone()
        conn.close()
        
        # 转换为ECharts所需格式
        result = []
        for item in city_data:
            result.append({
                'name': item['city'],
                'value': item['value']
            })
        
        # 如果数据不足，添加一些示例数据以确保可视化效果
        if len(result) < 10:
            sample_cities = [
                {'name': '北京', 'value': 50}, {'name': '上海', 'value': 45},
                {'name': '广州', 'value': 40}, {'name': '深圳', 'value': 38},
                {'name': '杭州', 'value': 35}, {'name': '南京', 'value': 30},
                {'name': '成都', 'value': 28}, {'name': '武汉', 'value': 25},
                {'name': '西安', 'value': 22}, {'name': '天津', 'value': 20}
            ]
            
            # 合并数据，避免重复
            existing_names = {item['name'] for item in result}
            for city in sample_cities:
                if city['name'] not in existing_names:
                    result.append(city)
        
        return jsonify({
            'success': True,
            'data': result,
            'total_data': total_data['total'] if total_data else 0
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/keyword-trend')
def get_keyword_trend():
    """获取关键字趋势数据"""
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    try:
        conn = get_db_connection()
        
        # 获取最近30天的关键字统计数据
        trend_data = conn.execute('''
            SELECT 
                DATE(crawled_at) as date,
                COUNT(*) as count
            FROM data_repository 
            WHERE crawled_at >= DATE('now', '-30 days')
            GROUP BY DATE(crawled_at)
            ORDER BY date ASC
        ''').fetchall()
        
        # 获取热门关键词
        keyword_data = conn.execute('''
            SELECT 
                keyword,
                COUNT(*) as count
            FROM keyword_analysis 
            WHERE created_at >= DATE('now', '-7 days')
            GROUP BY keyword
            ORDER BY count DESC
            LIMIT 10
        ''').fetchall()
        
        conn.close()
        
        return jsonify({
            'success': True,
            'trend_data': [dict(item) for item in trend_data],
            'keyword_data': [dict(item) for item in keyword_data]
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/risk-report')
def get_risk_report():
    """获取风险报表数据"""
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    try:
        conn = get_db_connection()
        
        # 获取风险关键词统计数据
        risk_keywords = [
            '诈骗', '钓鱼', '恶意', '攻击', '泄露', '漏洞', 
            '木马', '病毒', '入侵', '盗取', '假冒', '欺诈'
        ]
        
        risk_data = []
        for keyword in risk_keywords:
            count = conn.execute('''
                SELECT COUNT(*) as count
                FROM data_repository 
                WHERE title LIKE ? OR content LIKE ?
            ''', (f'%{keyword}%', f'%{keyword}%')).fetchone()
            
            risk_data.append({
                'keyword': keyword,
                'count': count['count'] if count else 0
            })
        
        # 按数量排序
        risk_data.sort(key=lambda x: x['count'], reverse=True)
        
        conn.close()
        
        return jsonify({
            'success': True,
            'risk_data': risk_data
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/latest-data')
def get_latest_data():
    """获取最新20条数据"""
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    try:
        conn = get_db_connection()
        
        # 获取最新的20条数据
        latest_data = conn.execute('''
            SELECT id, title, domain, crawled_at, city
            FROM data_repository 
            ORDER BY crawled_at DESC
            LIMIT 20
        ''').fetchall()
        
        conn.close()
        
        return jsonify({
            'success': True,
            'data': [dict(item) for item in latest_data]
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/dashboard-stats')
def get_dashboard_stats():
    """获取数据统计摘要"""
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    try:
        conn = get_db_connection()
        
        # 获取各种统计数据
        total_data = conn.execute('SELECT COUNT(*) as count FROM data_repository').fetchone()
        today_data = conn.execute('''
            SELECT COUNT(*) as count FROM data_repository 
            WHERE DATE(crawled_at) = DATE('now')
        ''').fetchone()
        success_data = conn.execute('''
            SELECT COUNT(*) as count FROM data_repository 
            WHERE status = 'success'
        ''').fetchone()
        risk_data = conn.execute('''
            SELECT COUNT(*) as count FROM data_repository 
            WHERE title LIKE '%风险%' OR title LIKE '%警告%' OR content LIKE '%风险%'
        ''').fetchone()
        
        # 获取域名分布
        domain_stats = conn.execute('''
            SELECT domain, COUNT(*) as count
            FROM data_repository 
            GROUP BY domain
            ORDER BY count DESC
            LIMIT 5
        ''').fetchall()
        
        conn.close()
        
        return jsonify({
            'success': True,
            'stats': {
                'total_data': total_data['count'] if total_data else 0,
                'today_data': today_data['count'] if today_data else 0,
                'success_data': success_data['count'] if success_data else 0,
                'risk_data': risk_data['count'] if risk_data else 0,
                'domain_stats': [dict(item) for item in domain_stats]
            }
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/real-time-feed')
def get_real_time_feed():
    """获取实时动态数据"""
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    try:
        conn = get_db_connection()
        
        # 获取最近的数据更新动态
        recent_data = conn.execute('''
            SELECT 
                id,
                title,
                domain,
                crawled_at,
                status,
                'data' as type
            FROM data_repository 
            WHERE crawled_at >= datetime('now', '-1 hour')
            ORDER BY crawled_at DESC
            LIMIT 10
        ''').fetchall()
        
        # 获取系统状态动态
        system_stats = conn.execute('''
            SELECT COUNT(*) as total_count,
                   SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END) as success_count,
                   SUM(CASE WHEN DATE(crawled_at) = DATE('now') THEN 1 ELSE 0 END) as today_count
            FROM data_repository
        ''').fetchone()
        
        # 获取风险数据统计
        risk_count = conn.execute('''
            SELECT COUNT(*) as count
            FROM data_repository 
            WHERE (title LIKE '%风险%' OR title LIKE '%警告%' OR content LIKE '%风险%')
            AND DATE(crawled_at) = DATE('now')
        ''').fetchone()
        
        conn.close()
        
        # 构建实时动态数据
        feed_items = []
        current_time = datetime.now()
        
        # 添加数据动态
        for item in recent_data:
            status_icon = 'check-circle' if item['status'] == 'success' else 'exclamation-triangle'
            feed_items.append({
                'type': 'success' if item['status'] == 'success' else 'warning',
                'message': f'新数据更新: {item["title"][:30]}...',
                'timestamp': item['crawled_at'],
                'icon': status_icon
            })
        
        # 添加系统状态动态
        if system_stats:
            success_rate = (system_stats['success_count'] / system_stats['total_count'] * 100) if system_stats['total_count'] > 0 else 0
            feed_items.append({
                'type': 'info',
                'message': f'系统运行正常，成功率: {success_rate:.1f}%',
                'timestamp': current_time.strftime('%Y-%m-%d %H:%M:%S'),
                'icon': 'info-circle'
            })
        
        # 添加风险统计动态
        if risk_count and risk_count['count'] > 0:
            feed_items.append({
                'type': 'error',
                'message': f'今日检测到 {risk_count["count"]} 条风险数据',
                'timestamp': current_time.strftime('%Y-%m-%d %H:%M:%S'),
                'icon': 'exclamation-triangle'
            })
        
        # 添加定期系统检查动态
        feed_items.append({
            'type': 'info',
            'message': '系统正在监控数据变化...',
            'timestamp': current_time.strftime('%Y-%m-%d %H:%M:%S'),
            'icon': 'sync-alt'
        })
        
        return jsonify(feed_items)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# 启动Flask应用
if __name__ == '__main__':
    print("🚀 启动Gin2 AI模型管理系统...")
    print("🌐 服务地址: http://localhost:5000")
    print("📝 默认登录账户: admin / admin")
    print("📊 数智大屏地址: http://localhost:5000/bigdata_dashboard")
    print("⏳ 正在启动服务器...")
    
    try:
        app.run(host='0.0.0.0', port=5000, debug=True)
    except KeyboardInterrupt:
        print("\n👋 服务器已停止")
    except Exception as e:
        print(f"❌ 启动失败: {str(e)}")
=======
# 首先导入eventlet并应用monkey_patch
import eventlet
eventlet.monkey_patch()

# 然后导入其他模块
from flask import Flask, render_template, request, jsonify, session, redirect, url_for, send_from_directory, abort
from flask_socketio import SocketIO, emit, join_room, leave_room
import os
import logging
import requests
import json
from config import SERVER_CONFIG
from database import init_db_manager, db_manager
from ai_chat import chat_with_chuanxiaonong

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('app.log', encoding='utf-8'),  # 日志文件输出
        logging.StreamHandler()  # 控制台输出
    ]
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['SECRET_KEY'] = SERVER_CONFIG['secret_key']
app.config['DEBUG'] = SERVER_CONFIG['debug']

# 初始化数据库管理器
with app.app_context():
    db_manager = init_db_manager()
    if db_manager is None:
        logger.error("数据库管理器初始化失败！")

# 初始化SocketIO
socketio = SocketIO(app, cors_allowed_origins="*", manage_session=True)

# 存储在线用户信息
online_users = {}
# 存储用户ID映射
user_sessions = {}
# 房间名称
ROOM_NAME = 'chat_room'

# 首页路由 - 登录页面
@app.route('/')
def login():
    return render_template('login.html', servers=SERVER_CONFIG['servers'])

# 验证昵称是否可用
@app.route('/validate_username', methods=['POST'])
def validate_username():
    username = request.json.get('username')
    # 检查用户名是否已被注册
    with app.app_context():
        if db_manager.check_account_exists(username):
            return jsonify({'valid': False, 'message': '用户名已被注册，请更换一个用户名'})
    return jsonify({'valid': True, 'message': '用户名可用'})

# 聊天室页面
@app.route('/chat', methods=['GET', 'POST'])
def chat():
    if 'username' not in session:
        # 重定向到登录页面
        return redirect('/')
    return render_template('chat.html', username=session['username'], online_users=list(online_users.values()))

# 提供天气背景图片的路由
@app.route('/chat_background/<filename>')
def chat_background(filename):
    # 构建图片的完整路径
    background_dir = os.path.join(app.root_path, 'chat_background')
    image_path = os.path.join(background_dir, filename)
    
    # 检查图片是否存在
    if os.path.exists(image_path):
        # 返回图片文件
        return send_from_directory(background_dir, filename)
    else:
        # 如果图片不存在，返回404错误
        abort(404)

# 注册处理
@app.route('/register', methods=['POST'])
def do_register():
    username = request.form.get('username')
    password = request.form.get('password')
    server_url = request.form.get('server_url')
    
    # 添加日志记录
    logger.info(f"注册请求: username={username}, method={request.method}, url={request.url}")
    
    # 检查参数是否存在
    if not username or not password or not server_url:
        logger.warning("注册失败: 缺少必要参数")
        return render_template('login.html', servers=SERVER_CONFIG['servers'], error='请填写所有必要信息')
    
    # 添加新账户到数据库
    with app.app_context():
        if not db_manager.add_account(username, password):
            logger.warning(f"注册失败: 用户名已被注册 - {username}")
            return render_template('login.html', servers=SERVER_CONFIG['servers'], error='用户名已被注册，请更换一个用户名')
    
    logger.info(f"注册成功: {username}")
    # 注册成功后自动登录
    session['username'] = username
    session['server_url'] = server_url
    
    with app.app_context():
        user_id = db_manager.save_user_login(username)
    session['user_id'] = user_id
    
    return render_template('chat.html', username=username, online_users=list(online_users.values()))

# 登录处理
@app.route('/login', methods=['GET', 'POST'])
def do_login():
    if request.method == 'GET':
        # 支持GET请求，重定向到根路径
        return redirect('/')
    
    username = request.form.get('username')
    password = request.form.get('password')
    server_url = request.form.get('server_url')
    
    # 添加日志记录
    logger.info(f"登录请求: username={username}, method={request.method}, url={request.url}, content_type={request.content_type}")
    
    # 处理JSON请求
    if request.content_type == 'application/json':
        try:
            data = request.get_json()
            username = data.get('username')
            password = data.get('password')
            server_url = data.get('server_url')
        except Exception as e:
            logger.error(f"解析JSON请求失败: {e}")
            return jsonify({'success': False, 'message': '请求格式错误'})
    
    # 检查参数是否存在
    if not username or not password or not server_url:
        logger.warning("登录失败: 缺少必要参数")
        
        # 根据请求头判断返回格式
        if request.content_type == 'application/json':
            return jsonify({'success': False, 'message': '请填写所有必要信息'})
        else:
            return render_template('login.html', servers=SERVER_CONFIG['servers'], error='请填写所有必要信息')
    
    # 验证用户名和密码
    with app.app_context():
        if not db_manager.verify_account(username, password):
            logger.warning(f"登录失败: 用户名或密码错误 - {username}")
            
            # 根据请求头判断返回格式
            if request.content_type == 'application/json':
                return jsonify({'success': False, 'message': '用户名或密码错误'})
            else:
                return render_template('login.html', servers=SERVER_CONFIG['servers'], error='用户名或密码错误')
    
    # 检查昵称是否已被使用（在线用户）
    if username in online_users.values():
        logger.warning(f"登录失败: 昵称已被使用 - {username}")
        
        # 根据请求头判断返回格式
        if request.content_type == 'application/json':
            return jsonify({'success': False, 'message': '该用户已在线，请更换一个用户名或稍后再试'})
        else:
            return render_template('login.html', servers=SERVER_CONFIG['servers'], error='该用户已在线，请更换一个用户名或稍后再试')
    
    # 保存用户信息到session
    session['username'] = username
    session['server_url'] = server_url
    
    # 记录用户登录到数据库（在应用上下文中）
    with app.app_context():
        user_id = db_manager.save_user_login(username)
    session['user_id'] = user_id
    
    logger.info(f"登录成功: {username}")
    
    # 根据请求头判断返回格式
    if request.content_type == 'application/json':
        return jsonify({'success': True, 'message': '登录成功'})
    else:
        return render_template('chat.html', username=username, online_users=list(online_users.values()))

# 退出登录
@app.route('/logout', methods=['GET', 'POST'])
def logout():
    if 'username' in session:
        username = session['username']
        user_id = session.get('user_id')
        
        # 更新数据库中的用户登出时间
        if user_id:
            with app.app_context():
                db_manager.update_user_logout(user_id)
        
        # 从在线用户和用户会话映射中移除
        for sid, user in list(online_users.items()):
            if user == username:
                del online_users[sid]
                if sid in user_sessions:
                    del user_sessions[sid]
                break
        
        session.pop('username', None)
        session.pop('server_url', None)
        session.pop('user_id', None)
    return render_template('login.html', servers=SERVER_CONFIG['servers'])

# 全局错误处理器 - 处理Method Not Allowed错误
@app.errorhandler(405)
def method_not_allowed(error):
    logger.error(f"Method Not Allowed: {request.method} {request.url}")
    # 重定向到登录页面
    return redirect('/')

# 全局错误处理器 - 处理404错误
@app.errorhandler(404)
def not_found(error):
    logger.error(f"Not Found: {request.url}")
    # 重定向到登录页面
    return redirect('/')

# 中间件 - 记录所有请求
@app.before_request
def log_request():
    logger.info(f"请求: {request.method} {request.url}")

# WebSocket事件处理
@socketio.on('connect')
def handle_connect():
    if 'username' in session:
        # 确保在请求上下文中使用数据库
        with app.app_context():
            # 将用户添加到房间
            join_room(ROOM_NAME)
            # 记录在线用户
            online_users[request.sid] = session['username']
            user_sessions[request.sid] = session.get('user_id')
            # 获取最近的聊天记录并发送给新用户
            recent_messages = db_manager.get_recent_messages(limit=50)
            
        for msg in recent_messages:
            emit('receive_message', msg)
        
        # 通知所有用户有新用户上线
        emit('user_joined', {'username': session['username'], 'online_users': list(online_users.values())},
             room=ROOM_NAME, include_self=False)
        # 发送当前在线用户列表给新连接的用户
        emit('update_online_users', {'online_users': list(online_users.values())})

@socketio.on('disconnect')
def handle_disconnect():
    if request.sid in online_users:
        username = online_users[request.sid]
        user_id = user_sessions.get(request.sid)
        
        # 从房间移除用户
        leave_room(ROOM_NAME)
        # 从在线用户列表和用户会话映射中移除
        del online_users[request.sid]
        if request.sid in user_sessions:
            del user_sessions[request.sid]
        
        # 更新数据库中的用户登出时间（如果还没有更新过）
        if user_id:
            with app.app_context():
                db_manager.update_user_logout(user_id)
        
        
        # 通知所有用户有用户下线
        emit('user_left', {'username': username, 'online_users': list(online_users.values())},
             room=ROOM_NAME)

@socketio.on('send_message')
def handle_message(data):
    # 检查是否有skip_processing标记，如果有则直接跳过处理
    if data.get('skip_processing'):
        logger.debug("收到带有skip_processing标记的消息，直接跳过处理")
        return
    
    message = data.get('message')
    # 在SocketIO事件处理函数中，优先从online_users字典获取用户名
    username = online_users.get(request.sid) or session.get('username') or '匿名用户'
    
    # 添加日志记录
    logger.info(f"收到消息: {username} - {message}")
    
    # 处理特殊命令
    if message.startswith('@'):
        # 解析命令
        parts = message.split(' ')
        command = parts[0][1:]
        
        if command == '电影':
            # 处理电影命令
            # 获取原始电影URL
            original_url = parts[1] if len(parts) > 1 else ''
            
            # 添加URL解析功能，使用指定的解析地址
            parser_base_url = 'https://jx.playerjy.com/?url='
            parsed_movie_url = parser_base_url + original_url if original_url else ''
            
            response = {
                'type': 'movie',
                'username': username,
                'message': f'@电影 {original_url}',
                'movie_url': original_url,  # 保留原始URL
                'parsed_movie_url': parsed_movie_url  # 添加解析后的URL
            }
            # 保存消息到数据库
            with app.app_context():
                db_manager.save_message(username, f'@电影 {original_url}', 'movie')
            emit('receive_message', response, room=ROOM_NAME)
        elif command == '伯小爵':
            # 处理伯小爵AI助手对话命令
            ai_message = ' '.join(parts[1:]) if len(parts) > 1 else '你好'
            
            # 伯小爵角色信息
            role_name = 'bojue'
            gender = '男'
            style = '痞中又阴湿'
            hobby = '玩galgame'
            real_identity = '侯卿'
            motto = '天命孤星，独望苍穹，无所待而游无穷，可谓真仙人'
            
            # 确定回复内容
            response_text = ''
            # 检查是否与自己相关的问题
            related_keywords = ['你', '谁', '什么', '叫', '角色', '性别', '风格', '爱好', '身份']
            love_keywords = ['爱', '喜欢', '恋爱', '感情', '心动']
            
            # 检查是否包含爱情相关内容
            contains_love = any(keyword in ai_message for keyword in love_keywords)
            if contains_love:
                # 询问爱情相关内容，揭示真实身份并说人生格言
                response_text = f'我真实身份是{real_identity}。{motto}'
            else:
                # 检查是否与自己相关
                is_related = any(keyword in ai_message for keyword in related_keywords)
                if is_related:
                    # 回答与自己相关的问题
                    if '你是谁' in ai_message or '你是' in ai_message:
                        response_text = f'我是{role_name}，性别{gender}，风格{style}，爱好{hobby}。ciallo~'
                    elif '你叫什么' in ai_message:
                        response_text = f'我叫{role_name}，ciallo~'
                    elif '性别' in ai_message:
                        response_text = f'我是{gender}的，ciallo~'
                    elif '风格' in ai_message:
                        response_text = f'我的风格是{style}，ciallo~'
                    elif '爱好' in ai_message:
                        response_text = f'我喜欢{hobby}，ciallo~'
                    elif '身份' in ai_message:
                        response_text = f'我是{role_name}，ciallo~'
                    else:
                        response_text = f'我是{role_name}，ciallo~'
                else:
                    # 与自己无关的问题
                    response_text = '阿玛特拉斯！'
            
            response = {
                'type': 'ai',
                'username': '伯小爵',
                'message': response_text,
                'ai_response': True
            }
            # 保存用户的提问和AI回复到数据库
            with app.app_context():
                db_manager.save_message(username, message, 'ai_query')
                db_manager.save_message('伯小爵', response_text, 'ai_response')
            emit('receive_message', response, room=ROOM_NAME)
        elif command == '川小农':
            # 与川小农大模型对话
            logger.info(f"用户{username}正在与川小农对话")
            question = ' '.join(parts[1:]) if len(parts) > 1 else '你好'
            
            # 显示"正在思考"的消息
            thinking_response = {
                'type': 'ai_thinking',
                'username': '川小农',
                'message': '...正在思考中...',
                'ai_response': True
            }
            emit('receive_message', thinking_response, room=ROOM_NAME)
            
            # 调用川小农API获取回复（使用流式响应）
            try:
                # 创建一个回调函数来处理Socket.IO消息发送
                def message_callback(data):
                    emit('receive_message', data, room=ROOM_NAME)
                
                # 调用AI API，启用流式响应并传入回调函数
                final_response = chat_with_chuanxiaonong(question, stream=True, room=ROOM_NAME, message_callback=message_callback)
                
                # 保存最终响应到数据库
                if final_response and not final_response.startswith('AI服务暂时不可用') and not final_response.startswith('调用AI服务失败'):
                    with app.app_context():
                        db_manager.save_message(username, message, 'ai_query')
                        db_manager.save_message('川小农', final_response, 'ai_response')
            except Exception as e:
                error_msg = f'川小农服务暂时不可用: {str(e)}'
                logger.error(error_msg)
                error_response = {
                    'type': 'error',
                    'username': '系统',
                    'message': error_msg
                }
                emit('receive_message', error_response, room=ROOM_NAME)
        elif command == '音乐':
            # 处理音乐播放命令
            music_id = ' '.join(parts[1:]) if len(parts) > 1 else ''
            
            if not music_id:
                # 如果没有提供音乐ID
                response = {
                    'type': 'error',
                    'username': '系统',
                    'message': '请提供网易云歌曲ID，例如：@音乐 1966155051'
                }
                emit('receive_message', response, room=ROOM_NAME)
                return
            
            # 保存消息到数据库
            with app.app_context():
                db_manager.save_message(username, f'@音乐 {music_id}', 'music')
            
            # 广播音乐消息
            response = {
                'type': 'music',
                'username': username,
                'message': f'@音乐 {music_id}',
                'music_id': music_id
            }
            emit('receive_message', response, room=ROOM_NAME)
            
        elif command == '天气':
            # 处理天气查询命令
            city = ' '.join(parts[1:]) if len(parts) > 1 else ''
            
            if not city:
                # 如果没有提供城市名称
                response = {
                    'type': 'error',
                    'username': '系统',
                    'message': '请提供要查询的城市名称，例如：@天气 成都'
                }
                emit('receive_message', response, room=ROOM_NAME)
                return
            
            try:
                logger.info(f"正在查询天气: {city}")
                
                # 调用真实的天气API
                api_key = '6a0492100153b01e'
                # 对城市名称进行URL编码，处理中文城市名
                import urllib.parse
                encoded_city = urllib.parse.quote(city)
                api_url = f'https://v2.xxapi.cn/api/weatherDetails?city={encoded_city}&key={api_key}'
                
                # 使用Python标准库urllib替代requests，解决eventlet环境下的兼容性问题
                import urllib.request
                import urllib.error
                
                try:
                    # 创建请求对象
                    req = urllib.request.Request(api_url)
                    # 设置超时
                    with urllib.request.urlopen(req, timeout=10) as response:
                        logger.info(f"API响应状态码: {response.getcode()}")
                        
                        # 读取响应内容
                        response_text = response.read().decode('utf-8')
                        logger.info(f"API响应内容: {response_text}")
                        
                        # 解析JSON响应
                        weather_data = json.loads(response_text)
                except urllib.error.HTTPError as e:
                    raise requests.RequestException(f"API请求失败，状态码: {e.code}, 原因: {e.reason}")
                except urllib.error.URLError as e:
                    raise requests.RequestException(f"网络请求错误: {str(e)}")
                
                if weather_data.get('code') != 200:
                    # 如果API返回错误
                    response = {
                        'type': 'error',
                        'username': '系统',
                        'message': f'天气查询失败: {weather_data.get("msg", "未知错误")}'
                    }
                    emit('receive_message', response, room=ROOM_NAME)
                    return
                
                # 提取城市名称和天气数据
                data = weather_data.get('data', {})
                city_name = data.get('city', city)
                # 根据API返回的数据结构，正确获取forecast_list
                forecast_list = data.get('data', [])
                
                if not forecast_list:
                    # 如果没有找到天气数据
                    response = {
                        'type': 'error',
                        'username': '系统',
                        'message': f'未找到{city}的天气数据，请检查城市名称是否正确'
                    }
                    emit('receive_message', response, room=ROOM_NAME)
                    return
                
                # 生成HTML内容
                forecast_items = []
                
                for i, day_data in enumerate(forecast_list[:7]):  # 最多显示7天预报
                    date = day_data.get('date', '')
                    day_name = day_data.get('day', '')
                    high_temp = day_data.get('high_temp', '')
                    low_temp = day_data.get('low_temp', '')
                    weather_from = day_data.get('weather_from', '')  # 白天天气状况
                    weather_to = day_data.get('weather_to', '')      # 晚上天气状况
                    wind_from = day_data.get('wind_from', '')        # 风向
                    wind_level_from = day_data.get('wind_level_from', '')  # 风力等级
                    
                    # 合并天气状况显示
                    weather_status = f"{weather_from}转{weather_to}" if weather_to != weather_from else weather_from
                    
                    item_html = "<div class='weather-item'>"
                    item_html += f"<span class='date'>{date} {day_name}</span>"
                    item_html += "<span class='weather-info'>"
                    item_html += f"<span style='color: #2c3e50;'>{weather_status}</span> | "
                    item_html += f"<span style='color: #e74c3c;'>{high_temp}°</span> / "
                    item_html += f"<span style='color: #3498db;'>{low_temp}°</span> | "
                    item_html += f"<span style='color: #3498db;'>{wind_from} {wind_level_from}</span>"
                    item_html += "</span>"
                    item_html += "</div>"
                    forecast_items.append(item_html)
                
                forecast_html = ''.join(forecast_items)
                
                # 生成完整的HTML内容
                html_content = f"""
                <!DOCTYPE html>
                <html lang='zh-CN'>
                <head>
                    <meta charset='UTF-8'>
                    <meta name='viewport' content='width=device-width, initial-scale=1.0'>
                    <title>{city_name} 天气信息</title>
                    <style>
                        body {{
                            font-family: Arial, sans-serif;
                            margin: 0;
                            padding: 10px;
                            background-color: #f5f5f5;
                            color: #333;
                        }}
                        .weather-card {{
                            background-color: white;
                            border-radius: 8px;
                            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                            padding: 15px;
                        }}
                        .city-title {{
                            text-align: center;
                            font-size: 20px;
                            font-weight: bold;
                            margin-bottom: 15px;
                            color: #2c3e50;
                        }}
                        .weather-item {{
                            display: flex;
                            justify-content: space-between;
                            padding: 8px 0;
                            border-bottom: 1px solid #eee;
                        }}
                        .weather-item:last-child {{
                            border-bottom: none;
                        }}
                        .date {{
                            font-weight: bold;
                            color: #555;
                        }}
                        .weather-info {{
                            text-align: right;
                        }}
                        .temp {{
                            color: #e74c3c;
                            font-weight: bold;
                        }}
                        .desc {{
                            font-size: 12px;
                            color: #777;
                        }}
                        .real-time {{
                            background-color: #e3f2fd;
                            padding: 10px;
                            border-radius: 4px;
                            margin-top: 10px;
                        }}
                        .real-time-title {{
                            font-weight: bold;
                            margin-bottom: 5px;
                        }}
                    </style>
                </head>
                <body>
                    <div class='weather-card'>
                        <div class='city-title'>{city_name}</div>
                        
                        <!-- 未来天气预报 -->
                        <div style='margin-top: 20px;'>
                            <div style='font-weight: bold; margin-bottom: 10px; color: #2c3e50;'>未来天气预报</div>
                            {forecast_html}
                        </div>
                    </div>
                </body>
                </html>
                """
                
                # 调试：确认forecast_list的内容
                print(f"调试：forecast_list长度: {len(forecast_list)}")
                if forecast_list:
                    print(f"调试：第一天预报: {forecast_list[0]}")
                
                # 确定当天的天气类型，用于设置背景图片
                today_weather = forecast_list[0].get('weather_from', '') if forecast_list else ''
                print(f"调试：today_weather: '{today_weather}'")
                
                # 天气类型映射到背景图片
                weather_bg_map = {
                    '晴': 'sunny',
                    '晴天': 'sunny',
                    '多云': 'cloudy',
                    '阴': 'cloudy',
                    '小雨': 'rain',
                    '中雨': 'rain',
                    '大雨': 'rain',
                    '暴雨': 'rain',
                    '雪': 'snow',
                    '小雪': 'snow',
                    '中雪': 'snow',
                    '大雪': 'snow',
                    '暴雪': 'snow'
                }
                
                # 获取对应的背景图片名称
                weather_bg = weather_bg_map.get(today_weather, 'sunny')
                print(f"调试：weather_bg: '{weather_bg}'")
                
                # 发送天气信息，包含天气类型用于背景切换
                weather_response = {
                    'type': 'weather',
                    'username': username,
                    'message': f'@天气 {city}',
                    'city': city_name,
                    'weather_content': html_content,
                    'weather_type': weather_bg
                }
                emit('receive_message', weather_response, room=ROOM_NAME)
                
                # 保存消息到数据库
                with app.app_context():
                    db_manager.save_message(username, message, 'weather')
                    
            except requests.exceptions.Timeout:
                error_msg = '天气查询超时，请稍后再试'
                logger.error(error_msg)
                error_response = {
                    'type': 'error',
                    'username': '系统',
                    'message': error_msg
                }
                emit('receive_message', error_response, room=ROOM_NAME)
            except requests.exceptions.RequestException as e:
                error_msg = f'天气查询网络错误: {str(e)}'
                logger.error(error_msg)
                error_response = {
                    'type': 'error',
                    'username': '系统',
                    'message': '天气查询网络错误，请稍后再试'
                }
                emit('receive_message', error_response, room=ROOM_NAME)
            except json.JSONDecodeError as e:
                error_msg = f'天气数据解析错误: {str(e)}'
                logger.error(error_msg)
                error_response = {
                    'type': 'error',
                    'username': '系统',
                    'message': '天气数据解析错误，请稍后再试'
                }
                emit('receive_message', error_response, room=ROOM_NAME)
            # 移除专门的RecursionError处理，避免复杂的本地变量检查导致递归
            except Exception as e:
                error_msg = f'天气查询服务错误: {type(e).__name__}: {str(e)}'
                logger.error(error_msg, exc_info=True)
                error_response = {
                    'type': 'error',
                    'username': '系统',
                    'message': '天气查询服务暂时不可用，请稍后再试'
                }
                emit('receive_message', error_response, room=ROOM_NAME)
        elif command == '新闻':
            # 处理新闻查询命令
            keyword = ' '.join(parts[1:]) if len(parts) > 1 else ''
            
            # 发送正在获取新闻的通知
            emit('news_fetching', {}, room=ROOM_NAME)
            
            try:
                logger.info(f"正在查询新闻: {keyword}")
                
                # 调用新闻API
                api_key = '0c0437a54f8d1ac63e4e29d3dd4f1126'
                api_url = 'https://api.qqsuu.cn/api/dm-it'
                
                # 构建请求参数
                params = {'num': 5, 'apiKey': api_key}
                if keyword:
                    params['word'] = keyword
                
                # 使用urllib替代requests，解决eventlet环境下的兼容性问题
                import urllib.parse
                import urllib.request
                import urllib.error
                
                # 构建完整的URL
                query_string = urllib.parse.urlencode(params)
                full_url = f"{api_url}?{query_string}"
                
                # 创建请求对象
                req = urllib.request.Request(full_url)
                
                # 设置超时
                with urllib.request.urlopen(req, timeout=10) as response:
                    logger.info(f"新闻API响应状态码: {response.getcode()}")
                    
                    # 读取响应内容
                    response_text = response.read().decode('utf-8')
                    logger.info(f"新闻API响应内容: {response_text}")
                    
                    # 解析JSON响应
                    news_data = json.loads(response_text)
                
                if news_data.get('code') != 200:
                    # 如果API返回错误
                    response = {
                        'type': 'error',
                        'username': '系统',
                        'message': f'新闻查询失败: {news_data.get("msg", "未知错误")}'
                    }
                    emit('receive_message', response, room=ROOM_NAME)
                    return
                
                # 提取新闻列表
                data = news_data.get('data', {})
                news_list = data.get('newslist', [])
                
                if not news_list:
                    # 如果没有找到新闻数据
                    response = {
                        'type': 'error',
                        'username': '系统',
                        'message': '未找到相关新闻数据'
                    }
                    emit('receive_message', response, room=ROOM_NAME)
                    return
                
                # 构建新闻响应数据
                news_response = {
                    'type': 'list',
                    'news': []
                }
                
                for news_item in news_list[:5]:  # 最多显示5条新闻
                    news = {
                        'title': news_item.get('title', ''),
                        'description': news_item.get('description', ''),
                        'url': news_item.get('url', ''),
                        'image': news_item.get('picUrl', ''),
                        'source': news_item.get('source', ''),
                        'time': news_item.get('ctime', '')
                    }
                    news_response['news'].append(news)
                
                # 发送新闻信息
                emit('news_results', news_response, room=ROOM_NAME)
                
                # 保存到数据库
                with app.app_context():
                    db_manager.save_message(username, message, 'news')
                    
            except urllib.error.HTTPError as e:
                error_msg = f'新闻API请求失败，状态码: {e.code}, 原因: {e.reason}'
                logger.error(error_msg)
                error_response = {
                    'type': 'error',
                    'username': '系统',
                    'message': '新闻查询网络错误，请稍后再试'
                }
                emit('receive_message', error_response, room=ROOM_NAME)
            except urllib.error.URLError as e:
                error_msg = f'新闻网络请求错误: {str(e)}'
                logger.error(error_msg)
                error_response = {
                    'type': 'error',
                    'username': '系统',
                    'message': '新闻查询网络错误，请稍后再试'
                }
                emit('receive_message', error_response, room=ROOM_NAME)
            except json.JSONDecodeError as e:
                error_msg = f'新闻数据解析错误: {str(e)}'
                logger.error(error_msg)
                error_response = {
                    'type': 'error',
                    'username': '系统',
                    'message': '新闻数据解析错误，请稍后再试'
                }
                emit('receive_message', error_response, room=ROOM_NAME)
            except Exception as e:
                error_msg = f'新闻查询服务错误: {type(e).__name__}: {str(e)}'
                logger.error(error_msg, exc_info=True)
                error_response = {
                    'type': 'error',
                    'username': '系统',
                    'message': '新闻查询服务暂时不可用，请稍后再试'
                }
                emit('receive_message', error_response, room=ROOM_NAME)
        else:
            # 处理普通@提醒
            mentioned_user = command
            response = {
                'type': 'mention',
                'username': username,
                'message': message,
                'mentioned_user': mentioned_user
            }
            # 保存消息到数据库
            with app.app_context():
                db_manager.save_message(username, message, 'mention')
            emit('receive_message', response, room=ROOM_NAME)
    else:
                    # 普通消息
                    response = {
                        'type': 'normal',
                        'username': username,
                        'message': message
                    }
                    # 保存消息到数据库
                    with app.app_context():
                        db_manager.save_message(username, message, 'normal')
                    emit('receive_message', response, room=ROOM_NAME)

if __name__ == '__main__':
    # 获取本地IP地址
    import socket
    def get_local_ip():
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(('10.255.255.255', 1))
            IP = s.getsockname()[0]
        except Exception:
            IP = '127.0.0.1'
        finally:
            s.close()
        return IP
    
    local_ip = get_local_ip()
    print(f"聊天室服务器启动在 http://{local_ip}:5000 和 http://127.0.0.1:5000")
    # 使用eventlet运行SocketIO服务器
    socketio.run(app, host='0.0.0.0', port=5000, debug=True)
>>>>>>> a09ef260db32f7fc7869eca6270aa61dd56c26b4
