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

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 导入百度爬虫模块
from baidu_spider import baidu_search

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

# 百度爬虫API
@app.route('/api/crawl', methods=['POST'])
def crawl():
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    keyword = request.json.get('keyword', '')
    if not keyword:
        return jsonify({'error': '请提供搜索关键词'}), 400
    
    try:
        # 调用百度爬虫
        results = baidu_search(keyword)
        if results:
            return jsonify({'success': True, 'data': results, 'keyword': keyword})
        else:
            return jsonify({'error': '爬虫获取数据失败'}), 500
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
            SELECT id, name, provider, model_name, description, status, max_tokens, temperature, created_at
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
            
            # 记录开始时间
            start_time = time.time()
            
            # 验证API端点格式
            api_endpoint = model['
def get_usage_summary():
    """获取AI模型使用总览"""
    if 'user_id' not in session:
        return jsonify({'error': '未登录'}), 401
    
    try:
        conn = get_db_connection()
        
        # 获取总体统计
        total_stats = conn.execute('''
            SELECT 
                COUNT(*) as total_requests,
                SUM(total_tokens) as total_tokens,
                SUM(cost) as total_cost,
                COUNT(DISTINCT model_id) as active_models
            FROM ai_model_usage
        ''').fetchone()
        
        # 获取每日统计
        daily_stats = conn.execute('''
            SELECT 
                DATE(created_at) as date,
                COUNT(*) as requests,
                SUM(total_tokens) as tokens,
                SUM(cost) as cost
            FROM ai_model_usage 
            WHERE created_at >= DATE('now', '-30 days')
            GROUP BY DATE(created_at)
            ORDER BY date DESC
        ''').fetchall()
        
        # 获取模型统计
        model_stats = conn.execute('''
            SELECT 
                m.id,
                m.name,
                m.provider,
                COUNT(u.id) as requests,
                SUM(u.total_tokens) as total_tokens,
                SUM(u.cost) as total_cost
            FROM ai_models m
            LEFT JOIN ai_model_usage u ON m.id = u.model_id
            GROUP BY m.id, m.name, m.provider
            ORDER BY total_tokens DESC
        ''').fetchall()
        
        conn.close()
        
        total = dict(total_stats) if total_stats else {}
        daily = [dict(stat) for stat in daily_stats] if daily_stats else []
        models = [dict(stat) for stat in model_stats] if model_stats else []
        
        return jsonify({
            'success': True,
            'total_stats': total,
            'daily_stats': daily,
            'model_stats': models
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)