import requests
from bs4 import BeautifulSoup
import re
import sys
import os

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 从app.py导入SmartContentParser
from app import SmartContentParser

def test_smart_parser():
    """测试SmartContentParser在不同网站上的表现"""
    
    # 测试用的URL列表（包括不同类型的网站）
    test_urls = [
        "https://example.com",  # 简单测试网站
        "https://www.w3schools.com/html/html_intro.asp",  # 教程网站
        "https://news.ycombinator.com/item?id=3456789",  # 新闻网站
    ]
    
    print("=== 测试SmartContentParser ===\n")
    
    for url in test_urls:
        print(f"测试URL: {url}")
        print("-" * 60)
        
        try:
            # 发送请求获取页面内容
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
            }
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()
            
            # 使用SmartContentParser解析内容
            parser = SmartContentParser(response.text, url)
            
            # 打印结果
            print(f"标题: {parser.title}")
            print(f"内容长度: {len(parser.content)} 字符")
            print(f"内容预览: {parser.content[:200]}...")
            
            # 验证内容是否有效
            if parser.content and parser.content != '无内容' and len(parser.content) > 50:
                print("✓ 内容提取成功")
            else:
                print("✗ 内容提取失败")
                
        except Exception as e:
            print(f"✗ 测试失败: {str(e)}")
        
        print("\n" + "="*60 + "\n")

def test_simple_html():
    """测试SmartContentParser对简单HTML的解析"""
    print("=== 测试简单HTML解析 ===\n")
    
    # 简单的HTML示例
    simple_html = """
    <html>
    <head>
        <title>测试页面</title>
        <meta name="description" content="这是一个测试页面的描述">
    </head>
    <body>
        <header>
            <h1>网站标题</h1>
            <nav>导航菜单</nav>
        </header>
        
        <div class="content">
            <h2>文章标题</h2>
            <p>这是文章的第一段内容。</p>
            <p>这是文章的第二段内容。</p>
            <p>这是文章的第三段内容，包含了更多的信息。</p>
        </div>
        
        <aside class="sidebar">
            <h3>侧边栏</h3>
            <p>这是侧边栏内容，不应该被提取。</p>
        </aside>
        
        <footer>
            <p>版权信息 © 2024</p>
        </footer>
    </body>
    </html>
    """
    
    try:
        parser = SmartContentParser(simple_html, "http://example.com")
        
        print(f"标题: {parser.title}")
        print(f"内容长度: {len(parser.content)} 字符")
        print(f"内容: {parser.content}")
        
        if parser.content and "这是文章的第一段内容" in parser.content:
            print("✓ 简单HTML解析成功")
        else:
            print("✗ 简单HTML解析失败")
            
    except Exception as e:
        print(f"✗ 测试失败: {str(e)}")
    
    print("\n" + "="*60 + "\n")

def test_title_purification():
    """测试标题净化逻辑"""
    print("=== 测试标题净化逻辑 ===\n")
    
    # 测试各种标题格式
    test_cases = [
        # (HTML, 预期标题, 测试名称)
        (
            '<html><head><title>文章标题 - 网站名称</title></head><body></body></html>',
            '文章标题',
            '英文分隔符 - 简单标题'
        ),
        (
            '<html><head><title>文章标题 | 网站名称</title></head><body></body></html>',
            '文章标题',
            '英文分隔符 | 简单标题'
        ),
        (
            '<html><head><title>文章标题 - 新闻资讯网</title></head><body></body></html>',
            '文章标题',
            '中文网站名称检测'
        ),
        (
            '<html><head><title>文章标题 | 科技博客</title></head><body></body></html>',
            '文章标题',
            '中文博客名称检测'
        ),
        (
            '<html><head><title>文章标题 · 技术论坛</title></head><body></body></html>',
            '文章标题',
            '中文论坛名称检测'
        ),
        (
            '<html><head><title>文章标题 - example.com</title></head><body></body></html>',
            '文章标题',
            '域名检测'
        )
    ]
    
    for html, expected_title, test_name in test_cases:
        try:
            parser = SmartContentParser(html, "http://example.com")
            actual_title = parser.title
            
            print(f"测试: {test_name}")
            print(f"预期: {expected_title}")
            print(f"实际: {actual_title}")
            
            if actual_title == expected_title:
                print("✓ 测试通过")
            else:
                print("✗ 测试失败")
                
        except Exception as e:
            print(f"✗ 测试失败: {str(e)}")
        
        print()
    
    print("="*60 + "\n")

def test_special_content_handling():
    """测试特殊内容（表格、列表）处理"""
    print("=== 测试特殊内容处理 ===\n")
    
    # 包含表格和列表的HTML示例
    html_with_tables_and_lists = """
    <html>
    <head><title>包含表格和列表的页面</title></head>
    <body>
        <div class="content">
            <h1>文章标题</h1>
            <p>这是一段包含表格和列表的文章内容。</p>
            
            <!-- 表格测试 -->
            <table>
                <tr><th>姓名</th><th>年龄</th><th>职业</th></tr>
                <tr><td>张三</td><td>25</td><td>工程师</td></tr>
                <tr><td>李四</td><td>30</td><td>设计师</td></tr>
            </table>
            
            <p>表格后面的内容。</p>
            
            <!-- 无序列表测试 -->
            <ul>
                <li>项目一</li>
                <li>项目二</li>
                <li>项目三</li>
            </ul>
            
            <!-- 有序列表测试 -->
            <ol>
                <li>第一步</li>
                <li>第二步</li>
                <li>第三步</li>
            </ol>
            
            <p>文章的最后一段内容。</p>
        </div>
    </body>
    </html>
    """
    
    try:
        parser = SmartContentParser(html_with_tables_and_lists, "http://example.com")
        
        print(f"标题: {parser.title}")
        print(f"内容长度: {len(parser.content)} 字符")
        print(f"内容: {parser.content}")
        
        # 验证表格内容
        has_table = "表格开始:" in parser.content and "张三" in parser.content and "工程师" in parser.content
        # 验证列表内容
        has_ul = "• 项目一" in parser.content and "• 项目二" in parser.content
        has_ol = "1. 第一步" in parser.content and "2. 第二步" in parser.content
        
        if has_table and has_ul and has_ol:
            print("✓ 特殊内容处理成功")
        else:
            print("✗ 特殊内容处理失败")
            print(f"表格处理: {'✓' if has_table else '✗'}")
            print(f"无序列表处理: {'✓' if has_ul else '✗'}")
            print(f"有序列表处理: {'✓' if has_ol else '✗'}")
            
    except Exception as e:
        print(f"✗ 测试失败: {str(e)}")
    
    print("\n" + "="*60 + "\n")

def test_content_extraction_enhancements():
    """测试增强的内容提取功能"""
    print("=== 测试增强的内容提取功能 ===\n")
    
    # 测试不同内容容器
    test_cases = [
        # (HTML, 预期关键词, 测试名称)
        (
            '<html><body><div class="article-content"><p>这是文章主体内容。</p></div></body></html>',
            '文章主体内容',
            '英文content容器'
        ),
        (
            '<html><body><div class="post-body"><p>这是博客文章内容。</p></div></body></html>',
            '博客文章内容',
            '英文post容器'
        ),
        (
            '<html><body><div class="正文"><p>这是中文正文内容。</p></div></body></html>',
            '中文正文内容',
            '中文正文容器'
        ),
        (
            '<html><body><div class="文章内容"><p>这是中文文章内容。</p></div></body></html>',
            '中文文章内容',
            '中文文章容器'
        ),
        (
            '<html><body><div class="main-content"><p>这是主要内容。</p></div></body></html>',
            '主要内容',
            '主要内容容器'
        )
    ]
    
    for html, expected_keyword, test_name in test_cases:
        try:
            parser = SmartContentParser(html, "http://example.com")
            content = parser.content
            
            print(f"测试: {test_name}")
            print(f"预期包含: {expected_keyword}")
            print(f"内容: {content}")
            
            if expected_keyword in content:
                print("✓ 测试通过")
            else:
                print("✗ 测试失败")
                
        except Exception as e:
            print(f"✗ 测试失败: {str(e)}")
        
        print()
    
    print("="*60 + "\n")

def test_content_cleaning():
    """测试增强的内容清理功能"""
    print("=== 测试增强的内容清理功能 ===\n")
    
    # 包含各种垃圾内容的HTML
    html_with_garbage = """
    <html>
    <head><title>测试页面</title></head>
    <body>
        <div class="content">
            <h1>文章标题</h1>
            <p>这是文章的主要内容。</p>
            
            <div class="ad">
                <p>广告内容：这是一条广告信息，应该被过滤掉。</p>
            </div>
            
            <p>这是文章的第二段内容。</p>
            
            <div class="share">
                <p>分享到：微信、微博、QQ</p>
            </div>
            
            <p>这是文章的第三段内容。</p>
            
            <div class="related">
                <p>相关推荐：</p>
                <ul>
                    <li>相关文章1</li>
                    <li>相关文章2</li>
                </ul>
            </div>
            
            <div class="copyright">
                <p>版权所有 © 2024 网站名称</p>
            </div>
        </div>
    </body>
    </html>
    """
    
    try:
        parser = SmartContentParser(html_with_garbage, "http://example.com")
        content = parser.content
        
        print(f"清理后的内容: {content}")
        
        # 验证垃圾内容被过滤
        garbage_removed = not any(keyword in content for keyword in ["广告内容", "分享到", "相关推荐", "版权所有"])
        # 验证主要内容保留
        main_content_preserved = all(keyword in content for keyword in ["文章标题", "主要内容", "第二段内容", "第三段内容"])
        
        if garbage_removed and main_content_preserved:
            print("✓ 内容清理成功")
        else:
            print("✗ 内容清理失败")
            print(f"垃圾内容过滤: {'✓' if garbage_removed else '✗'}")
            print(f"主要内容保留: {'✓' if main_content_preserved else '✗'}")
            
    except Exception as e:
        print(f"✗ 测试失败: {str(e)}")
    
    print("\n" + "="*60 + "\n")

if __name__ == "__main__":
    test_smart_parser()
    test_simple_html()