import requests
import sys
from urllib.parse import quote
from bs4 import BeautifulSoup


def baidu_search(query):
    """
    百度搜索爬虫函数
    :param query: 搜索关键词
    :return: 结构化的搜索结果列表
    """
    # 百度搜索URL
    base_url = "https://www.baidu.com/s"
    # 设置详细的请求头，模拟真实浏览器
    headers = {
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7',
        'Accept-Encoding': 'gzip, deflate',  # 只接受gzip和deflate压缩
        'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8,en-GB;q=0.7,en-US;q=0.6',
        'Cache-Control': 'max-age=0',
        'Connection': 'keep-alive',
        'Host': 'www.baidu.com',
        'Referer': 'https://www.baidu.com/',
        'Sec-Ch-Ua': '"Not_A Brand";v="8", "Chromium";v="120", "Microsoft Edge";v="120"',
        'Sec-Ch-Ua-Mobile': '?0',
        'Sec-Ch-Ua-Platform': '"Windows"',
        'Sec-Fetch-Dest': 'document',
        'Sec-Fetch-Mode': 'navigate',
        'Sec-Fetch-Site': 'same-origin',
        'Sec-Fetch-User': '?1',
        'Upgrade-Insecure-Requests': '1',
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36 Edg/120.0.0.0'
    }
    
    # 创建会话以保持cookie
    session = requests.Session()
    
    try:
        # 先访问百度首页获取cookie
        session.get('https://www.baidu.com', headers=headers)
        
        # 构建请求URL
        url = f"{base_url}?wd={quote(query)}"
        
        # 发送GET请求，允许重定向，关闭自动解压
        response = session.get(url, headers=headers, allow_redirects=True, stream=True)
        # 检查响应状态码
        response.raise_for_status()
        
        print(f"请求成功，状态码: {response.status_code}")
        print(f"响应URL: {response.url}")
        print(f"响应编码: {response.encoding}")
        print(f"内容类型: {response.headers.get('content-type')}")
        print(f"内容长度: {response.headers.get('content-length')}")
        print(f"压缩方式: {response.headers.get('content-encoding')}")
        
        # 手动处理压缩
        content = response.raw.read()
        encoding = response.headers.get('content-encoding')
        
        if encoding == 'gzip':
            import gzip
            content = gzip.decompress(content)
        elif encoding == 'deflate':
            import zlib
            content = zlib.decompress(content)
        
        # 尝试多种编码方式解码
        text = None
        encodings = ['utf-8', 'gbk', 'gb2312', 'iso-8859-1']
        for encoding in encodings:
            try:
                text = content.decode(encoding)
                print(f"使用{encoding}解码成功")
                break
            except UnicodeDecodeError as e:
                print(f"使用{encoding}解码失败: {e}")
        
        if not text:
            print("所有编码都失败，使用requests默认解码")
            text = response.text
        
        # 保存响应内容到文件（用于调试）
        with open('output.txt', 'w', encoding='utf-8') as f:
            f.write(text[:2000])  # 只保存前2000字符
        
        # 解析HTML并提取搜索结果
        results = parse_baidu_results(text)
        print(f"解析到 {len(results)} 条结果")
        return results
        
    except requests.exceptions.RequestException as e:
        print(f"请求失败: {e}")
        return None


def parse_baidu_results(html):
    """
    解析百度搜索结果
    :param html: 百度搜索结果页面的HTML内容
    :return: 结构化的搜索结果列表
    """
    results = []
    soup = BeautifulSoup(html, 'html.parser')
    
    # 查找搜索结果项的多种可能容器
    # 百度搜索结果的主要容器
    result_containers = soup.find_all(['div', 'ol'], class_=['result', 'c-container', 'result-op', 'opr-toplist1-table_content'])
    
    # 如果没找到，尝试更通用的选择器
    if not result_containers:
        result_containers = soup.select('div[id^="1"]')  # 可能的结果容器
        
    print(f"找到 {len(result_containers)} 个结果容器")
    
    for i, container in enumerate(result_containers):
        print(f"处理第 {i+1} 个容器")
        
        # 跳过广告和特殊结果
        if container.get('class') and ('ec_wise_ad' in container.get('class') or 'ad_corp' in container.get('class')):
            print("跳过广告")
            continue
            
        item = {
            'title': '',
            'url': '',
            'summary': '',
            'source': '',
            'type': 'normal'  # 普通搜索结果
        }
        
        # 提取标题和链接 - 尝试多种方式
        # 方式1: 查找h3标签内的a标签
        h3_tag = container.find('h3')
        if h3_tag:
            a_tag = h3_tag.find('a')
            if a_tag:
                item['title'] = a_tag.get_text(strip=True)
                item['url'] = a_tag.get('href', '')
                print(f"方式1找到标题: {item['title']}")
        
        # 方式2: 直接查找class包含title的a标签
        if not item['title']:
            a_tag = container.find('a', class_=lambda x: x and ('title' in x or 't' in x))
            if a_tag:
                item['title'] = a_tag.get_text(strip=True)
                item['url'] = a_tag.get('href', '')
                print(f"方式2找到标题: {item['title']}")
        
        # 方式3: 查找所有a标签，取第一个包含文本的
        if not item['title']:
            all_a_tags = container.find_all('a')
            for a in all_a_tags:
                if a.get_text(strip=True):
                    item['title'] = a.get_text(strip=True)
                    item['url'] = a.get('href', '')
                    print(f"方式3找到标题: {item['title']}")
                    break
        
        # 提取摘要
        # 方式1: 查找class包含abstract或content的div/span
        summary_elem = container.find(['div', 'span'], class_=lambda x: x and ('abstract' in x or 'content' in x or 'desc' in x))
        if summary_elem:
            item['summary'] = summary_elem.get_text(strip=True)
        
        # 方式2: 查找id包含content的元素
        if not item['summary']:
            summary_elem = container.find(id=lambda x: x and 'content' in x)
            if summary_elem:
                item['summary'] = summary_elem.get_text(strip=True)
        
        # 提取来源
        source_elem = container.find(['a', 'span'], class_=lambda x: x and ('url' in x or 'source' in x or 'm' in x))
        if source_elem:
            item['source'] = source_elem.get_text(strip=True)
        
        # 处理特殊结果类型
        if container.get('class'):
            if 'opr-toplist1-table_content' in container.get('class'):
                item['type'] = 'toplist'
            elif 'result-op' in container.get('class'):
                item['type'] = 'special'
        
        # 只添加有内容的结果
        if item['title']:
            # 如果没有URL，尝试从摘要中提取
            if not item['url']:
                import re
                url_pattern = re.compile(r'https?://[\w\-.]+(?:\.[\w\-.]+)+(?:[\w\-\._~:/?#[\]@!\$&\'\(\)\*\+,;=.]+)?')
                url_matches = url_pattern.findall(item['summary'])
                if url_matches:
                    item['url'] = url_matches[0]
            
            results.append(item)
            print(f"添加结果: {item['title']}")
    
    print(f"总共解析到 {len(results)} 条有效结果")
    return results


if __name__ == "__main__":
    # 支持命令行参数
    if len(sys.argv) > 1:
        keyword = " ".join(sys.argv[1:])
    else:
        # 默认搜索关键词"成都"
        keyword = "成都"
        print(f"未提供搜索关键词，使用默认关键词: {keyword}")
    
    result = baidu_search(keyword)
    if result:
        print(f"\n搜索关键词 '{keyword}' 的结果页面内容（前2000字符）:")
        # 处理编码问题
        try:
            print(result[:2000])
        except UnicodeEncodeError:
            # 编码为GBK并忽略无法编码的字符
            print(result[:2000].encode('gbk', errors='ignore').decode('gbk'))
        print(f"\n完整页面长度: {len(result)} 字符")
    else:
        print("搜索失败")
