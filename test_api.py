import requests
import json

# 基础URL
base_url = 'http://localhost:5000'

# 创建会话对象
session = requests.Session()

# 1. 登录
def test_login():
    login_url = f'{base_url}/login'
    login_data = {
        'username': 'admin',
        'password': 'admin888'
    }
    
    response = session.post(login_url, data=login_data, allow_redirects=False)
    print('Login status code:', response.status_code)
    print('Login headers:', dict(response.headers))
    return response.status_code == 302  # 登录成功会重定向

# 2. 测试数据仓库API
def test_data_repository():
    url = f'{base_url}/api/data_repository'
    response = session.get(url)
    print('Data repository response:', response.json())
    return response.json().get('success', False)

# 3. 测试嗅探功能
def test_sniff():
    url = f'{base_url}/api/sniff'
    sniff_data = {
        'url': 'https://example.com',
        'rule_name': '测试规则'
    }
    
    response = session.post(url, json=sniff_data)
    print('Sniff response:', response.json())
    return response.json().get('success', False)

# 运行测试
if __name__ == '__main__':
    print('开始测试API...')
    
    # 先登录
    if test_login():
        print('\n登录成功，开始测试其他API...')
        
        # 测试数据仓库
        print('\n测试数据仓库API:')
        test_data_repository()
        
        # 测试嗅探功能
        print('\n测试嗅探功能:')
        test_sniff()
    else:
        print('登录失败，无法测试其他API')