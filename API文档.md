# 聊天室API接口文档

## 简介

本文档详细介绍了聊天室系统提供的RESTful API接口，外部程序可以通过这些接口调用聊天室的全部功能。所有API接口都遵循RESTful设计原则，并返回JSON格式的数据。

## 基础信息

- API基础路径: `http://服务器地址:8770/api/v1/`
- 认证方式: Bearer Token（登录后获取）
- 数据格式: JSON

## 认证接口

### 1. 用户注册

**接口地址:** `/register`
**请求方法:** `POST`
**请求体:**
```json
{
    "username": "用户名",
    "password": "密码（至少6位）"
}
```
**响应示例:**
```json
// 成功
{
    "success": true,
    "message": "注册成功",
    "username": "用户名"
}

// 失败
{
    "success": false,
    "message": "用户名已存在"
}
```

### 2. 用户登录

**接口地址:** `/login`
**请求方法:** `POST`
**请求体:**
```json
{
    "username": "用户名",
    "password": "密码"
}
```
**响应示例:**
```json
// 成功
{
    "success": true,
    "message": "登录成功",
    "username": "用户名",
    "token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9..."  // 认证令牌
}

// 失败
{
    "success": false,
    "message": "用户名或密码错误"
}
```

### 3. 用户登出

**接口地址:** `/logout`
**请求方法:** `POST`
**请求头:**
```
Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...
```
**响应示例:**
```json
// 成功
{
    "success": true,
    "message": "登出成功"
}
```

## 消息相关接口

### 4. 发送消息

**接口地址:** `/messages`
**请求方法:** `POST`
**请求头:**
```
Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...
```
**请求体:**
```json
{
    "content": "消息内容",
    "recipient": "接收者用户名"  // 可选，不指定则为群聊
}
```
**响应示例:**
```json
// 成功
{
    "success": true,
    "message": "消息发送成功",
    "data": {
        "username": "发送者用户名",
        "message": "消息内容",
        "timestamp": "2023-01-01 12:00:00",
        "type": "normal",
        "data": null
    }
}
```

## 在线用户接口

### 5. 获取在线用户列表

**接口地址:** `/online-users`
**请求方法:** `GET`
**请求头:**
```
Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...
```
**响应示例:**
```json
{
    "success": true,
    "online_users": ["user1", "user2", "user3"],
    "count": 3
}
```

## 特殊功能接口

### 6. 天气查询

**接口地址:** `/weather`
**请求方法:** `GET`
**请求头:**
```
Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...
```
**请求参数:**
- `city`: 城市名称（可选，默认为北京）

**响应示例:**
```json
{
    "success": true,
    "city": "北京",
    "temperature": "25°C",
    "weather": "晴",
    "wind": "微风",
    "humidity": "45%",
    "message": "北京当前天气晴朗，温度25°C"
}
```

### 7. 音乐查询

**接口地址:** `/music`
**请求方法:** `GET`
**请求头:**
```
Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...
```
**请求参数:**
- `id`: 音乐ID（可选，默认为12345678）

**响应示例:**
```json
{
    "success": true,
    "music_id": "12345678",
    "mp3_url": "https://api.oick.cn/api/wyy?id=12345678&apikey=xxx",
    "data": {
        // 音乐详细信息
    }
}
```

### 8. 新闻查询

**接口地址:** `/news`
**请求方法:** `GET`
**请求头:**
```
Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...
```
**请求参数:**
- `keyword`: 搜索关键词（可选）
- `count`: 返回数量（可选，默认为5）

**响应示例:**
```json
{
    "success": true,
    "data": {
        "newslist": [
            {
                "title": "新闻标题",
                "description": "新闻描述",
                "url": "新闻链接",
                "source": "来源"
            },
            // 更多新闻...
        ]
    }
}
```

### 9. AI聊天接口

**接口地址:** `/ai-chat`
**请求方法:** `POST`
**请求头:**
```
Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...
```
**请求体:**
```json
{
    "message": "与AI的对话内容"
}
```
**响应示例:**
```json
{
    "success": true,
    "user_message": "与AI的对话内容",
    "ai_response": "AI的回复内容"
}
```

## 接口使用示例

### Python请求示例

```python
import requests
import json

# 1. 登录获取令牌
def login(username, password):
    url = 'http://127.0.0.1:8770/api/v1/login'
    data = {'username': username, 'password': password}
    response = requests.post(url, json=data)
    result = response.json()
    if result['success']:
        return result['token']
    else:
        print(f"登录失败: {result['message']}")
        return None

# 2. 发送消息
def send_message(token, content, recipient=None):
    url = 'http://127.0.0.1:8770/api/v1/messages'
    headers = {'Authorization': f'Bearer {token}'}
    data = {'content': content}
    if recipient:
        data['recipient'] = recipient
    response = requests.post(url, headers=headers, json=data)
    return response.json()

# 3. 查询在线用户
def get_online_users(token):
    url = 'http://127.0.0.1:8770/api/v1/online-users'
    headers = {'Authorization': f'Bearer {token}'}
    response = requests.get(url, headers=headers)
    return response.json()

# 4. 查询天气
def get_weather(token, city='北京'):
    url = f'http://127.0.0.1:8770/api/v1/weather?city={city}'
    headers = {'Authorization': f'Bearer {token}'}
    response = requests.get(url, headers=headers)
    return response.json()

# 使用示例
token = login('test_user', '123456')
if token:
    print("登录成功，获取令牌")
    # 发送群聊消息
    send_message(token, "Hello from API!")
    # 查询在线用户
    users = get_online_users(token)
    print(f"在线用户: {users['online_users']}")
    # 查询天气
    weather = get_weather(token, '上海')
    print(f"上海天气: {weather['message']}")
```

## 错误处理

所有API接口都遵循统一的错误响应格式：

```json
{
    "success": false,
    "message": "错误描述",
    "error": "详细错误信息（可选）"
}
```

常见错误码：
- 401 Unauthorized: 认证失败或令牌过期
- 400 Bad Request: 请求参数错误
- 500 Internal Server Error: 服务器内部错误

## 注意事项

1. 所有需要认证的接口都需要在请求头中包含有效的Bearer Token
2. Token有效期为24小时，过期后需要重新登录获取
3. 特殊命令（如@天气、@音乐、@新闻）可以直接在消息内容中使用，系统会自动识别并处理
4. 私聊消息只有在接收者在线时才能发送成功
5. 服务器地址和端口可能需要根据实际部署情况进行修改
