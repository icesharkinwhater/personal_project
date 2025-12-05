# 聊天室项目

这是一个基于Flask和WebSocket的实时聊天室应用。

## 功能特性

- 实时聊天功能
- 在线用户列表
- 音乐播放功能
- 天气查询功能
- 深色/浅色模式切换

## 技术栈

- 后端：Flask, Socket.IO
- 前端：HTML, CSS, JavaScript, Font Awesome
- 数据库：SQLite

## 安装和运行

1. 安装依赖：
```bash
pip install -r requirements.txt
```

2. 运行应用：
```bash
python app.py
```

3. 访问应用：
```
http://localhost:5000
```

## 使用说明

- 注册并登录账号
- 在聊天框中输入消息并发送
- 使用@音乐命令播放音乐（例如：@音乐 30496836）
- 使用@天气命令查询天气（例如：@天气 北京）
- 点击在线用户列表按钮查看在线用户

## 项目结构

```
聊天室/
├── ai_chat.py          # AI聊天功能
├── app.py              # 主应用程序
├── config.py           # 配置文件
├── database.py         # 数据库操作
├── static/             # 静态文件
│   ├── css/            # CSS样式
│   └── js/             # JavaScript文件
└── templates/          # HTML模板
    ├── chat.html       # 聊天室页面
    └── login.html      # 登录页面
```
