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