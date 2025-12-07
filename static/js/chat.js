document.addEventListener('DOMContentLoaded', function() {
    // 获取DOM元素
    const messageArea = document.getElementById('message-area');
    const messageInput = document.getElementById('message-input');
    const sendButton = document.getElementById('send-button');
    const logoutButton = document.getElementById('logout-button');
    const emojiBtn = document.getElementById('emoji-btn');
    const emojiPicker = document.getElementById('emoji-picker');
    const movieBtn = document.getElementById('movie-btn');
    const aiBtn = document.getElementById('ai-btn');
    
    // 获取当前用户名（从HTML中解析）
    const currentUsername = document.querySelector('.user-info span').textContent.replace('当前用户: ', '');
    
    // 初始化深色模式
    initDarkMode();
    
    // 初始化用户列表切换
    initUserListToggle();
    
    // 初始化命令面板
    initCommandPanel();
    
    // 执行移动设备样式添加
    addMobileStyles();
    
    // 建立Socket.io连接
    const socket = io();
    
    // 自动调整输入框高度
    messageInput.addEventListener('input', function() {
        this.style.height = 'auto';
        this.style.height = Math.min(this.scrollHeight, 120) + 'px';
        
        // 监听@符号，显示命令面板
        if (this.value.endsWith('@')) {
            const commandsPanel = document.getElementById('commands-panel');
            if (commandsPanel) commandsPanel.classList.add('visible');
        } else if (!this.value.includes('@') || this.value.indexOf('@') < this.value.length - 1) {
            const commandsPanel = document.getElementById('commands-panel');
            if (commandsPanel) commandsPanel.classList.remove('visible');
        }
    });
    
    // 发送消息
    function sendMessage() {
        const message = messageInput.value.trim();
        if (message) {
            // 检查是否是@电影消息
            if (message.startsWith('@电影')) {
                // 直接发送电影消息，URL解析由服务器端处理
                socket.emit('send_message', { 
                    message: message,
                    type: 'movie'
                });
            } else if (message.startsWith('@川小农')) {
                // 发送AI助手消息
                socket.emit('send_message', { 
                    message: message,
                    type: 'ai',
                    ai_mention: true
                });
            } else if (message.startsWith('@天气')) {
                // 发送天气查询消息
                socket.emit('send_message', { 
                    message: message,
                    type: 'weather'
                });
            } else if (message.startsWith('@音乐')) {
                // 发送音乐播放消息
                socket.emit('send_message', { 
                    message: message,
                    type: 'music'
                });
            } else {
                socket.emit('send_message', { message: message });
            }
            
            messageInput.value = '';
            messageInput.style.height = 'auto';
            
            // 隐藏表情选择器
            emojiPicker.style.display = 'none';
            
            // 隐藏命令面板
            const commandsPanel = document.getElementById('commands-panel');
            if (commandsPanel) commandsPanel.classList.remove('visible');
        }
    }
    
    // 点击发送按钮
    sendButton.addEventListener('click', sendMessage);
    
    // 按Enter发送消息（Shift+Enter换行）
    messageInput.addEventListener('keydown', function(event) {
        if (event.key === 'Enter' && !event.shiftKey) {
            event.preventDefault();
            sendMessage();
        }
    });
    
    // 表情选择器
    emojiBtn.addEventListener('click', function() {
        emojiPicker.style.display = emojiPicker.style.display === 'block' ? 'none' : 'block';
    });
    
    // 选择表情
    document.querySelectorAll('.emoji-grid span').forEach(emoji => {
        emoji.addEventListener('click', function() {
            messageInput.value += this.textContent;
            messageInput.focus();
        });
    });
    
    // 点击其他地方关闭表情选择器
    document.addEventListener('click', function(event) {
        if (!emojiBtn.contains(event.target) && !emojiPicker.contains(event.target)) {
            emojiPicker.style.display = 'none';
        }
    });
    
    // 电影按钮快捷操作
    movieBtn.addEventListener('click', function() {
        messageInput.value = '@电影 ';
        messageInput.focus();
    });
    
    // 川小农AI助手快捷操作
    aiBtn.addEventListener('click', function() {
        messageInput.value = '@川小农 ';
        messageInput.focus();
    });
    
    // 天气查询快捷操作
    const weatherBtn = document.getElementById('weather-btn');
    if (weatherBtn) {
        weatherBtn.addEventListener('click', function() {
            messageInput.value = '@天气 ';
            messageInput.focus();
        });
    }
    
    // 音乐播放快捷操作
    const musicBtn = document.getElementById('music-btn');
    if (musicBtn) {
        musicBtn.addEventListener('click', function() {
            messageInput.value = '@音乐 ';
            messageInput.focus();
        });
    }
    
    // 新闻查询快捷操作
    const newsBtn = document.createElement('button');
    newsBtn.className = 'tool-btn';
    newsBtn.id = 'news-btn';
    newsBtn.title = '新闻';
    newsBtn.textContent = '📰';
    const inputTools = document.querySelector('.input-tools');
    if (inputTools) {
        inputTools.appendChild(newsBtn);
        
        newsBtn.addEventListener('click', function() {
            messageInput.value = '@新闻 ';
            messageInput.focus();
        });
    }
    
    // 退出登录
    logoutButton.addEventListener('click', function() {
        if (confirm('确定要退出聊天室吗？')) {
            window.location.href = '/logout';
        }
    });
    
    // 初始化深色模式
    function initDarkMode() {
        const themeToggle = document.getElementById('theme-toggle');
        if (!themeToggle) return;
        
        const icon = themeToggle.querySelector('i');
        if (!icon) return;
        
        // 检查本地存储中的主题设置
        const savedTheme = localStorage.getItem('theme');
        if (savedTheme === 'dark' || (!savedTheme && window.matchMedia('(prefers-color-scheme: dark)').matches)) {
            document.body.classList.add('dark-mode');
            icon.classList.remove('fa-moon');
            icon.classList.add('fa-sun');
        }
        
        // 主题切换事件
        themeToggle.addEventListener('click', function() {
            document.body.classList.toggle('dark-mode');
            if (document.body.classList.contains('dark-mode')) {
                icon.classList.remove('fa-moon');
                icon.classList.add('fa-sun');
                localStorage.setItem('theme', 'dark');
            } else {
                icon.classList.remove('fa-sun');
                icon.classList.add('fa-moon');
                localStorage.setItem('theme', 'light');
            }
        });
    }
    
    // 初始化用户列表切换
    function initUserListToggle() {
        const userList = document.querySelector('.user-list');
        const toggleBtn = document.getElementById('toggle-user-list');
        const mobileToggleBtn = document.getElementById('toggle-users-btn');
        
        if (toggleBtn) {
            // 桌面端用户列表折叠功能
            toggleBtn.addEventListener('click', function() {
                userList.classList.toggle('collapsed');
                if (userList.classList.contains('collapsed')) {
                    toggleBtn.textContent = '》';
                } else {
                    toggleBtn.textContent = '《';
                }
            });
        }
        
        // 移动端用户列表显示/隐藏
        if (mobileToggleBtn && userList) {
            mobileToggleBtn.addEventListener('click', function() {
                userList.classList.toggle('active');
            });
            
            // 点击消息区域关闭用户列表（移动端）
            const messageArea = document.querySelector('.message-area');
            if (messageArea) {
                messageArea.addEventListener('click', function() {
                    if (window.innerWidth <= 768) {
                        userList.classList.remove('active');
                    }
                });
            }
        }
    }
    
    // 初始化命令面板
    function initCommandPanel() {
        const commandsPanel = document.getElementById('commands-panel');
        if (!commandsPanel) return;
        
        const commandItems = document.querySelectorAll('.command-item');
        const messageInput = document.getElementById('message-input');
        
        // 点击命令项自动输入到消息框
        commandItems.forEach(item => {
            item.addEventListener('click', function() {
                const prefix = this.querySelector('.command-prefix').textContent;
                messageInput.value = prefix + ' ';
                messageInput.focus();
                commandsPanel.classList.remove('visible');
            });
        });
        
        // 点击页面其他区域关闭命令面板
        document.addEventListener('click', function(event) {
            if (!commandsPanel.contains(event.target) && event.target !== messageInput && 
                !event.target.closest('.emoji-picker') && !event.target.closest('.tool-btn')) {
                commandsPanel.classList.remove('visible');
            }
        });
    }
    
    // 添加移动设备样式
    function addMobileStyles() {
        const style = document.createElement('style');
        style.textContent = `
            .mobile-only {
                display: none;
            }
            
            @media (max-width: 768px) {
                .mobile-only {
                    display: inline-block;
                    margin-right: 10px;
                    background: none;
                    border: none;
                    color: white;
                    font-size: 18px;
                    cursor: pointer;
                    padding: 8px;
                }
                
                .header-left {
                    display: flex;
                    align-items: center;
                }
            }
        `;
        document.head.appendChild(style);
    }
    
    // 切换背景图片的函数
    function changeBackground(weatherType) {
        const body = document.body;
        
        // 移除所有现有的背景类
        body.classList.remove('bg-sunny', 'bg-cloudy', 'bg-rain', 'bg-snow');
        
        // 添加新的背景类
        if (weatherType) {
            body.classList.add(`bg-${weatherType}`);
        }
    }
    
    // 存储AI流式响应的消息元素引用
    let aiStreamMessages = {};
    
    // 监听新闻获取状态事件
    socket.on('news_fetching', function(data) {
        const messageElement = document.createElement('div');
        messageElement.className = 'message-item other';
        
        const headerElement = document.createElement('div');
        headerElement.className = 'message-header';
        headerElement.innerHTML = `
            <span class="message-user">系统</span>
            <span class="message-time">${new Date().toLocaleTimeString()}</span>
        `;
        
        const contentElement = document.createElement('div');
        contentElement.className = 'message-content';
        contentElement.innerHTML = '<span class="loading-indicator">正在获取新闻...</span>';
        
        messageElement.appendChild(headerElement);
        messageElement.appendChild(contentElement);
        messageArea.appendChild(messageElement);
        
        scrollToBottom();
    });
    
    // 监听新闻结果事件
    socket.on('news_results', function(data) {
        addNewsList(data);
    });
    
    // 处理接收到的消息
    socket.on('receive_message', function(data) {
        // 处理AI流式响应
        if (data.type === 'ai_stream' && data.message_id) {
            // 如果是同一条消息的更新
            if (aiStreamMessages[data.message_id]) {
                const messageElement = aiStreamMessages[data.message_id];
                const contentElement = messageElement.querySelector('.message-content');
                contentElement.textContent = data.message;
                scrollToBottom();
                return;
            }
        }
        
        // 处理常规消息
        const messageElement = document.createElement('div');
        messageElement.className = `message-item ${data.username === currentUsername ? 'self' : 'other'}`;
        
        // 消息头部
        const headerElement = document.createElement('div');
        headerElement.className = 'message-header';
        headerElement.innerHTML = `
            <span class="message-user">${data.username}</span>
            <span class="message-time">${new Date().toLocaleTimeString()}</span>
        `;
        
        // 消息内容
        const contentElement = document.createElement('div');
        contentElement.className = 'message-content';
        
        // 根据消息类型处理内容
        if (data.type === 'movie' && data.parsed_movie_url) {
            contentElement.innerHTML = `
                <div>🎬 正在播放电影</div>
                <div class="movie-player">
                    <iframe src="${data.parsed_movie_url}" width="400" height="400" allowfullscreen></iframe>
                </div>
                <div class="movie-original-url">原链接: <a href="${data.movie_url}" target="_blank">${data.movie_url}</a></div>
            `;
        } else if (data.type === 'weather' && data.weather_content) {
            // 如果是天气消息，切换背景图片
            if (data.weather_type) {
                changeBackground(data.weather_type);
            }
            
            // 显示天气信息卡片
            contentElement.innerHTML = `
                <div>🌤️ ${data.city} 天气信息</div>
                <div class="weather-player">
                    <iframe srcdoc="${data.weather_content}" width="400" height="400" frameborder="0"></iframe>
                </div>
            `;
        } else if (data.type === 'music' && data.music_id) {
            // 显示自定义音乐播放器卡片
            contentElement.innerHTML = `
                <div>🎵 音乐播放</div>
                <div class="music-player">
                    <audio id="audio-${data.music_id}" preload="metadata"></audio>
                    <div class="music-controls">
                        <button class="music-btn" id="rewind-${data.music_id}" title="后退10秒">⏪</button>
                        <button class="music-btn" id="play-${data.music_id}" title="播放/暂停">▶️</button>
                        <button class="music-btn" id="forward-${data.music_id}" title="前进10秒">⏩</button>
                    </div>
                    <div class="music-progress">
                        <input type="range" id="progress-${data.music_id}" class="progress-bar" min="0" value="0" step="0.1">
                    </div>
                </div>
            `;
            
            // 初始化音乐播放器控制
            setTimeout(function() {
                const audioElement = document.getElementById(`audio-${data.music_id}`);
                const playBtn = document.getElementById(`play-${data.music_id}`);
                const rewindBtn = document.getElementById(`rewind-${data.music_id}`);
                const forwardBtn = document.getElementById(`forward-${data.music_id}`);
                const progressBar = document.getElementById(`progress-${data.music_id}`);
                
                // 检查所有元素是否都存在
                if (audioElement && playBtn && rewindBtn && forwardBtn && progressBar) {
                    // 直接设置音乐URL
                    audioElement.src = `https://api.oick.cn/api/wyy?id=${data.music_id}&apikey=7e9c367cd4a5cb9edce272d206cc7a94`;
                    
                    // 监听音频加载错误
                    audioElement.addEventListener('error', function(e) {
                        console.error('Error loading audio:', e);
                        playBtn.textContent = '❌';
                        playBtn.disabled = true;
                        rewindBtn.disabled = true;
                        forwardBtn.disabled = true;
                    });
                    
                    // 设置播放/暂停按钮事件
                    playBtn.addEventListener('click', function() {
                        if (audioElement.paused) {
                            audioElement.play();
                            playBtn.textContent = '⏸️';
                        } else {
                            audioElement.pause();
                            playBtn.textContent = '▶️';
                        }
                    });
                    
                    // 设置后退按钮事件
                    rewindBtn.addEventListener('click', function() {
                        audioElement.currentTime = Math.max(0, audioElement.currentTime - 10);
                    });
                    
                    // 设置前进按钮事件
                    forwardBtn.addEventListener('click', function() {
                        audioElement.currentTime = Math.min(audioElement.duration, audioElement.currentTime + 10);
                    });
                    
                    // 设置进度条事件
                    progressBar.addEventListener('input', function() {
                        audioElement.currentTime = progressBar.value;
                    });
                    
                    // 更新进度条
                    audioElement.addEventListener('timeupdate', function() {
                        progressBar.max = audioElement.duration;
                        progressBar.value = audioElement.currentTime;
                    });
                    
                    // 音乐播放结束时重置播放按钮
                    audioElement.addEventListener('ended', function() {
                        playBtn.textContent = '▶️';
                    });
                    
                    // 加载完成后设置进度条最大值
                    audioElement.addEventListener('loadedmetadata', function() {
                        progressBar.max = audioElement.duration;
                    });
                }
            }, 100); // 延迟100毫秒确保DOM元素已加载
        } else if (data.type === 'ai_thinking') {
            // 显示AI正在思考的状态
            contentElement.classList.add('ai-thinking');
            contentElement.innerHTML = `
                <div class="thinking-indicator">
                    <span class="thinking-dot"></span>
                    <span class="thinking-dot"></span>
                    <span class="thinking-dot"></span>
                </div>
                <span>${data.message}</span>
            `;
        } else if (data.type === 'ai' || data.ai_response) {
            // 处理AI的最终回复
            contentElement.classList.add('ai-response');
            contentElement.textContent = data.message;
            
            // 如果有对应的流式消息，替换它
            if (data.message_id && aiStreamMessages[data.message_id]) {
                const oldMessage = aiStreamMessages[data.message_id];
                messageArea.replaceChild(messageElement, oldMessage);
                delete aiStreamMessages[data.message_id];
                scrollToBottom();
                return;
            }
        } else if (data.type === 'ai_stream') {
            // 首次接收流式响应
            contentElement.classList.add('ai-response');
            contentElement.textContent = data.message;
            aiStreamMessages[data.message_id] = messageElement;
        } else if (data.type === 'mention' && data.mentioned_user) {
            // 高亮@提及的用户
            let formattedMessage = data.message.replace(
                `@${data.mentioned_user}`,
                `<span class="message-mention">@${data.mentioned_user}</span>`
            );
            contentElement.innerHTML = formattedMessage;
            
            // 如果提及的是当前用户，添加提醒
            if (data.mentioned_user === currentUsername) {
                contentElement.style.backgroundColor = '#fff3cd';
                // 可以添加声音提醒或其他效果
            }
        } else {
            contentElement.textContent = data.message;
        }
        
        // 组装消息元素
        messageElement.appendChild(headerElement);
        messageElement.appendChild(contentElement);
        messageArea.appendChild(messageElement);
        
        // 滚动到底部
        scrollToBottom();
    });
    
    // 用户加入通知
    socket.on('user_joined', function(data) {
        const notification = document.createElement('div');
        notification.className = 'welcome-message';
        notification.textContent = `${data.username} 加入了聊天室`;
        messageArea.appendChild(notification);
        scrollToBottom();
        updateOnlineUsers(data.online_users);
    });
    
    // 用户离开通知
    socket.on('user_left', function(data) {
        const notification = document.createElement('div');
        notification.className = 'welcome-message';
        notification.textContent = `${data.username} 离开了聊天室`;
        messageArea.appendChild(notification);
        scrollToBottom();
        updateOnlineUsers(data.online_users);
    });
    
    // 更新在线用户列表
    socket.on('update_online_users', function(data) {
        updateOnlineUsers(data.online_users);
    });
    
    // 更新在线用户列表UI
    function updateOnlineUsers(users) {
        const usersContainer = document.querySelector('.users');
        usersContainer.innerHTML = '';
        
        users.forEach(user => {
            const userElement = document.createElement('div');
            userElement.className = 'user-item';
            userElement.innerHTML = `
                <span class="user-status online"></span>
                <span class="user-name">${user}</span>
                ${user === currentUsername ? '<span class="self-tag">(我)</span>' : ''}
            `;
            usersContainer.appendChild(userElement);
        });
        
        // 更新用户数量
        document.querySelector('.user-list-header h3').textContent = `在线用户 (${users.length})`;
    }
    
    // 滚动到消息底部
    function scrollToBottom() {
        messageArea.scrollTop = messageArea.scrollHeight;
    }
    
    // 初始化滚动到底部
    scrollToBottom();
    
    // 处理WebSocket连接断开
    socket.on('disconnect', function() {
        const notification = document.createElement('div');
        notification.className = 'welcome-message';
        notification.style.color = '#dc3545';
        notification.textContent = '与服务器连接已断开，请刷新页面重试';
        messageArea.appendChild(notification);
        scrollToBottom();
    });
    
    // 处理WebSocket连接错误
    socket.on('connect_error', function(error) {
        console.error('连接错误:', error);
        const notification = document.createElement('div');
        notification.className = 'welcome-message';
        notification.style.color = '#dc3545';
        notification.textContent = '连接服务器时出错，请稍后重试';
        messageArea.appendChild(notification);
        scrollToBottom();
    });
    
    // 显示新闻列表的函数
    function addNewsList(data) {
        const messageElement = document.createElement('div');
        messageElement.className = 'message-item other';
        
        const headerElement = document.createElement('div');
        headerElement.className = 'message-header';
        headerElement.innerHTML = `
            <span class="message-user">新闻</span>
            <span class="message-time">${new Date().toLocaleTimeString()}</span>
        `;
        
        const contentElement = document.createElement('div');
        contentElement.className = 'message-content';
        
        if (data.type === 'list' && Array.isArray(data.news)) {
            // 创建新闻列表
            const newsList = document.createElement('div');
            newsList.className = 'news-list';
            
            data.news.forEach(news => {
                const newsItem = document.createElement('div');
                newsItem.className = 'news-item';
                
                const title = document.createElement('div');
                title.className = 'news-title';
                title.innerHTML = `<strong>${news.title}</strong>`;
                
                const description = document.createElement('div');
                description.className = 'news-description';
                description.textContent = news.description;
                
                const meta = document.createElement('div');
                meta.className = 'news-meta';
                meta.innerHTML = `<span class="news-source">${news.source}</span> · <span class="news-time">${news.time}</span>`;
                
                const link = document.createElement('a');
                link.className = 'news-link';
                link.href = news.url;
                link.target = '_blank';
                link.textContent = '查看详情';
                
                newsItem.appendChild(title);
                newsItem.appendChild(description);
                newsItem.appendChild(meta);
                newsItem.appendChild(link);
                
                newsList.appendChild(newsItem);
            });
            
            contentElement.appendChild(newsList);
        } else if (data.type === 'image') {
            // 保留对'image'类型的兼容处理
            const image = document.createElement('img');
            image.src = data.url;
            image.className = 'news-image';
            contentElement.appendChild(image);
        }
        
        messageElement.appendChild(headerElement);
        messageElement.appendChild(contentElement);
        messageArea.appendChild(messageElement);
        
        scrollToBottom();
    }
});