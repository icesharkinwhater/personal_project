import sqlite3
import datetime
import os

class DatabaseManager:
    def __init__(self, db_path='chat_database.db'):
        self.db_path = db_path
        self.conn = None
        self.cursor = None
        self.init_database()
    
    def init_database(self):
        """初始化数据库连接和创建表"""
        # 创建连接
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.cursor = self.conn.cursor()
        
        # 无论数据库是否存在，都创建表（使用IF NOT EXISTS确保不会报错）
        self.create_tables()
    
    def create_tables(self):
        """创建必要的数据库表"""
        # 创建消息表
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL,
                message TEXT NOT NULL,
                message_type TEXT DEFAULT 'normal',
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # 创建用户表（记录登录历史）
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL,
                login_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                logout_time TIMESTAMP
            )
        ''')
        
        # 创建账户表（存储用户名和密码）
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS accounts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        self.conn.commit()
    
    def save_message(self, username, message, message_type='normal'):
        """保存聊天消息到数据库"""
        try:
            self.cursor.execute(
                "INSERT INTO messages (username, message, message_type) VALUES (?, ?, ?)",
                (username, message, message_type)
            )
            self.conn.commit()
            return True
        except Exception as e:
            print(f"保存消息失败: {e}")
            return False
    
    def get_recent_messages(self, limit=50):
        """获取最近的聊天记录"""
        try:
            self.cursor.execute(
                "SELECT username, message, message_type, timestamp FROM messages ORDER BY timestamp DESC LIMIT ?",
                (limit,)
            )
            messages = self.cursor.fetchall()
            # 转换为列表格式，按时间正序返回
            result = []
            for msg in reversed(messages):
                result.append({
                    'username': msg[0],
                    'message': msg[1],
                    'type': msg[2],
                    'timestamp': msg[3]
                })
            return result
        except Exception as e:
            print(f"获取消息失败: {e}")
            return []
    
    def save_user_login(self, username):
        """保存用户登录记录"""
        try:
            self.cursor.execute(
                "INSERT INTO users (username) VALUES (?)",
                (username,)
            )
            self.conn.commit()
            return self.cursor.lastrowid
        except Exception as e:
            print(f"保存用户登录记录失败: {e}")
            return None
    
    def update_user_logout(self, user_id):
        """更新用户登出时间"""
        try:
            self.cursor.execute(
                "UPDATE users SET logout_time = CURRENT_TIMESTAMP WHERE id = ?",
                (user_id,)
            )
            self.conn.commit()
            return True
        except Exception as e:
            print(f"更新用户登出时间失败: {e}")
            return False
    
    def add_account(self, username, password):
        """添加新账户"""
        try:
            self.cursor.execute(
                "INSERT INTO accounts (username, password) VALUES (?, ?)",
                (username, password)
            )
            self.conn.commit()
            return True
        except sqlite3.IntegrityError:
            # 用户名已存在
            return False
        except Exception as e:
            print(f"添加账户失败: {e}")
            return False
    
    def get_account(self, username):
        """根据用户名获取账户"""
        try:
            self.cursor.execute(
                "SELECT * FROM accounts WHERE username = ?",
                (username,)
            )
            return self.cursor.fetchone()
        except Exception as e:
            print(f"获取账户失败: {e}")
            return None
    
    def check_account_exists(self, username):
        """检查账户是否存在"""
        try:
            self.cursor.execute(
                "SELECT COUNT(*) FROM accounts WHERE username = ?",
                (username,)
            )
            return self.cursor.fetchone()[0] > 0
        except Exception as e:
            print(f"检查账户存在失败: {e}")
            return False
    
    def verify_account(self, username, password):
        """验证账户密码"""
        try:
            self.cursor.execute(
                "SELECT * FROM accounts WHERE username = ? AND password = ?",
                (username, password)
            )
            return self.cursor.fetchone() is not None
        except Exception as e:
            print(f"验证账户失败: {e}")
            return False
    
    def close(self):
        """关闭数据库连接"""
        if self.conn:
            self.conn.close()

# 声明全局数据库管理器实例变量
db_manager = None

# 初始化数据库管理器的函数
def init_db_manager():
    """在应用上下文中初始化数据库管理器"""
    global db_manager
    if db_manager is None:
        db_manager = DatabaseManager()
    return db_manager
