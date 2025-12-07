import sqlite3
import hashlib

# 检查用户数据
db_path = 'data/liaowang.db'
conn = sqlite3.connect(db_path)
cursor = conn.cursor()

# 查看users表
cursor.execute('SELECT * FROM users')
users = cursor.fetchall()
print('👥 用户表数据:')
for user in users:
    print(f'   ID: {user[0]}, 用户名: {user[1]}, 密码: {user[2]}, 角色: {user[3]}')

# 验证admin密码
admin_password = 'admin'
hashed_admin = hashlib.md5(admin_password.encode()).hexdigest()
print(f'\n🔑 admin密码哈希: {hashed_admin}')
password_in_db = users[0][2] if users else "未找到"
print(f'🔍 数据库中admin密码: {password_in_db}')

# 检查是否匹配
if users and users[0][2] == hashed_admin:
    print('✅ 密码匹配')
else:
    print('❌ 密码不匹配')

conn.close()