import sqlite3
import hashlib

# 重置admin密码为"admin"
db_path = 'data/liaowang.db'
conn = sqlite3.connect(db_path)
cursor = conn.cursor()

# 计算"admin"的MD5哈希
admin_password = 'admin'
hashed_admin = hashlib.md5(admin_password.encode()).hexdigest()
print(f'🔑 新密码"admin"的哈希: {hashed_admin}')

# 更新admin用户密码
cursor.execute('UPDATE users SET password = ? WHERE username = ?', (hashed_admin, 'admin'))
print(f'✅ 已更新admin用户密码')

# 验证更新
cursor.execute('SELECT * FROM users WHERE username = ?', ('admin',))
user = cursor.fetchone()
print(f'📋 更新后的用户信息: ID={user[0]}, 用户名={user[1]}, 密码={user[2]}, 角色={user[3]}')

# 检查密码是否匹配
if user[2] == hashed_admin:
    print('✅ 密码重置成功！现在admin密码已设置为"admin"')
else:
    print('❌ 密码重置失败')

conn.commit()
conn.close()

print('\n🔄 测试新密码...')
# 测试新密码
test_password = 'admin'
test_hash = hashlib.md5(test_password.encode()).hexdigest()
print(f'测试密码"{test_password}"的哈希: {test_hash}')
print(f'数据库中的哈希: {hashed_admin}')
print(f'匹配结果: {"✅ 匹配" if test_hash == hashed_admin else "❌ 不匹配"}')