import sqlite3

# 连接到数据库
conn = sqlite3.connect('data/liaowang.db')
cursor = conn.cursor()

# 修改data_repository表，添加rule_id和rule_name字段
try:
    # 添加rule_id字段
    cursor.execute('''
    ALTER TABLE data_repository 
    ADD COLUMN rule_id INTEGER
    ''')
    print("成功添加rule_id字段到data_repository表")
except sqlite3.OperationalError as e:
    if "duplicate column name" in str(e):
        print("rule_id字段已存在")
    else:
        print(f"添加rule_id字段失败: {e}")

try:
    # 添加rule_name字段
    cursor.execute('''
    ALTER TABLE data_repository 
    ADD COLUMN rule_name TEXT
    ''')
    print("成功添加rule_name字段到data_repository表")
except sqlite3.OperationalError as e:
    if "duplicate column name" in str(e):
        print("rule_name字段已存在")
    else:
        print(f"添加rule_name字段失败: {e}")

# 提交更改并关闭连接
conn.commit()
conn.close()