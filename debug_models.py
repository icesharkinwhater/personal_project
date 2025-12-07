import sqlite3

# 连接数据库
db_path = 'data/liaowang.db'
conn = sqlite3.connect(db_path)
cursor = conn.cursor()

# 获取所有表名
cursor.execute('SELECT name FROM sqlite_master WHERE type="table"')
tables = cursor.fetchall()
print('📋 数据库中的所有表:')
for table in tables:
    print(f'   - {table[0]}')

print()

# 查看ai_models表结构和数据
print('🔍 ai_models表结构:')
cursor.execute('PRAGMA table_info(ai_models)')
columns = cursor.fetchall()
for col in columns:
    print(f'   {col[1]} ({col[2]}) - {col[5] and "NOT NULL" or "NULL"} - 默认值: {col[4]}')

print()

# 查看ai_models表中的所有记录（包含隐藏的）
print('📊 ai_models表中的所有记录:')
cursor.execute('SELECT COUNT(*) as total_records FROM ai_models')
count = cursor.fetchone()
print(f'   总记录数: {count[0]}')

cursor.execute('SELECT id, name, provider, status, created_at, updated_at FROM ai_models ORDER BY id')
all_records = cursor.fetchall()

for i, record in enumerate(all_records, 1):
    print(f'   记录 {i}: ID={record[0]}, 名称="{record[1]}", 提供商={record[2]}, 状态={record[3]}')

print()

# 检查是否有其他可能存储模型信息的表
print('🔍 搜索可能包含模型信息的表:')
for table in tables:
    table_name = table[0]
    try:
        cursor.execute(f'PRAGMA table_info({table_name})')
        columns = cursor.fetchall()
        column_names = [col[1] for col in columns]
        
        # 检查是否有与模型相关的字段
        model_related = any('model' in col.lower() or 'ai' in col.lower() or 'provider' in col.lower() for col in column_names)
        if model_related:
            print(f'   📋 {table_name}: {column_names}')
            
            # 如果有相关字段，查看是否有数据
            cursor.execute(f'SELECT COUNT(*) FROM {table_name}')
            record_count = cursor.fetchone()[0]
            if record_count > 0:
                print(f'      数据条数: {record_count}')
                
                # 查看前几条数据
                cursor.execute(f'SELECT * FROM {table_name} LIMIT 3')
                sample_data = cursor.fetchall()
                for j, row in enumerate(sample_data, 1):
                    print(f'      样本 {j}: {row[:3]}...')
    except Exception as e:
        print(f'   ❌ 检查表 {table_name} 时出错: {e}')

conn.close()