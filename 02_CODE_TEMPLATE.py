# ============================================================
# ШАБЛОН ДЛЯ МОДУЛЯ А (разбить на ячейки ноутбука по "# --- ЯЧЕЙКА")
# Места "# >>> ЗАМЕНИТЬ" — подставить реальные имена столбцов
# ============================================================

# --- ЯЧЕЙКА 1: импорты и загрузка (п. 1.1)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import RobustScaler, StandardScaler, MinMaxScaler
import os, zipfile

data = pd.read_csv('data.csv')
labels = pd.read_csv('labels.csv')

print("Форма data:", data.shape)
print("Форма labels:", labels.shape)
print("Столбцы data:", data.columns.tolist())
print("Столбцы labels:", labels.columns.tolist())
display(data.head())
display(labels.head())
data.info()
labels.info()

# --- ЯЧЕЙКА 2: сборка итогового датафрейма (п. 1.2)
df = data.copy()
# >>> ЗАМЕНИТЬ: имя столбца метки в labels.csv
target_col_in_labels = 'activity'
df['target'] = labels[target_col_in_labels].values
# Если общий ID и разный порядок строк:
# df = data.merge(labels, on='subject_id', how='inner')

print(df['target'].value_counts())
print(df.isnull().sum()[df.isnull().sum() > 0])

# --- ЯЧЕЙКА 3: удаление «подъёма по лестнице» (п. 1.4)
# >>> ЗАМЕНИТЬ: посмотреть value_counts выше и вписать точное имя
stairs_names = ['upstairs', 'climbing_stairs', 'stairs',
                'подъем по лестнице', 'Upstairs', 'Stairs']
before = len(df)
df = df[~df['target'].isin(stairs_names)].copy()
print("Удалено лестницы:", before - len(df), "Осталось:", len(df))
# Если не сработало:
# print(df['target'].unique())
# df = df[~df['target'].str.lower().str.contains('лестниц|stair|up', na=False)]

# --- ЯЧЕЙКА 4: дубликаты (п. 1.4)
before = len(df)
df = df.drop_duplicates().copy()
print("Удалено дубликатов:", before - len(df))

# --- ЯЧЕЙКА 5: train/test split (п. 1.3) — ДО всех расчётов!
# >>> ЗАМЕНИТЬ: если есть ID испытуемого — вписать имя, иначе None
group_col = None   # например 'subject_id'
if group_col is not None and group_col in df.columns:
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_i, te_i = next(gss.split(df, groups=df[group_col]))
    train, test = df.iloc[tr_i].copy(), df.iloc[te_i].copy()
    print("GroupShuffleSplit по", group_col)
else:
    train, test = train_test_split(df, test_size=0.2,
                                   random_state=42, stratify=df['target'])
    print("train_test_split со stratify")
print("Train:", train.shape, "Test:", test.shape)

# --- ЯЧЕЙКА 6: пропуски (статистики только по train!)
exclude = ['target'] + ([group_col] if group_col else [])
num_cols = train.select_dtypes(include=[np.number]).columns.drop(exclude, errors='ignore').tolist()
cat_cols = train.select_dtypes(exclude=[np.number]).columns.drop(exclude, errors='ignore').tolist()
print("Числовые:", num_cols)
print("Категориальные:", cat_cols)
print("Доли пропусков (train):\n", train.isnull().mean()[lambda s: s > 0])

for col in num_cols:
    med = train[col].median()
    train[col] = train[col].fillna(med)
    test[col]  = test[col].fillna(med)
for col in cat_cols:
    mode_val = train[col].mode()[0] if not train[col].mode().empty else 'unknown'
    train[col] = train[col].fillna(mode_val)
    test[col]  = test[col].fillna(mode_val)
print("Пропуски после:", train.isnull().sum().sum(), test.isnull().sum().sum())

# --- ЯЧЕЙКА 7: describe и boxplot (п. 1.5)
desc = train[num_cols].describe().T
desc['missing_train'] = train[num_cols].isnull().sum()
desc['missing_test']  = test[num_cols].isnull().sum()
desc['dtype'] = train[num_cols].dtypes
display(desc)
if len(num_cols) > 0:
    plt.figure(figsize=(12, 4))
    train[num_cols[:5]].boxplot(rot=45)
    plt.title("Boxplot (train) — поиск выбросов")
    plt.tight_layout(); plt.show()

# --- ЯЧЕЙКА 8: генерация признаков + скалирование (Лекция 4)
if len(num_cols) >= 2:
    c1, c2 = num_cols[0], num_cols[1]
    train[f'{c1}_div_{c2}'] = train[c1] / (train[c2] + 1e-9)
    test[f'{c1}_div_{c2}']  = test[c1]  / (test[c2]  + 1e-9)
if len(num_cols) >= 1:
    c1 = num_cols[0]
    if (train[c1] >= 0).all():
        train[f'log_{c1}'] = np.log1p(train[c1])
        test[f'log_{c1}']  = np.log1p(test[c1])

num_cols_all = train.select_dtypes(include=[np.number]).columns.drop(exclude, errors='ignore').tolist()
scaler = RobustScaler()                     # устойчив к выбросам
train[num_cols_all] = scaler.fit_transform(train[num_cols_all])  # fit только на train!
test[num_cols_all]  = scaler.transform(test[num_cols_all])
print("Скалирование готово")

# --- ЯЧЕЙКА 9: категориальные → One-Hot
if len(cat_cols) > 0:
    train = pd.get_dummies(train, columns=cat_cols, drop_first=True)
    test  = pd.get_dummies(test,  columns=cat_cols, drop_first=True)
    test  = test.reindex(columns=train.columns, fill_value=0)
print("Train:", train.shape, "Test:", test.shape)
display(train.head())

# --- ЯЧЕЙКА 10: сохранение в data.zip (п. 1.6)
os.makedirs('processed', exist_ok=True)
train.to_csv('processed/train_processed.csv', index=False)
test.to_csv('processed/test_processed.csv', index=False)
with zipfile.ZipFile('data.zip', 'w', zipfile.ZIP_DEFLATED) as zf:
    zf.write('processed/train_processed.csv', arcname='train_processed.csv')
    zf.write('processed/test_processed.csv',  arcname='test_processed.csv')
print("data.zip готов")
