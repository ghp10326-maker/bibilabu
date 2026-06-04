import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

# ── 一、数据导入 ──────────────────────────────────────────
# 将 bank-additional.csv 与本脚本放在同一文件夹下即可
data_path = Path(__file__).parent / 'bank-additional.csv'
df = pd.read_csv(data_path, sep=';')
print("数据集大小：", df.shape)
print("缺失值：\n", df.isnull().sum())
print("目标变量分布：\n", df['y'].value_counts())

# ── 二、数据预处理 ────────────────────────────────────────
df2 = df.copy()
le = LabelEncoder()
for col in df2.select_dtypes(include='object').columns:
    if col != 'y':
        df2[col] = le.fit_transform(df2[col])
df2['y'] = (df2['y'] == 'yes').astype(int)

X = df2.drop('y', axis=1)
y = df2['y']

# 标准化（统一处理，对逻辑回归收敛有帮助）
X_scaled = pd.DataFrame(StandardScaler().fit_transform(X), columns=X.columns)

# 7:3 划分，stratify 保证不平衡数据的类别比例一致
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42, stratify=y
)
print(f"\n训练集 {len(X_train)} 条，测试集 {len(X_test)} 条")

# ── 辅助函数 ──────────────────────────────────────────────
def run_model(name, model, Xtr, Xte, ytr, yte):
    model.fit(Xtr, ytr)
    y_pred = model.predict(Xte)
    y_prob = model.predict_proba(Xte)[:, 1]
    print(f"\n===== {name} =====")
    print(f"准确率={accuracy_score(yte, y_pred):.4f}  AUC={roc_auc_score(yte, y_prob):.4f}")
    print(classification_report(yte, y_pred, target_names=['no', 'yes']))

# ── 三、三种模型训练与评估（默认参数） ────────────────────
lr = LogisticRegression(max_iter=1000, random_state=42)
dt = DecisionTreeClassifier(random_state=42)
rf = RandomForestClassifier(n_estimators=100, random_state=42)

run_model("逻辑回归", lr, X_train, X_test, y_train, y_test)
run_model("决策树",   dt, X_train, X_test, y_train, y_test)
run_model("随机森林", rf, X_train, X_test, y_train, y_test)

# ── 四(1)：不同划分比例的影响 ─────────────────────────────
print("\n===== 不同划分比例对比 =====")
for ts in [0.2, 0.3, 0.4]:
    Xtr, Xte, ytr, yte = train_test_split(X_scaled, y, test_size=ts, random_state=42, stratify=y)
    for name, m in [("LR", LogisticRegression(max_iter=1000, random_state=42)),
                    ("DT", DecisionTreeClassifier(random_state=42)),
                    ("RF", RandomForestClassifier(n_estimators=100, random_state=42))]:
        m.fit(Xtr, ytr)
        acc = accuracy_score(yte, m.predict(Xte))
        auc = roc_auc_score(yte, m.predict_proba(Xte)[:, 1])
        print(f"测试集{ts:.0%} | {name} | Acc={acc:.4f}  AUC={auc:.4f}")

# ── 四(1)续：固定7:3，多次随机划分（不设种子） ───────────
print("\n===== 固定7:3，10次随机划分 =====")
accs = {'LR': [], 'DT': [], 'RF': []}
for i in range(10):
    Xtr, Xte, ytr, yte = train_test_split(X_scaled, y, test_size=0.3, stratify=y)
    for tag, m in [("LR", LogisticRegression(max_iter=1000)),
                   ("DT", DecisionTreeClassifier()),
                   ("RF", RandomForestClassifier(n_estimators=100))]:
        m.fit(Xtr, ytr)
        accs[tag].append(accuracy_score(yte, m.predict(Xte)))
    print(f"第{i+1}次  LR={accs['LR'][-1]:.4f}  DT={accs['DT'][-1]:.4f}  RF={accs['RF'][-1]:.4f}")
for tag in ['LR', 'DT', 'RF']:
    print(f"{tag}  均值={np.mean(accs[tag]):.4f}  标准差={np.std(accs[tag]):.4f}")

# ── 四(2)：参数影响分析 ───────────────────────────────────
print("\n===== 逻辑回归：正则化系数C =====")
for C in [0.01, 0.1, 1, 10, 100]:
    m = LogisticRegression(C=C, max_iter=1000, random_state=42).fit(X_train, y_train)
    acc = accuracy_score(y_test, m.predict(X_test))
    auc = roc_auc_score(y_test, m.predict_proba(X_test)[:, 1])
    print(f"C={C:<6}  Acc={acc:.4f}  AUC={auc:.4f}")

print("\n===== 决策树：最大深度max_depth =====")
for d in [2, 3, 5, 8, None]:
    m = DecisionTreeClassifier(max_depth=d, random_state=42).fit(X_train, y_train)
    tr = accuracy_score(y_train, m.predict(X_train))
    te = accuracy_score(y_test,  m.predict(X_test))
    auc = roc_auc_score(y_test, m.predict_proba(X_test)[:, 1])
    print(f"depth={str(d):<5}  训练Acc={tr:.4f}  测试Acc={te:.4f}  AUC={auc:.4f}")

print("\n===== 随机森林：n_estimators =====")
for n in [10, 50, 100, 200, 500]:
    m = RandomForestClassifier(n_estimators=n, random_state=42).fit(X_train, y_train)
    acc = accuracy_score(y_test, m.predict(X_test))
    auc = roc_auc_score(y_test, m.predict_proba(X_test)[:, 1])
    print(f"n={n:<5}  Acc={acc:.4f}  AUC={auc:.4f}")

# ── 四(3)：泛化能力——5折交叉验证 ─────────────────────────
print("\n===== 5折交叉验证 =====")
for name, model in [("逻辑回归", LogisticRegression(max_iter=1000, random_state=42)),
                    ("决策树",   DecisionTreeClassifier(random_state=42)),
                    ("随机森林", RandomForestClassifier(n_estimators=100, random_state=42))]:
    cv_acc = cross_val_score(model, X_scaled, y, cv=5, scoring='accuracy')
    cv_auc = cross_val_score(model, X_scaled, y, cv=5, scoring='roc_auc')
    print(f"{name}  Acc={cv_acc.mean():.4f}(±{cv_acc.std():.4f})  AUC={cv_auc.mean():.4f}(±{cv_auc.std():.4f})")

# ── 五、特征重要性 + 模型汇总 ────────────────────────────
print("\n===== 随机森林特征重要性 Top10 =====")
importances = pd.Series(rf.feature_importances_, index=X.columns)
print(importances.sort_values(ascending=False).head(10))

print("\n===== 三模型汇总（7:3，种子42）=====")
for name, m in [("逻辑回归", lr), ("决策树", dt), ("随机森林", rf)]:
    acc = accuracy_score(y_test, m.predict(X_test))
    auc = roc_auc_score(y_test, m.predict_proba(X_test)[:, 1])
    print(f"{name}  Acc={acc:.4f}  AUC={auc:.4f}")