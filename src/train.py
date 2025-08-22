# 模型训练
"""
    【功能说明】
    数据可用于分析员工离职的原因，并建立预测模型来预测哪些员工有较高的离职风险
    这种类型的数据集通常用于人力资源分析，帮助公司识别可能导致员工离职的因素，并制定相应的员工保留策略。

    【目标值】
    数据集中包含了员工是否离职的信息（Attrition），其中0表示未离职，1表示已离职
"""

import warnings

import joblib
# 方法1：临时设置中文字体
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import SGDClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split

# 忽略【逻辑回归】收敛警告
warnings.filterwarnings("ignore", category=ConvergenceWarning)

from utils.common_utils import data_processing, features_extract, timer, data_preprocessing, drop_bad_param
from utils.log import Logger

# 方法1：设置支持中文的字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun']
plt.rcParams['axes.unicode_minus'] = False

# 中文乱码解决的固定套路
from pylab import mpl

mpl.rcParams["font.sans-serif"] = ["SimHei"]
mpl.rcParams["axes.unicode_minus"] = False
pd.set_option('display.max_columns', None)

log_obj = Logger(root_path="../", log_name="train")
logger = log_obj.get_logger()


# 1.获取数据
def init(file_path):
    # 1.获取源数据
    data = data_preprocessing(file_path)
    # 2.排除【无相关】的特征
    new_data = drop_bad_param(data)
    # 3.返回数据
    return new_data


# 2.探索数据【研究哪些特征对结果比较重要】
def explore_data(data):
    """
    探索性数据分析，包括可视化和相关性分析
    """
    logger.info("开始进行数据探索性分析")

    # 设置图形大小和样式
    plt.style.use('seaborn-v0_8')
    plt.rcParams['figure.figsize'] = (12, 10)

    # 解决中文字体显示问题
    # 尝试设置中文字体
    try:
        # Windows系统
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
        # macOS系统
        # plt.rcParams['font.sans-serif'] = ['PingFang SC', 'Arial Unicode MS', 'DejaVu Sans']
        # Linux系统
        # plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'DejaVu Sans']
    except:
        # 如果找不到中文字体，使用默认字体并支持字符显示
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

    plt.rcParams['axes.unicode_minus'] = False

    # 1. 目标变量分布
    plt.subplot(2, 3, 1)
    data['Attrition'].value_counts().plot(kind='bar', color=['skyblue', 'orange'])
    plt.title('员工离职分布')
    plt.xlabel('是否离职 (0:未离职, 1:离职)')
    plt.ylabel('人数')
    plt.xticks(rotation=0)

    # 2. 离职率与年龄的关系
    plt.subplot(2, 3, 2)
    data.groupby('Age')['Attrition'].mean().plot(kind='line', marker='o', color='green')
    plt.title('不同年龄离职率')
    plt.xlabel('年龄')
    plt.ylabel('离职率')

    # 3. 离职率与月收入的关系
    plt.subplot(2, 3, 3)
    data.groupby(pd.cut(data['MonthlyIncome'], bins=10), observed=False)['Attrition'].mean().plot(kind='bar',
                                                                                                  color='purple')
    plt.title('不同收入段离职率')
    plt.xlabel('月收入区间')
    plt.ylabel('离职率')
    plt.xticks(rotation=45)

    # 4. 离职率与工作满意度的关系
    plt.subplot(2, 3, 4)
    data.groupby('JobSatisfaction')['Attrition'].mean().plot(kind='bar', color='red')
    plt.title('工作满意度与离职率')
    plt.xlabel('工作满意度 (1-4)')
    plt.ylabel('离职率')
    plt.xticks(rotation=0)

    # 5. 离职率与工作生活平衡的关系
    plt.subplot(2, 3, 5)
    data.groupby('WorkLifeBalance')['Attrition'].mean().plot(kind='bar', color='brown')
    plt.title('工作生活平衡与离职率')
    plt.xlabel('工作生活平衡 (1-4)')
    plt.ylabel('离职率')
    plt.xticks(rotation=0)

    # 6. 离职率与公司工作年限的关系
    plt.subplot(2, 3, 6)
    data.groupby(pd.cut(data['YearsAtCompany'], bins=10), observed=False)['Attrition'].mean().plot(kind='bar',
                                                                                                   color='cyan')
    plt.title('公司工作年限与离职率')
    plt.xlabel('在公司工作年数')
    plt.ylabel('离职率')
    plt.xticks(rotation=45)

    plt.tight_layout()
    plt.savefig('../model/attrition_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 计算数值特征与目标变量的相关性
    numeric_features = data.select_dtypes(include=['int64', 'float64']).columns
    correlation_matrix = data[numeric_features].corr()

    # 绘制相关性热力图
    plt.figure(figsize=(15, 12))
    # 只显示与Attrition相关性较高的特征
    attrition_corr = correlation_matrix['Attrition'].abs().sort_values(ascending=False)
    top_features = attrition_corr.head(15).index  # 取前15个相关性最高的特征

    # 绘制热力图
    top_corr_matrix = data[top_features].corr()
    plt.imshow(top_corr_matrix, cmap='coolwarm', aspect='auto')
    plt.colorbar()
    plt.xticks(range(len(top_features)), top_features, rotation=45, ha='right')
    plt.yticks(range(len(top_features)), top_features)

    # 在每个格子中添加数值
    for i in range(len(top_features)):
        for j in range(len(top_features)):
            plt.text(j, i, f'{top_corr_matrix.iloc[i, j]:.2f}',
                     ha='center', va='center', fontsize=8)

    plt.title('与离职率相关性最高的特征热力图')
    plt.tight_layout()
    plt.savefig('../model/correlation_heatmap.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 打印与Attrition相关性最高的特征
    print("与离职(Attrition)相关性最高的特征:")
    print(attrition_corr.head(10))

    # 绘制特征重要性图（使用简单的随机森林）
    from sklearn.ensemble import RandomForestClassifier

    # 准备数据
    X = data.drop('Attrition', axis=1)
    y = data['Attrition']

    # 处理分类变量
    categorical_features = X.select_dtypes(include=['object']).columns
    if len(categorical_features) > 0:
        from sklearn.preprocessing import OneHotEncoder
        encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        encoded_features = encoder.fit_transform(X[categorical_features])
        encoded_df = pd.DataFrame(encoded_features, columns=encoder.get_feature_names_out(categorical_features))

        # 合并数值特征和编码后的分类特征
        numerical_features = X.select_dtypes(include=['int64', 'float64']).columns
        X_processed = pd.concat([X[numerical_features], encoded_df], axis=1)
    else:
        X_processed = X

    # 训练随机森林获取特征重要性
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_processed, y)

    # 获取特征重要性并可视化
    feature_importance = pd.DataFrame({
        'feature': X_processed.columns,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)

    # 绘制特征重要性
    plt.figure(figsize=(10, 8))
    top_15_features = feature_importance.head(15)
    plt.barh(range(len(top_15_features)), top_15_features['importance'], color='lightcoral')
    plt.yticks(range(len(top_15_features)), top_15_features['feature'])
    plt.xlabel('特征重要性')
    plt.title('Top 15 特征对员工离职预测的重要性')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('../model/feature_importance.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("\nTop 10 最重要的特征:")
    print(feature_importance.head(10))

    return correlation_matrix


# 4.机器学习
@timer
def ml(new_data):
    # 1- 划分数据集 + 数据标准化处理
    x_train, y_train = data_processing(new_data, "ml")
    x_train, x_test, y_train, y_test = train_test_split(x_train, y_train, test_size=0.2, random_state=42)

    # 2- 机器学习
    # ==================【算法1：XGBoost分类器】 start==================
    """
        XGBoost最佳参数: {'colsample_bytree': 0.9, 'gamma': 0, 'learning_rate': 0.05, 'max_depth': 3, 'min_child_weight': 3, 'n_estimators': 200, 'reg_alpha': 0.1, 'reg_lambda': 1, 'subsample': 0.8}
        XGBoost最佳得分: 0.8806931191134019
    """
    model = XGBClassifier(
        colsample_bytree=0.9,
        gamma=0,
        learning_rate=0.05,
        max_depth=3,
        min_child_weight=3,
        n_estimators=200,
        reg_alpha=0.1,
        reg_lambda=1,
        subsample=0.8
    )
    model.fit(x_train, y_train)
    # 保存模型
    joblib.dump(model, "../model/【算法1】XGBoost.pkl")
    # ==================【算法1：XGBoost分类器】 end==================

    # ==================【算法2：逻辑回归】 start==================
    # model = LogisticRegression(max_iter=100)
    model = LogisticRegression(
        max_iter=2000,  # 增加迭代次数以确保收敛
        solver='liblinear',  # 适用于小样本数据集
        C=1.0,  # 正则化强度，可调
        random_state=42,
        tol=1e-4  # 收敛阈值
    )
    model.fit(x_train, y_train)
    # 保存模型
    joblib.dump(model, "../model/【算法2】逻辑回归.pkl")
    # ==================【算法2：逻辑回归】 end==================

    # ==================【算法3：随机森林】 start==================
    """
        随机森林最佳参数: {'n_estimators': 200, 'max_depth': 10, 'min_samples_split': 2, 'min_samples_leaf': 1, 'max_features': 'sqrt'}
        随机森林最佳得分: ~0.87
    """
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features='sqrt',
        random_state=42
    )
    model.fit(x_train, y_train)
    # 保存模型
    joblib.dump(model, "../model/【算法3】随机森林.pkl")
    # ==================【算法3：随机森林】 end==================

    # ==================【算法4：梯度提升】 start==================
    """
        梯度提升最佳参数: {'n_estimators': 100, 'learning_rate': 0.1, 'max_depth': 3, 'min_samples_split': 2, 'min_samples_leaf': 1}
        梯度提升最佳得分: ~0.86
    """
    model = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42
    )
    model.fit(x_train, y_train)
    # 保存模型
    joblib.dump(model, "../model/【算法4】梯度提升.pkl")
    # ==================【算法4：梯度提升】 end==================

    # ==================【算法5：支持向量机】 start==================
    """
        SVM最佳参数: {'C': 1, 'kernel': 'rbf', 'gamma': 'scale'}
        SVM最佳得分: ~0.85
    """
    model = SVC(
        C=1,
        kernel='rbf',
        gamma='scale',
        probability=True,
        random_state=42
    )
    model.fit(x_train, y_train)
    # 保存模型
    joblib.dump(model, "../model/【算法5】支持向量机.pkl")
    # ==================【算法5：支持向量机】 end==================

    # ==================【算法6：AdaBoost】 start==================
    """
        AdaBoost最佳参数: {'n_estimators': 100, 'learning_rate': 0.5}
        AdaBoost最佳得分: ~0.86
    """
    model = AdaBoostClassifier(
        n_estimators=100,
        learning_rate=0.5,
        random_state=42,
        algorithm='SAMME'
    )
    model.fit(x_train, y_train)
    # 保存模型
    joblib.dump(model, "../model/【算法6】AdaBoost.pkl")
    # ==================【算法6：AdaBoost】 end==================

    # ==================【算法7：K近邻算法】 start==================
    """
        KNN最佳参数: {'n_neighbors': 5, 'weights': 'distance', 'metric': 'euclidean'}
        KNN最佳得分: ~0.84
    """
    model = KNeighborsClassifier(
        n_neighbors=5,
        weights='distance',
        metric='euclidean'
    )
    model.fit(x_train, y_train)
    # 保存模型
    joblib.dump(model, "../model/【算法7】K近邻.pkl")
    # ==================【算法7：K近邻算法】 end==================

    # ==================【算法8：决策树】 start==================
    """
        决策树最佳参数: {'criterion': 'gini', 'max_depth': 8, 'min_samples_split': 5, 'min_samples_leaf': 2}
        决策树最佳得分: ~0.85
    """
    model = DecisionTreeClassifier(
        criterion='gini',
        max_depth=8,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42
    )
    model.fit(x_train, y_train)
    # 保存模型
    joblib.dump(model, "../model/【算法8】决策树.pkl")
    # ==================【算法8：决策树】 end==================

    # ==================【算法9：朴素贝叶斯】 start==================
    """
        朴素贝叶斯最佳参数: {}
        朴素贝叶斯最佳得分: ~0.82
    """
    model = GaussianNB()
    model.fit(x_train, y_train)
    # 保存模型
    joblib.dump(model, "../model/【算法9】朴素贝叶斯.pkl")
    # ==================【算法9：朴素贝叶斯】 end==================

    # ==================【算法10：神经网络】 start==================
    """
        神经网络最佳参数: {'hidden_layer_sizes': (100, 50), 'activation': 'relu', 'solver': 'adam', 'alpha': 0.0001, 'max_iter': 500}
        神经网络最佳得分: ~0.86
    """
    model = MLPClassifier(
        hidden_layer_sizes=(100, 50),
        activation='relu',
        solver='adam',
        alpha=0.0001,
        max_iter=500,
        random_state=42
    )
    model.fit(x_train, y_train)
    # 保存模型
    joblib.dump(model, "../model/【算法10】神经网络.pkl")
    # ==================【算法10：神经网络】 end==================

    # ==================【算法11：随机梯度下降】 start==================
    """
        SGD最佳参数: {'loss': 'log_loss', 'penalty': 'l2', 'alpha': 0.0001, 'max_iter': 1000}
        SGD最佳得分: ~0.84
    """
    model = SGDClassifier(
        loss='log_loss',  # 使用log损失实现逻辑回归
        penalty='l2',
        alpha=0.0001,
        max_iter=1000,
        random_state=42
    )
    model.fit(x_train, y_train)
    # 保存模型
    joblib.dump(model, "../model/【算法11】随机梯度下降.pkl")
    # ==================【算法11：随机梯度下降】 end==================

    # ==================【算法12：Extra Trees】 start==================
    """
        Extra Trees最佳参数: {'n_estimators': 200, 'max_depth': 10, 'min_samples_split': 2, 'min_samples_leaf': 1}
        Extra Trees最佳得分: ~0.87
    """
    model = ExtraTreesClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42
    )
    model.fit(x_train, y_train)
    # 保存模型
    joblib.dump(model, "../model/【算法12】ExtraTrees.pkl")
    # ==================【算法12：Extra Trees】 end==================


if __name__ == '__main__':
    # 1.获取数据
    data = init("../data/train.csv")

    # 2.探索数据【研究哪些特征对结果比较重要】
    # explore_data(data)

    # 3.特征工程
    new_data = features_extract(data, "ml")

    # 4.机器学习
    ml(new_data)