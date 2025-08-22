# 公用方法
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from utils.log import Logger
log_obj = Logger(root_path="../", log_name="train")
logger = log_obj.get_logger()
# 删除无用的字段
def drop_bad_param(data):
    # 排除后剩下【31-3=28】个字段
    # 模型准确率：0.9057 + AUC面积：0.8971
    # new_data = data.drop(["Over18", "StandardHours", "EmployeeNumber", "Department", "Education"], axis=1)
    # 模型准确率：0.9085 + AUC面积：0.8944
    # new_data = data.drop(["Over18", "StandardHours", "EmployeeNumber", "Department", "Education","DistanceFromHome"], axis=1)
    # 模型准确率：0.9085 + AUC面积：0.8986
    # new_data = data.drop(["Over18", "StandardHours", "EmployeeNumber", "Department", "Education","JobSatisfaction"], axis=1)
    # 模型准确率：0.9085 + AUC面积：0.8987
    # new_data = data.drop(["Over18", "StandardHours", "EmployeeNumber", "Department", "Education","JobSatisfaction","PerformanceRating"], axis=1)
    # 模型准确率：0.9085 + AUC面积：0.8996
    # new_data = data.drop(["Over18", "StandardHours", "EmployeeNumber", "Department", "Education","JobSatisfaction", "PerformanceRating", "YearsInCurrentRole"], axis=1)
    # 模型准确率：0.9028 + AUC面积：0.9017
    # new_data = data.drop(["Over18", "StandardHours", "EmployeeNumber", "Department", "Education", "JobSatisfaction",
    #                       "PerformanceRating", "YearsInCurrentRole"], axis=1)
    # 模型准确率：0.9028 + AUC面积：0.9036
    new_data = data.drop(["Over18", "StandardHours", "EmployeeNumber", "Department", "Education", "JobSatisfaction",
                          "PerformanceRating", "YearsInCurrentRole", "PercentSalaryHike"], axis=1)

    return new_data


# 寻找最优的[特征组合]
def find_best_param(new_data):
    # ===============有用特征start==================
    # 月收入和总工作年限的比值【公式：月收入/总工作年限】【说明：避免有些人的总工作年限是0，分母不能为0，所以+1】
    new_data["IncomeByWorkYears"] = new_data["MonthlyIncome"] / (new_data["TotalWorkingYears"] + 1)
    # # 年龄分组【使用 pd.cut 将 Age 列的值按照指定区间 [0, 25, 35, 50, 100] 分成四组，并分别标记为 1、2、3、4，代表不同的年龄段】
    new_data["AgeGroup"] = pd.cut(new_data["Age"], bins=[0, 25, 35, 50, 100], labels=[1, 2, 3, 4])
    new_data["TotalExperience"] = new_data["TotalWorkingYears"] + new_data["YearsAtCompany"]
    new_data["IncomeByJobLevel"] = new_data["MonthlyIncome"] / (new_data["JobLevel"] + 1)
    # 年龄与工作经验相关特征组合
    new_data["AgeIncomeRatio"] = new_data["MonthlyIncome"] / (new_data["Age"] + 1)
    new_data["IncomeLevel"] = (pd.qcut(new_data["MonthlyIncome"], q=4, labels=[1, 2, 3, 4], duplicates='drop')
                               .astype(int))
    new_data["CareerStage"] = new_data["Age"] / (new_data["TotalWorkingYears"] + 1)
    new_data['PromotionStagnation'] = new_data['YearsSinceLastPromotion'] / (new_data['YearsAtCompany'] + 1e-5)
    new_data['RecentTraining'] = new_data['TrainingTimesLastYear'] / (new_data['YearsAtCompany'] + 1)
    new_data['CommuteStress'] = pd.cut(new_data['DistanceFromHome'],
                                       bins=[0, 2, 5, 10, 20, 100],
                                       labels=[1, 2, 3, 4, 5]).astype(int)
    new_data['WorkIntensity'] = new_data['JobInvolvement'] * new_data['OverTime'].map({'Yes': 1, 'No': 0})  # 工作强度
    # BusinessTravel序数编码
    business_travel_mapping = {'Non-Travel': 0, 'Travel_Rarely': 1, 'Travel_Frequently': 2}
    new_data['BusinessTravel_Ordinal'] = new_data['BusinessTravel'].map(business_travel_mapping)
    # 4.4 压力指标
    new_data['WorkPressure'] = (new_data['OverTime'].map({'Yes': 1, 'No': 0}) +
                                new_data['BusinessTravel_Ordinal'] +
                                (6 - new_data['WorkLifeBalance'])) / 3  # 工作压力
    # ===============有用特征end==================


def data_preprocessing(file_path, encoding="UTF-8"):
    # 读取指定文件
    return pd.read_csv(file_path, encoding=encoding)


# 计时装饰器
def timer(func):
    def wrapper(*args, **kwargs):
        start_time = time.time()
        logger.info(f"开始执行 {func.__name__}...")

        result = func(*args, **kwargs)

        end_time = time.time()
        logger.info(f"{func.__name__} 执行完成，耗时: {end_time - start_time:.2f} 秒\n")
        return result

    return wrapper


# 对数据进行独热编码处理
def one_hot(data, fields, type):
    """
        参数:
            data: 输入的数据，通常为包含多个字段的数组或列表
            fields: 需要进行独热编码的字段索引或字段名列表
            type: 编码类型，指定处理方式或数据类型

        返回值:
            处理后的数据，其中指定字段已被转换为独热编码格式
    """
    global nd_data, encoder

    if type == "ml":
        # 1.创建热编码对象
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        # 2.对数据进行学习和转换
        nd_data = encoder.fit_transform(data[fields])
        # 3.保存热编码对象
        joblib.dump(encoder, "../model/one_hot.pkl")
    elif type == "em":
        # 1.加载热编码对象
        encoder = joblib.load("../model/one_hot.pkl")
        # 2.对数据进行转换
        nd_data = encoder.transform(data[fields])

    # 获取列名
    encode_feature_names = encoder.get_feature_names_out(fields)
    # 转成DataFrame
    df_data = pd.DataFrame(nd_data, columns=encode_feature_names)
    return df_data


def data_processing(new_data, type):
    """
        功能：划分数据集 + 数据标准化处理
        参数说明：
            new_data: 处理后的数据集
            type: 处理类型 ("ml"=机器学习训练阶段, "em"=模型评估阶段)
        返回值：
            x_test, x_train, y_test, y_train
    """
    # 1- 获取特征
    x_train = new_data.iloc[:, 1:]
    # 2- 获取目标值[Attrition]
    y_train = new_data.iloc[:, 0]

    # 3- 标准化处理
    if type == "ml":
        # 1- 创建标准化对象
        transformer = StandardScaler()
        # 2- 对[特征]进行学习和转换
        x_train = transformer.fit_transform(x_train)
        # 3- 保存标准化对象
        joblib.dump(transformer, "../model/transformer.pkl")
    elif type == "em":
        # 1- 加载标准化对象
        transformer = joblib.load("../model/transformer.pkl")
        # 2- 对[特征]进行转换
        x_train = transformer.transform(x_train)

    return x_train, y_train


# 特征工程
@timer
def features_extract(new_data, type):
    # 1.寻找最优的[特征组合]
    find_best_param(new_data)

    # 2.拆分[字符串类型]+[数值类型]
    int_fields = new_data.select_dtypes(exclude=["object"]).columns
    str_fields = new_data.select_dtypes(include=["object"]).columns

    # 3.热编码处理：针对[字符串类型]
    ont_hot_data = one_hot(new_data, str_fields, type)

    # 4.将[热编码后字符串]
    new_data = pd.concat([new_data[int_fields], ont_hot_data], axis=1)

    # 5.【用于排查问题】
    # print(f"int类型的字段为:{int_fields}, 数量为:{len(int_fields)}")
    # print(f"object类型的字段为:{str_fields}, 数量为:{len(str_fields)}")
    # print(f"热编码后的字段个数：{len(ont_hot_data.columns)}")
    # print(f"原数据和热编码数据合并后的字段个数：{len(new_data.columns)}")
    # print(f"特征提取完成，所有字段：{new_data.columns}")

    return new_data