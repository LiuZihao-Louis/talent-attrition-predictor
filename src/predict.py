import os

import joblib
import pandas as pd
# 中文乱码解决的固定套路
from pylab import mpl
from sklearn.metrics import accuracy_score, \
    precision_score, recall_score, f1_score, roc_auc_score

from utils.common_utils import data_processing, features_extract, timer, data_preprocessing, drop_bad_param
from utils.log import Logger

mpl.rcParams["font.sans-serif"] = ["SimHei"]
mpl.rcParams["axes.unicode_minus"] = False
pd.set_option('display.max_columns', None)

log_obj = Logger(root_path="../", log_name="predict")
logger = log_obj.get_logger()


def init(file_path):
    # 1.获取源数据
    data = data_preprocessing(file_path)
    # 2.排除【无相关】的特征
    new_data = drop_bad_param(data)
    # 3.将test2.csv的【目标值】移动到【字段的第一个位置】
    new_data = pd.concat([new_data.iloc[:, -1], new_data.iloc[:, :-1]], axis=1)

    return new_data


@timer
def predict_unknown(new_data):
    """
        ----------------【算法2】逻辑回归.pkl start----------------
        模型名称：【算法2】逻辑回归.pkl
        ——>模型准确率：0.9114285714285715
        精确率：0.7894736842105263
        召回率：0.5660377358490566
        F1值：0.6593406593406593
        ——>AUC面积：0.9055968489930756
        ----------------【算法2】逻辑回归.pkl end----------------
    """

    # 1- 划分数据集 + 数据标准化处理
    x_test, y_test = data_processing(new_data, "em")

    # 查找model文件夹中所有模型名称，文件名包含"算法"
    model_name_list = [model_name for model_name in os.listdir("../model") if "算法" in model_name]

    # 遍历模型，评估每个模型的性能，并添加序号
    for model_name in model_name_list:
        # 加载模型
        model = joblib.load("../model/" + model_name)
        # 预测值
        y_predict = model.predict(x_test)
        # 预测概率
        y_predict_proba = model.predict_proba(x_test)
        # 打印评估结果
        logger.info(f"----------------{model_name} start----------------")
        logger.info(f"模型名称：{model_name}")
        logger.info(f"——>模型准确率：{accuracy_score(y_test, y_predict)}")
        logger.info(f"精确率：{precision_score(y_test, y_predict)}")
        logger.info(f"召回率：{recall_score(y_test, y_predict)}")
        logger.info(f"F1值：{f1_score(y_test, y_predict)}")
        logger.info(f"——>AUC面积：{roc_auc_score(y_test, y_predict_proba[:, 1])}")
        logger.info(f"----------------{model_name} end----------------\n")


if __name__ == '__main__':
    # 1- 获取数据
    data = init("../data/test2.csv")

    # 2- 特征工程
    new_data = features_extract(data, "em")

    # 3- 未知数据预测
    y_predict = predict_unknown(new_data)