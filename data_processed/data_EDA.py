from config import Config
import torch
import pandas as pd
import json
import os
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文字体：黑体
plt.rcParams['axes.unicode_minus'] = False    # 正确显示负号

conf = Config()
def data_eda(filename):
    data = pd.read_csv(f"{conf.original_data_path}/{filename}",sep=',',encoding='utf-8')
    data.rename(columns={'标签':'label','文本':'text'},inplace=True)
    if not os.path.exists(conf.class_path):
        with open(conf.class_path,'w',encoding='utf-8') as f:
            class_list = data['label'].unique().tolist()
            json.dump(class_list,f)
            # print('已新建分类列表')
    else:
        # print('列表已存在')
        class_list = conf.class_list

    data['text_length'] = data['text'].str.len()
    print_data_info(data,filename)


def print_data_info(data,filename):
    label_num = len(conf.class_list)
    print(f'分类个数：{label_num}')
    print(data)
    # print(class_list)
    # print(label_num) #7
    all_rows = len(data)
    print(f'总样本数:{all_rows}')
    label_count = Counter(data['label'])

    # print(label_count) #Counter({'like': 1224, 'disgust': 1004, 'sadness': 838, 'happiness': 728, 'anger': 718, 'surprise': 310, 'fear': 115})
    for label, count in label_count.items():
        print(f'{label}的样本量为{count},占比为{count / all_rows:.2f}')
    print(f"句子长度均值:{data['text_length'].mean()}")
    print(f"句子长度标准差:{data['text_length'].std()}")
    print(f"句子长度最大值:{data['text_length'].max()}")
    print(f"句子长度最小值:{data['text_length'].min()}")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 20))
    sns.countplot(
        x='label',
        data=data,
        order=conf.class_list,
        ax=ax1
    )
    ax1.bar_label(ax1.containers[0])
    ax1.set_title('各类别样本数量')

    sns.stripplot(
        x='label',
        y='text_length',
        data=data,
        order=conf.class_list,
        ax=ax2
    )
    ax2.set_title('各类别文本长度')

    fig.suptitle(filename)
    plt.show()

if __name__ == '__main__':
    data_eda('Nlpcc2013Train_NoNone.tsv')
    # 分类个数：7
    # like的样本量为1224,占比为0.25
    # sadness的样本量为838,占比为0.17
    # anger的样本量为718,占比为0.15
    # happiness的样本量为728,占比为0.15
    # surprise的样本量为310,占比为0.06
    # disgust的样本量为1004,占比为0.20
    # fear的样本量为115,占比为0.02
    # 句子长度均值:26.499493619607048
    # 句子长度标准差:21.643055454796066
    # 句子长度最大值:185
    # 句子长度最小值:1
    data_eda('Nlpcc2014Train_NoNone.tsv')
    # 分类个数：7
    # like的样本量为4921,占比为0.28
    # disgust的样本量为3433,占比为0.19
    # surprise的样本量为901,占比为0.05
    # happiness的样本量为3192,占比为0.18
    # fear的样本量为332,占比为0.02
    # sadness的样本量为2787,占比为0.16
    # anger的样本量为2138,占比为0.12
    # 句子长度均值:27.831281066425667
    # 句子长度标准差:22.964119623151163
    # 句子长度最大值:185
    # 句子长度最小值:1