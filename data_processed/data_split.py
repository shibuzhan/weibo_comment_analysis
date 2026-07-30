import jieba

from config import Config
from sklearn.model_selection import train_test_split
import pandas as pd
from matplotlib import pyplot as plt


plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文字体：黑体
plt.rcParams['axes.unicode_minus'] = False    # 正确显示负号
from data_EDA import print_data_info

conf = Config()
def data_split():
    df = pd.read_csv(conf.balanced_data_path, sep=',', encoding='utf-8')
    print_data_info(df, '划分前数据')
    train_df,temp_df = train_test_split(df,
                                        test_size=0.3,
                                        random_state=100,
                                        stratify=df['label']
                                        )
    test_df,dev_df = train_test_split(temp_df,
                                        test_size=0.5,
                                        random_state=100,
                                        stratify=temp_df['label']
                                        )
    print_data_info(train_df, '训练集')
    print_data_info(test_df, '测试集')
    print_data_info(dev_df, '验证集')

    train_df[['label','text']].to_csv(conf.train_data_path, index=False, encoding='utf-8')
    test_df[['label','text']].to_csv(conf.test_data_path, index=False, encoding='utf-8')
    dev_df[['label','text']].to_csv(conf.dev_data_path, index=False, encoding='utf-8')


def cut_sentence(s):
    return ' '.join(jieba.lcut(s))

def get_data_cut(read_path,save_path):
    data = pd.read_csv(read_path, sep=',',encoding='utf-8')
    # apply series的自定义处理函数 会将每一行的元素作为参数传入，返回值作为新的一列
    data['words'] = data['text'].apply(cut_sentence)
    data['label_id'] = data['label'].apply(lambda label: conf.class_list.index(label))

    data[['text','label_id','words']].to_csv(save_path,sep='\t', index=False,encoding='utf-8')



if __name__ == '__main__':
    data_split()
    get_data_cut(conf.train_data_path,conf.seg_train_data_path)
    get_data_cut(conf.test_data_path,conf.seg_test_data_path)
    get_data_cut(conf.dev_data_path,conf.seg_dev_data_path)


