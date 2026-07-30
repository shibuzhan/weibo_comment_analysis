import os
import json

class Config():
    def __init__(self):
        self.original_data_path = '../original_data'
        self.class_path = '../data_processed/class_list.txt'
        if os.path.exists(self.class_path):
            with open(self.class_path,'r',encoding='utf-8') as f:
                self.class_list = json.load(f)
                # print(self.class_list)
        else:
            self.class_list = []
            print('分类列表不存在')

        self.balanced_data_path = '../data_processed/balanced_data.csv'

        self.data_path = '../data_processed/balanced_data/csv'

        self.train_data_path = '../data_processed/train_data.csv'
        self.test_data_path = '../data_processed/test_data.csv'
        self.dev_data_path = '../data_processed/dev_data.csv'

        self.seg_train_data_path = '../data_splited/train_data.tsv'
        self.seg_test_data_path = '../data_splited/test_data.tsv'
        self.seg_dev_data_path = '../data_splited/dev_data.tsv'

        self.stop_data_path = '../data_splited/stopwords.txt'

        self.save_model_path = '../save_model'

        self.ft_data_path = './ft_data'
