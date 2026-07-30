import os
import json
import torch
from transformers import BertTokenizer
import datetime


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
        #fasttext
        self.ft_data_path = './ft_data'
        #bert
        self.bert_path = 'D:/my_pycharm_project/comment_analysis/bert/bert-base-chinese'
        self.tokenizer = BertTokenizer.from_pretrained(self.bert_path)
        self.bert_best_model_path = self.save_model_path+'/bert_best_classifier.pt'
        self.bert_last_model_path = self.save_model_path+'/bert_last_classifier.pt'
        self.log_path = f'./log/log_{datetime.datetime.now().strftime("%Y%m%d")}.txt'

        self.bert_hidden_dim = 768
        self.class_num = len(self.class_list)
        self.epochs = 8
        self.batch_size = 256
        self.max_len = 64
        self.lr = 2e-5
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'


