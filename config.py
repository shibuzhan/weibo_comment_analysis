import os
import json

class Config():
    def __init__(self):
        self.original_datapath = '../original_data'
        self.class_path = '../data_processed/class_list.txt'
        if os.path.exists(self.class_path):
            with open(self.class_path,'r',encoding='utf-8') as f:
                self.class_list = json.load(f)
                # print(self.class_list)
        else:
            self.class_list = []
            print('分类列表不存在')

        self.balanced_datapath = '../data_processed/balanced_data.csv'