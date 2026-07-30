import torch
from path_setup import PROJECT_ROOT
from config import Config
from tqdm import tqdm
from torch.utils.data import DataLoader,Dataset

# todo 0:加载配置文件和加载分词器
conf = Config()


# todo 1:定义函数, 实现: 加载并处理原始数据.
# 函数功能: 从指定文本文件中加载数据, 处理成'文本内容-标签索引'的元组列表, 供后续数据集封装使用.
#     :param file_path: 原始数据文件路径. 文件内容(每行数据)格式为: '文本\t标签'
#     :return:
#         list: 元素为元组形式, 格式为: [('文本标题', '标签索引'), ('文本标题', '标签索引'), ...]
#         例如: [('体验2D 巅峰 倚天屠龙记十大创新概览', 8), ('六月触发考研“多米诺”--统考专业课指导', 3), ...]
def load_row_data(file_path):
    data = []
    with open(file_path,'r',encoding='utf-8') as f:
        next(f)
        for line in tqdm(f,'loading data...'):
            line = line.strip()
            if not line:
                continue
            text,label,_ = line.split('\t')
            data.append((text,int(label)))
    return data


# todo 2. 自定义数据集类.
# 自定义的数据集类, 封装"文本-标签"数据, 使PyTorch的DataLoader能批量加载.
# 我们自定义的数据集类的作用: 将原始数据(load_raw_data函数的输出结果) 转换为DataLoader可识别的格式.
class TextDataset(Dataset):
    def __init__(self,data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        x,y = self.data[item]
        return x,y


# todo 3. 定义批数据处理函数 collate_fn
# 函数作用: 对DataLoader的一个批次(batch)原始数据进行预处理, 例如: 分词, 填充, 转张量.
#     :param batch: 格式为: [(标题1, 分类索引), (标题2, 分类索引), (text3, label3)...]
#     :return: 包含3个PyTorch张量的元组
#         input_ids: 分词后token的id, 形状为: (batch_size, max_length)
#         attention_mask: 注意力掩码(标记有效token 和 填充token), 形状和 input_ids一致.
#         labels: 批次标签, 形状是: (batch_size, )
def collate_fn(batch):
    # 1.获取文本和标签
    texts = [item[0] for item in batch]
    labels = [item[1] for item in batch]
    # 2.将文本转换为索引号
    token_ids = conf.tokenizer(texts,
                               padding='max_length',
                               truncation=True,
                               max_length=conf.max_len,
                               return_tensors='pt')

    input_ids = token_ids['input_ids']
    attention_mask = token_ids['attention_mask']
    labels = torch.tensor(labels)

    return input_ids,attention_mask,labels


# todo 4. 构建数据加载器
# 函数作用: 构建训练集, 测试集, 验证集的数据加载器, 供模型训练, 评估使用.
#     :return: 包含3个DataLoader的元组, 顺序为: (train_dataloader, dev_dataloader, test_dataloader)
def build_dataloader(batch_size=None):
    train_data = load_row_data(conf.seg_train_data_path)
    test_data = load_row_data(conf.seg_test_data_path)
    dev_data = load_row_data(conf.seg_dev_data_path)

    train_dataset = TextDataset(train_data)
    test_dataset = TextDataset(test_data)
    dev_dataset = TextDataset(dev_data)

    batch_size = conf.batch_size if batch_size is None else batch_size
    train_dataloader = DataLoader(train_dataset,batch_size=batch_size,collate_fn=collate_fn,shuffle=True)
    test_dataloader = DataLoader(test_dataset,batch_size=batch_size,collate_fn=collate_fn,shuffle=False)
    dev_dataloader = DataLoader(dev_dataset,batch_size=batch_size,collate_fn=collate_fn,shuffle=False)

    return train_dataloader,test_dataloader,dev_dataloader

if __name__ == '__main__':
    build_dataloader()
#     模型评估结果:
#  acc:0.84571,precision:0.84818,recall:0.84571,f1:0.84624
# 分类评估报告:
#                precision    recall  f1-score   support
#
#            0       0.85      0.86      0.85       375
#            1       0.80      0.86      0.83       375
#            2       0.81      0.81      0.81       375
#            3       0.90      0.80      0.85       375
#            4       0.92      0.88      0.90       375
#            5       0.72      0.75      0.74       375
#            6       0.95      0.96      0.95       375
#
#     accuracy                           0.85      2625
#    macro avg       0.85      0.85      0.85      2625
# weighted avg       0.85      0.85      0.85      2625
