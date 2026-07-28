from config import Config
import pandas as pd
from sklearn.model_selection import train_test_split

config = Config()
data = pd.read_csv('../data/Nlpcc2013Train_NoNone.tsv',sep=',')
data = data.rename(columns={"标签":"label","文本":"text"})
train_data, test_data = train_test_split(data, test_size=0.3, random_state=42)
test_data,dev_data = train_test_split(test_data, test_size=0.5, random_state=42)
print(f'测试集大小:{test_data.count()}')
print(f'验证集大小:{dev_data.count()}')
print(f'训练集大小:{train_data.count()}')