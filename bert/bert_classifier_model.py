import torch.nn as nn
import torch
from transformers import BertModel
from path_setup import PROJECT_ROOT
from config import Config
from utils import build_dataloader

conf = Config()

class BertClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = BertModel.from_pretrained(conf.bert_path)
        self.dropout = nn.Dropout(p=0.2)
        self.fc = nn.Linear(conf.bert_hidden_dim,conf.class_num)

    def forward(self,input_ids,attention_mask):
        bert_output = self.bert(input_ids=input_ids,attention_mask=attention_mask)
        # output : last_hidden_state  pooler_output
        # print(bert_output)
        x = self.dropout(bert_output.pooler_output)
        logits = self.fc(x)

        return logits

if __name__ == '__main__':
    train_dataloader,test_dataloader,dev_dataloader = build_dataloader()
    model = BertClassifier()
    for input_ids,attention_mask,labels in train_dataloader:
        logits = model(input_ids,attention_mask)
        print(logits)
        break
