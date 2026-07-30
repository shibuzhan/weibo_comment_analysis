import torch

from path_setup import PROJECT_ROOT
from config import Config
from utils import build_dataloader
from bert_classifier_model import BertClassifier
from torch.nn import CrossEntropyLoss
from torch.optim import AdamW
from tqdm import tqdm
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,classification_report

conf = Config()

def model2train(train_dataloader,dev_dataloader,model:BertClassifier):
    loss_f = CrossEntropyLoss()
    optimizer = AdamW(model.parameters(),lr=conf.lr)

    best_score = 0
    total_item = 0
    for epoch in range(conf.epochs):
        model.train()
        total_loss,total_item_epoch,y_pre_list,y_true_list = 0,0,[],[]
        for i,(input_ids,attention_mask,labels) in enumerate(tqdm(train_dataloader,f'模型训练中...Epoch {epoch+1}')):
            input_ids = input_ids.to(conf.device)
            attention_mask = attention_mask.to(conf.device)
            labels = labels.to(conf.device)
            # 1.前向传播
            logits = model(input_ids, attention_mask)
            # print(logits)
            # print(labels)
            # 2.计算损失
            loss = loss_f(logits, labels)
            # 3.梯度清零
            optimizer.zero_grad()
            # 4.反向传播
            loss.backward()
            # 5.参数更新
            optimizer.step()
            # 更新训练日志参数
            total_loss += loss.item()
            total_item_epoch += 1
            y_pre = torch.argmax(logits,dim=-1)
            # print(y_pre)
            y_pre_list.extend(y_pre.cpu().tolist())
            y_true_list.extend(labels.cpu().tolist())
            total_item += 1

            # 每50步或者批次末尾
            if total_item % 10 == 0 or (i+1) == len(train_dataloader):
                avg_loss = total_loss / total_item_epoch
                acc = accuracy_score(y_true_list,y_pre_list)
                f1 = f1_score(y_true_list,y_pre_list,average='weighted')
                # 打印日志
                print(f'epoch:{epoch+1},迭代次数：{total_item},loss：{avg_loss:.5f},acc:{acc:.5f},f1:{f1:.5f}')
                total_loss,total_item_epoch,y_pre_list,y_true_list = 0,0,[],[]

                with open(conf.log_path,'a',encoding='utf-8') as f:
                    f.write(f'epoch:{epoch + 1},迭代次数：{total_item},loss：{avg_loss:.5f},acc:{acc:.5f},f1:{f1:.5f}\n')

            if total_item % 25 == 0 or (i+1) == len(train_dataloader):
                acc,precision,recall,f1,report = model2eval(dev_dataloader,model,conf.device)
                # print(
                #     f'模型评估结果:\n acc:{acc:.5f},precision:{precision:.5f},recall:{recall:.5f},f1:{f1:.5f}')
                print(f'分类评估报告:\n {report}')

                with open(conf.log_path, 'a', encoding='utf-8') as f:
                    f.write('模型验证结果:\n')
                    f.write(f'acc:{acc:.5f}, precision:{precision:.5f}, recall:{recall:.5f},f1: {f1:.5f}\n')
                    f.write(f'分类评估报告:\n {report}\n')

                if f1 > best_score:
                    best_score = f1
                    torch.save(model,conf.bert_best_model_path)
                print(f'best_score: {best_score}')
                model.train()


    torch.save(model,conf.bert_last_model_path)


def model2eval(dev_dataloader,model,device):
    model.eval()
    y_pre_list,y_true_list = [],[]
    with torch.no_grad():
        for i , (input_ids,attention_mask,labels) in enumerate(tqdm(dev_dataloader,desc='模型验证中...')):
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            logits = model(input_ids,attention_mask)
            y_pre = torch.argmax(logits,dim=-1)
            y_pre_list.extend(y_pre.cpu().tolist())
            y_true_list.extend(labels.cpu().tolist())

    acc = accuracy_score(y_true_list,y_pre_list)
    precision = precision_score(y_true_list,y_pre_list,average='weighted')
    recall = recall_score(y_true_list,y_pre_list,average='weighted')
    f1 = f1_score(y_true_list,y_pre_list,average='weighted')
    report = classification_report(y_true_list,y_pre_list)

    return acc,precision,recall,f1,report



def main():
    train_dataloader,test_dataloader,dev_dataloader = build_dataloader()
    model = BertClassifier().to(conf.device)
    model2train(train_dataloader,dev_dataloader,model)
    best_model = torch.load(
        conf.bert_best_model_path,
        map_location=conf.device,
        weights_only=False
    )
    best_model = best_model.to(conf.device)

    acc, precision, recall, f1, report = model2eval(
        test_dataloader, best_model, conf.device
    )
    print(f'模型评估结果:\n acc:{acc:.5f},precision:{precision:.5f},recall:{recall:.5f},f1:{f1:.5f}')
    print(f'分类评估报告:\n {report}')

if __name__ == '__main__':
    main()
