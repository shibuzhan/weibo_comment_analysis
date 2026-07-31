import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from torch.nn import CrossEntropyLoss, KLDivLoss
from torch.optim import AdamW
from tqdm import tqdm

from path_setup import PROJECT_ROOT
from config import Config
from bilstm_classifier import BilstmClassifier
from checkpoint_compat import register_legacy_bert_classifier_module
from utils import build_dataloader


conf = Config()


def model2eval(dataloader, model, device):
    model.eval()
    predictions, labels_all = [], []
    with torch.no_grad():
        for input_ids, attention_mask, labels in tqdm(dataloader, desc='Evaluating'):
            logits = model(input_ids.to(device), attention_mask.to(device))
            predictions.extend(torch.argmax(logits, dim=-1).cpu().tolist())
            labels_all.extend(labels.cpu().tolist())
    return (
        accuracy_score(labels_all, predictions),
        precision_score(labels_all, predictions, average='weighted', zero_division=0),
        recall_score(labels_all, predictions, average='weighted', zero_division=0),
        f1_score(labels_all, predictions, average='weighted', zero_division=0),
        classification_report(labels_all, predictions, zero_division=0),
    )


def model2distill(train_dataloader, dev_dataloader, teacher_model, student_model):
    soft_loss_fn = KLDivLoss(reduction='batchmean')
    hard_loss_fn = CrossEntropyLoss()
    optimizer = AdamW(student_model.parameters(), lr=conf.distill_lr)
    best_score = 0.0
    temperature, alpha = conf.distill_temperature, conf.distill_alpha

    for epoch in range(conf.distill_epochs):
        student_model.train()
        teacher_model.eval()
        total_loss, predictions, labels_all = 0.0, [], []
        for input_ids, attention_mask, labels in tqdm(train_dataloader, desc=f'Distilling epoch {epoch + 1}'):
            input_ids, attention_mask, labels = (input_ids.to(conf.device), attention_mask.to(conf.device), labels.to(conf.device))
            with torch.no_grad():
                teacher_logits = teacher_model(input_ids, attention_mask)
            student_logits = student_model(input_ids, attention_mask)
            soft_loss = soft_loss_fn(
                torch.log_softmax(student_logits / temperature, dim=-1),
                torch.softmax(teacher_logits / temperature, dim=-1),
            )
            hard_loss = hard_loss_fn(student_logits, labels)
            loss = alpha * soft_loss * temperature ** 2 + (1 - alpha) * hard_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            predictions.extend(torch.argmax(student_logits, dim=-1).detach().cpu().tolist())
            labels_all.extend(labels.cpu().tolist())

        train_f1 = f1_score(labels_all, predictions, average='weighted', zero_division=0)
        metrics = model2eval(dev_dataloader, student_model, conf.device)
        log_line = f'distill epoch={epoch + 1}, loss={total_loss / len(train_dataloader):.5f}, train_f1={train_f1:.5f}, dev_f1={metrics[3]:.5f}'
        print(log_line)
        with open(conf.log_path, 'a', encoding='utf-8') as log_file:
            log_file.write(log_line + '\n')
        if metrics[3] > best_score:
            best_score = metrics[3]
            torch.save(student_model, conf.distill_best_model_path)

    torch.save(student_model, conf.distill_last_model_path)


def main():
    conf.ensure_bert_directories()
    train_dataloader, test_dataloader, dev_dataloader = build_dataloader(batch_size=conf.distill_batch_size)
    register_legacy_bert_classifier_module()
    teacher_model = torch.load(conf.teacher_model_path, map_location=conf.device, weights_only=False).to(conf.device)
    student_model = BilstmClassifier().to(conf.device)
    model2distill(train_dataloader, dev_dataloader, teacher_model, student_model)
    metrics = model2eval(test_dataloader, student_model, conf.device)
    print(f'test acc={metrics[0]:.5f}, precision={metrics[1]:.5f}, recall={metrics[2]:.5f}, f1={metrics[3]:.5f}')
    print(metrics[4])


if __name__ == '__main__':
    main()
