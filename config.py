import json
import torch
from transformers import BertTokenizer
import datetime
from pathlib import Path


class Config():
    def __init__(self):
        self.project_dir = Path(__file__).resolve().parent
        self.bert_dir = self.project_dir / 'bert'
        self.original_data_path = self.project_dir / 'original_data'
        self.class_path = self.project_dir / 'data_processed' / 'class_list.txt'
        if self.class_path.exists():
            with open(self.class_path,'r',encoding='utf-8') as f:
                self.class_list = json.load(f)
                # print(self.class_list)
        else:
            self.class_list = []
            print('分类列表不存在')

        self.balanced_data_path = self.project_dir / 'data_processed' / 'balanced_data.csv'

        self.data_path = self.project_dir / 'data_processed' / 'balanced_data.csv'

        self.train_data_path = self.project_dir / 'data_processed' / 'train_data.csv'
        self.test_data_path = self.project_dir / 'data_processed' / 'test_data.csv'
        self.dev_data_path = self.project_dir / 'data_processed' / 'dev_data.csv'

        self.seg_train_data_path = self.project_dir / 'data_splited' / 'train_data.tsv'
        self.seg_test_data_path = self.project_dir / 'data_splited' / 'test_data.tsv'
        self.seg_dev_data_path = self.project_dir / 'data_splited' / 'dev_data.tsv'

        self.stop_data_path = self.project_dir / 'data_splited' / 'stopwords.txt'

        self.save_model_path = self.project_dir / 'save_model'
        #fasttext
        self.ft_data_path = './ft_data'
        #bert
        self.bert_path = self.bert_dir / 'bert-base-chinese'
        self.tokenizer = BertTokenizer.from_pretrained(self.bert_path)
        self.bert_log_dir = self.bert_dir / 'log'
        self.bert_best_model_path = self.save_model_path / 'bert_best_classifier.pt'
        self.bert_last_model_path = self.save_model_path / 'bert_last_classifier.pt'
        self.log_path = self.bert_log_dir / f'log_{datetime.datetime.now().strftime("%Y%m%d")}.txt'

        # BERT compression: source teacher and generated models use the shared
        # project save_model directory, with distinct names for each feature.
        self.teacher_model_path = self.bert_best_model_path
        self.distill_best_model_path = self.save_model_path / 'bert_distill_bilstm_best.pt'
        self.distill_last_model_path = self.save_model_path / 'bert_distill_bilstm_last.pt'
        self.pruning_model_path = self.save_model_path / 'bert_pruned_classifier.pt'
        self.quantization_model_path = self.save_model_path / 'bert_quantized_classifier.pt'
        self.pruning_amount = 0.2
        self.quantization_device = 'cpu'
        self.quantization_dtype = torch.qint8

        self.bert_hidden_dim = 768
        self.class_num = len(self.class_list)
        self.epochs = 8
        self.batch_size = 256
        self.max_len = 64
        self.lr = 2e-5
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        self.vocab_size = self.tokenizer.vocab_size
        self.embedding_dim = 128
        self.hidden_size = 128
        self.num_layers = 2
        self.dropout = 0.2
        # Keep student-model training independent from BERT fine-tuning settings.
        self.distill_lr = 1e-3
        self.distill_epochs = 20
        self.distill_batch_size = 128
        self.distill_temperature = 2.0
        self.distill_alpha = 0.3

    def ensure_bert_directories(self):
        self.bert_log_dir.mkdir(parents=True, exist_ok=True)
        self.save_model_path.mkdir(parents=True, exist_ok=True)

