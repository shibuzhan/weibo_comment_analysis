import torch
from torch.ao.quantization import quantize_dynamic

from path_setup import PROJECT_ROOT
from config import Config
from checkpoint_compat import register_legacy_bert_classifier_module
from train import model2eval
from utils import build_dataloader


conf = Config()


def quantize_model(model):
    return quantize_dynamic(model.to(conf.quantization_device), {torch.nn.Linear}, dtype=conf.quantization_dtype)


def main():
    conf.ensure_bert_directories()
    _, test_dataloader, _ = build_dataloader()
    register_legacy_bert_classifier_module()
    model = torch.load(conf.bert_best_model_path, map_location=conf.quantization_device, weights_only=False)
    quantized_model = quantize_model(model)
    metrics = model2eval(test_dataloader, quantized_model, conf.quantization_device)
    torch.save(quantized_model, conf.quantization_model_path)
    print(f'quantized model: acc={metrics[0]:.5f}, precision={metrics[1]:.5f}, recall={metrics[2]:.5f}, f1={metrics[3]:.5f}')


if __name__ == '__main__':
    main()
    # quantized model: acc=0.75848, precision=0.78819, recall=0.75848, f1=0.75697
