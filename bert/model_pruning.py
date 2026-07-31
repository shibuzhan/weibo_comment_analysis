import torch
from torch.nn.utils import prune

from path_setup import PROJECT_ROOT
from config import Config
from checkpoint_compat import register_legacy_bert_classifier_module
from train import model2eval
from utils import build_dataloader


conf = Config()


def model_sparsity(model):
    total, zeros = 0, 0
    for layer in model.bert.encoder.layer:
        for linear_layer in (layer.attention.self.query, layer.attention.self.key):
            weights = linear_layer.weight
            total += weights.numel()
            zeros += (weights == 0).sum().item()
    return zeros / total


def prune_model(model, amount=None):
    amount = conf.pruning_amount if amount is None else amount
    parameters = [
        (linear_layer, 'weight')
        for layer in model.bert.encoder.layer
        for linear_layer in (layer.attention.self.query, layer.attention.self.key)
    ]
    prune.global_unstructured(parameters, pruning_method=prune.L1Unstructured, amount=amount)
    for module, parameter_name in parameters:
        prune.remove(module, parameter_name)
    return model


def main():
    conf.ensure_bert_directories()
    _, test_dataloader, _ = build_dataloader()
    register_legacy_bert_classifier_module()
    model = torch.load(conf.bert_best_model_path, map_location=conf.device, weights_only=False).to(conf.device)
    before = model2eval(test_dataloader, model, conf.device)
    pruned_model = prune_model(model)
    after = model2eval(test_dataloader, pruned_model, conf.device)
    torch.save(pruned_model, conf.pruning_model_path)
    print(f'before pruning f1={before[3]:.5f}')
    print(f'after pruning f1={after[3]:.5f}, sparsity={model_sparsity(pruned_model):.2%}')


if __name__ == '__main__':
    main()
#     before pruning f1=0.84624
#     after pruning f1=0.84657, sparsity=20.00%
