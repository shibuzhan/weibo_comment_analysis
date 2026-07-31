"""Compatibility for full model checkpoints saved before `bert` became a package."""

import sys

from path_setup import PROJECT_ROOT
import bert_classifier_model


def register_legacy_bert_classifier_module():
    """Allow torch.load to resolve old `bert_classifier_model.BertClassifier` checkpoints."""
    sys.modules.setdefault('bert_classifier_model', bert_classifier_model)
