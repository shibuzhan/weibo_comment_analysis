"""Unified inference functions for every trained classifier in the project."""

from __future__ import annotations

import importlib
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import jieba
import joblib
import torch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
BERT_DIR = PROJECT_ROOT / "bert"
for import_path in (PROJECT_ROOT, BERT_DIR):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from config import Config


conf = Config()

MODEL_NAMES = {
    "rf": "随机森林 + TF-IDF",
    "fasttext-char": "FastText（字级）",
    "fasttext-word": "FastText（词级）",
    "bert": "原始 BERT",
    "bert-distill": "BERT 蒸馏 BiLSTM",
    "bert-pruned": "BERT 剪枝",
    "bert-quantized": "BERT 动态量化",
    "llm-deepseek": "DeepSeek 大语言模型",
}


def _require_text(data: dict[str, Any]) -> str:
    text = data.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("请求体必须包含非空字符串字段 text")
    return text.strip()


@lru_cache(maxsize=1)
def _load_rf():
    model = joblib.load(conf.save_model_path / "rf_model.pkl")
    vectorizer = joblib.load(conf.save_model_path / "tfidf.pkl")
    return model, vectorizer


@lru_cache(maxsize=2)
def _load_fasttext(model_name: str):
    import fasttext

    paths = {
        "fasttext-char": conf.save_model_path / "fasttext_char_auto.bin",
        "fasttext-word": conf.save_model_path / "fasttext_word_auto.bin",
    }
    return fasttext.load_model(str(paths[model_name]))


@lru_cache(maxsize=4)
def _load_bert(model_name: str):
    """Lazily load a checkpoint so starting the API does not load every BERT."""
    checkpoint_paths = {
        "bert": conf.bert_best_model_path,
        "bert-distill": conf.distill_best_model_path,
        "bert-pruned": conf.pruning_model_path,
        "bert-quantized": conf.quantization_model_path,
    }
    if model_name == "bert-distill":
        # The checkpoint stores the complete module, so its class must be importable.
        importlib.import_module("bilstm_classifier")
    else:
        from checkpoint_compat import register_legacy_bert_classifier_module

        register_legacy_bert_classifier_module()

    device = "cpu" if model_name == "bert-quantized" else conf.device
    model = torch.load(checkpoint_paths[model_name], map_location=device, weights_only=False)
    model = model.to(device)
    model.eval()
    return model, device


def _result(
    text: str, predictions: list[dict[str, str | float]], model_name: str
) -> dict[str, Any]:
    """Keep the top label for compatibility and expose the full sorted distribution."""
    return {
        "text": text,
        "label": str(predictions[0]["label"]),
        "model": model_name,
        "predictions": predictions,
    }


def _sorted_predictions(
    labels: list[str], probabilities: list[float]
) -> list[dict[str, str | float]]:
    pairs = sorted(zip(labels, probabilities), key=lambda item: item[1], reverse=True)
    return [
        {"label": label, "probability": round(float(probability), 6)}
        for label, probability in pairs
    ]


def _predict_rf(text: str) -> dict[str, str]:
    model, vectorizer = _load_rf()
    words = " ".join(jieba.lcut(text))
    vector = vectorizer.transform([words])
    probabilities = model.predict_proba(vector)[0].tolist()
    labels = [conf.class_list[int(label_id)] for label_id in model.classes_]
    return _result(text, _sorted_predictions(labels, probabilities), "rf")


def _predict_fasttext(text: str, model_name: str) -> dict[str, str]:
    model = _load_fasttext(model_name)
    words = " ".join(text) if model_name == "fasttext-char" else " ".join(jieba.lcut(text))
    labels, probabilities = model.predict(words, k=-1)
    clean_labels = [label.removeprefix("__label__") for label in labels]
    return _result(text, _sorted_predictions(clean_labels, probabilities.tolist()), model_name)


def _predict_bert(text: str, model_name: str) -> dict[str, str]:
    model, device = _load_bert(model_name)
    encoded = conf.tokenizer(
        text,
        max_length=conf.max_len,
        truncation=True,
        padding=True,
        return_tensors="pt",
    )
    with torch.inference_mode():
        logits = model(
            encoded["input_ids"].to(device),
            encoded["attention_mask"].to(device),
        )
        probabilities = torch.softmax(logits, dim=-1)[0].cpu().tolist()
    return _result(text, _sorted_predictions(conf.class_list, probabilities), model_name)


def prepare_model(model_name: str) -> None:
    """Load a local model before timing one prediction request.

    Cached loaders make this a no-op after the first request.  Keeping the
    loading step separate lets the API report prediction time without model
    initialization time.
    """
    if model_name == "rf":
        _load_rf()
    elif model_name.startswith("fasttext"):
        _load_fasttext(model_name)
    elif model_name.startswith("bert"):
        _load_bert(model_name)


def predict(data: dict[str, Any], model_name: str = "rf") -> dict[str, Any]:
    """Predict one text using any supported model.

    Parameters use the classroom API's JSON format: ``{"text": "..."}``.
    """
    if model_name not in MODEL_NAMES:
        supported = ", ".join(MODEL_NAMES)
        raise ValueError(f"不支持的模型 {model_name}，可选值：{supported}")

    text = _require_text(data)
    if model_name == "rf":
        return _predict_rf(text)
    if model_name.startswith("fasttext"):
        return _predict_fasttext(text, model_name)
    if model_name == "llm-deepseek":
        from LLM.predict import predict_llm

        return predict_llm({"text": text})
    return _predict_bert(text, model_name)
