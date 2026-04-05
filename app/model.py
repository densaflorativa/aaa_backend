import time
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel

MODEL_NAME = "sergeyzh/rubert-mini-frida"


class EmbeddingModel:
    def __init__(self):
        self.tokenizer = None
        self.model = None
        # выбираем устройство — если есть GPU, используем его
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def load(self):
        print(f"Загружаю модель {MODEL_NAME} на устройство: {self.device}")
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModel.from_pretrained(MODEL_NAME)
        self.model.to(self.device)
        self.model.eval()
        print("Модель загружена")

    def _mean_pool(self, token_embeddings, attention_mask):
        # усредняем эмбеддинги токенов, игнорируя паддинг через маску
        mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * mask_expanded, 1) / torch.clamp(mask_expanded.sum(1), min=1e-9)

    def embed(self, text: str):
        t0 = time.perf_counter()

        encoded = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}

        with torch.no_grad():
            output = self.model(**encoded)

        embedding = self._mean_pool(output.last_hidden_state, encoded["attention_mask"])
        # нормализуем, чтобы векторы были единичной длины (нужно для косинусного сходства)
        embedding = torch.nn.functional.normalize(embedding, p=2, dim=1)

        inference_ms = (time.perf_counter() - t0) * 1000
        return embedding[0].cpu().numpy().tolist(), inference_ms


embedding_model = EmbeddingModel()
