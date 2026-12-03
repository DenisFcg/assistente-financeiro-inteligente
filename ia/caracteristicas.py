"""Transforma a descrição e o valor de cada transação em um vetor numérico.

A rede neural só entende números. Cada descrição vira um vetor de tamanho fixo
pelo "truque do hashing": palavras, pares de palavras e trigramas de letras
são espalhados em DIM posições por uma função de hash estável (crc32).
Os trigramas deixam a rede tolerante a erros de digitação ("DROGASL" ainda
compartilha "DRO", "ROG", "OGA" com "DROGASIL"). O valor entra como log,
padronizado com a média e o desvio da base de treino.
"""
from __future__ import annotations

import re
import unicodedata
import zlib

import numpy as np

DIM = 1024


def normalizar(texto: str) -> str:
    t = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode().upper()
    t = re.sub(r"\d+", " ", t)  # códigos de loja e de transação não ajudam
    t = re.sub(r"[^A-Z]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def termos(texto_normalizado: str) -> list[str]:
    palavras = [p for p in texto_normalizado.split() if len(p) > 1]
    resultado = ["p:" + p for p in palavras]
    resultado += ["d:" + a + "_" + b for a, b in zip(palavras, palavras[1:])]
    for p in palavras:
        marcada = f"#{p}#"
        resultado += ["t:" + marcada[i : i + 3] for i in range(len(marcada) - 2)]
    return resultado


def _posicao(termo: str) -> int:
    return zlib.crc32(termo.encode()) % DIM


class Vetorizador:
    """Guarda a padronização do valor aprendida no treino para reusar depois."""

    def __init__(self, media_log: float = 0.0, desvio_log: float = 1.0):
        self.media_log = media_log
        self.desvio_log = desvio_log

    @property
    def n_caracteristicas(self) -> int:
        return DIM + 1

    def ajustar(self, valores) -> "Vetorizador":
        logs = np.log1p(np.abs(np.asarray(valores, dtype=float)))
        self.media_log = float(logs.mean())
        self.desvio_log = float(logs.std() or 1.0)
        return self

    def transformar(self, descricoes, valores) -> np.ndarray:
        descricoes = list(descricoes)
        valores = np.asarray(valores, dtype=float)
        X = np.zeros((len(descricoes), DIM + 1), dtype=np.float64)
        for i, descricao in enumerate(descricoes):
            for termo in termos(normalizar(descricao)):
                X[i, _posicao(termo)] += 1.0
            norma = np.linalg.norm(X[i, :DIM])
            if norma > 0:
                X[i, :DIM] /= norma
        X[:, DIM] = (np.log1p(np.abs(valores)) - self.media_log) / self.desvio_log
        return X

    def para_dict(self) -> dict:
        return {"media_log": self.media_log, "desvio_log": self.desvio_log}

    @classmethod
    def de_dict(cls, d: dict) -> "Vetorizador":
        return cls(float(d["media_log"]), float(d["desvio_log"]))
