"""RF02 - Rede Neural Artificial implementada do zero (só numpy).

Perceptron multicamadas (MLP) que classifica cada transação do extrato em uma
das categorias de gasto.

Arquitetura padrão: entrada (1025) -> oculta (64, ReLU, dropout) -> saída
(8, softmax). Treino por retropropagação com entropia cruzada, regularização
L2, otimizador Adam em minilotes e parada antecipada pela perda de validação.
Nenhuma biblioteca de aprendizado de máquina é usada: o passo para frente,
os gradientes e o otimizador estão escritos abaixo.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, z)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)  # estabilidade numérica
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def entropia_cruzada(probs: np.ndarray, y: np.ndarray) -> float:
    n = len(y)
    return float(-np.log(probs[np.arange(n), y] + 1e-12).mean())


@dataclass
class Historico:
    perda_treino: list[float] = field(default_factory=list)
    perda_validacao: list[float] = field(default_factory=list)
    acuracia_treino: list[float] = field(default_factory=list)
    acuracia_validacao: list[float] = field(default_factory=list)
    melhor_epoca: int = 0
    parou_cedo: bool = False


class RedeNeural:
    def __init__(
        self,
        n_entrada: int,
        n_saida: int,
        camadas_ocultas: tuple[int, ...] = (64,),
        taxa_aprendizado: float = 0.003,
        l2: float = 1e-4,
        dropout: float = 0.2,
        semente: int = 42,
    ):
        self.n_entrada = n_entrada
        self.n_saida = n_saida
        self.camadas_ocultas = tuple(camadas_ocultas)
        self.taxa_aprendizado = taxa_aprendizado
        self.l2 = l2
        self.dropout = dropout
        self.rng = np.random.default_rng(semente)

        tamanhos = [n_entrada, *self.camadas_ocultas, n_saida]
        self.W: list[np.ndarray] = []
        self.b: list[np.ndarray] = []
        for entrada, saida in zip(tamanhos, tamanhos[1:]):
            # Inicialização de He, adequada para ReLU.
            self.W.append(self.rng.normal(0.0, np.sqrt(2.0 / entrada), size=(entrada, saida)))
            self.b.append(np.zeros(saida))

        # Estado do Adam (primeiro e segundo momentos de cada parâmetro).
        self._m = [np.zeros_like(p) for p in self.W + self.b]
        self._v = [np.zeros_like(p) for p in self.W + self.b]
        self._passo = 0

    # ---------- passo para frente ----------
    def _frente(self, X: np.ndarray, treinando: bool):
        ativacoes = [X]
        mascaras = []
        a = X
        for i in range(len(self.W) - 1):
            z = a @ self.W[i] + self.b[i]
            a = relu(z)
            if treinando and self.dropout > 0:
                mascara = (self.rng.random(a.shape) >= self.dropout) / (1.0 - self.dropout)
                a = a * mascara
            else:
                mascara = None
            mascaras.append(mascara)
            ativacoes.append(a)
        probs = softmax(a @ self.W[-1] + self.b[-1])
        return probs, ativacoes, mascaras

    def prever_probabilidades(self, X: np.ndarray) -> np.ndarray:
        probs, _, _ = self._frente(X, treinando=False)
        return probs

    def prever(self, X: np.ndarray) -> np.ndarray:
        return self.prever_probabilidades(X).argmax(axis=1)

    # ---------- retropropagação ----------
    def _gradientes(self, X: np.ndarray, y: np.ndarray):
        n = len(y)
        probs, ativacoes, mascaras = self._frente(X, treinando=True)
        delta = probs.copy()
        delta[np.arange(n), y] -= 1.0  # derivada de softmax + entropia cruzada
        delta /= n

        grad_W = [np.zeros_like(w) for w in self.W]
        grad_b = [np.zeros_like(b) for b in self.b]
        for i in reversed(range(len(self.W))):
            grad_W[i] = ativacoes[i].T @ delta + self.l2 * self.W[i]
            grad_b[i] = delta.sum(axis=0)
            if i > 0:
                delta = delta @ self.W[i].T
                if mascaras[i - 1] is not None:
                    delta = delta * mascaras[i - 1]
                delta = delta * (ativacoes[i] > 0)  # derivada da ReLU
        return grad_W, grad_b

    def _adam(self, grad_W, grad_b, beta1=0.9, beta2=0.999, eps=1e-8):
        self._passo += 1
        params = self.W + self.b
        grads = grad_W + grad_b
        for k, (p, g) in enumerate(zip(params, grads)):
            self._m[k] = beta1 * self._m[k] + (1 - beta1) * g
            self._v[k] = beta2 * self._v[k] + (1 - beta2) * g * g
            m_hat = self._m[k] / (1 - beta1**self._passo)
            v_hat = self._v[k] / (1 - beta2**self._passo)
            p -= self.taxa_aprendizado * m_hat / (np.sqrt(v_hat) + eps)

    def treinar(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epocas: int = 60,
        tamanho_lote: int = 64,
        paciencia: int = 8,
        ao_fim_da_epoca=None,
    ) -> Historico:
        historico = Historico()
        melhor_perda = np.inf
        melhores_pesos = None
        sem_melhora = 0
        for epoca in range(epocas):
            ordem = self.rng.permutation(len(y))
            for inicio in range(0, len(y), tamanho_lote):
                lote = ordem[inicio : inicio + tamanho_lote]
                grad_W, grad_b = self._gradientes(X[lote], y[lote])
                self._adam(grad_W, grad_b)

            p_treino = self.prever_probabilidades(X)
            p_val = self.prever_probabilidades(X_val)
            historico.perda_treino.append(entropia_cruzada(p_treino, y))
            historico.perda_validacao.append(entropia_cruzada(p_val, y_val))
            historico.acuracia_treino.append(float((p_treino.argmax(1) == y).mean()))
            historico.acuracia_validacao.append(float((p_val.argmax(1) == y_val).mean()))
            if ao_fim_da_epoca:
                ao_fim_da_epoca(epoca + 1, epocas, historico)

            if historico.perda_validacao[-1] < melhor_perda - 1e-4:
                melhor_perda = historico.perda_validacao[-1]
                melhores_pesos = ([w.copy() for w in self.W], [b.copy() for b in self.b])
                historico.melhor_epoca = epoca + 1
                sem_melhora = 0
            else:
                sem_melhora += 1
                if sem_melhora >= paciencia:
                    historico.parou_cedo = True
                    break

        if melhores_pesos is not None:
            self.W, self.b = melhores_pesos
        return historico

    # ---------- persistência ----------
    def salvar(self, caminho: Path, **extras) -> None:
        dados = {f"W{i}": w for i, w in enumerate(self.W)}
        dados.update({f"b{i}": b for i, b in enumerate(self.b)})
        dados["camadas_ocultas"] = np.array(self.camadas_ocultas)
        for chave, valor in extras.items():
            dados["extra_" + chave] = np.array(valor)
        Path(caminho).parent.mkdir(parents=True, exist_ok=True)
        np.savez(caminho, **dados)

    @classmethod
    def carregar(cls, caminho: Path) -> tuple["RedeNeural", dict]:
        dados = np.load(caminho, allow_pickle=False)
        ocultas = tuple(int(x) for x in dados["camadas_ocultas"])
        n_camadas = len(ocultas) + 1
        W = [dados[f"W{i}"] for i in range(n_camadas)]
        rede = cls(W[0].shape[0], W[-1].shape[1], ocultas)
        rede.W = W
        rede.b = [dados[f"b{i}"] for i in range(n_camadas)]
        extras = {k[len("extra_") :]: dados[k] for k in dados.files if k.startswith("extra_")}
        return rede, extras


# ---------- métricas de avaliação (RF06) ----------
def matriz_confusao(y_real: np.ndarray, y_prev: np.ndarray, n_classes: int) -> np.ndarray:
    m = np.zeros((n_classes, n_classes), dtype=int)
    for r, p in zip(y_real, y_prev):
        m[r, p] += 1
    return m


def relatorio_por_classe(matriz: np.ndarray, nomes: list[str]) -> list[dict]:
    linhas = []
    for i, nome in enumerate(nomes):
        vp = matriz[i, i]
        previstos = matriz[:, i].sum()
        reais = matriz[i, :].sum()
        precisao = vp / previstos if previstos else 0.0
        revocacao = vp / reais if reais else 0.0
        f1 = 2 * precisao * revocacao / (precisao + revocacao) if precisao + revocacao else 0.0
        linhas.append(
            {"categoria": nome, "precisao": precisao, "revocacao": revocacao, "f1": f1, "suporte": int(reais)}
        )
    return linhas
