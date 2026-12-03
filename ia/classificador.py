"""Liga a rede neural aos dados: divide a base, treina, avalia e classifica extratos."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .caracteristicas import Vetorizador
from .dados import CATEGORIAS
from .rede_neural import Historico, RedeNeural, matriz_confusao, relatorio_por_classe

LIMIAR_CONFIANCA = 0.70  # abaixo disso a transação é marcada para revisão


@dataclass
class ConfigTreino:
    neuronios_ocultos: int = 64
    taxa_aprendizado: float = 0.003
    epocas: int = 60
    tamanho_lote: int = 64
    dropout: float = 0.2
    l2: float = 1e-4
    paciencia: int = 8
    semente: int = 42


@dataclass
class Avaliacao:
    acuracia: float
    f1_macro: float
    matriz: np.ndarray
    por_classe: list[dict]
    erros: pd.DataFrame  # exemplos do teste que a rede errou
    n_treino: int
    n_validacao: int
    n_teste: int


@dataclass
class Classificador:
    rede: RedeNeural
    vetorizador: Vetorizador
    historico: Historico | None = None
    avaliacao: Avaliacao | None = None

    def classificar(self, extrato: pd.DataFrame) -> pd.DataFrame:
        X = self.vetorizador.transformar(extrato["descricao"], extrato["valor"])
        probs = self.rede.prever_probabilidades(X)
        resultado = extrato.copy()
        resultado["categoria_prevista"] = [CATEGORIAS[i] for i in probs.argmax(axis=1)]
        resultado["confianca"] = probs.max(axis=1)
        ordem = np.argsort(-probs, axis=1)
        resultado["segunda_opcao"] = [CATEGORIAS[i] for i in ordem[:, 1]]
        resultado["revisar"] = resultado["confianca"] < LIMIAR_CONFIANCA
        return resultado

    def probabilidades(self, descricao: str, valor: float) -> dict[str, float]:
        X = self.vetorizador.transformar([descricao], [valor])
        probs = self.rede.prever_probabilidades(X)[0]
        return {c: float(p) for c, p in zip(CATEGORIAS, probs)}

    def salvar(self, caminho: Path) -> None:
        v = self.vetorizador.para_dict()
        self.rede.salvar(caminho, media_log=v["media_log"], desvio_log=v["desvio_log"])

    @classmethod
    def carregar(cls, caminho: Path) -> "Classificador":
        rede, extras = RedeNeural.carregar(caminho)
        vetorizador = Vetorizador(float(extras["media_log"]), float(extras["desvio_log"]))
        return cls(rede, vetorizador)


def dividir(n: int, semente: int, frac_val: float = 0.15, frac_teste: float = 0.15):
    """Separa índices em treino (70%), validação (15%) e teste (15%)."""
    ordem = np.random.default_rng(semente).permutation(n)
    n_teste = int(n * frac_teste)
    n_val = int(n * frac_val)
    return ordem[n_teste + n_val :], ordem[n_teste : n_teste + n_val], ordem[:n_teste]


def treinar_classificador(base: pd.DataFrame, config: ConfigTreino | None = None, ao_fim_da_epoca=None) -> Classificador:
    config = config or ConfigTreino()
    indice = {c: i for i, c in enumerate(CATEGORIAS)}
    y = base["categoria"].map(indice).to_numpy()
    if np.isnan(y.astype(float)).any():
        raise ValueError("A base de treino tem categorias fora da lista: " + str(set(base["categoria"]) - set(CATEGORIAS)))
    y = y.astype(int)

    i_treino, i_val, i_teste = dividir(len(base), config.semente)
    # A padronização do valor é aprendida só com o treino, para não vazar informação do teste.
    vetorizador = Vetorizador().ajustar(base["valor"].iloc[i_treino])
    X = vetorizador.transformar(base["descricao"], base["valor"])

    rede = RedeNeural(
        n_entrada=X.shape[1],
        n_saida=len(CATEGORIAS),
        camadas_ocultas=(config.neuronios_ocultos,),
        taxa_aprendizado=config.taxa_aprendizado,
        l2=config.l2,
        dropout=config.dropout,
        semente=config.semente,
    )
    historico = rede.treinar(
        X[i_treino], y[i_treino], X[i_val], y[i_val],
        epocas=config.epocas, tamanho_lote=config.tamanho_lote, paciencia=config.paciencia,
        ao_fim_da_epoca=ao_fim_da_epoca,
    )

    probs_teste = rede.prever_probabilidades(X[i_teste])
    prev_teste = probs_teste.argmax(axis=1)
    matriz = matriz_confusao(y[i_teste], prev_teste, len(CATEGORIAS))
    por_classe = relatorio_por_classe(matriz, CATEGORIAS)
    erros_mask = prev_teste != y[i_teste]
    teste = base.iloc[i_teste].reset_index(drop=True)
    erros = teste[erros_mask][["descricao", "valor", "categoria"]].copy()
    erros["prevista"] = [CATEGORIAS[i] for i in prev_teste[erros_mask]]
    erros["confianca"] = probs_teste.max(axis=1)[erros_mask]

    avaliacao = Avaliacao(
        acuracia=float((prev_teste == y[i_teste]).mean()),
        f1_macro=float(np.mean([linha["f1"] for linha in por_classe])),
        matriz=matriz,
        por_classe=por_classe,
        erros=erros.reset_index(drop=True),
        n_treino=len(i_treino),
        n_validacao=len(i_val),
        n_teste=len(i_teste),
    )
    return Classificador(rede, vetorizador, historico, avaliacao)


def gasto_mensal_por_categoria(classificado: pd.DataFrame) -> pd.Series:
    """Média mensal de gasto em cada categoria (meses presentes no extrato)."""
    meses = classificado["data"].dt.to_period("M").nunique() or 1
    total = classificado.groupby("categoria_prevista")["valor"].sum()
    mensal = (total / meses).reindex(CATEGORIAS, fill_value=0.0).astype(float)
    mensal.index.name = "categoria"
    mensal.name = "valor"
    return mensal


def assinaturas_detectadas(classificado: pd.DataFrame) -> pd.DataFrame:
    """Agrupa as transações classificadas como Assinaturas por serviço.

    O serviço é a primeira palavra da descrição. Nomes quase iguais (erro de
    digitação do banco, como "SPOTFY") são juntados ao nome mais frequente.
    O valor mensal é a mediana das cobranças, que é o preço do plano.
    """
    from difflib import SequenceMatcher

    from .caracteristicas import normalizar

    subs = classificado[classificado["categoria_prevista"] == "Assinaturas"].copy()
    if subs.empty:
        return pd.DataFrame(columns=["servico", "valor_mensal", "cobrancas"])
    subs["servico"] = subs["descricao"].map(lambda d: (normalizar(d).split() or ["?"])[0].title())
    def mesmo_servico(a: str, b: str) -> bool:
        a, b = a.lower(), b.lower()
        prefixo = min(len(a), len(b)) >= 4 and (a.startswith(b) or b.startswith(a))  # "Spotifybrasil" x "Spotify"
        return prefixo or SequenceMatcher(None, a, b).ratio() >= 0.8  # "Spotfy" x "Spotify"

    canonico: dict[str, str] = {}
    for nome in subs["servico"].value_counts().index:  # do mais frequente para o menos
        parecido = next((c for c in dict.fromkeys(canonico.values()) if mesmo_servico(nome, c)), None)
        canonico[nome] = parecido or nome
    subs["servico"] = subs["servico"].map(canonico)
    agrupado = subs.groupby("servico").agg(valor_mensal=("valor", "median"), cobrancas=("valor", "size")).reset_index()
    return agrupado.sort_values("valor_mensal", ascending=False).reset_index(drop=True)
