"""RF03 - Algoritmo Genético implementado do zero (só numpy).

Problema: montar o orçamento do próximo mês que alcance a meta de economia
com o menor "desconforto" possível para a pessoa.

Cromossomo (genes mistos):
  * um gene real por categoria: a fração de corte daquela categoria,
    entre 0 e o corte máximo permitido para ela;
  * um gene binário por assinatura detectada: 1 = cancelar, 0 = manter.

Como há genes contínuos e binários ao mesmo tempo, e a penalidade por não
bater a meta não é suave, este é um problema em que um algoritmo genético
é uma escolha natural.

Função de avaliação: custo = desconforto + penalidade por faltar dinheiro
para a meta + penalidade leve por cortar além do necessário.
Aptidão (fitness) = 1 / (1 + custo / meta): quanto maior, melhor (máximo 1).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

# Quanto "dói" cortar cada categoria e quanto dela pode ser cortado em um mês.
# Valores escolhidos pelo grupo; a pessoa pode protegê-las pelo pedido em texto.
PESO_DESCONFORTO = {
    "Moradia": 6.0,
    "Alimentação": 2.0,
    "Transporte": 1.5,
    "Saúde": 5.0,
    "Educação": 4.0,
    "Lazer": 1.0,
    "Compras": 0.8,
    "Assinaturas": 0.0,  # tratada pelos genes binários
}
CORTE_MAXIMO = {
    "Moradia": 0.10,
    "Alimentação": 0.35,
    "Transporte": 0.35,
    "Saúde": 0.10,
    "Educação": 0.15,
    "Lazer": 0.70,
    "Compras": 0.70,
    "Assinaturas": 0.0,
}
PESO_CANCELAR_ASSINATURA = 0.6  # desconforto por real de assinatura cancelada (dá para assinar de novo depois)
PENALIDADE_FALTA = 5.0  # cada real que falta para a meta custa 5
PENALIDADE_EXCESSO = 0.3  # cortar além da meta é um sacrifício desnecessário


@dataclass
class Problema:
    categorias: list[str]
    gasto_atual: np.ndarray  # R$/mês por categoria
    corte_max: np.ndarray  # fração máxima de corte por categoria
    peso: np.ndarray  # desconforto por categoria
    meta: float  # economia desejada em R$/mês
    assinaturas: list[str] = field(default_factory=list)
    valor_assinatura: np.ndarray = field(default_factory=lambda: np.zeros(0))
    peso_assinatura: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def n_reais(self) -> int:
        return len(self.categorias)

    @property
    def n_binarios(self) -> int:
        return len(self.assinaturas)

    @property
    def economia_maxima(self) -> float:
        return float(self.gasto_atual @ self.corte_max + self.valor_assinatura[self.peso_assinatura < np.inf].sum())


def montar_problema(
    gasto_por_categoria: dict[str, float],
    meta: float,
    assinaturas: dict[str, float] | None = None,
    protegidas: list[str] | None = None,
    preferidas: list[str] | None = None,
    assinaturas_manter: list[str] | None = None,
) -> Problema:
    """Traduz os dados e o pedido interpretado pelo LLM em um problema de otimização."""
    protegidas = set(protegidas or [])
    preferidas = set(preferidas or [])
    manter = {m.lower() for m in (assinaturas_manter or [])}
    categorias = list(gasto_por_categoria)
    gasto = np.array([gasto_por_categoria[c] for c in categorias], dtype=float)
    corte = np.array([0.0 if c in protegidas else CORTE_MAXIMO.get(c, 0.3) for c in categorias])
    peso = np.array([PESO_DESCONFORTO.get(c, 2.0) * (0.5 if c in preferidas else 1.0) for c in categorias])

    nomes = list((assinaturas or {}).keys())
    valores = np.array([assinaturas[n] for n in nomes], dtype=float) if nomes else np.zeros(0)
    pesos_ass = []
    for nome in nomes:
        if "Assinaturas" in protegidas or any(m in nome.lower() or nome.lower() in m for m in manter):
            pesos_ass.append(np.inf)  # proibido cancelar
        elif "Assinaturas" in preferidas:
            pesos_ass.append(PESO_CANCELAR_ASSINATURA * 0.5)
        else:
            pesos_ass.append(PESO_CANCELAR_ASSINATURA)
    return Problema(categorias, gasto, corte, peso, float(meta), nomes, valores, np.array(pesos_ass, dtype=float))


@dataclass
class Avaliado:
    custo: float
    aptidao: float
    economia: float
    desconforto: float
    falta: float


def avaliar(problema: Problema, reais: np.ndarray, binarios: np.ndarray) -> Avaliado:
    economia_cat = problema.gasto_atual * reais
    cancelar = binarios.astype(bool)
    economia = float(economia_cat.sum() + problema.valor_assinatura[cancelar].sum())
    # Desconforto quadrático na fração cortada: cortes pequenos e espalhados
    # doem menos que um corte grande em uma única categoria.
    desconforto = float((problema.peso * economia_cat * reais).sum() * 2.0)
    pesos_ass = problema.peso_assinatura[cancelar]
    if np.isinf(pesos_ass).any():
        desconforto = float("inf")
    else:
        desconforto += float((pesos_ass * problema.valor_assinatura[cancelar]).sum())
    falta = max(0.0, problema.meta - economia)
    excesso = max(0.0, economia - problema.meta)
    custo = desconforto + PENALIDADE_FALTA * falta + PENALIDADE_EXCESSO * excesso
    escala = max(problema.meta, 1.0)
    aptidao = 0.0 if np.isinf(custo) else 1.0 / (1.0 + custo / escala)
    return Avaliado(custo, aptidao, economia, desconforto, falta)


@dataclass
class ConfigAG:
    tamanho_populacao: int = 80
    max_geracoes: int = 300
    taxa_cruzamento: float = 0.9
    taxa_mutacao: float = 0.15
    tamanho_torneio: int = 3
    elitismo: int = 2
    paciencia: int = 50  # gerações sem melhora até parar
    semente: int = 1


@dataclass
class ResultadoAG:
    reais: np.ndarray
    binarios: np.ndarray
    avaliacao: Avaliado
    historico_melhor: list[float]
    historico_media: list[float]
    geracoes: int
    motivo_parada: str
    segundos: float

    def tabela(self, problema: Problema) -> list[dict]:
        cancelado = float(problema.valor_assinatura[self.binarios.astype(bool)].sum())
        linhas = []
        for i, c in enumerate(problema.categorias):
            atual = float(problema.gasto_atual[i])
            economia = atual * self.reais[i]
            if c == "Assinaturas":  # o corte desta categoria vem das assinaturas canceladas
                economia += min(cancelado, atual)
            linhas.append({
                "categoria": c,
                "gasto_atual": atual,
                "corte_pct": economia / atual * 100 if atual else 0.0,
                "orcamento": atual - economia,
                "economia": economia,
            })
        return linhas

    def assinaturas_canceladas(self, problema: Problema) -> list[tuple[str, float]]:
        return [
            (problema.assinaturas[j], float(problema.valor_assinatura[j]))
            for j in range(problema.n_binarios)
            if self.binarios[j]
        ]


class AlgoritmoGenetico:
    def __init__(self, problema: Problema, config: ConfigAG | None = None):
        self.p = problema
        self.c = config or ConfigAG()
        self.rng = np.random.default_rng(self.c.semente)

    # ---------- população ----------
    def _populacao_inicial(self):
        n = self.c.tamanho_populacao
        reais = self.rng.random((n, self.p.n_reais)) * self.p.corte_max
        binarios = (self.rng.random((n, self.p.n_binarios)) < 0.3).astype(np.int8)
        binarios[:, np.isinf(self.p.peso_assinatura)] = 0  # nunca cancela as protegidas
        return reais, binarios

    def _avaliar_todos(self, reais, binarios):
        return [avaliar(self.p, r, b) for r, b in zip(reais, binarios)]

    # ---------- operadores ----------
    def _torneio(self, aptidoes: np.ndarray) -> int:
        competidores = self.rng.integers(0, len(aptidoes), self.c.tamanho_torneio)
        return int(competidores[np.argmax(aptidoes[competidores])])

    def _cruzar(self, r1, b1, r2, b2):
        if self.rng.random() >= self.c.taxa_cruzamento:
            return r1.copy(), b1.copy(), r2.copy(), b2.copy()
        # Genes reais: cruzamento BLX-alfa (filhos podem cair um pouco fora do intervalo dos pais).
        alfa = 0.3
        menor, maior = np.minimum(r1, r2), np.maximum(r1, r2)
        amplitude = maior - menor
        f1 = self.rng.uniform(menor - alfa * amplitude, maior + alfa * amplitude)
        f2 = self.rng.uniform(menor - alfa * amplitude, maior + alfa * amplitude)
        # Genes binários: cruzamento uniforme.
        mascara = self.rng.random(len(b1)) < 0.5
        g1 = np.where(mascara, b1, b2)
        g2 = np.where(mascara, b2, b1)
        return f1, g1, f2, g2

    def _mutar(self, reais, binarios):
        muta_r = self.rng.random(len(reais)) < self.c.taxa_mutacao
        reais = reais + muta_r * self.rng.normal(0.0, 0.15, len(reais)) * self.p.corte_max
        muta_b = self.rng.random(len(binarios)) < self.c.taxa_mutacao
        binarios = np.where(muta_b, 1 - binarios, binarios).astype(np.int8)
        return reais, binarios

    def _reparar(self, reais, binarios):
        reais = np.clip(reais, 0.0, self.p.corte_max)
        binarios = binarios.copy()
        binarios[np.isinf(self.p.peso_assinatura)] = 0
        return reais, binarios

    # ---------- laço principal ----------
    def executar(self, ao_fim_da_geracao=None) -> ResultadoAG:
        inicio = time.perf_counter()
        reais, binarios = self._populacao_inicial()
        avaliados = self._avaliar_todos(reais, binarios)
        hist_melhor, hist_media = [], []
        melhor_aptidao = -1.0
        sem_melhora = 0
        motivo = f"atingiu o limite de {self.c.max_geracoes} gerações"
        geracao = 0

        for geracao in range(1, self.c.max_geracoes + 1):
            aptidoes = np.array([a.aptidao for a in avaliados])
            hist_melhor.append(float(aptidoes.max()))
            hist_media.append(float(aptidoes.mean()))
            if ao_fim_da_geracao:
                ao_fim_da_geracao(geracao, hist_melhor, hist_media)

            if aptidoes.max() > melhor_aptidao + 1e-7:
                melhor_aptidao = float(aptidoes.max())
                sem_melhora = 0
            else:
                sem_melhora += 1
                if sem_melhora >= self.c.paciencia:
                    motivo = f"{self.c.paciencia} gerações sem melhora"
                    break

            # Elitismo: os melhores passam direto para a próxima geração.
            elite = np.argsort(-aptidoes)[: self.c.elitismo]
            novos_r = [reais[i].copy() for i in elite]
            novos_b = [binarios[i].copy() for i in elite]
            while len(novos_r) < self.c.tamanho_populacao:
                p1, p2 = self._torneio(aptidoes), self._torneio(aptidoes)
                f1, g1, f2, g2 = self._cruzar(reais[p1], binarios[p1], reais[p2], binarios[p2])
                for f, g in ((f1, g1), (f2, g2)):
                    f, g = self._mutar(f, g)
                    f, g = self._reparar(f, g)
                    novos_r.append(f)
                    novos_b.append(g)
            reais = np.array(novos_r[: self.c.tamanho_populacao])
            binarios = np.array(novos_b[: self.c.tamanho_populacao], dtype=np.int8)
            avaliados = self._avaliar_todos(reais, binarios)

        aptidoes = np.array([a.aptidao for a in avaliados])
        i_melhor = int(np.argmax(aptidoes))
        return ResultadoAG(
            reais=reais[i_melhor],
            binarios=binarios[i_melhor],
            avaliacao=avaliados[i_melhor],
            historico_melhor=hist_melhor,
            historico_media=hist_media,
            geracoes=geracao,
            motivo_parada=motivo,
            segundos=time.perf_counter() - inicio,
        )


def solucao_corte_uniforme(problema: Problema) -> tuple[np.ndarray, np.ndarray, Avaliado]:
    """Linha de base para comparação: o mesmo percentual de corte em tudo que pode ser cortado.

    É o que uma pessoa faria sem otimização ("corta 15% de tudo").
    """
    elegivel = problema.corte_max > 0
    base = problema.gasto_atual[elegivel].sum()
    pct = min(problema.meta / base, 1.0) if base > 0 else 0.0
    reais = np.where(elegivel, np.minimum(pct, problema.corte_max), 0.0)
    binarios = np.zeros(problema.n_binarios, dtype=np.int8)
    return reais, binarios, avaliar(problema, reais, binarios)
