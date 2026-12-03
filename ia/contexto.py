"""Monta o JSON de resultados que o LLM recebe para escrever o relatório e responder perguntas.

Os números saem daqui, nunca do modelo: ele só redige e explica.
"""
from __future__ import annotations

import pandas as pd

from . import algoritmo_genetico as ag


def origem_da_meta(pedido: dict) -> str:
    meta = float(pedido.get("meta_economia_mensal", 0.0))
    calculo = pedido.get("calculo_da_meta", "")
    # O cálculo só vale se ainda bate com a meta: a pessoa pode ter mudado a meta à mão na aba 3.
    if calculo.endswith(f"= {meta:.2f} por mês") or calculo.startswith(f"{meta:.2f} por mês"):
        return calculo
    return f"{meta:.2f} por mês, definida pela pessoa"


def como_o_algoritmo_decide(problema: ag.Problema, protegidas: list[str], preferidas: list[str]) -> dict:
    proibidas = [n for n, p in zip(problema.assinaturas, problema.peso_assinatura) if p == float("inf")]
    return {
        "assinaturas_que_a_pessoa_pediu_para_manter (o algoritmo é proibido de cancelar)": proibidas,
        "regra": "o algoritmo procura a combinação de cortes que atinge a meta com a menor pontuação de desconforto; "
                 "cortar categorias com peso alto dói mais, e cortar muito uma só categoria dói mais que vários cortes pequenos",
        "peso_de_desconforto_por_categoria": {c: round(float(p), 2) for c, p in zip(problema.categorias, problema.peso)},
        "corte_maximo_permitido_pct": {c: round(float(m) * 100) for c, m in zip(problema.categorias, problema.corte_max)},
        "categorias_protegidas_pela_pessoa": protegidas,
        "categorias_preferidas_pela_pessoa (peso pela metade)": preferidas,
        "assinaturas": "cancelar uma assinatura tem peso baixo (0,6 por real), porque dá para assinar de novo depois",
    }


def montar_contexto(
    renda: float,
    gastos: pd.Series,
    pedido: dict,
    classificado: pd.DataFrame,
    acuracia_teste: float,
    resultado_ag: dict | None = None,
) -> dict:
    """`resultado_ag` tem as chaves problema, resultado e uniforme, como a interface guarda."""
    total = float(gastos.sum())
    revisar = classificado.loc[classificado["revisar"], "descricao"].drop_duplicates()
    ctx = {
        "renda_mensal": round(float(renda), 2),
        "gasto_total_mensal": round(total, 2),
        "saldo_atual": round(float(renda) - total, 2),
        "gasto_por_categoria": {k: round(float(v), 2) for k, v in gastos.items()},
        "pedido": pedido,
        "origem_da_meta": origem_da_meta(pedido),
        "rede_neural": {
            "transacoes": int(len(classificado)),
            "confianca_media": round(float(classificado["confianca"].mean()), 3),
            "para_revisar": int(classificado["revisar"].sum()),
            "exemplos_para_revisar": revisar.head(5).tolist(),
            "acuracia_no_teste": round(float(acuracia_teste), 3),
        },
    }
    if resultado_ag:
        pr, res = resultado_ag["problema"], resultado_ag["resultado"]
        _, _, uni = resultado_ag["uniforme"]
        ctx["algoritmo_genetico"] = {
            "meta": round(pr.meta, 2),
            "economia_obtida": round(res.avaliacao.economia, 2),
            "meta_atingida": bool(res.avaliacao.falta < 1),
            # Só as categorias com corte, da maior para a menor: modelos pequenos
            # omitiam itens quando recebiam a lista inteira com cortes de 0%.
            "cortes": [
                {"categoria": l["categoria"], "gasto_atual": round(l["gasto_atual"], 2),
                 "novo_orcamento": round(l["orcamento"], 2), "corte_pct": round(l["corte_pct"], 1)}
                for l in sorted(res.tabela(pr), key=lambda l: -l["corte_pct"])
                if l["corte_pct"] >= 0.1
            ],
            "categorias_sem_corte": [l["categoria"] for l in res.tabela(pr) if l["corte_pct"] < 0.1],
            "assinaturas_canceladas": [[n, round(v, 2)] for n, v in res.assinaturas_canceladas(pr)],
            "geracoes": res.geracoes,
            "comparacao_corte_uniforme": {
                "pontuacao_desconforto_ag (sem unidade, menor é melhor)": round(res.avaliacao.custo, 1),
                "pontuacao_desconforto_uniforme (sem unidade, menor é melhor)": round(uni.custo, 1),
                "economia_do_corte_uniforme_em_reais": round(uni.economia, 2),
            },
            "como_o_algoritmo_decide": como_o_algoritmo_decide(
                pr, pedido.get("categorias_protegidas", []), pedido.get("categorias_preferidas", [])
            ),
        }
    return ctx
