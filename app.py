"""Interface do Assistente Financeiro Inteligente (RF05).

Rodar:  streamlit run app.py
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ia import algoritmo_genetico as ag
from ia.classificador import (
    LIMIAR_CONFIANCA,
    ConfigTreino,
    assinaturas_detectadas,
    gasto_mensal_por_categoria,
    treinar_classificador,
)
from ia.contexto import montar_contexto as contexto_llm
from ia.dados import CATEGORIAS, gerar_base_treino, gerar_extrato_exemplo, ler_extrato
from ia.llm import (
    BATERIA_PEDIDOS,
    ErroLLM,
    ProvedorClaude,
    ProvedorOffline,
    ProvedorOllama,
    conferir_pedido,
    gerar_relatorio,
    interpretar_pedido,
    listar_modelos_ollama,
    responder_pergunta,
)

st.set_page_config(page_title="Assistente Financeiro Inteligente", page_icon="💰", layout="wide")

CORES = dict(zip(CATEGORIAS, px.colors.qualitative.Set2))
EXEMPLOS_PEDIDO = [
    "Quero juntar 3 mil reais em 6 meses para uma viagem, sem mexer no aluguel.",
    "Preciso guardar R$ 1.000 por mês. Pode cortar delivery e compras, mas não quero largar a academia nem a Netflix.",
    "Quero economizar 12% da minha renda para montar uma reserva de emergência.",
]
ss = st.session_state


def moeda(valor: float) -> str:
    return "R$ " + f"{valor:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


# ---------------------------------------------------------------------------
# Recursos com cache
# ---------------------------------------------------------------------------
@st.cache_data
def base_treino() -> pd.DataFrame:
    return gerar_base_treino()


@st.cache_resource(show_spinner="Treinando a rede neural pela primeira vez...")
def classificador_padrao():
    return treinar_classificador(base_treino(), ConfigTreino())


@st.cache_data
def extrato_exemplo_csv() -> bytes:
    return gerar_extrato_exemplo().to_csv(index=False).encode("utf-8")


@st.cache_data(ttl=30, show_spinner=False)
def modelos_ollama() -> list[str]:
    return listar_modelos_ollama()


def limpar_resultados() -> None:
    for chave in ("pedido", "resultado_ag", "relatorio", "avaliacao_ag", "bateria_llm"):
        ss.pop(chave, None)
    ss.chat = []


ss.setdefault("clf", None)
ss.setdefault("versao", 0)  # muda quando o extrato ou a rede mudam
ss.setdefault("chat", [])
if ss.clf is None:
    ss.clf = classificador_padrao()
clf = ss.clf

# ---------------------------------------------------------------------------
# Barra lateral: renda e modelo de linguagem
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Configurações")
    renda = st.number_input("Renda mensal líquida (R$)", min_value=0.0, value=7200.0, step=100.0, format="%.2f")

    st.subheader("Modelo de linguagem (LLM)")
    preferencia = st.radio(
        "Provedor",
        ["Automático", "Claude (API da Anthropic)", "Ollama (modelo local)", "Offline (sem LLM)"],
        help="Automático usa o Claude se houver chave; senão o Ollama, se houver modelo baixado; senão o modo offline.",
    )
    chave_api = st.text_input(
        "Chave da API da Anthropic",
        type="password",
        help="Opcional se a variável de ambiente ANTHROPIC_API_KEY já estiver definida. Não é salva em disco.",
    )
    disponiveis = modelos_ollama()
    modelo_local = st.selectbox("Modelo do Ollama", disponiveis) if disponiveis else None
    tem_chave = bool(chave_api or os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))

    provedor = ProvedorOffline()
    aviso_provedor = None
    if preferencia in ("Automático", "Claude (API da Anthropic)") and tem_chave:
        provedor = ProvedorClaude(chave_api or None)
    elif preferencia in ("Automático", "Ollama (modelo local)") and disponiveis:
        provedor = ProvedorOllama(modelo_local)
    elif preferencia == "Claude (API da Anthropic)":
        aviso_provedor = "Informe a chave da API para usar o Claude."
    elif preferencia == "Ollama (modelo local)":
        aviso_provedor = "Nenhum modelo do Ollama encontrado. Rode `ollama pull qwen2.5:3b` e recarregue a página."

    if provedor.e_llm:
        st.success(f"Usando: {provedor.nome}")
    else:
        st.warning("Modo offline: o pedido é lido por regras e o relatório usa um modelo de texto fixo. "
                   "Para cumprir o RF04, use o Claude ou o Ollama.")
    if aviso_provedor:
        st.info(aviso_provedor)

    st.divider()
    st.caption("Projeto V2 de Inteligência Artificial: RNA, Algoritmo Genético, IA Generativa e LLM em uma só aplicação.")

# ---------------------------------------------------------------------------
# Cabeçalho
# ---------------------------------------------------------------------------
st.title("💰 Assistente Financeiro Inteligente")
st.write(
    "Envie o extrato do banco. A **rede neural** separa os gastos por categoria, o **LLM** entende o que você quer "
    "economizar, o **algoritmo genético** monta o orçamento que chega na meta com o menor sacrifício e a **IA "
    "generativa** explica o plano."
)

abas = st.tabs(["1. Dados", "2. Rede neural", "3. Pedido (LLM)", "4. Algoritmo genético", "5. Relatório (IA)", "6. Avaliação"])

# ---------------------------------------------------------------------------
# 1. Dados (RF01)
# ---------------------------------------------------------------------------
with abas[0]:
    st.subheader("Entrada de dados")
    col_fonte, col_formato = st.columns([2, 3])
    with col_fonte:
        fonte = st.radio("De onde vêm as transações?", ["Extrato de exemplo (3 meses)", "Enviar meu CSV"], horizontal=True)
        arquivo = None
        if fonte == "Enviar meu CSV":
            arquivo = st.file_uploader("Arquivo CSV do extrato", type=["csv"])
    with col_formato:
        st.markdown(
            "**Formato do CSV:** colunas `data`, `descricao` e `valor`, separadas por vírgula ou ponto e vírgula. "
            "Datas em `AAAA-MM-DD` ou `DD/MM/AAAA`. Valores negativos são lidos como despesas."
        )
        st.download_button("Baixar o extrato de exemplo", extrato_exemplo_csv(), "extrato_exemplo.csv", "text/csv")

    chave_fonte = ("exemplo",) if arquivo is None else ("csv", arquivo.name, arquivo.size)
    if fonte == "Enviar meu CSV" and arquivo is None:
        chave_fonte = ss.get("chave_fonte", ("exemplo",))
    if ss.get("chave_fonte") != chave_fonte:
        try:
            ss.extrato = ler_extrato(extrato_exemplo_csv() if arquivo is None else arquivo.getvalue())
            ss.chave_fonte = chave_fonte
            ss.versao += 1
            limpar_resultados()
        except ValueError as erro:
            st.error(f"Não foi possível ler o arquivo: {erro}")
            if "extrato" not in ss:
                ss.extrato = ler_extrato(extrato_exemplo_csv())
                ss.chave_fonte = ("exemplo",)

    with st.expander("Adicionar uma transação pelo formulário"):
        with st.form("nova_transacao", clear_on_submit=True):
            c1, c2, c3 = st.columns([1, 3, 1])
            data_nova = c1.date_input("Data", format="DD/MM/YYYY")
            descricao_nova = c2.text_input("Descrição (como aparece no extrato)", placeholder="Ex.: IFOOD *PIZZARIA")
            valor_novo = c3.number_input("Valor (R$)", min_value=0.01, value=50.0, step=1.0)
            if st.form_submit_button("Adicionar") and descricao_nova.strip():
                nova = pd.DataFrame([{"data": pd.Timestamp(data_nova), "descricao": descricao_nova.strip().upper(), "valor": valor_novo}])
                ss.extrato = pd.concat([ss.extrato, nova], ignore_index=True)
                ss.versao += 1
                limpar_resultados()
                st.success("Transação adicionada. As outras abas foram atualizadas.")

    extrato = ss.extrato
    meses = extrato["data"].dt.to_period("M").nunique()
    m1, m2, m3 = st.columns(3)
    m1.metric("Transações", len(extrato))
    m2.metric("Meses no extrato", meses, help=f"De {extrato['data'].min():%d/%m/%Y} a {extrato['data'].max():%d/%m/%Y}")
    m3.metric("Gasto médio por mês", moeda(extrato["valor"].sum() / max(meses, 1)))
    st.dataframe(
        extrato,
        hide_index=True,
        width="stretch",
        height=320,
        column_config={
            "data": st.column_config.DateColumn("Data", format="DD/MM/YYYY"),
            "descricao": "Descrição",
            "valor": st.column_config.NumberColumn("Valor", format="R$ %.2f"),
        },
    )

# ---------------------------------------------------------------------------
# 2. Rede neural (RF02)
# ---------------------------------------------------------------------------
if ss.get("versao_classificado") != ss.versao:
    ss.classificado = clf.classificar(ss.extrato)
    ss.versao_classificado = ss.versao

with abas[1]:
    st.subheader("Classificação dos gastos pela rede neural")
    av = clf.avaliacao
    st.write(
        f"Rede neural MLP implementada do zero com numpy (1.025 entradas → {clf.rede.camadas_ocultas[0]} neurônios ReLU "
        f"→ 8 saídas softmax), treinada com {av.n_treino} transações rotuladas. "
        "Cada descrição vira um vetor numérico (palavras e trigramas de letras) somado ao valor da compra."
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Acurácia no teste", f"{av.acuracia:.1%}", help=f"{av.n_teste} transações que a rede nunca viu no treino")
    m2.metric("F1 médio das categorias", f"{av.f1_macro:.3f}")
    m3.metric("Épocas de treino", f"{len(clf.historico.perda_treino)}", help=f"Melhor época: {clf.historico.melhor_epoca}")
    a_revisar = int(ss.classificado["revisar"].sum())
    m4.metric("Para revisar no seu extrato", a_revisar, help=f"Confiança abaixo de {LIMIAR_CONFIANCA:.0%}")

    st.markdown("**Seu extrato classificado.** Você pode corrigir a categoria de qualquer linha; o resto do sistema usa a correção.")
    tabela = ss.classificado[["data", "descricao", "valor", "categoria_prevista", "confianca", "revisar"]].copy()
    tabela["confianca"] = tabela["confianca"] * 100
    editado = st.data_editor(
        tabela,
        key=f"editor_{ss.versao}",
        hide_index=True,
        width="stretch",
        height=360,
        disabled=["data", "descricao", "valor", "confianca", "revisar"],
        column_config={
            "data": st.column_config.DateColumn("Data", format="DD/MM/YYYY"),
            "descricao": "Descrição",
            "valor": st.column_config.NumberColumn("Valor", format="R$ %.2f"),
            "categoria_prevista": st.column_config.SelectboxColumn("Categoria", options=CATEGORIAS, required=True),
            "confianca": st.column_config.ProgressColumn("Confiança", min_value=0, max_value=100, format="%.0f%%"),
            "revisar": st.column_config.CheckboxColumn("Revisar?"),
        },
    )
    classificado = ss.classificado.copy()
    classificado["categoria_prevista"] = editado["categoria_prevista"].values
    corrigidas = int((classificado["categoria_prevista"] != ss.classificado["categoria_prevista"]).sum())
    if corrigidas:
        st.info(f"{corrigidas} categoria(s) corrigida(s) por você. Os gráficos e o orçamento já usam a correção.")

    gastos = gasto_mensal_por_categoria(classificado)
    assinaturas = assinaturas_detectadas(classificado)

    g1, g2 = st.columns([3, 2])
    with g1:
        fig = px.bar(
            gastos.sort_values().reset_index(), x="valor", y="categoria", orientation="h",
            color="categoria", color_discrete_map=CORES, labels={"valor": "R$ por mês", "categoria": ""},
            title="Gasto médio mensal por categoria",
        )
        fig.update_layout(showlegend=False, height=360)
        st.plotly_chart(fig, width="stretch")
    with g2:
        fig = px.pie(gastos.reset_index(), values="valor", names="categoria", color="categoria",
                     color_discrete_map=CORES, hole=0.5, title="Participação no total")
        fig.update_layout(height=360, showlegend=False)
        fig.update_traces(textinfo="percent+label")
        st.plotly_chart(fig, width="stretch")

    with st.expander("Testar a rede com uma descrição qualquer"):
        c1, c2 = st.columns([3, 1])
        desc_teste = c1.text_input("Descrição", value="PAG*DROGARIA ARAUJO UBERLANDIA")
        valor_teste = c2.number_input("Valor", min_value=0.01, value=48.0, key="valor_teste")
        probs = clf.probabilidades(desc_teste, valor_teste)
        dfp = pd.DataFrame({"categoria": list(probs), "probabilidade": list(probs.values())}).sort_values("probabilidade")
        fig = px.bar(dfp, x="probabilidade", y="categoria", orientation="h", range_x=[0, 1], text_auto=".0%",
                     color="categoria", color_discrete_map=CORES)
        fig.update_layout(showlegend=False, height=300, yaxis_title="", xaxis_tickformat=".0%")
        st.plotly_chart(fig, width="stretch")

    with st.expander("Treinar a rede de novo com outros hiperparâmetros"):
        c1, c2, c3, c4 = st.columns(4)
        neuronios = c1.select_slider("Neurônios ocultos", [8, 16, 32, 64, 128, 256], value=clf.rede.camadas_ocultas[0])
        taxa = c2.select_slider("Taxa de aprendizado", [0.0003, 0.001, 0.003, 0.01, 0.03], value=0.003)
        epocas = c3.slider("Épocas (máx.)", 5, 150, 60)
        dropout = c4.slider("Dropout", 0.0, 0.6, 0.2, 0.05)
        if st.button("Treinar", type="primary"):
            barra = st.progress(0.0, text="Treinando...")

            def progresso(epoca, total, hist):
                barra.progress(epoca / total, text=f"Época {epoca}/{total}: acurácia de validação {hist.acuracia_validacao[-1]:.1%}")

            ss.clf = treinar_classificador(
                base_treino(), ConfigTreino(neuronios_ocultos=neuronios, taxa_aprendizado=taxa, epocas=epocas, dropout=dropout),
                ao_fim_da_epoca=progresso,
            )
            ss.versao += 1
            limpar_resultados()
            st.rerun()

    h = clf.historico
    epocas_x = list(range(1, len(h.perda_treino) + 1))
    c1, c2 = st.columns(2)
    fig = go.Figure([go.Scatter(x=epocas_x, y=h.perda_treino, name="treino"), go.Scatter(x=epocas_x, y=h.perda_validacao, name="validação")])
    fig.update_layout(title="Curva de aprendizado: perda (entropia cruzada)", xaxis_title="época", height=320)
    c1.plotly_chart(fig, width="stretch")
    fig = go.Figure([go.Scatter(x=epocas_x, y=h.acuracia_treino, name="treino"), go.Scatter(x=epocas_x, y=h.acuracia_validacao, name="validação")])
    fig.update_layout(title="Curva de aprendizado: acurácia", xaxis_title="época", yaxis_tickformat=".0%", height=320)
    c2.plotly_chart(fig, width="stretch")

servicos = list(assinaturas["servico"])
valores_assinaturas = dict(zip(assinaturas["servico"], assinaturas["valor_mensal"]))

# ---------------------------------------------------------------------------
# 3. Pedido em linguagem natural (RF04 - LLM)
# ---------------------------------------------------------------------------
def aplicar_pedido(pedido) -> None:
    ss.pedido = pedido
    ss.p_meta = float(round(pedido.meta_economia_mensal, 2))
    ss.p_prot = pedido.categorias_protegidas
    ss.p_pref = pedido.categorias_preferidas
    ss.p_manter = [s for s in servicos if any(m.lower() in s.lower() or s.lower() in m.lower() for m in pedido.assinaturas_manter)]


with abas[2]:
    st.subheader("O que você quer fazer com o seu dinheiro?")
    st.write("Escreva do seu jeito. O modelo de linguagem transforma o pedido nos parâmetros do algoritmo genético.")
    st.caption(f"Provedor atual: **{provedor.nome}**")
    c = st.columns(len(EXEMPLOS_PEDIDO))
    for i, exemplo in enumerate(EXEMPLOS_PEDIDO):
        c[i].button(f"Exemplo {i + 1}", help=exemplo, on_click=lambda e=exemplo: ss.update(texto_pedido=e), width="stretch")
    texto_pedido = st.text_area("Seu pedido", key="texto_pedido", height=100, placeholder=EXEMPLOS_PEDIDO[0])

    if st.button("Interpretar o pedido", type="primary", disabled=not texto_pedido.strip()):
        try:
            with st.spinner(f"Interpretando com {provedor.nome}..."):
                aplicar_pedido(interpretar_pedido(provedor, texto_pedido, renda, servicos))
        except ErroLLM as erro:
            st.error(f"{erro} Usei o modo offline (regras) no lugar.")
            aplicar_pedido(interpretar_pedido(ProvedorOffline(), texto_pedido, renda, servicos))

    ss.setdefault("p_meta", float(round(renda * 0.10, 2)))
    ss.setdefault("p_prot", [])
    ss.setdefault("p_pref", [])
    ss.setdefault("p_manter", [])
    ss.p_manter = [s for s in ss.p_manter if s in servicos]

    if "pedido" in ss:
        p = ss.pedido
        st.success(f"**Objetivo entendido:** {p.objetivo}")
        st.caption(f"Cálculo da meta (feito pelo sistema com os números que o modelo extraiu): {p.calculo_da_meta}")
        if p.observacoes:
            st.caption(f"Observações do modelo: {p.observacoes}")
        with st.expander("JSON devolvido pelo modelo"):
            st.json(p.para_dict())
    else:
        st.info("Nenhum pedido interpretado ainda. O algoritmo genético usará os parâmetros abaixo (meta padrão de 10% da renda).")

    st.markdown("**Parâmetros que vão para o algoritmo genético** (você pode ajustar):")
    c1, c2 = st.columns(2)
    c1.number_input("Meta de economia por mês (R$)", min_value=0.0, step=50.0, key="p_meta", format="%.2f")
    c1.multiselect("Categorias que não podem ser cortadas", CATEGORIAS, key="p_prot")
    c2.multiselect("Categorias onde você prefere cortar", CATEGORIAS, key="p_pref")
    c2.multiselect("Assinaturas que você quer manter", servicos, key="p_manter")

# ---------------------------------------------------------------------------
# 4. Algoritmo genético (RF03)
# ---------------------------------------------------------------------------
def problema_atual() -> ag.Problema:
    return ag.montar_problema(
        gastos.to_dict(), ss.p_meta, valores_assinaturas, ss.p_prot,
        [c for c in ss.p_pref if c not in ss.p_prot], ss.p_manter,
    )


with abas[3]:
    st.subheader("Orçamento otimizado pelo algoritmo genético")
    st.write(
        "Cada indivíduo da população é um orçamento: um percentual de corte por categoria e, para cada assinatura, "
        "cancelar ou manter. A aptidão premia orçamentos que batem a meta com menos desconforto (cortar moradia e "
        "saúde dói mais que cortar compras e lazer)."
    )
    c1, c2, c3, c4, c5 = st.columns(5)
    tam_pop = c1.slider("População", 20, 300, 80, 10)
    max_ger = c2.slider("Máx. gerações", 20, 1000, 300, 20)
    tx_mut = c3.slider("Taxa de mutação", 0.0, 0.5, 0.15, 0.01)
    tx_cruz = c4.slider("Taxa de cruzamento", 0.0, 1.0, 0.9, 0.05)
    semente = c5.number_input("Semente", 0, 9999, 1)

    problema = problema_atual()
    if problema.meta > problema.economia_maxima:
        st.warning(f"A meta ({moeda(problema.meta)}) é maior que o máximo que dá para cortar com os limites atuais "
                   f"({moeda(problema.economia_maxima)}). O algoritmo vai chegar o mais perto possível.")

    if st.button("Rodar o algoritmo genético", type="primary"):
        barra = st.progress(0.0, text="Evoluindo a população...")

        def progresso_ag(geracao, melhor, media):
            if geracao % 10 == 0:
                barra.progress(min(geracao / max_ger, 1.0), text=f"Geração {geracao}: melhor aptidão {melhor[-1]:.4f}")

        config = ag.ConfigAG(tamanho_populacao=tam_pop, max_geracoes=max_ger, taxa_mutacao=tx_mut,
                             taxa_cruzamento=tx_cruz, semente=int(semente))
        resultado = ag.AlgoritmoGenetico(problema, config).executar(progresso_ag)
        barra.empty()
        ss.resultado_ag = {"problema": problema, "resultado": resultado, "uniforme": ag.solucao_corte_uniforme(problema), "config": config}
        ss.pop("relatorio", None)

    if "resultado_ag" in ss:
        problema_r = ss.resultado_ag["problema"]
        res = ss.resultado_ag["resultado"]
        _, _, uniforme = ss.resultado_ag["uniforme"]
        a = res.avaliacao
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Economia por mês", moeda(a.economia), delta=f"meta {moeda(problema_r.meta)}", delta_color="off")
        m2.metric("Meta atingida?", "Sim" if a.falta < 1 else f"Faltam {moeda(a.falta)}")
        m3.metric("Aptidão do melhor", f"{a.aptidao:.4f}")
        m4.metric("Gerações", res.geracoes, help=f"Parou porque: {res.motivo_parada}. Tempo: {res.segundos:.2f}s")

        tabela_ag = pd.DataFrame(res.tabela(problema_r))
        c1, c2 = st.columns([3, 2])
        with c1:
            fig = go.Figure([
                go.Bar(x=tabela_ag["categoria"], y=tabela_ag["gasto_atual"], name="Gasto atual", marker_color="#B0B7C3"),
                go.Bar(x=tabela_ag["categoria"], y=tabela_ag["orcamento"], name="Orçamento proposto", marker_color="#2E86AB"),
            ])
            fig.update_layout(barmode="group", title="Gasto atual x orçamento proposto (R$/mês)", height=380)
            st.plotly_chart(fig, width="stretch")
        with c2:
            st.dataframe(
                tabela_ag[["categoria", "gasto_atual", "corte_pct", "orcamento"]], hide_index=True, width="stretch",
                column_config={
                    "categoria": "Categoria",
                    "gasto_atual": st.column_config.NumberColumn("Atual", format="R$ %.2f"),
                    "corte_pct": st.column_config.NumberColumn("Corte", format="%.1f%%"),
                    "orcamento": st.column_config.NumberColumn("Novo", format="R$ %.2f"),
                },
            )
            canceladas = res.assinaturas_canceladas(problema_r)
            if canceladas:
                st.markdown("**Assinaturas a cancelar:** " + ", ".join(f"{n} ({moeda(v)})" for n, v in canceladas))
            else:
                st.markdown("**Assinaturas:** manter todas.")

        c1, c2 = st.columns(2)
        with c1:
            ger = list(range(1, len(res.historico_melhor) + 1))
            fig = go.Figure([
                go.Scatter(x=ger, y=res.historico_melhor, name="melhor indivíduo"),
                go.Scatter(x=ger, y=res.historico_media, name="média da população"),
            ])
            fig.update_layout(title="Convergência: aptidão por geração", xaxis_title="geração", yaxis_title="aptidão", height=340)
            st.plotly_chart(fig, width="stretch")
        with c2:
            st.markdown("**Comparação com o corte uniforme** (o mesmo percentual em tudo que pode ser cortado):")
            comp = pd.DataFrame([
                {"solução": "Algoritmo genético", "economia": a.economia, "desconforto": a.desconforto, "custo total": a.custo},
                {"solução": "Corte uniforme", "economia": uniforme.economia, "desconforto": uniforme.desconforto, "custo total": uniforme.custo},
            ])
            st.dataframe(comp, hide_index=True, width="stretch", column_config={
                "economia": st.column_config.NumberColumn(format="R$ %.2f"),
                "desconforto": st.column_config.NumberColumn(format="%.1f"),
                "custo total": st.column_config.NumberColumn(format="%.1f"),
            })
            if uniforme.custo > 0 and a.custo < uniforme.custo:
                st.success(f"O algoritmo genético chegou na meta com custo {1 - a.custo / uniforme.custo:.0%} menor que o corte uniforme.")
    else:
        st.info("Ajuste os parâmetros, se quiser, e clique em **Rodar o algoritmo genético**.")

# ---------------------------------------------------------------------------
# 5. Relatório e perguntas (RF04 - IA generativa)
# ---------------------------------------------------------------------------
def montar_contexto() -> dict:
    pedido = (ss.pedido.para_dict() if "pedido" in ss else {"objetivo": "Economizar"}) | {
        "meta_economia_mensal": float(ss.p_meta), "categorias_protegidas": ss.p_prot,
        "categorias_preferidas": ss.p_pref, "assinaturas_manter": ss.p_manter,
    }
    # As categorias corrigidas à mão entram no gasto, mas a confiança é a da rede.
    return contexto_llm(renda, gastos, pedido, ss.classificado, clf.avaliacao.acuracia, ss.get("resultado_ag"))


with abas[4]:
    st.subheader("Relatório personalizado")
    if "resultado_ag" not in ss:
        st.info("Rode o algoritmo genético na aba 4 para gerar o relatório.")
    else:
        if st.button("Gerar relatório", type="primary"):
            try:
                with st.spinner(f"Escrevendo com {provedor.nome}..."):
                    ss.relatorio = (gerar_relatorio(provedor, montar_contexto()), provedor.nome)
            except ErroLLM as erro:
                st.error(f"{erro} Gerei o relatório pelo modelo de texto fixo no lugar.")
                ss.relatorio = (gerar_relatorio(ProvedorOffline(), montar_contexto()), ProvedorOffline.nome)
        if "relatorio" in ss:
            texto, autor = ss.relatorio
            st.caption(f"Gerado por: {autor}")
            with st.container(border=True):
                st.markdown(texto)
            st.download_button("Baixar relatório (.md)", texto.encode("utf-8"), "relatorio_financeiro.md", "text/markdown")

    st.divider()
    st.subheader("Pergunte ao assistente")
    for msg in ss.chat:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    pergunta = st.chat_input("Ex.: por que o algoritmo cortou mais em compras do que em alimentação?")
    if pergunta:
        with st.chat_message("user"):
            st.markdown(pergunta)
        try:
            with st.spinner("Pensando..."):
                resposta = responder_pergunta(provedor, pergunta, montar_contexto(), ss.chat)
        except ErroLLM as erro:
            resposta = f"Não consegui responder: {erro}"
        ss.chat += [{"role": "user", "content": pergunta}, {"role": "assistant", "content": resposta}]
        with st.chat_message("assistant"):
            st.markdown(resposta)

# ---------------------------------------------------------------------------
# 6. Avaliação (RF06)
# ---------------------------------------------------------------------------
with abas[5]:
    st.subheader("Avaliação das técnicas, limitações e erros")

    st.markdown("### Rede neural")
    av = clf.avaliacao
    c1, c2 = st.columns([3, 2])
    with c1:
        fig = px.imshow(av.matriz, x=CATEGORIAS, y=CATEGORIAS, text_auto=True, color_continuous_scale="Blues",
                        labels={"x": "Categoria prevista", "y": "Categoria real", "color": "transações"},
                        title=f"Matriz de confusão no conjunto de teste ({av.n_teste} transações)")
        fig.update_layout(height=460)
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.dataframe(pd.DataFrame(av.por_classe), hide_index=True, width="stretch", column_config={
            "categoria": "Categoria",
            "precisao": st.column_config.NumberColumn("Precisão", format="%.3f"),
            "revocacao": st.column_config.NumberColumn("Revocação", format="%.3f"),
            "f1": st.column_config.NumberColumn("F1", format="%.3f"),
            "suporte": "Exemplos",
        })
        st.caption(f"Divisão da base: {av.n_treino} treino, {av.n_validacao} validação (parada antecipada), {av.n_teste} teste.")
    st.markdown(f"**Erros da rede no teste ({len(av.erros)}).** Parte deles vem do ruído de rótulo proposital "
                "(2% da base foi rotulada errado, como acontece quando alguém categoriza à mão).")
    st.dataframe(av.erros, hide_index=True, width="stretch", column_config={
        "valor": st.column_config.NumberColumn(format="R$ %.2f"),
        "categoria": "Real", "prevista": "Prevista",
        "confianca": st.column_config.NumberColumn("Confiança", format="%.2f"),
    })

    st.markdown("### Algoritmo genético")
    st.write("Um algoritmo genético é estocástico: cada semente dá uma evolução diferente. Rodar várias vezes mostra se o resultado é estável.")
    n_execucoes = st.slider("Execuções", 3, 20, 10)
    if st.button("Rodar várias sementes"):
        problema_av = problema_atual()
        linhas = []
        barra = st.progress(0.0)
        for s in range(n_execucoes):
            r = ag.AlgoritmoGenetico(problema_av, ag.ConfigAG(semente=s)).executar()
            linhas.append({"semente": s, "economia": r.avaliacao.economia, "custo": r.avaliacao.custo,
                           "aptidão": r.avaliacao.aptidao, "gerações": r.geracoes, "segundos": r.segundos})
            barra.progress((s + 1) / n_execucoes)
        barra.empty()
        ss.avaliacao_ag = (pd.DataFrame(linhas), ag.solucao_corte_uniforme(problema_av)[2])
    if "avaliacao_ag" in ss:
        df_ag, uni = ss.avaliacao_ag
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Custo médio", f"{df_ag['custo'].mean():.1f}", help="Quanto menor, melhor")
        m2.metric("Desvio padrão do custo", f"{df_ag['custo'].std():.2f}")
        m3.metric("Custo do corte uniforme", f"{uni.custo:.1f}")
        m4.metric("Execuções melhores que o uniforme", f"{(df_ag['custo'] < uni.custo).sum()}/{len(df_ag)}")
        st.dataframe(df_ag, hide_index=True, width="stretch", column_config={
            "economia": st.column_config.NumberColumn(format="R$ %.2f"),
            "custo": st.column_config.NumberColumn(format="%.2f"),
            "aptidão": st.column_config.NumberColumn(format="%.4f"),
            "segundos": st.column_config.NumberColumn(format="%.2f"),
        })

    st.markdown("### Modelo de linguagem")
    st.write(f"Bateria de pedidos com resposta conhecida, interpretados pelo provedor atual (**{provedor.nome}**). "
             "A conferência é exata: proteger ou manter algo que o pedido não citou também conta como erro.")
    if st.button("Rodar a bateria de pedidos"):
        linhas = []
        barra = st.progress(0.0, text="Interpretando os pedidos...")
        for i, esperado in enumerate(BATERIA_PEDIDOS):
            try:
                p = interpretar_pedido(provedor, esperado["texto"], renda, servicos)
                erros = conferir_pedido(p, esperado, renda)
                linhas.append({"pedido": esperado["texto"], "meta entendida": p.meta_economia_mensal,
                               "protegidas": ", ".join(p.categorias_protegidas),
                               "preferidas": ", ".join(p.categorias_preferidas),
                               "manter": ", ".join(p.assinaturas_manter),
                               "acertou": "sim" if not erros else "não",
                               "diferenças": "; ".join(erros)})
            except ErroLLM as erro:
                linhas.append({"pedido": esperado["texto"], "acertou": "não", "diferenças": f"erro: {erro}"})
            barra.progress((i + 1) / len(BATERIA_PEDIDOS), text=f"Pedido {i + 1} de {len(BATERIA_PEDIDOS)}")
        barra.empty()
        ss.bateria_llm = pd.DataFrame(linhas)
    if "bateria_llm" in ss:
        df_llm = ss.bateria_llm
        st.metric("Pedidos entendidos corretamente", f"{(df_llm['acertou'] == 'sim').sum()}/{len(df_llm)}")
        st.dataframe(df_llm, hide_index=True, width="stretch")

    st.markdown("### Limitações conhecidas")
    st.markdown(
        """
- **Dados sintéticos.** A rede foi treinada com transações geradas a partir de modelos de descrição. Em extratos reais,
  com estabelecimentos que ela nunca viu, a acurácia tende a cair. As transações com confiança baixa são marcadas para revisão.
- **Categorias ambíguas.** "AMAZON" pode ser compra ou assinatura (Prime); farmácia e academia caem em Saúde mesmo quando a
  pessoa pensa nelas de outro jeito. A pessoa pode corrigir a categoria na aba 2.
- **Pesos de desconforto fixos.** O quanto "dói" cortar cada categoria foi definido pelo grupo. Pessoas diferentes dariam pesos
  diferentes; o pedido em texto ajusta isso só em parte (proteger ou preferir categorias).
- **O algoritmo genético não garante o ótimo global.** Ele encontra uma solução boa e estável (ver as execuções acima), mas
  um solver exato poderia achar um custo um pouco menor na parte contínua do problema.
- **O LLM pode errar a interpretação.** Por isso o JSON é validado (categorias fora da lista são descartadas, valores negativos
  viram zero) e os parâmetros ficam visíveis e editáveis antes de rodar o algoritmo.
- **O relatório é gerado por IA** e pode conter imprecisões de texto; os números vêm do sistema, não do modelo.
  Não é aconselhamento financeiro profissional.
"""
    )
