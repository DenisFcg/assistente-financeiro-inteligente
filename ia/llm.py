"""RF04 - IA Generativa e LLM.

O modelo de linguagem tem três papéis no sistema:
  1. interpretar o pedido em linguagem natural ("quero juntar 3 mil em 6 meses
     sem mexer no aluguel") e transformá-lo nos parâmetros do algoritmo
     genético (meta mensal, categorias protegidas, etc.);
  2. gerar o relatório personalizado a partir dos resultados da rede neural e
     do algoritmo genético;
  3. responder perguntas da pessoa sobre o plano.

Provedores suportados, em ordem de preferência:
  * Claude (API da Anthropic) - modelo claude-opus-5-5;
  * Ollama (modelo local, sem custo) - qualquer modelo baixado com `ollama pull`;
  * Offline - regras e modelos de texto fixos, só para a aplicação funcionar
    sem internet. O modo offline NÃO é um LLM e não cumpre o RF04 sozinho.
"""
from __future__ import annotations

import json
import os
import re
import unicodedata
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field

from .dados import CATEGORIAS

MODELO_CLAUDE = "claude-opus-5-5"
URL_OLLAMA = "http://localhost:11434"


class ErroLLM(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Estrutura do pedido interpretado
# ---------------------------------------------------------------------------
# O modelo só EXTRAI o que está escrito; a meta mensal é calculada pelo código
# (_validar_pedido). Modelos pequenos erram contas como 12000 / 12.
ESQUEMA_PEDIDO = {
    "type": "object",
    "properties": {
        "objetivo": {"type": "string", "description": "Resumo curto do objetivo, ex.: 'Juntar dinheiro para viagem'"},
        "valor_por_mes": {"type": "number", "description": "Valor em reais que a pessoa quer guardar POR MÊS; 0 se ela não disse"},
        "valor_total": {"type": "number", "description": "Valor total em reais que a pessoa quer juntar; 0 se ela não disse"},
        "prazo_meses": {"type": "integer", "description": "Prazo em meses (1 ano = 12); 0 se ela não disse"},
        "percentual_da_renda": {"type": "number", "description": "Porcentagem da renda que ela quer guardar, ex.: 15; 0 se ela não disse"},
        "nao_cortar": {
            "type": "array",
            "items": {"type": "string", "enum": CATEGORIAS},
            "description": "Categorias que o pedido PROÍBE cortar ('sem mexer em', 'não corta', 'não quero largar')",
        },
        "pode_cortar": {
            "type": "array",
            "items": {"type": "string", "enum": CATEGORIAS},
            "description": "Categorias em que o pedido QUER gastar menos ('pode cortar', 'gastar menos com', 'reduzir')",
        },
        "assinaturas_manter": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Serviços de assinatura que o pedido cita pelo nome para manter, ex.: 'Netflix'",
        },
        "observacoes": {"type": "string", "description": "Algo do pedido que não coube nos campos acima"},
    },
    "required": [
        "objetivo", "valor_por_mes", "valor_total", "prazo_meses", "percentual_da_renda",
        "nao_cortar", "pode_cortar", "assinaturas_manter", "observacoes",
    ],
    "additionalProperties": False,
}

SISTEMA_INTERPRETAR = f"""Você é o módulo de interpretação de um assistente de organização financeira pessoal.
Sua tarefa é ler o pedido da pessoa e extrair o que ela escreveu. Não faça contas: o sistema calcula a meta mensal.

Categorias de gasto e as palavras que pertencem a cada uma:
- Moradia: aluguel, condomínio, luz, energia, água, internet, casa
- Alimentação: mercado, supermercado, comida, delivery, iFood, restaurante, lanche
- Transporte: Uber, 99, gasolina, combustível, carro, ônibus, estacionamento
- Saúde: academia, ginástica, farmácia, remédio, médico, plano de saúde, dentista
- Educação: faculdade, curso, escola, livros, inglês
- Lazer: cinema, bar, festa, show, jogos, passeio
- Compras: roupas, sapatos, compras online, Shopee, Mercado Livre
- Assinaturas: streaming, assinaturas em geral

Regras:
- O campo categoria_de_cada_palavra_do_pedido já diz a categoria de cada palavra conhecida do pedido. Use essas categorias; sua tarefa é decidir se a pessoa quer proteger, cortar ou nada.
- Copie os números como estão escritos: "3 mil" = 3000, "12 mil" = 12000, "um ano" = 12 meses.
- Porcentagem ("12% da renda") vai em percentual_da_renda, e valor_por_mes fica 0.
- nao_cortar: SOMENTE categorias que o pedido proíbe cortar. Se o pedido não proíbe nada, a lista fica vazia.
- pode_cortar: SOMENTE categorias em que o pedido quer gastar menos. "Gastar menos com delivery" coloca Alimentação em pode_cortar, nunca em nao_cortar.
- assinaturas_manter: SOMENTE serviços citados pelo nome para manter. A lista "assinaturas_que_a_pessoa_tem" é só informação: não copie esses nomes.
- "Não cancela a Netflix" coloca só "Netflix" em assinaturas_manter. A categoria Assinaturas só vai para nao_cortar se o pedido falar de todas as assinaturas ("não mexe nas assinaturas", "nenhum streaming").
- O objetivo da economia (viagem, carro) não é uma categoria a proteger.
- Responda apenas com o JSON pedido.

Exemplos:
Pedido: "Preciso guardar 800 por mês."
{{"objetivo": "Guardar dinheiro todo mês", "valor_por_mes": 800, "valor_total": 0, "prazo_meses": 0, "percentual_da_renda": 0, "nao_cortar": [], "pode_cortar": [], "assinaturas_manter": [], "observacoes": ""}}

Pedido: "Quero juntar 3 mil em 6 meses para uma viagem, sem mexer no aluguel."
{{"objetivo": "Juntar dinheiro para uma viagem", "valor_por_mes": 0, "valor_total": 3000, "prazo_meses": 6, "percentual_da_renda": 0, "nao_cortar": ["Moradia"], "pode_cortar": [], "assinaturas_manter": [], "observacoes": ""}}

Pedido: "Quero guardar 15% da renda, gastar menos com iFood e roupas, mas não cancela o Spotify."
{{"objetivo": "Guardar parte da renda", "valor_por_mes": 0, "valor_total": 0, "prazo_meses": 0, "percentual_da_renda": 15, "nao_cortar": [], "pode_cortar": ["Alimentação", "Compras"], "assinaturas_manter": ["Spotify"], "observacoes": ""}}"""

SISTEMA_RELATORIO = """Você é um assistente de organização financeira pessoal que escreve para pessoas comuns, em português do Brasil.
Você recebe, em JSON, os resultados de um sistema que:
- classificou o extrato da pessoa em categorias com uma rede neural;
- montou um orçamento com um algoritmo genético para atingir a meta de economia com o menor desconforto.

Escreva um relatório em Markdown com estas seções, nesta ordem:
## Diagnóstico
## Plano para o próximo mês
## Por que este plano
## Dicas práticas
## Limites desta análise

Regras:
- Use somente os números do JSON. Não invente valores, datas ou estabelecimentos.
- Formate dinheiro como R$ 1.234,56.
- Em "Diagnóstico", fale da renda, do gasto atual, do saldo e de onde vem a meta (campo origem_da_meta). A lista de cortes aparece só em "Plano para o próximo mês".
- Em "Plano para o próximo mês", cite apenas as categorias com corte maior que zero e as assinaturas canceladas.
- Em "Por que este plano", use o campo como_o_algoritmo_decide para explicar em linguagem simples por que o algoritmo cortou mais em umas categorias do que em outras, e compare com o corte uniforme. A "pontuação de desconforto" não é dinheiro: não escreva R$ antes dela.
- Se a meta não foi atingida, diga isso com clareza e quanto faltou.
- Se houver transações marcadas para revisão, peça para a pessoa conferi-las.
- Não recomende investimentos, produtos financeiros, bancos ou empréstimos.
- Entre 300 e 500 palavras."""

SISTEMA_PERGUNTAS = """Você é um assistente de organização financeira pessoal. Responda em português do Brasil, de forma curta e direta.
Use o contexto em JSON (resultados da rede neural e do algoritmo genético) para responder perguntas sobre os gastos e o plano.
Para perguntas sobre por que o algoritmo cortou mais em uma categoria, use o campo como_o_algoritmo_decide (peso de desconforto, corte máximo, categorias protegidas e preferidas).
Não invente números que não estão no contexto. Não recomende investimentos, produtos financeiros ou empréstimos.
Se a pessoa quiser mudar a meta ou proteger uma categoria, explique que ela pode reescrever o pedido na aba "3. Pedido" e rodar o algoritmo de novo."""


@dataclass
class PedidoInterpretado:
    objetivo: str = "Economizar"
    meta_economia_mensal: float = 0.0
    valor_total: float = 0.0
    prazo_meses: int = 0
    percentual_da_renda: float = 0.0
    calculo_da_meta: str = ""
    categorias_protegidas: list[str] = field(default_factory=list)
    categorias_preferidas: list[str] = field(default_factory=list)
    assinaturas_manter: list[str] = field(default_factory=list)
    observacoes: str = ""
    fonte: str = ""

    def para_dict(self) -> dict:
        return asdict(self)


def _validar_pedido(bruto: dict, renda: float, fonte: str, texto: str = "") -> PedidoInterpretado:
    """Confere e corrige o que veio do modelo antes de usar no algoritmo genético."""

    def lista_categorias(chave):
        return list(dict.fromkeys(c for c in bruto.get(chave, []) if c in CATEGORIAS))

    # Uma assinatura só é mantida se o pedido citar o nome dela. Modelos pequenos
    # tendem a copiar a lista inteira de assinaturas que recebem como contexto.
    texto_normal = _sem_acentos(texto)

    def citada(servico: str) -> bool:
        nome = _sem_acentos(servico).split()[0] if servico.strip() else ""
        return len(nome) >= 3 and (not texto or nome in texto_normal)

    def numero(chave, padrao=0.0):
        try:
            return max(0.0, float(bruto.get(chave, padrao) or 0.0))
        except (TypeError, ValueError):
            return padrao

    por_mes = numero("valor_por_mes")
    total = numero("valor_total")
    prazo = int(numero("prazo_meses"))
    pct = min(numero("percentual_da_renda"), 100.0)

    # A meta mensal é calculada aqui, não pelo modelo. Total e prazo vêm primeiro
    # porque um "valor por mês" ao lado deles costuma ser uma conta errada do modelo.
    if total > 0 and prazo > 0:
        meta = round(total / prazo, 2)
        calculo = f"{total:.2f} reais em {prazo} meses = {meta:.2f} por mês"
    elif por_mes > 0:
        meta = round(por_mes, 2)
        calculo = f"{meta:.2f} por mês, como a pessoa pediu"
    elif pct > 0 and renda > 0:
        meta = round(renda * pct / 100, 2)
        calculo = f"{pct:g}% da renda de {renda:.2f} = {meta:.2f} por mês"
    elif total > 0:
        meta = round(total / 12, 2)
        calculo = f"{total:.2f} reais sem prazo informado; usados 12 meses = {meta:.2f} por mês"
    else:
        meta = round(renda * 0.10, 2)
        calculo = f"meta não informada; usados 10% da renda = {meta:.2f} por mês"

    protegidas = lista_categorias("nao_cortar")
    manter = [str(s) for s in bruto.get("assinaturas_manter", []) if citada(str(s))]
    # Pedir para manter uma assinatura pelo nome não protege todas as outras.
    if manter and "Assinaturas" in protegidas and not re.search(r"assinatura|streaming", texto_normal):
        protegidas.remove("Assinaturas")
    pedido = PedidoInterpretado(
        objetivo=str(bruto.get("objetivo") or "Economizar").strip()[:120],
        meta_economia_mensal=meta,
        valor_total=total,
        prazo_meses=prazo,
        percentual_da_renda=pct,
        calculo_da_meta=calculo,
        categorias_protegidas=protegidas,
        # Uma categoria não pode ser protegida e preferida ao mesmo tempo: a proteção vence.
        categorias_preferidas=[c for c in lista_categorias("pode_cortar") if c not in protegidas],
        assinaturas_manter=manter,
        observacoes=str(bruto.get("observacoes") or "").strip(),
        fonte=fonte,
    )
    return pedido


# ---------------------------------------------------------------------------
# Provedores
# ---------------------------------------------------------------------------
class Provedor:
    nome = "base"
    e_llm = True

    def gerar_json(self, sistema: str, usuario: str, esquema: dict) -> dict:
        raise NotImplementedError

    def gerar_texto(self, sistema: str, mensagens: list[dict], esforco: str = "medium") -> str:
        raise NotImplementedError


class ProvedorClaude(Provedor):
    def __init__(self, chave_api: str | None = None, modelo: str = MODELO_CLAUDE):
        import anthropic

        self._anthropic = anthropic
        # Sem chave explícita, o SDK lê ANTHROPIC_API_KEY do ambiente.
        self.cliente = anthropic.Anthropic(api_key=chave_api) if chave_api else anthropic.Anthropic()
        self.modelo = modelo
        self.nome = f"Claude ({modelo})"

    def _chamar(self, sistema: str, mensagens: list[dict], output_config: dict, max_tokens: int = 16000) -> str:
        a = self._anthropic
        try:
            resposta = self.cliente.beta.messages.create(
                model=self.modelo,
                max_tokens=max_tokens,
                system=sistema,
                messages=mensagens,
                output_config=output_config,
                # Se o modelo recusar por política, a API tenta de novo em um modelo reserva.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except a.AuthenticationError as erro:
            raise ErroLLM("Chave da API da Anthropic inválida.") from erro
        except a.PermissionDeniedError as erro:
            raise ErroLLM("A chave não tem permissão para usar este modelo.") from erro
        except a.RateLimitError as erro:
            raise ErroLLM("Limite de uso da API atingido. Tente de novo em alguns segundos.") from erro
        except a.APIStatusError as erro:
            raise ErroLLM(f"Erro da API ({erro.status_code}): {erro.message}") from erro
        except a.APIConnectionError as erro:
            raise ErroLLM("Sem conexão com a API da Anthropic.") from erro

        if resposta.stop_reason == "refusal":
            raise ErroLLM("O modelo recusou o pedido.")
        texto = "".join(b.text for b in resposta.content if b.type == "text").strip()
        if resposta.stop_reason == "max_tokens" or not texto:
            raise ErroLLM("A resposta do modelo veio incompleta.")
        return texto

    def gerar_json(self, sistema, usuario, esquema):
        texto = self._chamar(
            sistema,
            [{"role": "user", "content": usuario}],
            {"effort": "low", "format": {"type": "json_schema", "schema": esquema}},
        )
        return json.loads(texto)

    def gerar_texto(self, sistema, mensagens, esforco="medium"):
        return self._chamar(sistema, mensagens, {"effort": esforco})


def listar_modelos_ollama(url: str = URL_OLLAMA) -> list[str]:
    try:
        with urllib.request.urlopen(f"{url}/api/tags", timeout=2) as resposta:
            dados = json.load(resposta)
        return [m["name"] for m in dados.get("models", [])]
    except (urllib.error.URLError, OSError, ValueError):
        return []


class ProvedorOllama(Provedor):
    def __init__(self, modelo: str, url: str = URL_OLLAMA):
        self.modelo = modelo
        self.url = url
        self.nome = f"Ollama local ({modelo})"

    def _chat(self, mensagens: list[dict], formato=None) -> str:
        # num_ctx: o contexto padrão do Ollama é curto e cortaria o JSON de resultados mandado para o relatório.
        opcoes = {"temperature": 0.2, "num_ctx": 8192}
        if formato is not None:
            corpo_formato = formato
            # Extração de parâmetros: sem aleatoriedade, o mesmo pedido dá sempre o mesmo JSON.
            opcoes.update(temperature=0.0, seed=42)
        corpo = {"model": self.modelo, "messages": mensagens, "stream": False, "options": opcoes}
        if formato is not None:
            corpo["format"] = corpo_formato
        requisicao = urllib.request.Request(
            f"{self.url}/api/chat", data=json.dumps(corpo).encode(), headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(requisicao, timeout=300) as resposta:
                return json.load(resposta)["message"]["content"].strip()
        except (urllib.error.URLError, OSError, KeyError, ValueError) as erro:
            raise ErroLLM(f"Falha ao falar com o Ollama: {erro}") from erro

    def gerar_json(self, sistema, usuario, esquema):
        texto = self._chat([{"role": "system", "content": sistema}, {"role": "user", "content": usuario}], esquema)
        try:
            return json.loads(texto)
        except json.JSONDecodeError as erro:
            raise ErroLLM("O modelo local não devolveu um JSON válido.") from erro

    def gerar_texto(self, sistema, mensagens, esforco="medium"):
        return self._chat([{"role": "system", "content": sistema}, *mensagens])


# ---------------------------------------------------------------------------
# Modo offline (sem LLM): regras simples para a aplicação não parar
# ---------------------------------------------------------------------------
PALAVRAS_CATEGORIA = [
    ("mercado livre", "Compras"), ("plano de saude", "Saúde"),
    ("aluguel", "Moradia"), ("moradia", "Moradia"), ("condominio", "Moradia"), ("casa", "Moradia"),
    ("energia", "Moradia"), ("luz", "Moradia"), ("agua", "Moradia"), ("internet", "Moradia"),
    ("supermercado", "Alimentação"), ("mercado", "Alimentação"), ("comida", "Alimentação"),
    ("alimentacao", "Alimentação"), ("ifood", "Alimentação"), ("delivery", "Alimentação"), ("restaurante", "Alimentação"),
    ("uber", "Transporte"), ("transporte", "Transporte"), ("gasolina", "Transporte"), ("combustivel", "Transporte"),
    ("carro", "Transporte"), ("onibus", "Transporte"),
    ("saude", "Saúde"), ("farmacia", "Saúde"), ("remedio", "Saúde"), ("academia", "Saúde"), ("medico", "Saúde"),
    ("faculdade", "Educação"), ("educacao", "Educação"), ("curso", "Educação"), ("estudo", "Educação"), ("ingles", "Educação"),
    ("lazer", "Lazer"), ("cinema", "Lazer"), ("bar", "Lazer"), ("festa", "Lazer"), ("viagem", "Lazer"), ("jogo", "Lazer"),
    ("compras", "Compras"), ("roupa", "Compras"), ("shopee", "Compras"), ("amazon", "Compras"),
    ("assinatura", "Assinaturas"), ("streaming", "Assinaturas"),
]
SERVICOS = ["netflix", "spotify", "disney", "prime", "max", "youtube", "globoplay", "deezer", "apple"]
NEGACOES = ("nao ", "sem ", "manter", "mantenha", "preservar", "nunca", "nem ")


def palavras_conhecidas(texto: str) -> dict[str, str]:
    """Palavras do dicionário que aparecem no texto e a categoria de cada uma.

    "mercado livre" é testado antes de "mercado", e a palavra achada sai do
    texto para não ser contada duas vezes.
    """
    restante = f" {_sem_acentos(texto)} "
    achadas = {}
    for palavra, categoria in PALAVRAS_CATEGORIA:
        if re.search(rf"\b{palavra}", restante):
            achadas[palavra] = categoria
            restante = re.sub(rf"\b{palavra}\w*", " ", restante)
    return achadas
CORTES = ("cortar", "corta", "reduzir", "reduz", "diminuir", "menos", "economizar em", "economizar no", "economizar na")


def _sem_acentos(texto: str) -> str:
    return unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode().lower()


def _numero_br(texto: str) -> float:
    t = texto.replace(".", "").replace(",", ".") if "," in texto or re.search(r"\.\d{3}\b", texto) else texto
    return float(t)


def interpretar_por_regras(texto: str, renda: float) -> dict:
    t = _sem_acentos(texto)
    prazo = 0
    m = re.search(r"(\d+)\s*(mes|meses)\b", t)
    if m:
        prazo = int(m.group(1))
    m = re.search(r"(\d+|um)\s*anos?\b", t)
    if m:
        prazo = 12 * (1 if m.group(1) == "um" else int(m.group(1)))

    por_mes, valor_total, percentual = 0.0, 0.0, 0.0
    pct = re.search(r"(\d+(?:[.,]\d+)?)\s*%", t)
    valores = []
    for m in re.finditer(r"(r\$\s*)?(\d+(?:[.,]\d+)*)\s*(mil|k|reais)?", t):
        resto = t[m.end() : m.end() + 24]
        if re.match(r"\s*(mes|meses|ano|anos|%)", resto):
            continue
        mensal = bool(re.match(r"\s*(reais\s*)?(por mes|ao mes|mensal|todo mes|cada mes|por mês)", resto))
        if not (m.group(1) or m.group(3) or mensal):
            continue
        valor = _numero_br(m.group(2)) * (1000 if m.group(3) in ("mil", "k") else 1)
        valores.append((valor, mensal))
    if pct:
        percentual = _numero_br(pct.group(1))
    elif valores:
        valor, mensal = max(valores)
        if mensal:
            por_mes = valor
        else:
            valor_total = valor

    def categorias_em(trecho: str) -> list[str]:
        return list(palavras_conhecidas(trecho).values())

    def depois_de(trecho: str, gatilhos) -> str | None:
        posicoes = [trecho.find(g) for g in gatilhos if g in trecho]
        return trecho[min(posicoes):] if posicoes else None

    protegidas, preferidas, manter = set(), set(), set()
    for trecho in re.split(r"[,.;!?]| mas | porem | e sem ", f" {t} "):
        # Só conta o que vem depois da negação: em "juntar para viagem sem mexer
        # no aluguel", a palavra "viagem" não deve proteger o Lazer.
        negado = depois_de(trecho, NEGACOES)
        if negado is not None:
            protegidas.update(categorias_em(negado))
            manter.update(s.title() for s in SERVICOS if re.search(rf"\b{s}\b", negado))
            continue
        cortado = depois_de(trecho, CORTES)
        if cortado is not None:
            preferidas.update(categorias_em(cortado))

    objetivo = "Economizar"
    for chave, nome in [("viagem", "Juntar dinheiro para uma viagem"), ("carro", "Juntar dinheiro para um carro"),
                        ("emergencia", "Montar uma reserva de emergência"), ("intercambio", "Juntar dinheiro para intercâmbio"),
                        ("casamento", "Juntar dinheiro para o casamento"), ("divida", "Quitar dívidas")]:
        if chave in t:
            objetivo = nome
            break

    return {
        "objetivo": objetivo,
        "valor_por_mes": por_mes,
        "valor_total": valor_total,
        "prazo_meses": prazo,
        "percentual_da_renda": percentual,
        "nao_cortar": sorted(protegidas),
        "pode_cortar": sorted(preferidas - protegidas),
        "assinaturas_manter": sorted(manter),
        "observacoes": "Interpretado por regras (modo offline, sem LLM).",
    }


def _moeda(valor: float) -> str:
    return "R$ " + f"{valor:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def relatorio_por_modelo(ctx: dict) -> str:
    ag = ctx["algoritmo_genetico"]
    rn = ctx["rede_neural"]
    linhas = [
        "## Diagnóstico",
        f"Renda mensal: {_moeda(ctx['renda_mensal'])}. Gasto médio mensal: {_moeda(ctx['gasto_total_mensal'])} "
        f"(saldo de {_moeda(ctx['saldo_atual'])}).",
        f"A rede neural classificou {rn['transacoes']} transações; {rn['para_revisar']} ficaram com confiança baixa e merecem conferência.",
        "",
        "## Plano para o próximo mês",
        f"Meta: economizar {_moeda(ag['meta'])} por mês ({ctx['pedido']['objetivo'].lower()}).",
    ]
    for c in ag["cortes"]:
        if c["corte_pct"] >= 0.5:
            linhas.append(f"- {c['categoria']}: de {_moeda(c['gasto_atual'])} para {_moeda(c['novo_orcamento'])} (-{c['corte_pct']:.0f}%)")
    for nome, valor in ag["assinaturas_canceladas"]:
        linhas.append(f"- Cancelar {nome}: {_moeda(valor)} por mês")
    situacao = "Meta atingida." if ag["meta_atingida"] else f"Meta não atingida: faltaram {_moeda(ag['meta'] - ag['economia_obtida'])}."
    linhas += ["", f"Economia prevista: {_moeda(ag['economia_obtida'])}. {situacao}", "", "## Por que este plano",
               "O algoritmo genético concentra os cortes onde o desconforto é menor e evita cortar categorias essenciais."]
    if "comparacao_corte_uniforme" in ag:
        comp = list(ag["comparacao_corte_uniforme"].values())
        linhas.append(f"Pontuação de desconforto do plano: {comp[0]:.0f}; a de cortar o mesmo percentual de tudo: {comp[1]:.0f} (menor é melhor).")
    linhas += ["", "## Dicas práticas", "- Revise o orçamento a cada semana.", "- Separe o valor da meta logo que receber.",
               "", "## Limites desta análise",
               "Relatório gerado por modelo de texto fixo (modo offline, sem LLM). Configure o Claude ou o Ollama para o texto personalizado."]
    return "\n".join(linhas)


class ProvedorOffline(Provedor):
    nome = "Offline (regras, sem LLM)"
    e_llm = False


# ---------------------------------------------------------------------------
# Funções usadas pela interface
# ---------------------------------------------------------------------------
def escolher_provedor(chave_api: str | None = None, preferencia: str = "auto", modelo_ollama: str | None = None) -> Provedor:
    tem_chave = bool(chave_api or os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
    if preferencia in ("auto", "claude") and tem_chave:
        return ProvedorClaude(chave_api)
    if preferencia in ("auto", "ollama"):
        modelos = listar_modelos_ollama()
        if modelos:
            return ProvedorOllama(modelo_ollama if modelo_ollama in modelos else modelos[0])
    return ProvedorOffline()


def interpretar_pedido(provedor: Provedor, texto: str, renda: float, assinaturas: list[str]) -> PedidoInterpretado:
    if not provedor.e_llm:
        return _validar_pedido(interpretar_por_regras(texto, renda), renda, provedor.nome, texto)
    # O gasto por categoria fica de fora de propósito: com ele, modelos pequenos
    # passavam a "proteger" as categorias maiores sem o pedido falar delas.
    # O código acha as palavras conhecidas e a categoria de cada uma (dicionário);
    # o modelo decide o que a pessoa quer fazer com elas (proteger, cortar ou nada).
    usuario = json.dumps(
        {
            "pedido": texto,
            "renda_mensal": round(renda, 2),
            "categoria_de_cada_palavra_do_pedido": palavras_conhecidas(texto),
            "assinaturas_que_a_pessoa_tem": assinaturas,
        },
        ensure_ascii=False,
    )
    bruto = provedor.gerar_json(SISTEMA_INTERPRETAR, usuario, ESQUEMA_PEDIDO)
    return _validar_pedido(bruto, renda, provedor.nome, texto)


# Pedidos com resposta conhecida, usados na aba 6.
# meta None = 10% da renda. A conferência é exata: proteger ou manter algo que
# o pedido não citou também conta como erro.
BATERIA_PEDIDOS = [
    {"texto": "Quero juntar 3 mil em 6 meses para uma viagem, sem mexer no aluguel.",
     "meta": 500, "protegidas": ["Moradia"], "preferidas": [], "manter": []},
    {"texto": "Preciso guardar 800 por mês.",
     "meta": 800, "protegidas": [], "preferidas": [], "manter": []},
    {"texto": "Quero economizar 10% da renda, mas não corta minha academia.",
     "meta": None, "protegidas": ["Saúde"], "preferidas": [], "manter": []},
    {"texto": "Juntar 12 mil em um ano para dar entrada num carro, sem mexer na faculdade.",
     "meta": 1000, "protegidas": ["Educação"], "preferidas": [], "manter": []},
    {"texto": "Quero gastar menos com delivery e Uber e guardar uns 600 reais por mês.",
     "meta": 600, "protegidas": [], "preferidas": ["Alimentação", "Transporte"], "manter": []},
    {"texto": "Quero guardar 700 por mês, mas não cancela a Netflix.",
     "meta": 700, "protegidas": [], "preferidas": [], "manter": ["Netflix"]},
]


def conferir_pedido(pedido: PedidoInterpretado, esperado: dict, renda: float) -> list[str]:
    """Compara o pedido interpretado com a resposta esperada. Lista vazia = acertou."""
    erros = []
    meta = esperado["meta"] if esperado["meta"] is not None else round(renda * 0.10, 2)
    if abs(pedido.meta_economia_mensal - meta) > 1:
        erros.append(f"meta {pedido.meta_economia_mensal:.2f}, esperada {meta:.2f}")
    for campo, obtido in (("protegidas", pedido.categorias_protegidas), ("preferidas", pedido.categorias_preferidas)):
        if set(obtido) != set(esperado[campo]):
            erros.append(f"{campo} {sorted(obtido)}, esperadas {sorted(esperado[campo])}")
    manter = {_sem_acentos(m).split()[0] for m in pedido.assinaturas_manter if m.strip()}
    if manter != {_sem_acentos(m) for m in esperado["manter"]}:
        erros.append(f"manter {sorted(pedido.assinaturas_manter)}, esperadas {esperado['manter']}")
    return erros


def gerar_relatorio(provedor: Provedor, contexto: dict) -> str:
    if not provedor.e_llm:
        return relatorio_por_modelo(contexto)
    conteudo = "Resultados do sistema:\n" + json.dumps(contexto, ensure_ascii=False, indent=2)
    return provedor.gerar_texto(SISTEMA_RELATORIO, [{"role": "user", "content": conteudo}], esforco="medium")


def responder_pergunta(provedor: Provedor, pergunta: str, contexto: dict, historico: list[dict]) -> str:
    if not provedor.e_llm:
        return ("O modo offline não conversa. Configure o Claude (chave da API) ou o Ollama (modelo local) "
                "na barra lateral para fazer perguntas em linguagem natural.")
    primeira = {"role": "user", "content": "Contexto:\n" + json.dumps(contexto, ensure_ascii=False)}
    entendido = {"role": "assistant", "content": "Entendido. Pode perguntar."}
    mensagens = [primeira, entendido, *historico[-8:], {"role": "user", "content": pergunta}]
    return provedor.gerar_texto(SISTEMA_PERGUNTAS, mensagens, esforco="low")
