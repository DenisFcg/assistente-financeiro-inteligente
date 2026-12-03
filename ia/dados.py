"""RF01 - Entrada de dados.

Gera os dados sintéticos usados no projeto (base de treino rotulada e um
extrato de exemplo) e lê/valida extratos enviados pelo usuário em CSV.

Os dados são sintéticos porque extratos bancários reais são dados pessoais.
As descrições imitam o formato de extratos brasileiros (PIX, débito
automático, compras no cartão) e usam estabelecimentos comuns em Uberlândia.
"""
from __future__ import annotations

import io
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

CATEGORIAS = [
    "Moradia",
    "Alimentação",
    "Transporte",
    "Saúde",
    "Educação",
    "Lazer",
    "Compras",
    "Assinaturas",
]

# Cada modelo de descrição: (texto com {marcadores}, valor médio em R$, dispersão).
# A dispersão é o desvio da distribuição lognormal; 0 significa valor fixo.
MODELOS: dict[str, list[tuple[str, float, float]]] = {
    "Moradia": [
        ("PIX ENVIADO {imobiliaria}", 1250, 0.12),
        ("DEB AUT CEMIG DISTRIBUICAO", 190, 0.30),
        ("DEB AUT DMAE UBERLANDIA", 85, 0.30),
        ("PAG BOLETO CONDOMINIO {condominio}", 390, 0.15),
        ("DEB AUT {internet}", 115, 0.10),
        ("PAG BOLETO IPTU PREFEITURA UDI", 160, 0.35),
        ("COMPRA CARTAO {construcao}", 140, 0.60),
        ("PIX ENVIADO GAS {gas}", 120, 0.15),
    ],
    "Alimentação": [
        ("COMPRA CARTAO {supermercado}", 260, 0.55),
        ("IFD*{restaurante}", 58, 0.40),
        ("IFOOD *{restaurante}", 55, 0.40),
        ("COMPRA CARTAO PADARIA {padaria}", 24, 0.50),
        ("COMPRA CARTAO {restaurante}", 75, 0.50),
        ("PIX ENVIADO HORTIFRUTI {hortifruti}", 45, 0.40),
        ("COMPRA DEB ACOUGUE {acougue}", 90, 0.45),
    ],
    "Transporte": [
        ("UBER *TRIP {codigo}", 23, 0.50),
        ("99APP *99POP {codigo}", 19, 0.50),
        ("COMPRA CARTAO POSTO {posto}", 190, 0.35),
        ("ESTACIONAMENTO {estacionamento}", 16, 0.50),
        ("RECARGA CARTAO TRANSPORTE SIU", 70, 0.30),
        ("PAG BOLETO IPVA DETRAN MG", 950, 0.25),
        ("COMPRA CARTAO OFICINA {oficina}", 380, 0.60),
        ("SEM PARAR PEDAGIO", 48, 0.30),
    ],
    "Saúde": [
        ("COMPRA CARTAO {farmacia}", 65, 0.60),
        ("PAG BOLETO UNIMED UBERLANDIA", 430, 0.15),
        ("PIX ENVIADO DR {medico} CONSULTA", 260, 0.25),
        ("COMPRA CARTAO LABORATORIO {laboratorio}", 130, 0.50),
        ("PIX ENVIADO CLINICA ODONTO {medico}", 220, 0.45),
        ("DEB AUT SMARTFIT ACADEMIA", 119.9, 0.0),
        ("PIX ENVIADO PSICOLOGA {medico}", 180, 0.15),
    ],
    "Educação": [
        ("PAG BOLETO MENSALIDADE {faculdade}", 920, 0.08),
        ("UDEMY *CURSO ONLINE", 35, 0.40),
        ("ALURA CURSOS ONLINE", 89.9, 0.0),
        ("COMPRA CARTAO LIVRARIA {livraria}", 75, 0.50),
        ("PAG BOLETO CURSO DE INGLES {idiomas}", 290, 0.15),
        ("COMPRA CARTAO PAPELARIA {papelaria}", 38, 0.60),
        ("COMPRA DEB COPIADORA XEROX {papelaria}", 12, 0.50),
    ],
    "Lazer": [
        ("COMPRA CARTAO CINEMARK UBERLANDIA", 48, 0.30),
        ("INGRESSO.COM *{evento}", 130, 0.50),
        ("COMPRA CARTAO BAR {bar}", 95, 0.50),
        ("STEAM PURCHASE", 60, 0.60),
        ("PLAYSTATION NETWORK", 85, 0.55),
        ("SYMPLA *{evento}", 85, 0.50),
        ("BOOKING.COM HOTEL {cidade}", 480, 0.45),
        ("COMPRA CARTAO PARQUE {parque}", 75, 0.40),
    ],
    "Compras": [
        ("MERCADOLIVRE*{loja}", 150, 0.80),
        ("AMAZON MARKETPLACE BR", 135, 0.80),
        ("SHOPEE *{loja}", 70, 0.70),
        ("COMPRA CARTAO MAGAZINE LUIZA", 320, 0.80),
        ("COMPRA CARTAO {vestuario}", 165, 0.60),
        ("KABUM COMERCIO ELETRONICO", 420, 0.80),
        ("SHEIN *PEDIDO {codigo}", 120, 0.60),
        ("COMPRA CARTAO CENTAURO {shopping}", 210, 0.50),
    ],
    "Assinaturas": [
        ("NETFLIX.COM", 44.9, 0.0),
        ("SPOTIFY BRASIL", 21.9, 0.0),
        ("DISNEY PLUS", 33.9, 0.0),
        ("AMAZON PRIME BR", 19.9, 0.0),
        ("MAX STREAMING", 34.9, 0.0),
        ("GOOGLE *YOUTUBE PREMIUM", 24.9, 0.0),
        ("APPLE.COM/BILL", 14.9, 0.0),
        ("GLOBOPLAY", 24.9, 0.0),
        ("DEEZER PREMIUM", 22.9, 0.0),
    ],
}

MARCADORES: dict[str, list[str]] = {
    "imobiliaria": ["IMOBILIARIA CENTRAL", "IMOB TRIANGULO", "ALUGUEL APTO 302", "JOSE A SILVA ALUGUEL", "IMOBILIARIA SANTA MONICA"],
    "condominio": ["RES PARQUE DAS ARVORES", "ED MIRANTE DO SOL", "COND VILLAGE UDI"],
    "internet": ["ALGAR TELECOM", "VIVO FIBRA", "CLARO NET VIRTUA"],
    "construcao": ["LEROY MERLIN", "CASA DO CONSTRUTOR", "MATERIAIS SANTA LUZIA"],
    "gas": ["ULTRAGAZ", "LIQUIGAS DISK"],
    "supermercado": ["SUPERMERCADO BRETAS", "ATACADAO", "CARREFOUR HIPER", "PAO DE ACUCAR", "MERCADINHO DO BAIRRO", "ASSAI ATACADISTA", "SUPERMERCADO BAHAMAS"],
    "restaurante": ["BURGER KING", "OUTBACK STEAKHOUSE", "PIZZARIA NAPOLI", "SUSHI TOKYO", "MC DONALDS", "RESTAURANTE SABOR MINEIRO", "ACAI DA PRACA", "TEMAKERIA ZEN"],
    "padaria": ["PAO QUENTE", "SANTA CLARA", "DOCE PAO"],
    "hortifruti": ["DONA MARIA", "SACOLAO CENTRAL"],
    "acougue": ["BOI GORDO", "CASA DE CARNES TRIANGULO"],
    "posto": ["IPIRANGA", "SHELL SELECT", "PETROBRAS BR", "ALE COMBUSTIVEIS"],
    "estacionamento": ["CENTER SHOPPING", "UBERLANDIA SHOPPING", "ESTAPAR"],
    "oficina": ["AUTO CENTER UDI", "MECANICA DO ZE", "PNEUS TRIANGULO"],
    "farmacia": ["DROGASIL", "DROGARIA PACHECO", "DROGA RAIA", "FARMACIA POPULAR", "DROGARIA SAO PAULO"],
    "medico": ["CARLOS MENDES", "ANA PAULA SOUZA", "RICARDO LIMA", "FERNANDA ROCHA"],
    "laboratorio": ["SABIN", "HERMES PARDINI", "LAB SAO LUCAS"],
    "faculdade": ["CENTRO UNIVERSITARIO", "FACULDADE TRIANGULO", "UNIVERSIDADE PARTICULAR"],
    "livraria": ["LEITURA", "SARAIVA", "CULTURA"],
    "idiomas": ["FISK", "WIZARD", "CNA"],
    "papelaria": ["CENTRAL", "UNIVERSITARIA", "KALUNGA"],
    "evento": ["SHOW SERTANEJO", "FESTIVAL DE VERAO", "STAND UP COMEDY", "TEATRO MUNICIPAL"],
    "bar": ["CHOPERIA DO PORTO", "BOTECO DO MANE", "PUB IRISH"],
    "cidade": ["ARAXA", "CALDAS NOVAS", "SAO PAULO", "BELO HORIZONTE"],
    "parque": ["DO SABIA", "AQUATICO HOT PARK", "DIVERSOES"],
    "loja": ["ELETRONICOS", "CASA E DECOR", "LOJA OFICIAL", "ACESSORIOS"],
    "vestuario": ["RENNER", "C&A MODAS", "RIACHUELO", "ZARA"],
    "shopping": ["CENTER SHOPPING", "UBERLANDIA SHOPPING"],
}

PREFIXOS_CARTAO = ["COMPRA CARTAO ", "COMPRA DEB ", "PAG*", "CARTAO VIRTUAL "]
SUFIXOS = ["", "", "", " UBERLANDIA BR", " UDI", " LJ {n}", " *{n}"]

# Peso de cada categoria no sorteio da base de treino (categorias do dia a dia
# aparecem mais vezes em um extrato real).
FREQUENCIA = {
    "Moradia": 0.10,
    "Alimentação": 0.22,
    "Transporte": 0.17,
    "Saúde": 0.09,
    "Educação": 0.08,
    "Lazer": 0.11,
    "Compras": 0.13,
    "Assinaturas": 0.10,
}


def _preencher(modelo: str, rng: np.random.Generator) -> str:
    texto = modelo
    while "{" in texto:
        inicio = texto.index("{")
        fim = texto.index("}", inicio)
        chave = texto[inicio + 1 : fim]
        if chave == "codigo":
            valor = str(rng.integers(1000, 9999))
        else:
            opcoes = MARCADORES[chave]
            valor = opcoes[rng.integers(len(opcoes))]
        texto = texto[:inicio] + valor + texto[fim + 1 :]
    return texto


def _ruido(texto: str, rng: np.random.Generator) -> str:
    """Imita a variação de formato entre bancos: prefixos, sufixos e erros de digitação."""
    if texto.startswith("COMPRA CARTAO ") and rng.random() < 0.35:
        texto = PREFIXOS_CARTAO[rng.integers(len(PREFIXOS_CARTAO))] + texto[len("COMPRA CARTAO ") :]
    sufixo = SUFIXOS[rng.integers(len(SUFIXOS))].replace("{n}", str(rng.integers(10, 999)))
    texto = texto + sufixo
    if rng.random() < 0.06 and len(texto) > 8:
        pos = int(rng.integers(2, len(texto) - 1))
        texto = texto[:pos] + texto[pos + 1 :]
    return texto


def _valor(media: float, dispersao: float, rng: np.random.Generator) -> float:
    if dispersao == 0:
        return round(media, 2)
    mu = np.log(media) - dispersao**2 / 2
    return round(float(rng.lognormal(mu, dispersao)), 2)


def gerar_transacao(categoria: str, rng: np.random.Generator, indice_modelo: int | None = None) -> tuple[str, float]:
    modelos = MODELOS[categoria]
    if indice_modelo is None:
        indice_modelo = int(rng.integers(len(modelos)))
    modelo, media, dispersao = modelos[indice_modelo]
    return _ruido(_preencher(modelo, rng), rng), _valor(media, dispersao, rng)


def gerar_base_treino(n: int = 3200, semente: int = 7, ruido_rotulo: float = 0.02) -> pd.DataFrame:
    """Base rotulada para treinar a rede neural.

    `ruido_rotulo` troca o rótulo de uma pequena fração das linhas, como
    acontece quando uma pessoa categoriza o próprio extrato à mão.
    """
    rng = np.random.default_rng(semente)
    categorias = list(FREQUENCIA)
    probs = np.array([FREQUENCIA[c] for c in categorias])
    probs = probs / probs.sum()
    linhas = []
    inicio = date(2026, 1, 1)
    for _ in range(n):
        categoria = categorias[rng.choice(len(categorias), p=probs)]
        descricao, valor = gerar_transacao(categoria, rng)
        rotulo = categoria
        if rng.random() < ruido_rotulo:
            rotulo = categorias[rng.integers(len(categorias))]
        dia = inicio + timedelta(days=int(rng.integers(0, 300)))
        linhas.append({"data": dia.isoformat(), "descricao": descricao, "valor": valor, "categoria": rotulo})
    return pd.DataFrame(linhas)


# Perfil do extrato de exemplo: (categoria, índice do modelo, vezes por mês).
PERFIL_EXEMPLO = [
    ("Moradia", 0, 1), ("Moradia", 1, 1), ("Moradia", 2, 1), ("Moradia", 3, 1), ("Moradia", 4, 1),
    ("Alimentação", 0, 4), ("Alimentação", 1, 6), ("Alimentação", 2, 4), ("Alimentação", 3, 6), ("Alimentação", 4, 3),
    ("Transporte", 0, 9), ("Transporte", 1, 4), ("Transporte", 2, 2), ("Transporte", 3, 3),
    ("Saúde", 0, 2), ("Saúde", 5, 1),
    ("Educação", 4, 1), ("Educação", 1, 1),
    ("Lazer", 0, 2), ("Lazer", 2, 3), ("Lazer", 3, 1), ("Lazer", 5, 1),
    ("Compras", 0, 2), ("Compras", 2, 2), ("Compras", 4, 1),
    ("Assinaturas", 0, 1), ("Assinaturas", 1, 1), ("Assinaturas", 2, 1), ("Assinaturas", 4, 1), ("Assinaturas", 5, 1),
]


# Transações que não seguem nenhum modelo da base de treino: estabelecimentos
# que a rede nunca viu e PIX para pessoas. Servem para mostrar a rede com
# confiança baixa (RF06).
NOVIDADES_EXEMPLO = [
    ("PIX ENVIADO MARIA EDUARDA COSTA", 150.00),
    ("MP *LOJINHA DA ANA", 85.00),
    ("PAG*DROGARIA ARAUJO", 54.30),
    ("HOTMART *CURSO DE EXCEL", 97.00),
    ("PAYPAL *STEAMGAMES", 45.90),
    ("ZE DELIVERY BEBIDAS", 89.40),
    ("CAFETERIA GRAO NOBRE", 18.50),
    ("TAG PEDAGIO CONECTCAR", 38.20),
    ("PIX ENVIADO JOAO PEDRO ALVES", 60.00),
]


def gerar_extrato_exemplo(meses: int = 3, semente: int = 2026) -> pd.DataFrame:
    """Extrato de três meses de uma pessoa fictícia (sem a coluna de categoria)."""
    rng = np.random.default_rng(semente)
    linhas = []
    for m in range(meses):
        mes = 9 + m  # setembro a novembro de 2026
        for categoria, indice, vezes in PERFIL_EXEMPLO:
            for _ in range(vezes):
                descricao, valor = gerar_transacao(categoria, rng, indice)
                dia = int(rng.integers(1, 29))
                linhas.append({"data": date(2026, mes, dia).isoformat(), "descricao": descricao, "valor": valor})
        for i in rng.choice(len(NOVIDADES_EXEMPLO), size=3, replace=False):
            descricao, valor = NOVIDADES_EXEMPLO[i]
            linhas.append({"data": date(2026, mes, int(rng.integers(1, 29))).isoformat(), "descricao": descricao, "valor": valor})
    extrato = pd.DataFrame(linhas).sort_values("data").reset_index(drop=True)
    return extrato


def _converter_valor(texto) -> float:
    if isinstance(texto, (int, float, np.number)):
        return abs(float(texto))
    t = str(texto).strip().replace("R$", "").replace(" ", "")
    if "," in t:  # formato brasileiro: 1.234,56
        t = t.replace(".", "").replace(",", ".")
    return abs(float(t))


def ler_extrato(arquivo: bytes | str | Path) -> pd.DataFrame:
    """Lê um CSV com as colunas data, descricao e valor (separador , ou ;).

    Valores negativos são tratados como despesas (o sinal é descartado).
    Levanta ValueError com uma mensagem clara se o arquivo não servir.
    """
    if isinstance(arquivo, (str, Path)):
        bruto = Path(arquivo).read_bytes()
    else:
        bruto = arquivo
    texto = None
    for codificacao in ("utf-8-sig", "latin-1"):
        try:
            texto = bruto.decode(codificacao)
            break
        except UnicodeDecodeError:
            continue
    if not texto or not texto.strip():
        raise ValueError("O arquivo está vazio.")
    separador = ";" if texto.splitlines()[0].count(";") > texto.splitlines()[0].count(",") else ","
    df = pd.read_csv(io.StringIO(texto), sep=separador, dtype=str)
    df.columns = [c.strip().lower().replace("ç", "c").replace("ã", "a") for c in df.columns]
    faltando = {"data", "descricao", "valor"} - set(df.columns)
    if faltando:
        raise ValueError(
            "O CSV precisa das colunas data, descricao e valor. Faltando: " + ", ".join(sorted(faltando))
        )
    df = df[["data", "descricao", "valor"] + (["categoria"] if "categoria" in df.columns else [])].copy()
    df = df.dropna(subset=["descricao", "valor"])
    try:
        df["valor"] = df["valor"].map(_converter_valor)
    except ValueError as erro:
        raise ValueError(f"Valor inválido no CSV: {erro}") from erro
    datas_texto = df["data"].astype(str).str.strip()
    datas = pd.to_datetime(datas_texto, format="%Y-%m-%d", errors="coerce")
    datas = datas.fillna(pd.to_datetime(datas_texto, format="%d/%m/%Y", errors="coerce"))
    df["data"] = datas
    if df["data"].isna().all():
        raise ValueError("Nenhuma data válida. Use o formato AAAA-MM-DD ou DD/MM/AAAA.")
    df = df.dropna(subset=["data"])
    df = df[df["valor"] > 0].reset_index(drop=True)
    if df.empty:
        raise ValueError("Nenhuma transação válida no arquivo.")
    return df


def salvar_dados_padrao(pasta: Path) -> None:
    pasta.mkdir(parents=True, exist_ok=True)
    gerar_base_treino().to_csv(pasta / "base_treino_rotulada.csv", index=False, encoding="utf-8")
    gerar_extrato_exemplo().to_csv(pasta / "extrato_exemplo.csv", index=False, encoding="utf-8")
