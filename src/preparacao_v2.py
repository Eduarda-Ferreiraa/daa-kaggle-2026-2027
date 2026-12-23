"""
Preparação de dados v2 — ML@DAA 2026/2027 (previsão de AGE_RANGE).

Ideia central: quase todas as 236 colunas são respostas de um questionário (texto),
mas 209 delas usam apenas 81 escalas de resposta, a maioria COM ORDEM
("Nenhuma < Alguma < Muita dificuldade < Não consegue"). O one-hot deita fora essa
ordem; aqui cada escala é mapeada para números pela ordem certa.

As respostas especiais NÃO são tratadas como lixo:
  * "Não aplicável"  -> NaN no valor + flag <col>__na  (pergunta saltada pelo
                        questionário: muito informativa da idade, ex. perguntas de
                        trabalho para reformados, de gravidez para mulheres jovens);
  * "Sem resposta"/"NR" -> NaN no valor + flag <col>__sr.

Por cima disso criam-se scores por domínio com significado clínico
(doenças crónicas, limitações funcionais, autonomia, PHQ-8, dor, IMC, tabaco,
álcool, atividade física, alimentação, apoio social, fase de vida).

Uso:
    from preparacao_v2 import PreparacaoV2
    prep = PreparacaoV2()                 # one_hot=True por defeito
    X_train = prep.fit_transform(train_df)  # ignora AGE_RANGE, PID, HHID
    X_test  = prep.transform(test_df)
    y = train_df["AGE_RANGE"]

Tudo é determinístico, exceto as categorias do one-hot, que se aprendem no fit
(só com o treino). Não há nenhuma estatística do alvo, por isso não há fuga de
informação dentro da validação cruzada.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# ---------------------------------------------------------------------------
# Respostas especiais
# ---------------------------------------------------------------------------
SEM_RESPOSTA = {"Sem resposta", "NR"}
NAO_APLICAVEL = {"Não aplicável", "Não aplicável (nunca tentou ou não precisa de o fazer)"}

EXCLUIR = ["PID", "HHID", "PROXY", "COUNTRY", "AGE_RANGE"]  # ids, constantes, alvo

# ---------------------------------------------------------------------------
# Escalas ordinais (valor -> número, do "menos" para o "mais")
# ---------------------------------------------------------------------------
SIM_NAO = {"Não": 0, "Sim": 1}
DIFICULDADE = {"Nenhuma dificuldade": 0, "Alguma dificuldade": 1,
               "Muita dificuldade": 2, "Não consegue de todo": 3}
FREQ_MH = {"Nunca": 0, "Vários dias": 1, "Mais do que metade dos dias": 2,
           "Quase todos os dias": 3}
FREQ_ALIM = {"Nunca": 0, "Menos de uma vez por semana": 1, "1 a 3 vezes por semana": 2,
             "4 a 6 vezes por semana": 3, "Uma vez ou mais por dia": 4}
ACORDO = {"Totalmente em desacordo": 1, "Em desacordo": 2, "Mais ou menos em desacordo": 3,
          "Nem de acordo nem em desacordo": 4, "Mais ou menos de acordo": 5,
          "De acordo": 6, "Totalmente de acordo": 7}
NECESSIDADE = {"Não houve necessidade": 0, "Precisou e satisfez essa necessidade": 1,
               "Precisou e não satisfez essa necessidade": 2}
SAUDE = {"Muito bom": 0, "Bom": 1, "Razoável": 2, "Mau": 3, "Muito mau": 4}
TEMPO_PA234 = {"Nos últimos 12 meses": 0, "Entre 1 ano e menos de 3 anos": 1,
               "Entre 3 anos e menos de 5 anos": 2, "5 anos ou mais": 3, "Nunca": 4}
TEMPO_AM24 = {"Há menos de 12 meses": 0, "Há 12 meses ou mais": 1, "Nunca": 2}
TEMPO_PA78 = {"Nos últimos 12 meses": 0, "Entre 1 ano e menos de 2 anos": 1,
              "Entre 2 anos e menos de 3 anos": 2, "Entre 3 anos e menos de 5 anos": 3,
              "5 anos ou mais": 4, "Nunca": 5}
UN1 = {"Não houve necessidade": 0, "Não": 1, "Sim": 2}
DURACAO_PE = {"10 a 29 minutos": 20, "30 a 59 minutos": 45, "1 hora a menos de 2 horas": 90,
              "2 horas a menos de 3 horas": 150, "3 horas ou mais": 200}
BEBIDAS = {"0 bebidas por dia": 0, "1 bebida por dia": 1, "2 bebidas por dia": 2,
           "3 bebidas por dia": 3, "4 a 5 bebidas por dia": 4.5, "6 a 9 bebidas por dia": 7.5,
           "10 a 15 bebidas por dia": 12.5, "16 ou mais bebidas por dia": 16}
DIAS_AL = {"Em nenhum dos dias": 0, "1 dia": 1, "2 dias": 2, "3 dias": 3, "4 dias": 4}
FREQ_ALCOOL = {"Nunca consumiu, ou só ocasionalmente para provar": 0,
               "Não consumiu nos últimos 12 meses, por ter deixado de consumir álcool": 0,
               "Menos de uma vez por mês": 1, "Uma vez por mês": 2, "2 a 3 dias por mês": 3,
               "1 a 2 dias por semana": 4, "3 a 4 dias por semana": 5,
               "5 a 6 dias por semana": 6, "Todos os dias ou quase todos os dias": 7}
DIAS_POR_SEMANA_ALCOOL = {0: 0, 1: 0.1, 2: 0.25, 3: 0.6, 4: 1.5, 5: 3.5, 6: 5.5, 7: 7}

ORDINAIS: Dict[str, Dict[str, float]] = {}


def _reg(cols, mapping):
    for c in cols:
        ORDINAIS[c] = mapping


_reg(["IN1", "IN7a", "IN7b", "IN7c", "IN7d", "IN7e", "IN7f", "IN7g", "IN7h", "AW1", "PC2", "PC3",
      "HA2", "HA3", "IN60", "NT1", "NT2", "IN23", "NT3", "IN28", "IN30", "IN31", "IN32", "IN33",
      "IN34", "IN35", "IN36", "IN37", "IN38", "IN39", "IN40", "IN41", "IN42", "SK3", "IN461",
      "IN462", "IN463", "IN464", "IN465", "IN466", "IN467", "IN10", "IN12",
      "IN6", "HS2", "CD1A", "CD1B", "CD1C", "CD1D", "CD1E", "CD1F", "CD1G", "CD1H", "CD1I", "CD1J",
      "CD1K", "CD1L", "CD1M", "CD1N", "CD1O", "CD1P", "AC1A", "AC1B", "AC1C", "AM6A", "AM6B",
      "AM7", "IN61", "MD1", "MD2", "IN63", "IN64", "IN65", "IN66", "IC1", "IN67",
      "AC_IN1", "AC_IN2"], SIM_NAO)
_reg(["PL2", "PL4", "PL5", "PC1A", "PC1B", "PC1C", "PC1D", "PC1E", "IN15",
      "HA1A", "HA1B", "HA1C", "HA1D", "HA1E", "HA1F", "HA1G",
      "IN8", "PL6", "IN9", "PL7", "PL8", "PL9_tot"], DIFICULDADE)
_reg([f"MH1{l}" for l in "ABCDEFGH"], FREQ_MH)
_reg(["DH1", "DH3", "DH5", "DH6", "IN68", "IN69", "IN70", "IN71"], FREQ_ALIM)
_reg(["IN50", "IN51", "IN52", "IN53", "IN54"], ACORDO)
_reg(["UN2A", "UN2B", "UN2C", "UN2D"], NECESSIDADE)
_reg(["HS1", "CD2"], SAUDE)
_reg(["PA2", "PA3", "PA4"], TEMPO_PA234)
_reg(["AM2", "AM4"], TEMPO_AM24)
_reg(["PA7_NAC", "PA8_NAC"], TEMPO_PA78)
_reg(["UN1A", "UN1B"], UN1)
_reg(["PE3", "PE5"], DURACAO_PE)
_reg(["AL3", "AL5"], BEBIDAS)
_reg(["AL2", "AL4"], DIAS_AL)
_reg(["AL1", "AL6"], FREQ_ALCOOL)
ORDINAIS.update({
    "SEX": {"Homem": 0, "Mulher": 1},
    "DEG_URB": {"Áreas pouco povoadas": 0, "Áreas mediamente povoadas": 1,
                "Áreas densamente povoadas": 2},
    "HATLEVEL": {"Nenhum nível completado": 0, "Básico 1º e 2º ciclo": 1, "Básico 3º ciclo": 2,
                 "Secundário": 3, "Pós secundário": 4, "C.T.Superior Profissional": 5,
                 "Bacharelato ou licenciatura 1º ciclo": 6,
                 "Licenciatura pré-bolonha ou mestrado 2º ciclo": 7, "Doutoramento": 8},
    "HHINCOME": {f"{i}º quintil": i for i in range(1, 6)},
    "HS3": {"Nada limitado": 0, "Limitado mas não severamente": 1, "Severamente limitado": 2},
    "AC2": {"Não foi necessária intervenção": 0, "Intervenção médica ou de enfermeiro": 1,
            "Cuidados em hospital (com ou sem internamento)": 2},
    "AW2_COD": {"1-7": 4, "8-14": 11, "15-30": 22.5, "31-180": 105, ">= 181": 200},
    "PL1": {"Não": 0, "Sim": 1, "Cego (não consegue ver de todo)": 2},
    "PL3": {"Não": 0, "Sim": 1, "Surdo (surdez profunda)": 2},
    "PN1": {"Nenhuma": 0, "Muito ligeira": 1, "Ligeira": 2, "Moderada": 3, "Intensa": 4,
            "Muito intensa": 5},
    "PN2": {"Nada": 0, "Um pouco": 1, "De forma moderada": 2, "Bastante": 3,
            "De forma extrema": 4},
    "AM1": {"Há menos de 6 meses": 0, "6 a menos de 12 meses": 1, "Há 12 meses ou mais": 2,
            "Nunca": 3},
    "IN18": {"Nunca": 0, "Menos de uma vez por semana": 1, "Algumas vezes por semana": 2,
             "Todos os dias, apenas de manhã": 3, "Todos os dias, apenas antes de se deitar": 3,
             "Todos os dias, de manhã e antes de se deitar": 4,
             "Todos os dias, de manhã, após o almoço e antes de se deitar": 5},
    "IN19": {"Há menos de 10 anos": 0, "Entre 10 anos e menos de 20 anos": 1,
             "20 anos ou mais": 2, "Nunca": 3},
    "PA5": {"Nos últimos 12 meses": 0, "Entre 1 ano e menos de 2 anos": 1,
            "Entre 2 anos e menos de 3 anos": 2, "3 anos ou mais": 3, "Nunca": 4},
    "PA6": {"Nos últimos 12 meses": 0, "Entre 1 ano e menos de 5 anos": 1,
            "Entre 5 anos e menos de 10 anos": 2, "10 anos ou mais": 3, "Nunca": 4},
    "IN27": {"Não fumou": 0, "Ocasionalmente (menos de uma vez por mês)": 1,
             "Ocasionalmente (uma vez por mês)": 2, "Ocasionalmente (alguns dias por mês)": 3,
             "Ocasionalmente (alguns dias por semana)": 4, "Diariamente": 5},
    "PE1": {"Não executa nenhuma das tarefas indicadas": 0,
            "Sentada ou em pé em atividades que envolvem um esforço físico ligeiro": 1,
            "Em movimento ou em tarefas que exigem um esforço físico moderado": 2,
            "Em trabalhos pesados ou fisicamente exigentes": 3},
    "IN43": {"Não fuma": 0, "Já fumou, mas atualmente não fuma": 1, "Fuma ocasionalmente": 2,
             "Fuma diariamente": 3},
    "SK6": {"Nunca": 0, "Não, mas já utilizou": 1, "Sim, ocasionalmente": 2,
            "Sim, diariamente": 3},
    "SK5": {"Nunca ou quase nunca": 0, "Menos de uma vez por semana": 1,
            "Pelo menos uma vez por semana (mas não diariamente)": 2,
            "Diariamente, menos de 1 hora por dia": 3, "Diariamente, 1 hora ou mais por dia": 4},
    "SS1": {"Nenhuma": 0, "1 ou 2": 1, "3 a 5": 2, "6 ou mais": 3},
    "SS2": {"Nenhuma preocupação e interesse": 0, "Pouca preocupação e interesse": 1,
            "Alguma preocupação e interesse": 2, "Muita preocupação e interesse": 3},
    "SS3": {"Muito difícil": 0, "Difícil": 1, "Possível": 2, "Fácil": 3, "Muito fácil": 4},
    "IC3": {"Menos de 10 horas": 5, "Entre 10 horas e menos de 20 horas": 15,
            "20 horas ou mais": 25},
    "IN11": {"Não": 0, "Sim": 1, "Desloca-se em cadeira de rodas": 2},
    "IN13": {"Sozinho, sem dificuldade": 0, "Sozinho, mas com dificuldade": 1,
             "Só com ajuda": 2},
    "UN_DUMMY": {},
})
ORDINAIS.pop("UN_DUMMY")

# Valores "especiais" de escalas ordinais que não são Não aplicável nem Sem resposta
OUTROS_ESPECIAIS = {"SS2": {"Não consegue avaliar"}}

# ---------------------------------------------------------------------------
# Colunas numéricas guardadas como texto
# ---------------------------------------------------------------------------
NUMERICAS = ["IN2", "IN3", "IN4", "HO12_COD", "HO34_COD", "AM3", "AM5", "IN25", "IN26", "BM1",
             "BM2", "DH2", "DH4", "SK2", "IN45", "IN47", "IN55", "IN56", "IN57", "IN59",
             "PE2", "PE4", "PE6", "PE8", "IN29", "HHNBPERS_COD", "HHNBPERS_0_13_COD",
             "HH_ACT", "HH_INACT", "REFMONTH", "REFYEAR"]
HORAS_MINUTOS = ["PE7", "PE9"]          # formato HHMM, ex. "0130" = 90 minutos

# ---------------------------------------------------------------------------
# Colunas nominais (sem ordem) -> one-hot
# ---------------------------------------------------------------------------
NOMINAIS = ["NUTS1", "REGION", "NUTS2_AG", "CITIZEN_COD", "BIRTHPLACE_COD",
            "BIRTHPLACEFATH_COD", "BIRTHPLACEMOTH_COD", "MARSTALEGAL", "PARTNERS", "MAINSTAT",
            "FT_PT", "JOBSTAT_COD", "JOBISCO_COD", "LOCNACE_COD", "HHTYPE", "IN5", "IN16",
            "IN17", "IN62", "IN20", "IN21", "IN22", "IN44", "IN49", "IC2", "IN14"]

# Grupos para os scores por domínio
DOENCAS_CRONICAS = [f"CD1{l}" for l in "ABCDEFGHIJKLMNOP"]
SENSORIAL_MOTOR = ["PL2", "PL4", "PL5", "PL6", "PL7", "PL8", "PL9_tot", "IN8", "IN9"]
CUIDADOS_PESSOAIS = ["PC1A", "PC1B", "PC1C", "PC1D", "PC1E"]
TAREFAS_CASA = ["HA1A", "HA1B", "HA1C", "HA1D", "HA1E", "HA1F", "HA1G"]
PHQ8 = [f"MH1{l}" for l in "ABCDEFGH"]
ALIMENTACAO = ["DH1", "DH3", "DH5", "DH6", "IN68", "IN69", "IN70", "IN71"]
ACORDO_COLS = ["IN50", "IN51", "IN52", "IN53", "IN54"]
NECESSIDADES = ["UN2A", "UN2B", "UN2C", "UN2D", "UN1A", "UN1B"]


def _num(series: pd.Series) -> pd.Series:
    """Converte texto numérico, incluindo '>= 25', '53 ou mais', '>=7'."""
    s = series.astype("string").str.strip()
    s = s.str.replace(r"^>=?\s*", "", regex=True).str.replace(r"\s*ou mais$", "", regex=True)
    return pd.to_numeric(s, errors="coerce")


def _hhmm(series: pd.Series) -> pd.Series:
    s = series.astype("string").str.strip()
    ok = s.str.fullmatch(r"\d{3,4}").fillna(False)
    v = pd.Series(np.nan, index=series.index)
    z = s[ok].str.zfill(4)
    v[ok] = z.str[:2].astype(float) * 60 + z.str[2:].astype(float)
    return v


class PreparacaoV2(BaseEstimator, TransformerMixin):
    """Transformador sklearn: DataFrame bruto -> DataFrame numérico (com NaN).

    Parâmetros
    ----------
    one_hot : bool
        True cria colunas 0/1 para as nominais (para qualquer modelo).
        False deixa as nominais como dtype 'category' (LightGBM/CatBoost nativos).
    flags_especiais : bool
        Cria as flags <col>__na e <col>__sr (só para colunas onde ocorrem no treino).
    scores : bool
        Cria os scores por domínio.
    """

    def __init__(self, one_hot: bool = True, flags_especiais: bool = True, scores: bool = True,
                 min_freq_flag: int = 5):
        self.one_hot = one_hot
        self.flags_especiais = flags_especiais
        self.scores = scores
        self.min_freq_flag = min_freq_flag

    # ----------------------------------------------------------------- base
    def _base(self, df: pd.DataFrame) -> (pd.DataFrame, pd.DataFrame):
        out = {}
        flags = {}
        cols = [c for c in df.columns if c not in EXCLUIR]
        for c in cols:
            raw = df[c].astype("string").str.strip()
            is_sr = raw.isin(SEM_RESPOSTA)
            is_na = raw.isin(NAO_APLICAVEL)
            flags[f"{c}__sr"] = is_sr.fillna(False).astype("int8")
            flags[f"{c}__na"] = is_na.fillna(False).astype("int8")
            if c in ORDINAIS:
                out[c] = raw.map(ORDINAIS[c]).astype(float)
                for extra in OUTROS_ESPECIAIS.get(c, ()):
                    flags[f"{c}__outro"] = (raw == extra).fillna(False).astype("int8")
            elif c in NUMERICAS:
                out[c] = _num(raw)
            elif c in HORAS_MINUTOS:
                out[c] = _hhmm(raw)
            elif c in NOMINAIS:
                out[c] = raw.where(~(is_sr | is_na))
            elif c == "PA1":   # data AAAAMM da última vez / 'Há mais de 1 ano' / 'Nunca'
                ref = df["REFYEAR"].astype(float) * 12 + df["REFMONTH"].astype(float)
                d = _num(raw)
                meses = ref - ((d // 100) * 12 + d % 100)
                meses = meses.where(d > 190000)
                meses = meses.where(meses >= 0, 0)
                meses[raw == "Há mais de 1 ano"] = 18
                out["PA1_meses"] = meses
                flags["PA1__nunca"] = (raw == "Nunca").fillna(False).astype("int8")
            elif c == "IN24":  # ano de um acontecimento (ex. último parto) -> anos decorridos
                ano = _num(raw)
                out["IN24_anos_desde"] = df["REFYEAR"].astype(float) - ano
                flags["IN24__sem_termo"] = raw.str.contains("Gravidez sem termo").fillna(False).astype("int8")
            else:
                # coluna nova/desconhecida: tenta número, senão nominal
                num = _num(raw)
                out[c] = num if num.notna().mean() > 0.5 else raw.where(~(is_sr | is_na))
                if c not in NOMINAIS and not (num.notna().mean() > 0.5):
                    self._extra_nominais.add(c)
        return pd.DataFrame(out, index=df.index), pd.DataFrame(flags, index=df.index)

    # --------------------------------------------------------------- scores
    @staticmethod
    def _scores(X: pd.DataFrame, F: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
        S = {}

        # Número da pessoa dentro do agregado: HHID = PID * 100 + nº da pessoa.
        # A pessoa 1 (responsável pelo agregado) quase nunca tem 15-17 anos; as pessoas 3+ são
        # sobretudo filhos jovens. Mesma distribuição no treino e no teste.
        if "HHID" in df.columns and "PID" in df.columns:
            membro = (pd.to_numeric(df["HHID"], errors="coerce")
                      - pd.to_numeric(df["PID"], errors="coerce") * 100)
            S["membro_agregado"] = membro.where(membro.between(1, 20))
            S["e_responsavel"] = (S["membro_agregado"] == 1).astype(float)
            S["e_terceiro_ou_mais"] = (S["membro_agregado"] >= 3).astype(float)

        def g(cols):
            return X[[c for c in cols if c in X.columns]]

        # Doenças crónicas
        cd = g(DOENCAS_CRONICAS)
        S["n_doencas_cronicas"] = cd.sum(axis=1, min_count=1)
        S["prop_doencas_cronicas"] = cd.mean(axis=1)
        S["multimorbilidade"] = (S["n_doencas_cronicas"] >= 2).astype(float)

        # Limitações funcionais
        for nome, cols in [("sensorial_motor", SENSORIAL_MOTOR), ("cuidados_pessoais", CUIDADOS_PESSOAIS),
                           ("tarefas_casa", TAREFAS_CASA)]:
            b = g(cols)
            S[f"{nome}_soma"] = b.sum(axis=1, min_count=1)
            S[f"{nome}_max"] = b.max(axis=1)
            S[f"{nome}_n_com_dificuldade"] = (b >= 1).sum(axis=1)
            S[f"{nome}_n_grave"] = (b >= 2).sum(axis=1)
        S["limitacao_global"] = (S["sensorial_motor_soma"].fillna(0) + S["cuidados_pessoais_soma"].fillna(0)
                                 + S["tarefas_casa_soma"].fillna(0))
        S["usa_oculos_ou_cego"] = X.get("PL1")
        S["usa_aparelho_auditivo"] = X.get("PL3")

        # Saúde mental (PHQ-8: 0-24; >=10 = depressão moderada+)
        phq = g(PHQ8)
        S["phq8"] = phq.sum(axis=1, min_count=6)
        S["phq8_depressao"] = (S["phq8"] >= 10).astype(float).where(S["phq8"].notna())

        # Dor
        S["dor_total"] = X.get("PN1", 0) + X.get("PN2", 0)

        # Saúde autoavaliada combinada
        S["saude_mau_e_limitado"] = X.get("HS1") * (X.get("HS3").fillna(0) + 1)

        # IMC com limites plausíveis
        h = X.get("BM1"); w = X.get("BM2")
        hv = h.where(h.between(120, 215)); wv = w.where(w.between(30, 250))
        imc = wv / (hv / 100) ** 2
        S["imc"] = imc.where(imc.between(12, 70))
        S["imc_classe"] = pd.cut(S["imc"], [0, 18.5, 25, 30, 35, 40, 100], labels=False).astype(float)
        S["altura_valida"] = hv
        S["peso_valido"] = wv

        # Atividade física
        for dias, dur, nome in [("PE2", "PE3", "min_caminhar_semana"), ("PE4", "PE5", "min_bicicleta_semana")]:
            d = X.get(dias); m = X.get(dur)
            S[nome] = (d.fillna(0) * m.fillna(0)).where(d.notna())
        S["min_desporto_semana"] = (X.get("PE6").fillna(0) * X.get("PE7").fillna(0)).where(X.get("PE6").notna())
        S["min_atividade_total"] = S["min_caminhar_semana"].fillna(0) + S["min_bicicleta_semana"].fillna(0) \
            + S["min_desporto_semana"].fillna(0)
        S["cumpre_oms_150min"] = (S["min_atividade_total"] >= 150).astype(float)
        S["min_sentado_dia"] = X.get("PE9")

        # Tabaco
        fum = X.get("IN43")
        S["fumador_atual"] = fum.isin([2, 3]).astype(float).where(fum.notna())
        S["ex_fumador"] = (fum == 1).astype(float).where(fum.notna())
        S["fumou_alguma_vez"] = (fum >= 1).astype(float).where(fum.notna())

        # Álcool
        freq = X.get("AL1")
        dias_sem = freq.map(DIAS_POR_SEMANA_ALCOOL)
        S["alcool_dias_semana"] = dias_sem
        S["alcool_bebidas_semana"] = dias_sem * X.get("AL3").fillna(0)
        raw_al1 = df["AL1"].astype("string")
        S["ex_bebedor"] = raw_al1.str.startswith("Não consumiu nos últimos 12 meses").fillna(False).astype(float)
        S["nunca_bebeu"] = raw_al1.str.startswith("Nunca consumiu").fillna(False).astype(float)
        S["binge"] = X.get("AL6")

        # Alimentação
        ali = g(ALIMENTACAO)
        S["alimentacao_soma"] = ali.sum(axis=1, min_count=4)
        S["alimentacao_media"] = ali.mean(axis=1)

        # Apoio social
        S["apoio_social"] = X.get("SS1").fillna(1) + X.get("SS2").fillna(1.5) + X.get("SS3").fillna(2)
        ac = g(ACORDO_COLS)
        S["acordo_media"] = ac.mean(axis=1)
        nec = g(NECESSIDADES)
        S["n_necessidades_nao_satisfeitas"] = (nec == 2).sum(axis=1)

        # Uso de cuidados de saúde
        S["n_contactos_saude"] = g(["AM6A", "AM6B", "AM7", "MD1", "MD2", "IN61", "IN63", "IN64",
                                    "IN65", "IN66", "IN67"]).sum(axis=1, min_count=1)
        S["internamento_noites"] = X.get("HO12_COD")

        # Fase de vida (estrutura do questionário / agregado)
        raw = lambda c: df[c].astype("string") if c in df.columns else pd.Series(pd.NA, index=df.index)
        S["reformado"] = raw("MAINSTAT").str.startswith("Reformado").fillna(False).astype(float)
        S["estudante"] = raw("MAINSTAT").str.startswith("Aluno").fillna(False).astype(float)
        S["empregado"] = raw("MAINSTAT").str.startswith("Tem um emprego").fillna(False).astype(float)
        S["viuvo"] = (raw("MARSTALEGAL") == "Viúvo").fillna(False).astype(float)
        S["solteiro"] = (raw("MARSTALEGAL") == "Solteiro").fillna(False).astype(float)
        S["menopausa"] = (raw("IN22") == "Está na menopausa").fillna(False).astype(float)
        S["filhos_menores_25"] = raw("HHTYPE").str.contains("< 25").fillna(False).astype(float)
        S["filhos_todos_maiores_25"] = raw("HHTYPE").str.contains(">= 25").fillna(False).astype(float)
        S["vive_so"] = (raw("HHTYPE") == "Agregado unipessoal").fillna(False).astype(float)
        S["n_pessoas_agregado"] = X.get("HHNBPERS_COD")
        S["n_criancas_agregado"] = X.get("HHNBPERS_0_13_COD")
        S["prop_inativos_agregado"] = X.get("HH_INACT") / X.get("HHNBPERS_COD")
        S["escolaridade_x_reformado"] = X.get("HATLEVEL") * S["reformado"]

        # Idades de acontecimentos (nunca ultrapassam a idade real -> limite mínimo)
        #   IN47 = idade em que começou a fumar; IN45 = idade em que deixou de fumar;
        #   IN2, IN3, IN4 = idades de outros acontecimentos (verificado: valor <= idade em ~100%)
        idades = g(["IN2", "IN3", "IN4", "IN45", "IN47"])
        S["idade_minima"] = idades.max(axis=1)
        limites = np.array([18, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85])
        S["escalao_minimo"] = pd.Series(np.searchsorted(limites, S["idade_minima"].fillna(0), side="right"),
                                        index=X.index).astype(float).where(S["idade_minima"].notna())
        S["anos_fumou_ex"] = (X.get("IN45") - X.get("IN47")).where(lambda v: v >= 0)
        S["cigarros_dia"] = X.get("SK2")
        S["idade_filho_ou_evento"] = X.get("IN24_anos_desde")

        # Portas por idade do questionário (descobertas nos dados; regra sem exceções no treino):
        #   PC1A respondida  <=> 55+ anos;  NT1 respondida (só mulheres) <=> <= 59 anos
        porta55 = (1 - F["PC1A__na"]).astype(float) if "PC1A__na" in F else np.nan
        portaNT = (1 - F["NT1__na"]).astype(float) if "NT1__na" in F else np.nan
        S["porta_55_mais"] = porta55
        S["porta_mulher_ate_59"] = portaNT
        S["certeza_55_59"] = porta55 * portaNT

        # Padrão de respostas do questionário (perguntas saltadas e sem resposta)
        na_cols = [c for c in F.columns if c.endswith("__na")]
        sr_cols = [c for c in F.columns if c.endswith("__sr")]
        S["n_nao_aplicavel"] = F[na_cols].sum(axis=1)
        S["n_sem_resposta"] = F[sr_cols].sum(axis=1)
        for prefixo in ["IN2", "PE", "AL", "SK", "IN4", "IC", "PA", "AM", "UN", "AC"]:
            cols = [c for c in na_cols if c.startswith(prefixo)]
            if cols:
                S[f"n_na_{prefixo}"] = F[cols].sum(axis=1)
        return pd.DataFrame(S, index=X.index).astype(float)

    # ------------------------------------------------------------- sklearn
    def fit(self, X: pd.DataFrame, y=None):
        self._extra_nominais = set()
        base, flags = self._base(X)
        self.nominais_ = [c for c in NOMINAIS if c in base.columns] + sorted(self._extra_nominais)
        # flags: só as que existem com frequência mínima no treino
        keep = flags.columns[flags.sum() >= self.min_freq_flag]
        self.flags_ = list(keep)
        self.categorias_ = {c: sorted(base[c].dropna().unique().tolist()) for c in self.nominais_}
        out = self._montar(base, flags, X)
        self.colunas_ = list(out.columns)
        return self

    def _montar(self, base, flags, df):
        partes = []
        num = base.drop(columns=[c for c in self.nominais_ if c in base.columns])
        partes.append(num.astype(float))
        if self.one_hot:
            for c in self.nominais_:
                cats = self.categorias_[c]
                oh = pd.DataFrame({f"{c}=={v}": (base[c] == v).fillna(False).astype("int8") for v in cats},
                                  index=base.index)
                partes.append(oh)
        else:
            cat = pd.DataFrame({c: pd.Categorical(base[c], categories=self.categorias_[c])
                                for c in self.nominais_}, index=base.index)
            partes.append(cat)
        if self.flags_especiais:
            partes.append(flags.reindex(columns=self.flags_, fill_value=0))
        if self.scores:
            partes.append(self._scores(base, flags, df))
        out = pd.concat(partes, axis=1)
        out.columns = [re.sub(r"[^0-9A-Za-z_=À-ÿ]+", "_", c) for c in out.columns]
        return out

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._extra_nominais = set()
        base, flags = self._base(X)
        for c in self.nominais_:
            if c not in base.columns:
                base[c] = np.nan
        out = self._montar(base, flags, X)
        return out.reindex(columns=self.colunas_, fill_value=0)


def relatorio_mapeamento(df: pd.DataFrame) -> pd.DataFrame:
    """Para cada coluna: tipo atribuído e respostas que NÃO foram mapeadas (deve ficar vazio)."""
    linhas = []
    for c in df.columns:
        if c in EXCLUIR:
            continue
        vals = set(df[c].dropna().astype(str).str.strip().unique())
        if c in ORDINAIS:
            tipo = "ordinal"
            falta = vals - set(ORDINAIS[c]) - SEM_RESPOSTA - NAO_APLICAVEL - OUTROS_ESPECIAIS.get(c, set())
        elif c in NUMERICAS or c in HORAS_MINUTOS:
            tipo = "numérica"
            conv = _num(df[c]) if c in NUMERICAS else _hhmm(df[c])
            falta = set(df[c][conv.isna() & df[c].notna()].astype(str).str.strip()) - SEM_RESPOSTA - NAO_APLICAVEL
        elif c in NOMINAIS:
            tipo, falta = "nominal", set()
        elif c in ("PA1", "IN24"):
            tipo, falta = "especial", set()
        else:
            tipo, falta = "NÃO MAPEADA", vals
        linhas.append({"coluna": c, "tipo": tipo, "n_valores": len(vals),
                       "respostas_nao_mapeadas": sorted(falta)})
    return pd.DataFrame(linhas)
