# Preparação de dados v2

Módulo: `src/preparacao_v2.py` (classe `PreparacaoV2`, compatível com scikit-learn: `fit` / `transform`).

## Resultado

Mesmo modelo (LightGBM, `class_weight='balanced'`, early stopping), mesma validação cruzada
estratificada de 5 folds (`random_state=42`), métrica Macro F1 sobre as previsões out-of-fold:

| Configuração | Macro F1 | Nº de features |
|---|---|---|
| Preparação atual (`src/preparar_dados.py`, one-hot de tudo) | 0,4602 | 2 519 |
| v2 sem scores por domínio | 0,4724 | 664 |
| v2 sem flags de respostas especiais | 0,4720 | 432 |
| v2 completa | 0,4743 | 736 |
| **v2.1 (+ idade mínima e portas explícitas)** | **0,4747** | 744 |

O LightGBM serve aqui só como "régua" para comparar preparações: o modelo, os folds e os
hiperparâmetros são iguais em todas as linhas, muda apenas a preparação.

O maior ganho vem da **codificação ordinal** (+0,012). As flags de respostas especiais e os scores
por domínio somam cerca de +0,002 cada.

## Descobertas nos dados

### 1. 209 das 236 colunas usam só 81 escalas de resposta, quase todas com ordem
Exemplos: "Nenhuma < Alguma < Muita dificuldade < Não consegue de todo";
"Nunca < Vários dias < Mais do que metade dos dias < Quase todos os dias";
"Muito bom < Bom < Razoável < Mau < Muito mau". O one-hot trata estas respostas como categorias
sem relação. A v2 converte cada escala para números pela ordem certa. A lista completa está em
`ORDINAIS` no módulo, e `dicionario_de_dados.csv` confirma que **nenhuma resposta ficou por
mapear** (treino e teste).

### 2. O questionário tem portas por idade (regra determinística, sem exceções no treino)
- As perguntas de autonomia **PC1A–PC1E, IN15, HA1A–HA1G, PC2, PC3, HA2, HA3** só foram feitas a
  pessoas com **55 ou mais anos**. Respondeu ⇔ escalão 9–15; "Não aplicável" ⇔ escalão 0–8.
- As perguntas **NT1–NT3, IN20–IN28** (saúde reprodutiva) só foram feitas a **mulheres até aos
  59 anos**.
- Consequência: as mulheres que responderam às duas são **todas do escalão 55–59** (101 no treino,
  sem exceção; **35 no teste**). A v2 marca-as com `certeza_55_59`.

### 3. Algumas colunas numéricas são idades de acontecimentos
Verificado nos dados: o valor nunca ultrapassa a idade real do escalão.
- `IN47`: idade em que começou a fumar (fumadores e ex-fumadores);
- `IN45`: idade em que deixou de fumar (ex-fumadores);
- `IN2`, `IN3`, `IN4`: idades de outros acontecimentos.

Daqui saem `idade_minima` (o máximo destas idades), `escalao_minimo` e `anos_fumou_ex`.
`IN24` é um ano, convertido em `IN24_anos_desde` (= REFYEAR − IN24); tem correlação de 0,76
com o escalão.

### 4. O número da pessoa dentro do agregado
`HHID = PID × 100 + nº da pessoa no agregado`. A pessoa 1 (responsável) quase nunca tem 15–17
anos; as pessoas 3 e seguintes são sobretudo filhos jovens (15–24 anos). A distribuição é igual no
treino e no teste, por isso é informação real do inquérito, não fuga. A v2 cria `membro_agregado`,
`e_responsavel` e `e_terceiro_ou_mais` (os identificadores em si continuam fora do modelo).
Ganho medido no LightGBM ordinal: 0,4911 → 0,4956.

### 5. Respostas especiais são informação
- "Não aplicável" quase sempre quer dizer que o questionário saltou a pergunta (pelas portas de
  idade e sexo, pela situação profissional, por nunca ter fumado…). As flags `<col>__na` de PC1
  têm **correlação de 0,84 com o escalão**.
- "Sem resposta"/"NR" ficam com uma flag `<col>__sr` própria.
- Em ambos os casos o valor ordinal fica NaN (os modelos de árvores tratam NaN nativamente).
- Só se criam flags que aparecem pelo menos 5 vezes no treino.

## O que a v2 produz

| Bloco | Como |
|---|---|
| Ordinais (171 colunas) | mapeamento explícito da escala para números |
| Numéricas em texto (33) | conversão, incluindo `">= 25"`, `"53 ou mais"`, `">=7"`; `PE7`/`PE9` HHMM → minutos; `PA1` data AAAAMM → meses decorridos |
| Nominais (26) | one-hot (ou `category` com `one_hot=False`, para LightGBM/CatBoost nativos) |
| Flags de respostas especiais | `<col>__na`, `<col>__sr` |
| Scores por domínio | ver abaixo |
| Removidas | `PID`, `HHID` (identificadores; só se usa o nº da pessoa no agregado), `PROXY`, `COUNTRY` (constantes) |

### Scores por domínio
- **Doenças crónicas:** nº de doenças (CD1A–CD1P), proporção, multimorbilidade (≥ 2).
- **Limitações** (sensoriais/motoras PL e IN8/IN9, cuidados pessoais PC1, tarefas da casa HA1):
  soma, máximo, nº de itens com dificuldade e com dificuldade grave; limitação global.
- **Saúde mental:** PHQ-8 (MH1A–MH1H, 0–24) e indicador de depressão (≥ 10).
- **Dor:** PN1 + PN2.
- **IMC:** BM2 / (BM1/100)², só com altura 120–215 cm e peso 30–250 kg; classes da OMS; altura e
  peso válidos.
- **Atividade física:** minutos por semana a caminhar, de bicicleta e de desporto; cumpre os 150
  min da OMS; minutos sentado.
- **Tabaco:** fumador atual, ex-fumador, alguma vez fumou, anos a fumar (ex), cigarros por dia.
- **Álcool:** dias por semana, bebidas por semana, ex-bebedor, nunca bebeu, binge.
- **Alimentação, apoio social, concordância** (IN50–IN54), necessidades de saúde não satisfeitas,
  contactos com cuidados de saúde.
- **Fase de vida:** reformado, estudante, empregado, viúvo, solteiro, menopausa, filhos < 25 ou
  todos ≥ 25, vive só, dimensão do agregado, proporção de inativos.
- **Padrão do questionário:** nº total de "Não aplicável" e de "Sem resposta", por grupo de
  perguntas.
- **Portas por idade:** `porta_55_mais`, `porta_mulher_ate_59`, `certeza_55_59`.

## Como usar

```python
import sys; sys.path.insert(0, "src")
import pandas as pd
from preparacao_v2 import PreparacaoV2

train = pd.read_csv("notebooks/dataset_train.csv", low_memory=False)
test = pd.read_csv("notebooks/dataset_test_X.csv", low_memory=False)

prep = PreparacaoV2()            # one_hot=True, flags_especiais=True, scores=True
X_train = prep.fit_transform(train)
X_test = prep.transform(test)
y = train["AGE_RANGE"]
```

- **Boosting** (LightGBM, XGBoost, CatBoost, HistGradientBoosting): usar diretamente; os NaN são
  tratados pelo modelo. Para Random Forest/árvores do sklearn, imputar antes (ex. `-1`).
- **MLP, SVM, regressão logística, KNN:** acrescentar `SimpleImputer(strategy="median",
  add_indicator=True)` + `StandardScaler()` num `Pipeline`, depois da v2.
- **Dentro da validação cruzada**, fazer `fit` só no fold de treino. A v2 não usa o alvo em
  nenhuma estatística, por isso não há fuga de informação, mas as categorias do one-hot e as
  flags aprendem-se no `fit`.

## Script de comparação

`scripts_v2/comparar_preparacoes.py <cfg>` (correr a partir da raiz do repositório) repete a
tabela acima; `cfg` ∈ `atual`, `v2`, `v21`, `v2_sem_scores`, `v2_sem_flags`, `v2_cat`.
Cerca de 3 minutos por configuração. Os resultados vão para `outputs/v2/` (já no `.gitignore`).

## Verificação de coerência

Coerência entre as idades de acontecimentos e as portas do questionário: **0 contradições** no
treino e no teste (ninguém tem `idade_minima` ≥ 55 sem ter passado a porta dos 55).
