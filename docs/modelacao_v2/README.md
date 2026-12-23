# Competição ML@DAA 2026/2027 — registo de todas as tentativas

Prever `AGE_RANGE` (16 escalões, 0 = 15–17 … 15 = 85+) a partir do inquérito de saúde de 2019. Métrica: **Macro F1**.

## Como foi validado (igual para tudo)

- **Folds:** sempre os mesmos 5, com `StratifiedKFold(5, shuffle=True, random_state=42)`. Macro F1 *out-of-fold* (OOF) em 10 962 linhas.
- **Early stopping:** só num split interno de 15% do treino de cada fold. O fold de validação nunca é usado.
- **Ajustes posteriores ao treino** (pesos de blend, pesos de classe, meta-modelos, limiares): validados com CV aninhada. Muitos foram rejeitados por isso.
- **Ajuste do modelo:** registámos o desvio entre folds e a diferença entre treino e OOF.
- **Comparação com o público:** o leaderboard público usa ~1 100 linhas e o Kaggle mostra só 2 casas decimais. Só o acaso já faz o score variar ±0.016. O público sempre acompanhou a validação.

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `src/preparacao_v2.py` | Preparação dos dados (transformer sklearn `PreparacaoV2`) |
| `docs/modelacao_v2/` | Relatório da preparação (`preparacao_v2.md`), dicionário de dados, relatório dos primeiros modelos |
| `scripts/modelacao_v2/` | Todos os scripts de modelação e experiências (ver abaixo) |
| `docs/modelacao_v2/resultados/` | `info_*.json` de cada experiência e `tabela_experiencias.csv` (resumo ordenado) |
| `submissions/modelacao_v2/` | As 21 submissões enviadas (`RowId,AGE_RANGE`, 3655 linhas) |

Todos os scripts correm **a partir da raiz do repositório**:
- leem os dados de `notebooks/` e a preparação de `src/`;
- escrevem resultados intermédios (folds em cache, OOF, previsões) em `outputs/modelos/`. Criem essa pasta antes de correr.

## Scripts

| Script | O que faz |
|---|---|
| `folds.py` | Cria e guarda em cache os 5 folds já preparados (a preparação é ajustada só no treino de cada fold) |
| `modelo.py <nome> [SUF]` | Modelos base: LGBM/XGB multiclasse, regressão, ordinal (15 binários), MLP, HGB |
| `exp.py <modo> <nome> '<json>'` | Experiências: `ord` (ordinal 15 binários), `ordexp` (ordinal com dados expandidos), `cbord` (CatBoost ordinal). Opções: `fixo`, `frac`, `topk`, `seed`, `pkl`, `wpow`, `lgb`, `cb` |
| `final.py <ord\|ordexp> <n_iter> <seeds> [pkl]` | Modelos finais treinados com 100% do treino |
| `viz.py`, `fullviz.py` | Variáveis de vizinhança por PID (v1, a que foi usada) |
| `viz2.py`, `viz3.py` | Vizinhança v2 (janelas por região) e v3 (pesos por proximidade). **Rejeitadas** |
| `pseudo.py` | Pseudo-labelling (CV honesta e versão final) |
| `blend2.py`, `stack.py`, `dec.py`, `bias.py` | Blends aninhados, stacking, regras de decisão, ajuste de viés por classe |
| `regras.py`, `puras.py` | Mineração de regras resposta→idade |
| `av.py`, `grupos.py` | Avaliar médias de OOF com as regras do questionário |
| `comparar_preparacoes.py` | Comparar a preparação da equipa com a v2 |

## O que funcionou (por ordem de ganho)

1. **Preparação v2** (escalas ordinais, flags "Não aplicável"/"Sem resposta", scores por domínio, idade mínima pelos eventos, portas do questionário): **0.460 → 0.474** com o mesmo LGBM, e menos variáveis (2519 → 736).
2. **Modelo ordinal:** 15 classificadores binários "idade > k", com pesos de classe √balanced: **0.474 → 0.499**.
3. **Número do membro no agregado:** HHID − PID×100. O membro 1 quase nunca tem 15–17 anos; do membro 3 em diante a maioria é jovem. Ganho: +0.004.
4. **Ordinal com dados expandidos:** um único modelo com a variável `limiar`. Sozinho dá 0.501, com diferença treino−OOF de 0.29 (o ordinal com 15 binários tem 0.43). Junto ao ordinal de 15 binários dá ~0.507.
5. **Média de várias sementes:** o mesmo modelo varia ±0.005 só com a semente. A média de 5–10 sementes dá +0.005 a +0.006.
6. **Treino final com 100% dos dados**, com o número de iterações fixo. Validámos em CV que treinar com iterações fixas não piora (0.5018 vs 0.501).
7. **Vizinhança por PID (v1):** os PIDs estão ordenados por região e, dentro dela, por grau de urbanização. A idade média e a % de 55+ dos vizinhos (±10/30/80 PIDs) e médias da zona sem rótulos dão +0.002 a +0.004. O ganho foi consistente em 3 sementes. **Sem fuga de informação:**
   - os rótulos dos vizinhos vêm só do treino;
   - para as linhas de treino usa-se codificação out-of-fold interna;
   - nenhuma linha usa o próprio rótulo.
8. **Regras do questionário sem exceções** (aplicadas às probabilidades):
   - quem responde aos blocos das mulheres ≤59 **e** dos 55+ é sempre do escalão 9;
   - nunca prever um escalão abaixo da idade mínima que a pessoa declarou;
   - mulheres no bloco das ≤59 não podem ter 60+.

   Ganho: +0.0015.

**Melhor validação: ≈0.513.** Público: 0.51.

## O que foi testado e rejeitado

| Ideia | Resultado (OOF) | Porquê |
|---|---|---|
| Pesos de classe ajustados no OOF | 0.486 aninhado vs 0.491 | Sobreajuste ao OOF |
| Stacking com regressão logística | 0.463 | Pior |
| Decisão pelo valor esperado com limiares | 0.483 | Pior |
| Regras resposta→idade mineradas (como máscaras) | −0.002 a −0.009 | 190–418 violações reais |
| Afinação de hiperparâmetros (31 folhas; 7 folhas) | 0.490 / 0.493 | Pior ou igual |
| Seleção das 200 melhores variáveis (aninhada) | 0.492 | Pior |
| Ajuste de viés por classe (aninhado) | 0.507 vs 0.511 | Instável entre folds |
| Ordinal expandido mais complexo (31 folhas, lr 0.06) | ~0.494 | Sobreajusta |
| Vizinhança v2 (janelas por região + mais variáveis) | 3 sementes abaixo da v1 | Mais ruído |
| Vizinhança v3 (pesos por proximidade, k vizinhos) | 0.502 vs 0.506 (média de 3 sementes) | Pior |
| CatBoost ordinal | 0.495; não acrescenta à média | Não acrescenta diversidade |
| Mediana ordinal / suavização das probabilidades | Igual ou pior que o argmax | — |
| Pesos de classe mais fortes (potência 0.8 e 1.0) | 0.503 / 0.500 | Dentro do ruído |
| Learning rate 0.03 | 0.499 | Pior |
| Pseudo-labelling (1 462 linhas de teste confiantes) | +0.001 | Dentro do ruído |

## Submissões

Os valores de validação são o Macro F1 OOF do conjunto equivalente, com as regras aplicadas quando a submissão as usa.

| # | Ficheiro | Conteúdo | Validação | Público |
|---|---|---|---|---|
| 1–3 | `submissao_1…3` | Primeiros ordinais/blends (preparação v2) | ~0.49 | 0.49 / 0.48 / 0.49 |
| 4 | `submissao_4_blend_6_modelos` | Blend aninhado de 6 modelos | 0.4995 | lote 4–6: 0.50 / 0.49 / 0.50 |
| 5 | `submissao_5_ordinal_lgb_equilibrado` | Ordinal LGBM, pesos √balanced | 0.4987 | ↑ |
| 6 | `submissao_6_ordinal_media_3` | Média de 3 ordinais | 0.5006 | ↑ |
| 7 | `submissao_7_ordinal_5_sementes` | Ordinal, 5 sementes | 0.5015 | lote 7–9: 0.49 / 0.50 / 0.50 |
| 8 | `submissao_8_5_sementes_mais_ord_xgb` | + ord + xgb | 0.4997 | ↑ |
| 9 | `submissao_9_ordinal_3_sementes` | Ordinal, 3 sementes | 0.5043 | ↑ |
| 10 | `submissao_10_completo_ord_mais_expandido` | Ordinal + expandido, 100% dos dados | 0.5074 | 0.51 |
| 11 | `submissao_11_completo_expandido` | Só expandido, 100% dos dados | 0.5018 | 0.50 |
| 12 | `submissao_12_completo_mais_folds` | 10 + modelos dos folds | ~0.507 | 0.51 |
| 13 | `submissao_13_vizinhanca_4_modelos` | Com e sem vizinhança + regras | 0.5118 | 0.51 |
| 14 | `submissao_14_vizinhanca_2_modelos` | Só vizinhança + regras | ~0.509 | 0.50 |
| 15 | `submissao_15_sem_vizinhanca_com_regras` | 10 + regras | ~0.508 | 0.51 |
| **16** | `submissao_16_vizinhanca_mais_sementes` | Vizinhança: ordinal 10 sementes + expandido 6 sementes | **0.5125** | 0.51 |
| 17 | `submissao_17_4_grupos_mais_sementes` | 4 grupos com mais sementes | ~0.511 | 0.51 |
| **18** | `submissao_18_sem_vizinhanca_mais_sementes` | Sem vizinhança: 5 + 5 sementes | **0.5115** | 0.51 |
| 19 | `submissao_19_vizinhanca_pseudo_ordinal` | 16 + pseudo-labelling na parte ordinal | 0.5135 | 0.51 |
| 20 | `submissao_20_vizinhanca_mais_pseudo` | 16 + pseudo-labelling com o mesmo peso | 0.5129 | 0.50 |
| 21 | `submissao_21_todos_mais_pseudo` | Tudo + pseudo-labelling | 0.513 | 0.50 |

Na validação, as submissões 16–21 estão empatadas: as diferenças são menores do que a variação entre sementes. A 0.50/0.51 no público depende do arredondamento.

**Submissão final recomendada:**
- **16**, se a equipa aceitar a vizinhança por PID;
- **18**, se não aceitar. Só perde ~0.001 na validação.

## Reproduzir a submissão 16

```bash
mkdir -p outputs/modelos
# preparação completa + vizinhança (treino inteiro e teste)
python3 -c "import sys,pickle,pandas as pd; sys.path.insert(0,'src'); from preparacao_v2 import PreparacaoV2; tr=pd.read_csv('notebooks/dataset_train.csv',low_memory=False); te=pd.read_csv('notebooks/dataset_test_X.csv',low_memory=False); p=PreparacaoV2(); A=p.fit_transform(tr); T=p.transform(te); pickle.dump((tr.AGE_RANGE.values,A,T),open('outputs/modelos/full.pkl','wb'))"
python3 scripts/modelacao_v2/fullviz.py
python3 scripts/modelacao_v2/final.py ord 300 0,1,2,3,4,5,6,7,8,9 outputs/modelos/full_viz.pkl
python3 scripts/modelacao_v2/final.py ordexp 1200 0,1,2,3,4,5 outputs/modelos/full_viz.pkl
# a seguir: média (ord + ordexp)/2, aplicar as 3 regras do questionário e argmax
```
