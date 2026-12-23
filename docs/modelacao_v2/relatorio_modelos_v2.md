# Modelos testados com a preparação v2

Validação: os mesmos 5 folds estratificados para todos os modelos (`StratifiedKFold(5, shuffle=True,
random_state=42)`). Early stopping num subconjunto interno de 15% do treino de cada fold, nunca no
fold de validação. A Macro F1 é calculada nas previsões out-of-fold (OOF). Tudo o que é ajustado
depois do modelo (pesos do blend, pesos por classe, meta-modelo, limiares) é avaliado com
**CV aninhada** (ajustado em 4/5 do OOF, medido no 1/5 restante).

## Modelos base

| Modelo | Macro F1 OOF | Desvio entre folds | F1 no treino | Intervalo treino−OOF |
|---|---|---|---|---|
| **LightGBM ordinal** (15 binários "escalão > k") | **0,4911** | 0,005 | 0,91 | 0,42 |
| XGBoost ordinal (15 binários) | 0,4810 | 0,010 | 0,83 | **0,35** |
| XGBoost classificador | 0,4737 | 0,010 | 0,93 | 0,46 |
| LightGBM classificador | 0,4727 | 0,004 | 0,99 | 0,52 |
| LightGBM regularização média | 0,4710 | 0,006 | 0,93 | 0,46 |
| LightGBM regularização forte | 0,4685 | 0,007 | 0,83 | 0,36 |
| LightGBM regressor (arredondado) | 0,4437 | 0,009 | 0,82 | 0,38 |
| MLP (imputação + standardização + sobreamostragem) | 0,3844 | 0,012 | 0,83 | 0,45 |

**Sobre o ajuste:**
- Todos os modelos de boosting param por early stopping, no ponto em que a validação interna deixa
  de melhorar. Não há subajuste: os boosting ficam todos muito acima do MLP e do regressor.
- Regularizar mais **fecha o intervalo treino−OOF, mas baixa a Macro F1 fora da amostra**. O
  intervalo grande é típico do boosting com 16 classes e ruído; não é overfitting prejudicial.
- O **XGBoost ordinal** é o que tem o melhor equilíbrio (intervalo mais pequeno com F1 alta).
- A **abordagem ordinal ganha ~+0,02** aos classificadores normais: confirma que aproveitar a
  ordem dos escalões é o que mais conta neste problema.

## Combinações (CV aninhada)

| Abordagem | Macro F1 | Por fold |
|---|---|---|
| LightGBM ordinal + pesos por classe | 0,4862 | 0,474–0,504 |
| **Blend de 5 modelos (pesos aprendidos)** | **0,4928** | 0,487–0,510 |
| Blend + pesos por classe | 0,4925 | 0,484–0,509 |
| Stacking (regressão logística sobre log-probabilidades) | 0,4634 | 0,439–0,494 |
| Blend ordinal fixo 0,75 LGBM + 0,25 XGB (argmax) | 0,4953 | (pesos fixados à partida) |
| Valor esperado + limiares otimizados | 0,4834 | 0,468–0,507 |
| Mediana da distribuição | 0,4888 | — |

**O que não usar:** os **pesos por classe** e o **stacking com meta-modelo** pioram fora da amostra
(ajustam-se ao ruído do OOF). Os limiares sobre o valor esperado também.

Em todas as submissões aplica-se a regra determinística do questionário: as mulheres que
responderam às perguntas PC1 e NT1 são do escalão 55–59 (35 casos no teste).

## As 3 submissões, por ordem

1. `submissao_1_ordinal_lgb075_xgb025.csv`: 0,75 × LightGBM ordinal + 0,25 × XGBoost ordinal.
   Estimativa 0,495. Pesos fixos, só dois modelos, por isso é a mais robusta.
2. `submissao_2_blend_5_modelos.csv`: blend dos 5 modelos com os pesos aprendidos
   (0,57 LGBM ordinal, 0,19 XGB ordinal, 0,13 XGB, 0,06 LGBM, 0,06 MLP). Estimativa 0,493.
3. `submissao_3_ordinal_lgb_sozinho.csv`: só o LightGBM ordinal. Estimativa 0,491.

As três concordam em 94–96% das previsões. A distribuição das classes previstas no teste
acompanha a do treino, sem nenhuma classe "esquecida".

O leaderboard público usa só parte do teste: diferenças abaixo de ~0,01 entre submissões são
ruído. Para escolher a submissão final, a estimativa da CV é mais fiável do que o público.

## Não incluído
- **CatBoost**: demasiado lento neste ambiente (2 CPUs) para a CV completa com 16 classes.
- **Modelo por bloco etário**: no teste anterior deu só +0,0015 e o ganho ordinal é muito maior.
