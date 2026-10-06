# Resumo dos resultados

Gerado por `tcc/06_artigo.py`. Rendimentos em t/ha; nível municipal salvo indicação.

## Definições

- **Avaliação.** *LOYO 20 anos*: leave-one-year-out 2001–2020, as 20 previsões anuais juntas (protocolo do artigo
  original). *Fixo 2019–2020*: treino até 2018, teste em 2019 e 2020. *Janela 2011–2020*: para cada ano t,
  treino até t−1 e teste em t; as 10 previsões anuais juntas.
- **Viés** = média de (previsto − observado). **rRMSE** = RMSE / média observada.
- **R² agregado**: pares zona climática × ano (AF agrupada em AM), com previsão e observado em média ponderada
  pela área plantada (SOY_AREA); 120 pares no LOYO, 12 no teste fixo e 60 na janela.
- **Tendência (a)**: YIELD_TREND fornecida no CSV do artigo original. **Tendência (b)**: reta ajustada na média
  anual ponderada pela área usando só os anos de treino, extrapolada para o ano de teste.
- **C4b**: rendimento do município na safra anterior menos a tendência (b) daquele ano.
- Fases: 1 replicação fiel; 2 correções cumulativas; 3a robustez da tendência e isolamento do C4;
  3b modelo geral × por zona; 4 modelo final. RF usa média de 5 sementes nas fases 1 e 2 e 1 semente depois.
- Waterfall de Tupanciretã 2012: a saída do modelo é o desvio da tendência; valor base E[f(X)] = −0,234 t/ha, f(x) = −1,088 t/ha, tendência 2,91, previsto 1,83, observado 1,02 t/ha.

## Tabela consolidada

| Fase | Configuração | Modelo | Avaliação | R² | RMSE (t/ha) | rRMSE (%) | MAE (t/ha) | Viés (t/ha) | R² agregado |
|---|---|---|---|---|---|---|---|---|---|
| 1 Replicação | Original, média de 5 sementes, set–mar | RF | LOYO 20 anos | 0,573 | 0,468 | 17,3 | 0,359 | 0,009 | 0,680 |
| 1 Replicação | Original, tree_method exact, set–mar | XGB | LOYO 20 anos | 0,583 | 0,462 | 17,1 | 0,354 | 0,028 | 0,700 |
| 1 Replicação | Original, tree_method hist, set–mar | XGB | LOYO 20 anos | 0,583 | 0,462 | 17,1 | 0,354 | 0,032 | 0,698 |
| 1 Replicação | Original, média de 5 sementes, set–fev | RF | LOYO 20 anos | 0,579 | 0,465 | 17,2 | 0,353 | 0,022 | 0,701 |
| 1 Replicação | Original, tree_method exact, set–fev | XGB | LOYO 20 anos | 0,562 | 0,474 | 17,5 | 0,359 | 0,041 | 0,693 |
| 1 Replicação | Original, tree_method hist, set–fev | XGB | LOYO 20 anos | 0,561 | 0,475 | 17,6 | 0,360 | 0,041 | 0,703 |
| 2 Correções | B0 original (LOYO), métricas em 2019–2020 | RF | fixo 2019–2020 | 0,475 | 0,527 | 17,1 | 0,390 | 0,205 | 0,724 |
| 2 Correções | B0 original (LOYO), métricas em 2019–2020 | XGB | fixo 2019–2020 | 0,481 | 0,524 | 17,1 | 0,396 | 0,220 | 0,729 |
| 2 Correções | C1 divisão cronológica | RF | fixo 2019–2020 | 0,476 | 0,526 | 17,1 | 0,393 | 0,229 | 0,684 |
| 2 Correções | C1 divisão cronológica | XGB | fixo 2019–2020 | 0,481 | 0,524 | 17,0 | 0,398 | 0,228 | 0,682 |
| 2 Correções | C2 + imputação pelo ano anterior | RF | fixo 2019–2020 | 0,477 | 0,527 | 17,2 | 0,395 | 0,235 | 0,652 |
| 2 Correções | C2 + imputação pelo ano anterior | XGB | fixo 2019–2020 | 0,492 | 0,519 | 16,9 | 0,394 | 0,245 | 0,656 |
| 2 Correções | C3 + tendência ajustada só no treino | RF | fixo 2019–2020 | 0,605 | 0,458 | 14,9 | 0,346 | 0,035 | 0,674 |
| 2 Correções | C3 + tendência ajustada só no treino | XGB | fixo 2019–2020 | 0,642 | 0,436 | 14,2 | 0,332 | 0,021 | 0,697 |
| 2 Correções | C4 + safra anterior bruta | RF | fixo 2019–2020 | 0,543 | 0,493 | 16,0 | 0,363 | 0,148 | 0,741 |
| 2 Correções | C4 + safra anterior bruta | XGB | fixo 2019–2020 | 0,566 | 0,480 | 15,6 | 0,359 | 0,164 | 0,791 |
| 3a Robustez | Janela, tendência (a) do CSV | RF | janela 2011–2020 | 0,454 | 0,470 | 15,7 | 0,351 | 0,101 | 0,709 |
| 3a Robustez | Janela, tendência (a) do CSV | XGB | janela 2011–2020 | 0,473 | 0,462 | 15,5 | 0,343 | 0,131 | 0,698 |
| 3a Robustez | Janela, tendência (b) reta no treino | RF | janela 2011–2020 | 0,509 | 0,446 | 14,9 | 0,339 | −0,071 | 0,705 |
| 3a Robustez | Janela, tendência (b) reta no treino | XGB | janela 2011–2020 | 0,525 | 0,438 | 14,7 | 0,334 | −0,073 | 0,708 |
| 3a Robustez | C3 (1 semente) | RF | fixo 2019–2020 | 0,608 | 0,457 | 14,9 | 0,346 | 0,028 | 0,668 |
| 3a Robustez | C3 (1 semente) | XGB | fixo 2019–2020 | 0,642 | 0,436 | 14,2 | 0,332 | 0,021 | 0,697 |
| 3a Robustez | C3b sem a safra de 2001 no treino | RF | fixo 2019–2020 | 0,604 | 0,459 | 14,9 | 0,346 | 0,032 | 0,677 |
| 3a Robustez | C3b sem a safra de 2001 no treino | XGB | fixo 2019–2020 | 0,641 | 0,436 | 14,2 | 0,333 | 0,027 | 0,713 |
| 3a Robustez | C4a C3b + safra anterior bruta | RF | fixo 2019–2020 | 0,536 | 0,497 | 16,2 | 0,369 | 0,152 | 0,730 |
| 3a Robustez | C4a C3b + safra anterior bruta | XGB | fixo 2019–2020 | 0,566 | 0,480 | 15,6 | 0,359 | 0,164 | 0,791 |
| 3a Robustez | C4b C3b + safra anterior sem tendência | RF | fixo 2019–2020 | 0,585 | 0,469 | 15,3 | 0,349 | 0,066 | 0,728 |
| 3a Robustez | C4b C3b + safra anterior sem tendência | XGB | fixo 2019–2020 | 0,628 | 0,445 | 14,5 | 0,331 | 0,086 | 0,800 |
| 3b Zonas | G modelo geral, sem C4b | RF | fixo 2019–2020 | 0,600 | 0,461 | 15,0 | 0,347 | 0,037 | 0,702 |
| 3b Zonas | Z um modelo por zona, sem C4b | RF | fixo 2019–2020 | 0,563 | 0,482 | 15,7 | 0,361 | 0,004 | 0,331 |
| 3b Zonas | G modelo geral, sem C4b | XGB | fixo 2019–2020 | 0,641 | 0,436 | 14,2 | 0,333 | 0,027 | 0,713 |
| 3b Zonas | Z um modelo por zona, sem C4b | XGB | fixo 2019–2020 | 0,591 | 0,466 | 15,2 | 0,353 | 0,011 | 0,626 |
| 3b Zonas | G modelo geral, com C4b | RF | fixo 2019–2020 | 0,585 | 0,469 | 15,3 | 0,349 | 0,066 | 0,728 |
| 3b Zonas | Z um modelo por zona, com C4b | RF | fixo 2019–2020 | 0,587 | 0,468 | 15,2 | 0,347 | 0,026 | 0,490 |
| 3b Zonas | G modelo geral, com C4b | XGB | fixo 2019–2020 | 0,628 | 0,445 | 14,5 | 0,331 | 0,086 | 0,800 |
| 3b Zonas | Z um modelo por zona, com C4b | XGB | fixo 2019–2020 | 0,577 | 0,474 | 15,4 | 0,353 | 0,065 | 0,618 |
| 3b Zonas | G modelo geral, sem C4b | RF | janela 2011–2020 | 0,512 | 0,445 | 14,9 | 0,338 | −0,070 | 0,722 |
| 3b Zonas | Z um modelo por zona, sem C4b | RF | janela 2011–2020 | 0,462 | 0,466 | 15,6 | 0,353 | −0,080 | 0,303 |
| 3b Zonas | G modelo geral, sem C4b | XGB | janela 2011–2020 | 0,521 | 0,440 | 14,7 | 0,335 | −0,067 | 0,721 |
| 3b Zonas | Z um modelo por zona, sem C4b | XGB | janela 2011–2020 | 0,391 | 0,496 | 16,6 | 0,350 | −0,068 | −1,632 |
| 3b Zonas | G modelo geral, com C4b | RF | janela 2011–2020 | 0,520 | 0,441 | 14,8 | 0,330 | −0,059 | 0,732 |
| 3b Zonas | Z um modelo por zona, com C4b | RF | janela 2011–2020 | 0,488 | 0,455 | 15,2 | 0,341 | −0,069 | 0,276 |
| 3b Zonas | G modelo geral, com C4b | XGB | janela 2011–2020 | 0,547 | 0,428 | 14,3 | 0,319 | −0,038 | 0,768 |
| 3b Zonas | Z um modelo por zona, com C4b | XGB | janela 2011–2020 | 0,395 | 0,495 | 16,6 | 0,342 | −0,041 | −1,782 |
| 4 Modelo final | **FINAL: originais, sem regra de discrepantes** | XGB | fixo 2019–2020 | 0,628 | 0,445 | 14,5 | 0,331 | 0,086 | 0,800 |
| 4 Modelo final | **FINAL: originais, sem regra de discrepantes** | XGB | janela 2011–2020 | 0,547 | 0,428 | 14,3 | 0,319 | −0,038 | 0,768 |
| 4 Modelo final | originais + regra MAD (pré-registrada) | XGB | fixo 2019–2020 | 0,623 | 0,448 | 14,6 | 0,334 | 0,081 | 0,783 |
| 4 Modelo final | originais + regra MAD (pré-registrada) | XGB | janela 2011–2020 | 0,548 | 0,428 | 14,3 | 0,319 | −0,036 | 0,761 |
| 4 Modelo final | originais + regra MAD sem municípios com MAD = 0 (sensibilidade) | XGB | fixo 2019–2020 | 0,622 | 0,448 | 14,6 | 0,334 | 0,072 | 0,785 |
| 4 Modelo final | originais + regra MAD sem municípios com MAD = 0 (sensibilidade) | XGB | janela 2011–2020 | 0,546 | 0,429 | 14,4 | 0,320 | −0,035 | 0,761 |
| 4 Modelo final | ajustados (busca 2002–2010) + regra MAD | XGB | fixo 2019–2020 | 0,590 | 0,466 | 15,2 | 0,346 | 0,112 | 0,722 |
| 4 Modelo final | ajustados (busca 2002–2010) + regra MAD | XGB | janela 2011–2020 | 0,550 | 0,427 | 14,3 | 0,320 | −0,037 | 0,750 |

## Modelo final

XGBoost (tree_method exact, hiperparâmetros originais: n_estimators 70, max_depth 4, learning_rate 0,1, gamma 4,5,
reg_alpha 3, reg_lambda 1,5), modelo geral, tendência (b), C4b, imputação pelo mesmo município no ano anterior, sem
regra de discrepantes. Escolhido por parcimônia: a regra MAD e os hiperparâmetros ajustados empataram na janela
expansiva (diferenças de RMSE de 0,0003 e 0,0014 t/ha) e pioraram o teste fixo e o R² agregado.

Modelo da ferramenta (`tcc/models/xgb_final.joblib`): treinado em 2002–2020 (22750 linhas,
134 atributos); tendência = 44,72 × ano −87.049,6 kg/ha (ajustada em 2001–2020).

## Explicabilidade (SHAP fora da amostra, janela 2011–2020, modelo final)

Valores SHAP das previsões de cada ano t com o modelo treinado até t−1; 10 anos juntos
(12.187 previsões). Importância de um grupo = média de |soma dos SHAP do grupo|. O grupo "área" não aparece porque
SOY_AREA não é atributo do modelo.

### Importância por grupo

| Grupo | Média de \|SHAP do grupo\| (t/ha) | Participação (%) |
|---|---|---|
| Clima | 0,224 | 41,0 |
| Índices de vegetação | 0,154 | 28,2 |
| Safra anterior | 0,112 | 20,6 |
| Localização | 0,033 | 6,1 |
| ONI | 0,022 | 4,1 |

### Importância por grupo e estado (t/ha)

| Estado | Clima | Índices de vegetação | Safra anterior | Localização | ONI |
|---|---|---|---|---|---|
| Bahia | 0,191 | 0,184 | 0,141 | 0,033 | 0,022 |
| Goiás | 0,202 | 0,065 | 0,089 | 0,012 | 0,024 |
| Mato Grosso | 0,229 | 0,110 | 0,083 | 0,013 | 0,026 |
| Mato Grosso do Sul | 0,212 | 0,131 | 0,098 | 0,032 | 0,023 |
| Minas Gerais | 0,182 | 0,078 | 0,110 | 0,016 | 0,021 |
| Paraná | 0,203 | 0,193 | 0,131 | 0,049 | 0,023 |
| Rio Grande do Sul | 0,267 | 0,192 | 0,115 | 0,038 | 0,020 |
| Todos | 0,224 | 0,154 | 0,112 | 0,033 | 0,022 |

### 10 atributos principais

| # | Atributo | Coluna | Grupo | Média de \|SHAP\| (t/ha) |
|---|---|---|---|---|
| 1 | Rendimento da safra anterior (sem tendência) | YIELD_LAG1_SEM_TENDENCIA | Safra anterior | 0,112 |
| 2 | Evapotranspiração potencial (fev) | ETP_2 | Clima | 0,062 |
| 3 | GLI (jan) | MEAN_GLI_1 | Índices de vegetação | 0,058 |
| 4 | NDVI (jan) | MEAN_NDVI_1 | Índices de vegetação | 0,058 |
| 5 | Evapotranspiração potencial (jan) | ETP_1 | Clima | 0,051 |
| 6 | Déficit hídrico (fev) | DEF_2 | Clima | 0,042 |
| 7 | Estado: Rio Grande do Sul | STATE_RIO_GRANDE_DO_SUL | Localização | 0,029 |
| 8 | Evapotranspiração potencial (mar) | ETP_3 | Clima | 0,028 |
| 9 | Déficit hídrico (mar) | DEF_3 | Clima | 0,022 |
| 10 | ONI (jan) | ONI_1 | ONI | 0,021 |

### Importância por mês

| Mês | Média de \|SHAP somado no mês\| (t/ha) |
|---|---|
| Set | 0,022 |
| Out | 0,019 |
| Nov | 0,020 |
| Dez | 0,057 |
| Jan | 0,161 |
| Fev | 0,124 |
| Mar | 0,060 |

### Casos locais

Maior área plantada em cada situação; o ano "normal" do Paraná (2014) é o de menor desvio médio ponderado
em relação à tendência.

| Município | Safra | Situação | Área (ha) | Observado (t/ha) | Previsto (t/ha) | Tendência (t/ha) | Três maiores contribuições SHAP (t/ha) |
|---|---|---|---|---|---|---|---|
| Tupanciretã (RS) | 2012 | seca | 140.000 | 1,02 | 1,83 | 2,91 | Evapotranspiração potencial (jan) −0,21; GLI (jan) −0,14; Evapotranspiração potencial (fev) −0,09 |
| Tupanciretã (RS) | 2020 | seca | 149.100 | 2,21 | 2,41 | 3,29 | Evapotranspiração potencial (fev) −0,17; Déficit hídrico (fev) −0,14; Evapotranspiração potencial (mar) −0,11 |
| Tibagi (PR) | 2014 | ano normal | 107.300 | 3,00 | 3,31 | 2,91 | Rendimento da safra anterior (sem tendência) 0,25; GLI (jan) 0,15; NDVI (jan) 0,14 |
