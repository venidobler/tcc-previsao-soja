# Previsão Explicável da Produtividade da Soja em Escala Municipal com Aprendizado de Máquina

Trabalho de Conclusão de Curso de **Engenharia de Software** da **Faculdade Donaduzzi**.
Autores: Venícius Rocha Dobler e Vinicius Tessele.

Este repositório replica e estende o estudo

> von Bloh, M. et al. (2023). *Machine learning for soybean yield forecasting in Brazil*.
> Agricultural and Forest Meteorology. DOI: [10.1016/j.agrformet.2023.109670](https://doi.org/10.1016/j.agrformet.2023.109670)

a partir do código e dos dados publicados pelos autores em
[github.com/maltevb/ML_Soybean_Yield_Forecasting_Brazil](https://github.com/maltevb/ML_Soybean_Yield_Forecasting_Brazil).
O README original está preservado em [README_original.md](README_original.md).

## O que o trabalho faz

1. **Replica** o protocolo original de Random Forest e XGBoost (leave-one-year-out, 2001–2020) e reproduz as
   métricas do artigo (R² ≈ 0,58, RMSE ≈ 0,46 t/ha, rRMSE ≈ 17%).
2. **Corrige** o protocolo, uma mudança por vez: divisão cronológica, imputação sem uso de valores posteriores,
   tendência de produtividade ajustada só nos anos de treino e rendimento da safra anterior sem tendência.
3. **Avalia** em janela expansiva (treino até t−1, teste em t, 2011–2020) e compara um modelo geral com
   modelos por zona climática.
4. **Explica** o modelo final (XGBoost) com SHAP sobre previsões fora da amostra.

O resumo de todas as fases está em [tcc/results/resumo_resultados.md](tcc/results/resumo_resultados.md).

## Estrutura

| Caminho | Conteúdo |
|---|---|
| raiz | código e dados originais de von Bloh et al. (não modificados) |
| `tcc/01_…py` a `tcc/07_…py` | scripts do TCC |
| `tcc/results/` | métricas, previsões e figuras de cada fase |
| `tcc/results/shap/` | importâncias SHAP e gráficos |
| `tcc/results/figuras_artigo/` | figuras do artigo em PDF |
| `tcc/models/` | modelo final para a ferramenta (`xgb_final.joblib` + `xgb_final.json`) |
| `tcc/artigo/` | artigo em LaTeX (template SBC) |

## Como executar

Requer Python com `pandas`, `numpy`, `scikit-learn`, `xgboost`, `shap`, `matplotlib` e `joblib`
(versões usadas: Python 3.14, pandas 3.0.6, numpy 2.5.3, scikit-learn 1.9.1, xgboost 3.4.1, shap 0.52.0,
matplotlib 3.11.2, joblib 1.6.0). TensorFlow não é necessário.

Execute a partir da raiz do repositório, nesta ordem (cada script lê os resultados dos anteriores):

| # | Script | O que faz | Tempo aprox. |
|---|---|---|---|
| 1 | `tcc/01_replicacao_original.py` | Replicação fiel do protocolo original (RF e XGBoost, LOYO 2001–2020) | ~1h40 |
| 2 | `tcc/02_protocolo_corrigido.py` | Correções cumulativas B0–C4, teste 2019–2020 | ~15 min |
| 3 | `tcc/03_janela_expansiva.py` | Janela expansiva 2011–2020 e isolamento do efeito da safra anterior | ~10 min |
| 4 | `tcc/04_zonas.py` | Modelo geral × um modelo por zona climática | ~20 min |
| 5 | `tcc/05_modelo_final.py` | Regra de discrepantes, busca de hiperparâmetros, SHAP e modelo da ferramenta | ~20 min |
| 6 | `tcc/06_artigo.py` | Configuração final, resumo consolidado e figuras do artigo | ~12 min |

```bash
python tcc/01_replicacao_original.py
python tcc/02_protocolo_corrigido.py
python tcc/03_janela_expansiva.py
python tcc/04_zonas.py
python tcc/05_modelo_final.py
python tcc/06_artigo.py
python tcc/07_figuras_15cm.py   # opcional: refaz as figuras c e d em 15 cm; rodar depois do 06
```

O script 06 sobrescreve `tcc/results/shap/` e `tcc/models/` com a configuração final (hiperparâmetros
originais, sem regra de discrepantes), escolhida por parcimônia.

## Modelo final

XGBoost com os hiperparâmetros originais, modelo geral, tendência linear da média nacional ponderada por área
e rendimento da safra anterior sem tendência. Na janela expansiva 2011–2020: R² 0,547, RMSE 0,428 t/ha,
rRMSE 14,3% (nível municipal).

Para usar o modelo salvo:

```python
import joblib
pacote = joblib.load('tcc/models/xgb_final.joblib')
modelo, features, tendencia = pacote['modelo'], pacote['features'], pacote['tendencia']
# previsão (kg/ha) = modelo.predict(X[features]) + tendencia(ano)
# tendencia(ano) = inclinacao_kg_ha_por_ano * ano + intercepto_kg_ha
```

## Ferramenta de apoio à decisão

Interface web (Streamlit) para consultar, por município e safra de 2011 a 2020, o rendimento observado, a
previsão fora da amostra, a tendência e a explicação SHAP de cada previsão, além de uma visão agregada por zona
climática. A interface só apresenta resultados: os dados vêm de `tcc/app/dados/` (gerados por
`tcc/08_exportar_ferramenta.py`) e as consultas de `tcc/app/core.py`, sem treinar nem carregar o modelo.

```bash
pip install -r tcc/requirements.txt
streamlit run tcc/app/streamlit_app.py
```

Testes do núcleo e da interface:

```bash
python -m pytest tcc/app/tests
```

## Licença

O código e os dados originais de von Bloh et al. continuam sob a **GNU GPL-3.0** (ver [LICENSE](LICENSE)).
O código do TCC em `tcc/` deriva desse código e é distribuído sob a mesma licença.
