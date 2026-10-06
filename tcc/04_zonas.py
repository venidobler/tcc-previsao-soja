"""
Fase 3: modelo geral (G) × um modelo por zona climática (Z), com e sem o rendimento da safra anterior
sem tendência (C4b).

Base C3b: imputação do C2; tendência (b) nacional = reta na média anual ponderada por SOY_AREA ajustada em
2001…t−1 (2001 entra só como histórico da tendência); linhas de 2001 fora do treino. Hiperparâmetros
originais; XGBoost exact e RF com 1 semente.

Zonas: CLIMATE_ZONE com AF agrupado em AM. O agrupamento só define os modelos de Z; as features mantêm o
one-hot original de CLIMATE_ZONE, para que G seja idêntico ao C3b/C4b da fase anterior.

Avaliações: teste fixo (treino 2002–2018, teste 2019–2020) e janela expansiva (t = 2011…2020, treino
2002…t−1, teste t; as 10 previsões anuais juntas).

Níveis de métrica:
  municipal          todas as zonas juntas: R², RMSE, rRMSE, MAE, viés
  municipal_zona     por zona, G e Z nas mesmas linhas de teste
  agregado_zona_ano  médias ponderadas por SOY_AREA de previsão e observado por zona × ano

Uso:  .venv/Scripts/python.exe tcc/04_zonas.py
Saída: tcc/results/metricas_zonas.csv
"""
import importlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
m02 = importlib.import_module('02_protocolo_corrigido')
m03 = importlib.import_module('03_janela_expansiva')
orig = m02.orig

# ----------------------------------------------------------------------------- parâmetros
AGRUPAR_ZONAS = {'AF': 'AM'}
MODELOS = ['RF', 'XGB']
CENARIOS = ['G', 'Z']
AVALIACOES = {
    # nome: lista de janelas (anos de treino, anos de teste, anos usados na reta de tendência)
    'fixo': [(list(range(2002, 2019)), [2019, 2020], list(range(2001, 2019)))],
    'janela': [(list(range(2002, t)), [t], list(range(2001, t))) for t in range(2011, 2021)],
}
RESULTS = orig.RESULTS


# ----------------------------------------------------------------------------- dados
def preparar(base_lag, base_c2, anos_tendencia, com_c4b):
    """Tendência (b) da janela; com_c4b adiciona YIELD da safra anterior menos a tendência daquele ano."""
    coef = m03.reta(base_c2, anos_tendencia)
    data = m02.aplicar_tendencia(base_lag, coef)
    if com_c4b:
        data['YIELD_LAG1_SEM_TENDENCIA'] = data['YIELD_LAG1'] - np.polyval(coef, data['HARVESTED'] - 1.0)
    return data.drop(columns='YIELD_LAG1')


def prever(data, modelo, cenario, anos_treino, anos_teste, semente, zona_de):
    if cenario == 'G':
        pred, n_treino, _ = m03.ajustar(data, modelo, anos_treino, anos_teste, semente)
    else:
        partes, n_treino = [], 0
        for zona in sorted(zona_de.unique()):
            sub = data[data['CODE'].map(zona_de) == zona]
            p, n, _ = m03.ajustar(sub, modelo, anos_treino, anos_teste, semente)
            partes.append(p); n_treino += n
        pred = pd.concat(partes, ignore_index=True)
    pred['ZONA'] = pred['CODE'].map(zona_de)
    return pred, n_treino


# ----------------------------------------------------------------------------- métricas
def metricas_agregadas(pred):
    """Pares zona × ano com médias ponderadas por SOY_AREA (como em Azevedo e Boccato)."""
    w = pred['SOY_AREA']
    g = pred.assign(obs_w=pred['YIELD'] * w, prev_w=pred['PRED_YIELD'] * w).groupby(['ZONA', 'HARVESTED'])
    pares = pd.DataFrame({'obs': g['obs_w'].sum() / g['SOY_AREA'].sum(),
                          'prev': g['prev_w'].sum() / g['SOY_AREA'].sum()}) / 1000
    rmse = np.sqrt(orig.mean_squared_error(pares['obs'], pares['prev']))
    return {'n_teste': len(pares), 'R2': orig.r2_score(pares['obs'], pares['prev']), 'RMSE_t_ha': rmse,
            'rRMSE_pct': 100 * rmse / pares['obs'].mean(), 'MAE_t_ha': orig.mean_absolute_error(pares['obs'], pares['prev']),
            'vies_t_ha': (pares['prev'] - pares['obs']).mean()}


def tabela_metricas(pred, chave):
    linhas = [{**chave, 'nivel': 'municipal', 'escopo': 'TODAS', **m03.metricas(pred)},
              {**chave, 'nivel': 'agregado_zona_ano', 'escopo': 'TODAS', **metricas_agregadas(pred)}]
    for zona, g in pred.groupby('ZONA'):
        linhas.append({**chave, 'nivel': 'municipal_zona', 'escopo': zona, **m03.metricas(g)})
    return linhas


# ----------------------------------------------------------------------------- execução
def main():
    RESULTS.mkdir(exist_ok=True)
    semente = int(np.loadtxt(orig.ROOT / 'random_states.txt')[0])
    bruto = orig.selecionar_colunas(pd.read_csv(orig.ROOT / 'Data_cast_Paper.csv'), m02.MESES)
    base_c2 = m02.limpar_c2(bruto, [])
    base_lag = m02.adicionar_lag(base_c2, bruto, [])  # remove as linhas de 2001 (sem safra anterior)
    zona_de = base_lag.groupby('CODE')['CLIMATE_ZONE'].first().replace(AGRUPAR_ZONAS)

    contagem = base_lag.assign(ZONA=base_lag['CODE'].map(zona_de)).groupby('ZONA').agg(
        municipios=('CODE', 'nunique'), linhas=('CODE', 'size'),
        treino_2002_2018=('HARVESTED', lambda s: (s <= 2018).sum()),
        teste_2019_2020=('HARVESTED', lambda s: (s >= 2019).sum())).sort_values('linhas', ascending=False)
    print('=== Zonas (AF agrupada em AM), base sem 2001 ===')
    print(contagem.to_string())
    print(f'total: {contagem["municipios"].sum()} municípios, {contagem["linhas"].sum()} linhas\n', flush=True)

    linhas = []
    for avaliacao, janelas in AVALIACOES.items():
        for com_c4b in [False, True]:
            preds = {(m, c): [] for m in MODELOS for c in CENARIOS}
            treinos = {k: [] for k in preds}
            for anos_treino, anos_teste, anos_tend in janelas:
                data = preparar(base_lag, base_c2, anos_tend, com_c4b)
                for modelo in MODELOS:
                    for cenario in CENARIOS:
                        t0 = time.time()
                        p, n = prever(data, modelo, cenario, anos_treino, anos_teste, semente, zona_de)
                        preds[(modelo, cenario)].append(p); treinos[(modelo, cenario)].append(n)
                        print(f'  {avaliacao} C4b={com_c4b} teste={anos_teste} {modelo} {cenario}: '
                              f'{time.time() - t0:.0f}s', flush=True)
            for (modelo, cenario), lista in preds.items():
                chave = {'avaliacao': avaliacao, 'modelo': modelo, 'cenario': cenario,
                         'c4b': 'com' if com_c4b else 'sem', 'n_treino_medio': int(np.mean(treinos[(modelo, cenario)]))}
                linhas += tabela_metricas(pd.concat(lista, ignore_index=True), chave)

    met = pd.DataFrame(linhas)
    met.to_csv(RESULTS / 'metricas_zonas.csv', index=False)
    relatorio(met)


def relatorio(met):
    pd.set_option('display.width', 220)
    chave = ['avaliacao', 'modelo', 'c4b', 'cenario']
    a = met[met['nivel'] == 'municipal'].set_index(chave)[['R2', 'RMSE_t_ha', 'rRMSE_pct', 'MAE_t_ha', 'vies_t_ha']]
    c = met[met['nivel'] == 'agregado_zona_ano'].set_index(chave)[['n_teste', 'R2', 'RMSE_t_ha', 'rRMSE_pct']]
    c.columns = ['pares_zona_ano', 'R2_agr', 'RMSE_agr', 'rRMSE_agr']
    print('\n=== Resumo: (a) municipal, todas as zonas  |  (c) agregado zona × ano (ponderado por área) ===')
    print(a.join(c).sort_index().round(3).to_string())

    b = met[met['nivel'] == 'municipal_zona']
    lado = b.pivot_table(index=['avaliacao', 'modelo', 'c4b', 'escopo'], columns='cenario',
                         values=['n_teste', 'R2', 'RMSE_t_ha'])
    zb = pd.DataFrame({'n': lado[('n_teste', 'G')].astype(int),
                       'R2_G': lado[('R2', 'G')], 'R2_Z': lado[('R2', 'Z')],
                       'dR2': lado[('R2', 'Z')] - lado[('R2', 'G')],
                       'RMSE_G': lado[('RMSE_t_ha', 'G')], 'RMSE_Z': lado[('RMSE_t_ha', 'Z')]})
    assert (lado[('n_teste', 'G')] == lado[('n_teste', 'Z')]).all(), 'G e Z devem ter as mesmas linhas de teste'
    zb['Z_ganha'] = np.where(zb['dR2'] > 0, 'Z', 'G')
    print('\n=== (b) Por zona, G × Z nas mesmas linhas de teste ===')
    print(zb.round(3).to_string())
    resumo = zb.groupby(['avaliacao', 'modelo', 'c4b'])['Z_ganha'].apply(lambda s: f'{(s == "Z").sum()}/{len(s)}')
    print('\nZonas em que Z teve R² maior que G:')
    print(resumo.to_string())


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
