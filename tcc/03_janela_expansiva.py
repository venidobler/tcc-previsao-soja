"""
Fase 3: robustez da correção de tendência (C3) e isolamento do efeito do C4.

Parte A — janela expansiva: para cada t em 2011–2020, treino 2001..t−1, teste só em t, imputação do C2.
  (a) YIELD_TREND do CSV
  (b) reta da média anual ponderada por SOY_AREA ajustada só nos anos de treino de t, extrapolada para t
  Dentro de um ano a tendência é constante, então o R² anual é o mesmo com ou sem tendência; o viés não.

Parte B — split 2001–2018 / 2019–2020, todas com a reta do C3 (ajustada em 2001–2018):
  C3   referência (recalculada com 1 semente)
  C3b  C3 sem a safra de 2001 no treino
  C4a  C3b + YIELD da safra anterior bruto (mesmos dados do C4 da fase 2)
  C4b  C3b + YIELD da safra anterior menos a tendência (b) daquele ano

RF com 1 semente (primeira de random_states.txt), XGBoost exact, hiperparâmetros originais.

Uso:  .venv/Scripts/python.exe tcc/03_janela_expansiva.py
Saídas: tcc/results/metricas_janela.csv, metricas_c4.csv, vies_janela_expansiva.png
"""
import importlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
m02 = importlib.import_module('02_protocolo_corrigido')  # imputação C2, tendência, lag, embaralhamento
orig = m02.orig
plt = m02.plt

# ----------------------------------------------------------------------------- parâmetros
ANOS_TESTE_A = list(range(2011, 2021))
ANOS_TREINO_B = list(range(2001, 2019))
ANOS_TESTE_B = [2019, 2020]
MODELOS = ['RF', 'XGB']
TENDENCIAS = {'a': 'CSV', 'b': 'reta treino'}
RESULTS = orig.RESULTS


# ----------------------------------------------------------------------------- utilitários
def reta(data, anos):
    """Coeficientes da reta rendimento ~ ano sobre a média anual ponderada por área dos anos dados."""
    media = m02.media_ponderada(data[data['HARVESTED'].isin(anos)])
    return np.polyfit(media.index.to_numpy(dtype=float), media.to_numpy(), 1)


def ajustar(data_base, modelo, anos_treino, anos_teste, semente):
    """Embaralhamento + one-hot do original, um modelo treinado em anos_treino e previsto em anos_teste."""
    cfg = orig.MODELOS[modelo]
    np.random.seed(semente)
    data = m02.embaralhar_codificar(data_base)
    train = data[data['HARVESTED'].isin(anos_treino)]
    test = data[data['HARVESTED'].isin(anos_teste)]
    X_train, X_test = train.drop(columns=orig.NAO_FEATURES), test.drop(columns=orig.NAO_FEATURES)
    y_train = train[['YIELD_TREND_CORRECTED']]
    if cfg['para_float']:
        X_train = X_train.astype(float); y_train = y_train.astype(float)
        X_test = X_test.astype(float)
    est = cfg['criar'](m02.XGB_TREE_METHOD)
    est.fit(X_train, y_train)
    pred = data_base.loc[data_base['HARVESTED'].isin(anos_teste),
                         ['CODE', 'COUNTY', 'STATE', 'HARVESTED', 'SOY_AREA', 'YIELD', 'YIELD_TREND']]
    pred = pred.merge(pd.DataFrame({'CODE': test['CODE'].to_numpy(), 'HARVESTED': test['HARVESTED'].to_numpy(),
                                    'PRED_ALVO': np.asarray(est.predict(X_test)).flatten()}),
                      on=['CODE', 'HARVESTED'], validate='1:1')
    pred['PRED_YIELD'] = pred['PRED_ALVO'] + pred['YIELD_TREND']
    pred['ALVO'] = pred['YIELD'] - pred['YIELD_TREND']
    return pred, len(train), X_train.shape[1]


def metricas(df):
    obs, prev = df['YIELD'] / 1000, df['PRED_YIELD'] / 1000
    rmse = np.sqrt(orig.mean_squared_error(obs, prev))
    return {'n_teste': len(df), 'R2': orig.r2_score(obs, prev), 'RMSE_t_ha': rmse,
            'rRMSE_pct': 100 * rmse / obs.mean(), 'MAE_t_ha': orig.mean_absolute_error(obs, prev),
            'vies_t_ha': (prev - obs).mean(), 'R2_sem_tendencia': orig.r2_score(df['ALVO'], df['PRED_ALVO'])}


# ----------------------------------------------------------------------------- Parte A
def parte_a(base_c2, semente):
    linhas, preds = [], []
    for t in ANOS_TESTE_A:
        anos_treino = list(range(2001, t))
        coef = reta(base_c2, anos_treino)
        media_t = m02.media_ponderada(base_c2[base_c2['HARVESTED'] == t]).iat[0] / 1000
        for tend in TENDENCIAS:
            data = base_c2 if tend == 'a' else m02.aplicar_tendencia(base_c2, coef)
            tend_t = data.loc[data['HARVESTED'] == t, 'YIELD_TREND'].iat[0] / 1000
            for modelo in MODELOS:
                t0 = time.time()
                pred, n_treino, _ = ajustar(data, modelo, anos_treino, [t], semente)
                linhas.append({'tipo': 'anual', 'ano_teste': t, 'modelo': modelo, 'tendencia': tend,
                               'n_treino': n_treino, **metricas(pred), 'tendencia_t_ha': tend_t,
                               'media_ponderada_obs_t_ha': media_t})
                preds.append(pred.assign(modelo=modelo, tendencia=tend))
                print(f'  A t={t} ({tend}) {modelo}: {time.time() - t0:.0f}s', flush=True)

    todas = pd.concat(preds, ignore_index=True)
    for (modelo, tend), g in todas.groupby(['modelo', 'tendencia']):
        linhas.append({'tipo': 'agregado_2011_2020', 'modelo': modelo, 'tendencia': tend, **metricas(g)})
    return pd.DataFrame(linhas)


def grafico_vies(met, caminho):
    anual = met[met['tipo'] == 'anual']
    cores = {'a': m02.LARANJA, 'b': m02.VERDE_AGUA}
    nomes = {'a': '(a) YIELD_TREND do CSV', 'b': '(b) reta nos anos de treino'}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150, sharey=True)
    for ax, modelo in zip(axes, MODELOS):
        ax.axhline(0, color=m02.TINTA_2, lw=1)
        for tend in TENDENCIAS:
            g = anual[(anual['modelo'] == modelo) & (anual['tendencia'] == tend)]
            ax.plot(g['ano_teste'], g['vies_t_ha'], color=cores[tend], lw=2, marker='o', ms=5, label=nomes[tend])
        ax.set_title(modelo, loc='left', fontsize=11, color=m02.TINTA, weight='bold')
        ax.set_xticks(ANOS_TESTE_A[::1])
        ax.tick_params(axis='x', labelrotation=45)
        ax.grid(axis='y', color=m02.GRADE, lw=0.8)
        ax.set_axisbelow(True)
        for lado in ['top', 'right', 'left']:
            ax.spines[lado].set_visible(False)
        ax.spines['bottom'].set_color(m02.GRADE)
        ax.tick_params(colors=m02.TINTA_2, length=0, labelsize=9)
    axes[0].set_ylabel('Viés médio: previsão − observado (t/ha)', color=m02.TINTA_2, fontsize=9)
    axes[0].legend(loc='best', frameon=False, fontsize=9, labelcolor=m02.TINTA)
    fig.suptitle('Viés por ano de teste na janela expansiva (treino 2001…t−1, teste t)', x=0.01, ha='left',
                 fontsize=13, color=m02.TINTA, weight='bold')
    fig.tight_layout()
    fig.savefig(caminho)
    plt.close(fig)


# ----------------------------------------------------------------------------- Parte B
def parte_b(base_c2, bruto, semente):
    coef = reta(base_c2, ANOS_TREINO_B)
    base_c3 = m02.aplicar_tendencia(base_c2, coef)
    base_lag = m02.adicionar_lag(base_c3, bruto, [])  # remove só as linhas de 2001 (sem safra anterior)
    base_c4b = base_lag.assign(YIELD_LAG1=base_lag['YIELD_LAG1'] - np.polyval(coef, base_lag['HARVESTED'] - 1.0))
    base_c4b = base_c4b.rename(columns={'YIELD_LAG1': 'YIELD_LAG1_SEM_TENDENCIA'})
    sem_2001 = ANOS_TREINO_B[1:]

    configs = {
        'C3': (base_c3, ANOS_TREINO_B, 'reta do C3; treino 2001–2018'),
        'C3b': (base_c3, sem_2001, 'C3 sem a safra de 2001 no treino'),
        'C4a': (base_lag, sem_2001, 'C3b + YIELD da safra anterior bruto'),
        'C4b': (base_c4b, sem_2001, 'C3b + YIELD da safra anterior menos a tendência daquele ano'),
    }
    linhas = []
    for nome, (data, anos_treino, desc) in configs.items():
        for modelo in MODELOS:
            t0 = time.time()
            pred, n_treino, n_feat = ajustar(data, modelo, anos_treino, ANOS_TESTE_B, semente)
            chave = {'config': nome, 'descricao': desc, 'modelo': modelo, 'n_treino': n_treino, 'n_features': n_feat}
            linhas.append({**chave, 'escopo': 'BRASIL', **metricas(pred)})
            for estado, g in pred.groupby('STATE'):
                linhas.append({**chave, 'escopo': estado, **metricas(g)})
            print(f'  B {nome} {modelo}: {time.time() - t0:.0f}s ({n_feat} features)', flush=True)
    return pd.DataFrame(linhas)


# ----------------------------------------------------------------------------- execução e relatório
def main():
    RESULTS.mkdir(exist_ok=True)
    semente = int(np.loadtxt(orig.ROOT / 'random_states.txt')[0])
    bruto = orig.selecionar_colunas(pd.read_csv(orig.ROOT / 'Data_cast_Paper.csv'), m02.MESES)
    base_c2 = m02.limpar_c2(bruto, [])

    met_a = parte_a(base_c2, semente)
    met_a.to_csv(RESULTS / 'metricas_janela.csv', index=False)
    grafico_vies(met_a, RESULTS / 'vies_janela_expansiva.png')

    met_b = parte_b(base_c2, bruto, semente)
    met_b.to_csv(RESULTS / 'metricas_c4.csv', index=False)
    relatorio(met_a, met_b)


def relatorio(met_a, met_b):
    pd.set_option('display.width', 220)
    anual = met_a[met_a['tipo'] == 'anual'].astype({'ano_teste': int})
    lado =anual.pivot_table(index='ano_teste', columns=['modelo', 'tendencia'], values=['R2', 'vies_t_ha'])
    tab = pd.DataFrame(index=lado.index)
    for modelo in MODELOS:
        for tend in TENDENCIAS:
            tab[f'{modelo} R2 ({tend})'] = lado[('R2', modelo, tend)]
        for tend in TENDENCIAS:
            tab[f'{modelo} viés ({tend})'] = lado[('vies_t_ha', modelo, tend)]
    tend_t = anual.drop_duplicates(['ano_teste', 'tendencia']).pivot(index='ano_teste', columns='tendencia',
                                                                       values='tendencia_t_ha')
    tab['tend (a)'] = tend_t['a']; tab['tend (b)'] = tend_t['b']
    tab['obs pond.'] = anual.drop_duplicates('ano_teste').set_index('ano_teste')['media_ponderada_obs_t_ha']
    print('\n=== Parte A: janela expansiva, por ano de teste (viés e tendências em t/ha) ===')
    print(tab.round(3).to_string())

    agg = met_a[met_a['tipo'] != 'anual'][['modelo', 'tendencia', 'n_teste', 'R2', 'RMSE_t_ha', 'rRMSE_pct',
                                            'MAE_t_ha', 'vies_t_ha', 'R2_sem_tendencia']]
    print('\n=== Parte A: 10 previsões anuais (2011–2020) agregadas ===')
    print(agg.round(3).to_string(index=False))
    for modelo in MODELOS:
        vence = (tab[f'{modelo} R2 (b)'] > tab[f'{modelo} R2 (a)']).sum()
        menor_vies = (tab[f'{modelo} viés (b)'].abs() < tab[f'{modelo} viés (a)'].abs()).sum()
        print(f'{modelo}: (b) teve R² maior que (a) em {vence} de {len(tab)} anos; '
              f'|viés| menor em {menor_vies} de {len(tab)}')

    br = met_b[met_b['escopo'] == 'BRASIL'].copy()
    br['dR2_vs_anterior'] = br.groupby('modelo')['R2'].diff()
    print('\n=== Parte B: isolando o C4 (teste 2019–2020) ===')
    print(br[['modelo', 'config', 'n_treino', 'n_features', 'R2', 'dR2_vs_anterior', 'RMSE_t_ha', 'rRMSE_pct',
              'MAE_t_ha', 'vies_t_ha', 'R2_sem_tendencia', 'descricao']].round(3).fillna('').to_string(index=False))
    est = met_b[met_b['escopo'] != 'BRASIL']
    print('\n=== Parte B: R² por estado ===')
    print(est.pivot_table(index='escopo', columns=['modelo', 'config'], values='R2')
          .reindex(columns=['C3', 'C3b', 'C4a', 'C4b'], level=1).round(3).to_string())


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
