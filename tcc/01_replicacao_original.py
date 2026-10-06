"""
Replicação fiel do protocolo de von Bloh et al. (2023) para Random Forest e XGBoost
(estimativa de fim de safra, leave-one-year-out 2001–2020).

Reproduz o pré-processamento de RF_Forecasting.py / XGBoost_Forecasting.py sem correções:
dropna(SOY_AREA) -> ffill transposto -> ordenação + 10 embaralhamentos -> one-hot -> LOYO,
alvo YIELD_TREND_CORRECTED, previsão final = previsão + YIELD_TREND.

Diferenças deliberadas em relação ao original:
- fillna(method='ffill') substituído por .ffill() (mesmo comportamento);
- np.random.seed(semente) fixado antes de cada (modelo, variante, semente), em vez de uma vez
  por execução de main.py (no original o RNG é consumido pelos meses anteriores e pela ANN);
- variantes de meses e de tree_method do XGBoost controladas pelos parâmetros abaixo.

Uso:  .venv/Scripts/python.exe tcc/01_replicacao_original.py
Saídas: tcc/results/predicoes_original.csv, tcc/results/metricas_original.csv,
        tcc/results/divergencias_original.txt, tcc/results/cache/ (previsões por semente)
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import DataConversionWarning
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

warnings.filterwarnings('ignore', category=DataConversionWarning)  # y como DataFrame, igual ao original

# ----------------------------------------------------------------------------- parâmetros
N_SEEDS = 5                           # sementes do RF (primeiras linhas de random_states.txt)
N_SEEDS_XGB = 1                       # XGBoost é determinístico (random_state=0, sem subsample)
XGB_TREE_METHODS = ['exact', 'hist']  # 'exact' ~ padrão do xgboost 1.x (2023); 'hist' = padrão atual
MESES = {
    'set-mar': [9, 10, 11, 12, 1, 2, 3],  # o que o código faz (bug do get_idd_features)
    'set-fev': [9, 10, 11, 12, 1, 2],     # o que o artigo descreve
}
ANOS = range(2001, 2021)

ROOT = Path(__file__).resolve().parent.parent
RESULTS = Path(__file__).resolve().parent / 'results'
CACHE = RESULTS / 'cache'

CONSTANT_FEATURES = ['CODE', 'CLIMATE_ZONE', 'STATE', 'COUNTY', 'HARVESTED', 'YIELD', 'YIELD_TREND',
                     'YIELD_TREND_CORRECTED', 'SOY_AREA']
SERIES_FEATURES = ['MEAN_SRAD', 'MEAN_TMIN', 'MEAN_TMAX', 'HOT_DAYS', 'ACC_RAINFALL', 'LOWRAIN_DAYS', 'MEAN_NDVI',
                   'MEAN_EVI', 'MEAN_CVI', 'MEAN_GLI', 'SPI1', 'SPI3', 'STI1', 'EXC', 'DEF', 'ETP', 'ONI']
VEG_INDICES = ['MEAN_NDVI', 'MEAN_EVI', 'MEAN_CVI', 'MEAN_GLI']
NAO_FEATURES = ['COUNTY', 'CODE', 'SOY_AREA', 'HARVESTED', 'YIELD', 'YIELD_TREND', 'YIELD_TREND_CORRECTED']

# valores informados no artigo (fim de safra)
ARTIGO = [
    {'modelo': 'Artigo RF', 'R2': 0.58, 'RMSE_t_ha': 0.46, 'rRMSE_pct': 17.0},
    {'modelo': 'Artigo XGB', 'R2': 0.59, 'RMSE_t_ha': 0.46, 'rRMSE_pct': 17.0},
]


# ----------------------------------------------------------------------------- dados
def selecionar_colunas(bruto, meses):
    """Colunas que get_idd_features deveria devolver, na ordem do arquivo (como read_csv(usecols=...))."""
    desejadas = set(CONSTANT_FEATURES) | {f'{f}_{m}' for f in SERIES_FEATURES for m in meses}
    return bruto[[c for c in bruto.columns if c in desejadas]]


def preprocessar(dataframe):
    """Cópia literal do pré-processamento de RF_Forecasting.run_model / XGBoost_Forecasting.run_model."""
    data = dataframe.copy()
    data = data.dropna(subset=['SOY_AREA'])

    # ffill ao longo das colunas de cada linha (o original usa o mesmo truque do .T)
    data = data.T
    data = data.ffill()
    data = data.T

    data = data.sort_values(by=['COUNTY', 'HARVESTED'])
    for _ in range(10):
        data = data.sample(frac=1)

    data = data.reset_index(drop=True)
    data = pd.get_dummies(data, columns=['STATE', 'CLIMATE_ZONE'], prefix=['STATE', 'CLIMATE_ZONE'])
    return data


def auditar_ffill(dataframe):
    """Para cada célula ausente (após dropna de SOY_AREA), qual coluna anterior forneceu o valor do ffill."""
    data = dataframe.dropna(subset=['SOY_AREA'])
    origem = np.full(len(data), None, dtype=object)
    registros = []
    for col in data.columns:
        nulos = data[col].isna().to_numpy()
        for i in np.flatnonzero(nulos):
            registros.append((data.index[i], col, origem[i]))
        origem[~nulos] = col
    aud = pd.DataFrame(registros, columns=['linha', 'destino', 'origem'])
    aud['grupo_destino'] = aud['destino'].str.rsplit('_', n=1).str[0]
    return aud


# ----------------------------------------------------------------------------- modelos
def criar_rf(_):
    return RandomForestRegressor(n_jobs=-1)


def criar_xgb(tree_method):
    return XGBRegressor(n_estimators=70, max_depth=4, learning_rate=0.1, gamma=4.5, reg_alpha=3, reg_lambda=1.5,
                        tree_method=tree_method)


MODELOS = {
    'RF': {'criar': criar_rf, 'para_float': False, 'n_seeds': N_SEEDS, 'tree_methods': ['-']},
    'XGB': {'criar': criar_xgb, 'para_float': True, 'n_seeds': N_SEEDS_XGB, 'tree_methods': XGB_TREE_METHODS},
}


def loyo(data, modelo, tree_method):
    """Loop leave-one-year-out do original; devolve a previsão sem tendência por CODE × ano."""
    cfg = MODELOS[modelo]
    saidas = []
    for ano in ANOS:
        test_data = data[data['HARVESTED'] == ano]
        train_data = data[data['HARVESTED'] != ano]

        y_train = train_data[['YIELD_TREND_CORRECTED']]
        X_train = train_data.drop(columns=NAO_FEATURES)
        X_test = test_data.drop(columns=NAO_FEATURES)
        if cfg['para_float']:  # como no XGBoost_Forecasting.py; o sklearn converte sozinho no RF
            X_train = X_train.astype(float); y_train = y_train.astype(float)
            X_test = X_test.astype(float)

        est = cfg['criar'](tree_method)
        est.fit(X_train, y_train)
        pred = np.asarray(est.predict(X_test)).flatten()
        saidas.append(pd.DataFrame({'CODE': test_data['CODE'].to_numpy(), 'HARVESTED': ano,
                                    'PRED_TREND_CORRECTED': pred}))
    return pd.concat(saidas, ignore_index=True)


def rodar_semente(bruto_meses, modelo, tree_method, nome_meses, semente):
    arquivo = CACHE / f'{modelo}_{tree_method}_{nome_meses}_{semente}.csv'
    if arquivo.exists():
        return pd.read_csv(arquivo)
    np.random.seed(semente)  # controla o embaralhamento e o RF (random_state=None usa o RNG global)
    t0 = time.time()
    pred = loyo(preprocessar(bruto_meses), modelo, tree_method)
    pred.to_csv(arquivo, index=False)
    print(f'  {modelo} {tree_method} {nome_meses} semente {semente}: {time.time() - t0:.0f}s', flush=True)
    return pred


# ----------------------------------------------------------------------------- métricas
def metricas(df):
    obs = df['YIELD'] / 1000  # kg/ha -> t/ha
    prev = df['PRED_YIELD'] / 1000
    rmse = np.sqrt(mean_squared_error(obs, prev))
    return {
        'n': len(df),
        'R2': r2_score(obs, prev),
        'RMSE_t_ha': rmse,
        'rRMSE_pct': 100 * rmse / obs.mean(),
        'MAE_t_ha': mean_absolute_error(obs, prev),
        'R2_sem_tendencia': r2_score(df['YIELD_TREND_CORRECTED'], df['PRED_TREND_CORRECTED']),
    }


def tabela_metricas(pred, chave, agregacao, por_estado=True):
    linhas = [{**chave, 'agregacao': agregacao, 'escopo': 'BRASIL', **metricas(pred)}]
    if por_estado:
        for estado, g in pred.groupby('STATE'):
            linhas.append({**chave, 'agregacao': agregacao, 'escopo': estado, **metricas(g)})
    return linhas


# ----------------------------------------------------------------------------- execução
def main():
    RESULTS.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    sementes = np.loadtxt(ROOT / 'random_states.txt').astype(np.int64)

    bruto = pd.read_csv(ROOT / 'Data_cast_Paper.csv')
    info = bruto.dropna(subset=['SOY_AREA'])[['CODE', 'COUNTY', 'STATE', 'HARVESTED', 'SOY_AREA', 'YIELD',
                                              'YIELD_TREND', 'YIELD_TREND_CORRECTED']]

    todas_pred, todas_met, auditorias = [], [], {}
    for nome_meses, meses in MESES.items():
        bruto_meses = selecionar_colunas(bruto, meses)
        auditorias[nome_meses] = auditar_ffill(bruto_meses)
        for modelo, cfg in MODELOS.items():
            for tm in cfg['tree_methods']:
                chave = {'modelo': modelo, 'tree_method': tm, 'meses': nome_meses}
                usadas = sementes[:cfg['n_seeds']]
                por_semente = []
                for s in usadas:
                    p = rodar_semente(bruto_meses, modelo, tm, nome_meses, int(s))
                    p = info.merge(p, on=['CODE', 'HARVESTED'], validate='1:1')
                    p['PRED_YIELD'] = p['PRED_TREND_CORRECTED'] + p['YIELD_TREND']
                    por_semente.append(p)
                    if len(usadas) > 1:
                        todas_met += tabela_metricas(p, chave, f'semente_{s}', por_estado=False)

                media = por_semente[0].copy()  # todas vêm do mesmo merge com info, logo na mesma ordem
                media['PRED_TREND_CORRECTED'] = np.mean([p['PRED_TREND_CORRECTED'] for p in por_semente], axis=0)
                media['PRED_YIELD'] = media['PRED_TREND_CORRECTED'] + media['YIELD_TREND']
                todas_met += tabela_metricas(media, chave, f'media_{len(usadas)}_sementes')
                todas_pred.append(media.assign(**chave, n_sementes=len(usadas)))

    pred = pd.concat(todas_pred, ignore_index=True)
    pred = pred[['modelo', 'tree_method', 'meses', 'n_sementes', 'CODE', 'COUNTY', 'STATE', 'HARVESTED', 'SOY_AREA',
                 'YIELD', 'YIELD_TREND', 'YIELD_TREND_CORRECTED', 'PRED_TREND_CORRECTED', 'PRED_YIELD']]
    pred.to_csv(RESULTS / 'predicoes_original.csv', index=False)  # rendimentos em kg/ha, como no CSV original
    met = pd.DataFrame(todas_met)
    met.to_csv(RESULTS / 'metricas_original.csv', index=False)
    relatorio(met, auditorias)


def relatorio(met, auditorias):
    pd.set_option('display.width', 200)
    cols = ['R2', 'RMSE_t_ha', 'rRMSE_pct', 'MAE_t_ha', 'R2_sem_tendencia']
    fmt = {'R2': '{:.3f}', 'RMSE_t_ha': '{:.3f}', 'rRMSE_pct': '{:.1f}', 'MAE_t_ha': '{:.3f}',
           'R2_sem_tendencia': '{:.3f}'}

    def formatar(df):
        df = df.copy()
        for c, f in fmt.items():
            if c in df:
                df[c] = df[c].map(lambda v: '' if pd.isna(v) else f.format(v))
        return df

    principal = met[(met['escopo'] == 'BRASIL') & met['agregacao'].str.startswith('media')]
    principal = principal[['modelo', 'tree_method', 'meses', 'agregacao'] + cols]
    ref = pd.DataFrame(ARTIGO).assign(tree_method='', meses='set-fev', agregacao='')
    comp = pd.concat([principal, ref], ignore_index=True)
    print('\n=== Comparação com o artigo (nível municipal, 2001–2020 agrupados) ===')
    print(formatar(comp).to_string(index=False))

    sem = met[met['agregacao'].str.startswith('semente_')]
    if len(sem):
        print('\n=== RF: variação entre sementes individuais (BRASIL) ===')
        print(sem.groupby(['modelo', 'meses'])[cols].agg(['mean', 'std']).round(4).to_string())

    est = met[(met['escopo'] != 'BRASIL') & met['agregacao'].str.startswith('media')].copy()
    est['combinacao'] = est['modelo'] + '|' + est['tree_method'] + '|' + est['meses']
    for c in ['R2', 'rRMSE_pct']:
        print(f'\n=== {c} por estado ===')
        print(est.pivot(index='escopo', columns='combinacao', values=c).round(3).to_string())

    texto = divergencias(auditorias)
    print('\n' + texto)
    (RESULTS / 'divergencias_original.txt').write_text(texto, encoding='utf-8')


def divergencias(auditorias):
    linhas = ['=== Divergências artigo × código (e entre código e intenção) ===']
    for nome, aud in auditorias.items():
        veg = aud[aud['grupo_destino'].isin(VEG_INDICES)]
        veg_lr = veg[veg['origem'].str.startswith('LOWRAIN_DAYS', na=False)]
        spi = aud[aud['destino'] == 'SPI3_9']
        dez = veg[veg['destino'].str.endswith('_12') & ~veg['linha'].isin(veg_lr['linha'])]
        linhas.append(f'[{nome}] ffill transposto (após dropna de SOY_AREA):')
        linhas.append(f'  - índices de vegetação preenchidos com {sorted(veg_lr["origem"].unique())}: '
                      f'{veg_lr["linha"].nunique()} linhas ({veg_lr["destino"].nunique()} colunas por linha)')
        for orig, g in spi.groupby('origem'):
            linhas.append(f'  - SPI3_9 (setembro) preenchido com {orig}: {g["linha"].nunique()} linhas')
        linhas.append(f'  - índices de vegetação de dezembro preenchidos com novembro: {dez["linha"].nunique()} linhas')
    linhas += [
        '- Imputação: o artigo descreve imputação (ex.: KNN); o código usa ffill ao longo das colunas da linha, '
        'na ordem do CSV (meses 1,2,3,9,10,11,12), o que gera os vazamentos acima.',
        '- Meses: get_idd_features() não tem return (e geraria nomes "9_MEAN_SRAD" em vez de "MEAN_SRAD_9"); '
        'read_csv(usecols=None) carrega todas as colunas, então toda previsão usa set–mar, inclusive as intra-safra. '
        'O artigo descreve fim de safra com dados até fevereiro.',
        '- Tendência: YIELD_TREND vem pronta no CSV — um único valor nacional por ano (igual para todos os municípios), '
        'não linear e diferente da média dos rendimentos da amostra; o código que a calcula não está no repositório; '
        'se ajustada com 2001–2020 completo, inclui informação do ano de teste.',
        '- Sem conjunto de validação para RF/XGB (só LOYO); municípios repetem entre treino e teste em outros anos.',
        '- Repetições: main.py roda uma semente por execução (sys.argv[1]); random_states.txt tem 103 sementes e não '
        'há driver de repetições no repositório. O RNG global é consumido por set→fev e pela ANN antes de março, '
        'então a reprodução bit a bit é impossível.',
        '- XGBoost: random_state=0 e sem subsample -> as sementes não alteram o modelo; versão do xgboost não fixada '
        'em requirements.txt (tree_method padrão exact em 1.x, hist em >=2.0).',
        '- main.py não executa como está: importa BiLSTM_forecasting (inexistente) e TensorFlow.',
    ]
    return '\n'.join(linhas) + '\n'


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
