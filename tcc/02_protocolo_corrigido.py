"""
Fase 2: correções do protocolo de von Bloh et al. (2023) aplicadas uma de cada vez (cumulativas),
avaliadas sempre no teste 2019–2020. Variante de meses set–mar; RF com média de N_SEEDS sementes,
XGBoost com tree_method='exact' e hiperparâmetros originais.

B0  protocolo original (LOYO), métricas restritas a 2019–2020 (lido de predicoes_original.csv)
C1  divisão cronológica: treino 2001–2018, teste 2019–2020, um único modelo
C2  imputação pelo mesmo município no ano anterior; remove municípios sem índices de vegetação
C3  tendência linear da média anual ponderada por área, ajustada só em 2001–2018
C4  feature YIELD do mesmo município na safra anterior

Escala "sem tendência": alvo (YIELD − tendência) contra a previsão do modelo. RMSE e MAE são
idênticos nas duas escalas (a tendência entra dos dois lados), por isso só o R² é reportado duas vezes.

Uso:  .venv/Scripts/python.exe tcc/02_protocolo_corrigido.py
Saídas: tcc/results/metricas_corrigido.csv, predicoes_corrigido.csv, remocoes_corrigido.csv, tendencias.png
"""
import importlib
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
orig = importlib.import_module('01_replicacao_original')  # reaproveita pré-processamento, modelos e métricas

# ----------------------------------------------------------------------------- parâmetros
N_SEEDS = 5
N_SEEDS_XGB = 1
XGB_TREE_METHOD = 'exact'
MESES = orig.MESES['set-mar']
ANOS_TREINO = list(range(2001, 2019))
ANOS_TESTE = [2019, 2020]
CONFIGS = ['B0', 'C1', 'C2', 'C3', 'C4']

ROOT = orig.ROOT
RESULTS = orig.RESULTS
SERIES_COLS = [f'{f}_{m}' for f in orig.SERIES_FEATURES for m in MESES]

# paleta categórica (slots 1–3 da paleta de referência, validados para pares)
AZUL, LARANJA, VERDE_AGUA = '#2a78d6', '#eb6834', '#1baf7a'
TINTA, TINTA_2, GRADE, FAIXA = '#262624', '#6b6a64', '#e5e4e0', '#f0efec'


# ----------------------------------------------------------------------------- dados por configuração
def limpar_c2(bruto, remocoes):
    """Imputação pelo mesmo município no ano anterior + regras de remoção, registrando cada uma."""
    def registrar(regra, antes, depois):
        saiu = antes[~antes.index.isin(depois.index)]
        restantes = set(depois['CODE'])
        remocoes.append({'regra': regra, 'linhas_removidas': len(saiu),
                         'municipios_afetados': saiu['CODE'].nunique(),
                         'municipios_removidos_por_inteiro': len(set(saiu['CODE']) - restantes)})

    data = bruto.sort_values(['CODE', 'HARVESTED'])
    veg = [c for c in SERIES_COLS if c.rsplit('_', 1)[0] in orig.VEG_INDICES]
    sem_veg = data.groupby('CODE')[veg].apply(lambda g: g.isna().all().all())
    depois = data[~data['CODE'].isin(sem_veg[sem_veg].index)]
    registrar('C2: municípios sem nenhum índice de vegetação', data, depois)
    data = depois

    # painel completo (20 anos por município): limit=1 garante "exatamente o ano anterior"
    nulos_antes = int(data[SERIES_COLS].isna().sum().sum())
    data[SERIES_COLS] = data.groupby('CODE')[SERIES_COLS].ffill(limit=1)
    remocoes.append({'regra': f'C2: células imputadas com o ano anterior ({nulos_antes} ausentes antes)',
                     'linhas_removidas': 0, 'municipios_afetados': np.nan,
                     'municipios_removidos_por_inteiro': 0,
                     'celulas_imputadas': nulos_antes - int(data[SERIES_COLS].isna().sum().sum())})

    depois = data.dropna(subset=['SOY_AREA'])
    registrar('C2: SOY_AREA ausente (regra do original)', data, depois)
    data = depois

    depois = data.dropna(subset=SERIES_COLS)
    registrar('C2: ausentes remanescentes após imputação', data, depois)
    return depois


def tendencia_linear(data):
    """Média anual ponderada por SOY_AREA nos anos de treino e reta rendimento ~ ano."""
    media = media_ponderada(data[data['HARVESTED'].isin(ANOS_TREINO)])
    coef = np.polyfit(media.index.to_numpy(dtype=float), media.to_numpy(), 1)
    return coef


def media_ponderada(data):
    pesos = data['SOY_AREA']
    return (data['YIELD'] * pesos).groupby(data['HARVESTED']).sum() / pesos.groupby(data['HARVESTED']).sum()


def aplicar_tendencia(data, coef):
    data = data.copy()
    data['YIELD_TREND'] = np.polyval(coef, data['HARVESTED'].astype(float))
    data['YIELD_TREND_CORRECTED'] = data['YIELD'] - data['YIELD_TREND']
    return data


def adicionar_lag(data, bruto, remocoes):
    """YIELD do mesmo município na safra anterior (do painel bruto, conhecido antes da safra)."""
    lag = bruto.sort_values(['CODE', 'HARVESTED']).assign(
        YIELD_LAG1=lambda d: d.groupby('CODE')['YIELD'].shift(1))[['CODE', 'HARVESTED', 'YIELD_LAG1']]
    data = data.merge(lag, on=['CODE', 'HARVESTED'], how='left', validate='1:1').set_index(data.index)
    depois = data.dropna(subset=['YIELD_LAG1'])
    saiu = data[~data.index.isin(depois.index)]
    remocoes.append({'regra': 'C4: sem YIELD da safra anterior (primeiro ano)', 'linhas_removidas': len(saiu),
                     'municipios_afetados': saiu['CODE'].nunique(),
                     'municipios_removidos_por_inteiro': len(set(saiu['CODE']) - set(depois['CODE']))})
    return depois


def embaralhar_codificar(dataframe):
    """Passos finais do pré-processamento original, sem o ffill transposto."""
    data = dataframe.sort_values(by=['COUNTY', 'HARVESTED'])
    for _ in range(10):
        data = data.sample(frac=1)
    data = data.reset_index(drop=True)
    return pd.get_dummies(data, columns=['STATE', 'CLIMATE_ZONE'], prefix=['STATE', 'CLIMATE_ZONE'])


# ----------------------------------------------------------------------------- treino cronológico
def ajustar_cronologico(data, modelo):
    cfg = orig.MODELOS[modelo]
    train = data[data['HARVESTED'].isin(ANOS_TREINO)]
    test = data[data['HARVESTED'].isin(ANOS_TESTE)]
    X_train, X_test = train.drop(columns=orig.NAO_FEATURES), test.drop(columns=orig.NAO_FEATURES)
    y_train = train[['YIELD_TREND_CORRECTED']]
    if cfg['para_float']:
        X_train = X_train.astype(float); y_train = y_train.astype(float)
        X_test = X_test.astype(float)
    est = cfg['criar'](XGB_TREE_METHOD)
    est.fit(X_train, y_train)
    pred = pd.DataFrame({'CODE': test['CODE'].to_numpy(), 'HARVESTED': test['HARVESTED'].astype(int).to_numpy(),
                         'PRED_ALVO': np.asarray(est.predict(X_test)).flatten()})
    return pred, len(train), list(X_train.columns)


def rodar_config(nome, base, preparar, info, modelo, sementes):
    preds, n_treino = [], None
    for s in sementes:
        np.random.seed(int(s))
        t0 = time.time()
        pred, n_treino, features = ajustar_cronologico(preparar(base), modelo)
        preds.append(info.merge(pred, on=['CODE', 'HARVESTED'], validate='1:1'))
        print(f'  {nome} {modelo} semente {s}: {time.time() - t0:.0f}s ({len(features)} features)', flush=True)
    media = preds[0].copy()  # mesma ordem: todas vêm do merge com info
    media['PRED_ALVO'] = np.mean([p['PRED_ALVO'] for p in preds], axis=0)
    media['PRED_YIELD'] = media['PRED_ALVO'] + media['TENDENCIA']
    return media.assign(config=nome, modelo=modelo, n_sementes=len(sementes)), n_treino


def info_teste(data):
    """Colunas de identificação e alvo das linhas de teste, com a tendência da configuração."""
    t = data[data['HARVESTED'].isin(ANOS_TESTE)]
    return pd.DataFrame({'CODE': t['CODE'], 'COUNTY': t['COUNTY'], 'STATE': t['STATE'],
                         'HARVESTED': t['HARVESTED'].astype(int), 'SOY_AREA': t['SOY_AREA'].astype(float),
                         'YIELD': t['YIELD'].astype(float), 'TENDENCIA': t['YIELD_TREND'].astype(float),
                         'ALVO': t['YIELD_TREND_CORRECTED'].astype(float)}).reset_index(drop=True)


# ----------------------------------------------------------------------------- métricas
def metricas(df):
    obs, prev = df['YIELD'] / 1000, df['PRED_YIELD'] / 1000
    rmse = np.sqrt(orig.mean_squared_error(obs, prev))
    return {'n_teste': len(df), 'R2': orig.r2_score(obs, prev), 'RMSE_t_ha': rmse,
            'rRMSE_pct': 100 * rmse / obs.mean(), 'MAE_t_ha': orig.mean_absolute_error(obs, prev),
            'R2_sem_tendencia': orig.r2_score(df['ALVO'], df['PRED_ALVO'])}


def tabela_metricas(pred, n_treino):
    chave = {'config': pred['config'].iat[0], 'modelo': pred['modelo'].iat[0], 'n_sementes': pred['n_sementes'].iat[0],
             'n_treino': n_treino}
    linhas = [{**chave, 'escopo': 'BRASIL', **metricas(pred)}]
    for estado, g in pred.groupby('STATE'):
        linhas.append({**chave, 'escopo': estado, **metricas(g)})
    return linhas


# ----------------------------------------------------------------------------- B0 e gráfico
def carregar_b0():
    """Previsões LOYO já calculadas na replicação, restritas a 2019–2020."""
    p = pd.read_csv(RESULTS / 'predicoes_original.csv')
    p = p[(p['meses'] == 'set-mar') & (((p['modelo'] == 'RF') & (p['tree_method'] == '-'))
                                       | ((p['modelo'] == 'XGB') & (p['tree_method'] == XGB_TREE_METHOD)))]
    n_total = p.groupby('modelo').size().iat[0]
    p = p[p['HARVESTED'].isin(ANOS_TESTE)]
    # LOYO: o modelo de cada ano de teste treina em todas as outras linhas
    n_treino = int(np.mean([n_total - (p[p['modelo'] == 'RF']['HARVESTED'] == a).sum() for a in ANOS_TESTE]))
    p = p.rename(columns={'YIELD_TREND': 'TENDENCIA', 'YIELD_TREND_CORRECTED': 'ALVO',
                          'PRED_TREND_CORRECTED': 'PRED_ALVO'}).assign(config='B0')
    return [g.reset_index(drop=True) for _, g in p.groupby('modelo')], n_treino


def grafico_tendencias(bruto, base_c2, coef, caminho):
    anos = np.arange(2001, 2021)
    csv = bruto.groupby('HARVESTED')['YIELD_TREND'].first() / 1000
    media = media_ponderada(base_c2) / 1000
    reta = np.polyval(coef, anos) / 1000
    treino = anos <= max(ANOS_TREINO)

    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    ax.axvspan(max(ANOS_TREINO) + 0.5, max(ANOS_TESTE) + 0.5, color=FAIXA, zorder=0, lw=0)

    ax.plot(csv.index, csv.values, color=LARANJA, lw=2, marker='o', ms=5, label='YIELD_TREND do CSV (original)')
    ax.plot(media.index[treino], media.values[treino], color=AZUL, lw=2, marker='o', ms=5,
            label='Média anual ponderada por área (amostra)')
    ax.plot(media.index[~treino], media.values[~treino], color=AZUL, lw=0, marker='o', ms=6, mfc='white', mew=2,
            label='Média ponderada 2019–2020 (não usada no ajuste)')
    ax.plot(anos[treino], reta[treino], color=VERDE_AGUA, lw=2, label='Reta ajustada em 2001–2018 (C3)')
    ax.plot(anos[max(ANOS_TREINO) - 2001:], reta[max(ANOS_TREINO) - 2001:], color=VERDE_AGUA, lw=2, ls='--',
            label='Extrapolação para 2019–2020')

    # rótulos diretos em 2020, afastados verticalmente para não se sobreporem
    rotulos = sorted([('CSV', csv.values[-1]), ('média', media.values[-1]), ('reta', reta[-1])], key=lambda r: r[1])
    pos = [rotulos[0][1]]
    for _, y in rotulos[1:]:
        pos.append(max(y, pos[-1] + 0.05))
    for (serie, y), yt in zip(rotulos, pos):
        ax.annotate(f'{serie} {y:.2f}', (2020, y), xytext=(2020.35, yt), va='center', fontsize=9, color=TINTA)
    ax.text(max(ANOS_TESTE) + 0.4, ax.get_ylim()[0], 'teste', color=TINTA_2, fontsize=9, ha='right', va='bottom')

    ax.text(0, 1.06, 'Tendência de rendimento: original × corrigida', transform=ax.transAxes, fontsize=13,
            color=TINTA, weight='bold')
    ax.text(0, 1.015, 'Rendimento de soja (t/ha), nacional por ano, 2001–2020', transform=ax.transAxes,
            fontsize=10, color=TINTA_2)
    ax.set_xticks(anos[::2])
    ax.set_xlim(2000.5, 2021.6)
    ax.grid(axis='y', color=GRADE, lw=0.8)
    ax.set_axisbelow(True)
    for lado in ['top', 'right', 'left']:
        ax.spines[lado].set_visible(False)
    ax.spines['bottom'].set_color(GRADE)
    ax.tick_params(colors=TINTA_2, length=0, labelsize=9)
    ax.legend(loc='upper left', frameon=False, fontsize=9, labelcolor=TINTA)
    fig.tight_layout()
    fig.savefig(caminho)
    plt.close(fig)
    return pd.DataFrame({'YIELD_TREND_csv': csv.values, 'media_ponderada': media.reindex(anos).values,
                         'reta_C3': reta}, index=anos).round(3)


# ----------------------------------------------------------------------------- execução
def main():
    RESULTS.mkdir(exist_ok=True)
    sementes = np.loadtxt(ROOT / 'random_states.txt').astype(np.int64)
    bruto = orig.selecionar_colunas(pd.read_csv(ROOT / 'Data_cast_Paper.csv'), MESES)

    remocoes = []
    base_c2 = limpar_c2(bruto, remocoes)
    coef = tendencia_linear(base_c2)
    base_c3 = aplicar_tendencia(base_c2, coef)
    base_c4 = adicionar_lag(base_c3, bruto, remocoes)
    pd.DataFrame(remocoes).to_csv(RESULTS / 'remocoes_corrigido.csv', index=False)

    tend = grafico_tendencias(bruto, base_c2, coef, RESULTS / 'tendencias.png')
    print(f'Reta C3 (2001–2018): rendimento = {coef[0]:.2f}·ano {coef[1]:+.1f} kg/ha  → '
          f'{coef[0] / 1000:.3f} t/ha por ano')
    print(tend.to_string())

    # (dados base, função de preparo por semente) de cada configuração cronológica
    configs = {
        'C1': (bruto, orig.preprocessar),  # dropna SOY_AREA + ffill transposto + embaralhamento + one-hot
        'C2': (base_c2, embaralhar_codificar),
        'C3': (base_c3, embaralhar_codificar),
        'C4': (base_c4, embaralhar_codificar),
    }
    b0_preds, b0_treino = carregar_b0()
    todas_pred, todas_met = [], []
    for p in b0_preds:
        todas_pred.append(p); todas_met += tabela_metricas(p, b0_treino)

    for nome, (base, preparar) in configs.items():
        info = info_teste(base.dropna(subset=['SOY_AREA']))
        for modelo, n in [('RF', N_SEEDS), ('XGB', N_SEEDS_XGB)]:
            pred, n_treino = rodar_config(nome, base, preparar, info, modelo, sementes[:n])
            todas_pred.append(pred); todas_met += tabela_metricas(pred, n_treino)

    pred = pd.concat(todas_pred, ignore_index=True)
    pred = pred[['config', 'modelo', 'n_sementes', 'CODE', 'COUNTY', 'STATE', 'HARVESTED', 'SOY_AREA', 'YIELD',
                 'TENDENCIA', 'ALVO', 'PRED_ALVO', 'PRED_YIELD']]
    pred.to_csv(RESULTS / 'predicoes_corrigido.csv', index=False)  # kg/ha
    met = pd.DataFrame(todas_met)
    met.to_csv(RESULTS / 'metricas_corrigido.csv', index=False)
    relatorio(met, pd.DataFrame(remocoes), coef)


def relatorio(met, remocoes, coef):
    pd.set_option('display.width', 220)
    print('\n=== Remoções de linhas ===')
    print(remocoes.fillna('').to_string(index=False))

    br = met[met['escopo'] == 'BRASIL'].copy()
    br['ordem'] = br['config'].map(CONFIGS.index)
    br = br.sort_values(['modelo', 'ordem'])
    br['dR2'] = br.groupby('modelo')['R2'].diff()
    cols = ['modelo', 'config', 'n_treino', 'n_teste', 'R2', 'dR2', 'RMSE_t_ha', 'rRMSE_pct', 'MAE_t_ha',
            'R2_sem_tendencia']
    print('\n=== Teste 2019–2020 (nível municipal); dR2 = variação em relação à configuração anterior ===')
    print(br[cols].round({'R2': 3, 'dR2': 3, 'RMSE_t_ha': 3, 'rRMSE_pct': 1, 'MAE_t_ha': 3,
                          'R2_sem_tendencia': 3}).fillna('').to_string(index=False))

    est = met[met['escopo'] != 'BRASIL'].copy()
    est['col'] = est['modelo'] + '|' + est['config']
    ordem = [f'{m}|{c}' for m in ['RF', 'XGB'] for c in CONFIGS]
    print('\n=== R² por estado (teste 2019–2020) ===')
    print(est.pivot(index='escopo', columns='col', values='R2')[ordem].round(3).to_string())

    n = br.set_index(['config', 'modelo'])
    print('\n=== O que mudou em cada configuração ===')
    frases = {
        'B0': 'protocolo original (LOYO 2001–2020); só as previsões de 2019 e 2020 entram nas métricas, '
              'mas os modelos de 2019 viram 2020 no treino e vice-versa.',
        'C1': 'treino só com 2001–2018 e um único modelo para 2019–2020; o modelo deixa de ver o futuro, '
              'mas ainda usa o ffill transposto e a YIELD_TREND do CSV.',
        'C2': 'ausentes preenchidos com o mesmo município no ano anterior; saem os 10 municípios sem índices de '
              f'vegetação ({int(n.loc[("C1", "RF"), "n_teste"] - n.loc[("C2", "RF"), "n_teste"])} linhas de teste a menos).',
        'C3': f'tendência própria: reta da média ponderada por área ajustada só em 2001–2018 '
              f'({coef[0]:+.1f} kg/ha por ano), extrapolada para 2019–2020; a YIELD_TREND do CSV é descartada.',
        'C4': 'nova feature com o rendimento do município na safra anterior; sai o ano de 2001 do treino '
              f'(n_treino {int(n.loc[("C3", "RF"), "n_treino"])} → {int(n.loc[("C4", "RF"), "n_treino"])}).',
    }
    for c in CONFIGS:
        deltas = ', '.join(f'{m} ΔR² {n.loc[(c, m), "dR2"]:+.3f}' for m in ['RF', 'XGB'] if c != 'B0')
        print(f'- {c}: {frases[c]}' + (f' [{deltas}]' if deltas else ''))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
