"""
Fase 4: modelo final e explicabilidade.

Base: XGBoost (tree_method exact), cenário G (modelo geral), C4b (YIELD da safra anterior menos a tendência
daquele ano), tendência (b) = reta na média anual ponderada por SOY_AREA ajustada em 2001…t−1, linhas de
2001 fora do treino, imputação do C2. Avaliação principal: janela expansiva 2011–2020; também teste fixo.

Parte A  regra de discrepantes (pré-registrada): em cada janela, por município, mediana e MAD do YIELD nos
         anos de treino; sai do TREINO a linha com |YIELD − mediana| > 4 × 1,4826 × MAD. Teste nunca filtrado.
         A regra só altera as linhas de treino do modelo (a reta de tendência não muda).
         Sensibilidade, fora da decisão: mesma regra sem remover nada em municípios com MAD = 0.
         Decisão: mantém a regra se o RMSE da janela expansiva não aumentar.
Parte B  40 combinações sorteadas com ParameterSampler (o sorteio do RandomizedSearchCV), avaliadas em
         validação temporal só com 2002–2010: dobra k treina em 2002…k−1 e valida em k (k = 2006…2010).
         As dobras são executadas manualmente porque tendência, C4b e regra de discrepantes são recalculados
         por dobra com os anos de treino daquela dobra. Métrica: RMSE médio das dobras (t/ha).
         Decisão: usa os hiperparâmetros ajustados se o RMSE da janela expansiva diminuir.
Parte C  SHAP (TreeExplainer) fora da amostra: modelo até t−1 explicando as previsões de t, 10 anos juntos.
Parte D  modelo final treinado em 2002–2020, salvo com joblib em tcc/models/.

Uso:  .venv/Scripts/python.exe tcc/05_modelo_final.py
"""
import importlib
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from matplotlib.colors import LinearSegmentedColormap
from sklearn.model_selection import ParameterSampler
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
m02 = importlib.import_module('02_protocolo_corrigido')
m03 = importlib.import_module('03_janela_expansiva')
m04 = importlib.import_module('04_zonas')
orig = m02.orig
plt = m02.plt

# ----------------------------------------------------------------------------- parâmetros
SEMENTE = 1  # primeira de random_states.txt; controla o embaralhamento e o sorteio da busca
PARAMS_ORIGINAIS = dict(n_estimators=70, max_depth=4, learning_rate=0.1, gamma=4.5, reg_alpha=3, reg_lambda=1.5,
                        subsample=1.0, colsample_bytree=1.0, min_child_weight=1)
# alvo em kg/ha: gamma, alpha e lambda precisam de faixas largas para ter efeito
ESPACO = {
    'max_depth': [2, 3, 4, 5, 6, 8],
    'n_estimators': [50, 70, 100, 150, 200, 300, 500],
    'learning_rate': [0.01, 0.02, 0.05, 0.1, 0.2],
    'subsample': [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    'colsample_bytree': [0.3, 0.5, 0.7, 0.85, 1.0],
    'min_child_weight': [1, 3, 5, 10, 20, 50],
    'reg_alpha': [0, 3, 10, 100, 1000],
    'reg_lambda': [0, 1.5, 10, 100, 1000],
    'gamma': [0, 4.5, 1e3, 1e4, 1e5, 1e6],
}
N_ITER = 40
ANOS_VALIDACAO_CV = list(range(2006, 2011))
AVALIACOES = m04.AVALIACOES  # 'fixo' e 'janela'
ANOS_FINAL = (list(range(2002, 2021)), list(range(2001, 2021)))  # treino e tendência do modelo da ferramenta
REGRAS = {'sem': None, 'MAD': False, 'MAD_sem_MAD0': True}  # valor = ignorar municípios com MAD = 0
CASOS_ALVO = {('L5040', 2005): 'Sete Lagoas 2005', ('L3686', 2007): 'Peabiru 2007',
              ('L3315', 2011): 'Nova Crixás 2011'}

RESULTS = orig.RESULTS
SHAP_DIR = RESULTS / 'shap'
MODELS = Path(__file__).resolve().parent / 'models'

GRUPOS = ['clima', 'índices de vegetação', 'ONI', 'safra anterior', 'localização', 'área']
MESES_ORDEM = [9, 10, 11, 12, 1, 2, 3]
NOME_MES = {9: 'set', 10: 'out', 11: 'nov', 12: 'dez', 1: 'jan', 2: 'fev', 3: 'mar'}
NOME_ESTADO = {'BAHIA': 'Bahia', 'GOIAS': 'Goiás', 'MATO_GROSSO': 'Mato Grosso',
               'MATO_GROSSO_DO_SUL': 'Mato Grosso do Sul', 'MINAS_GERAIS': 'Minas Gerais', 'PARANA': 'Paraná',
               'RIO_GRANDE_DO_SUL': 'Rio Grande do Sul'}
RAMPA_AZUL = ['#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b']


# ----------------------------------------------------------------------------- dados e ajuste
def carregar():
    bruto = orig.selecionar_colunas(pd.read_csv(orig.ROOT / 'Data_cast_Paper.csv'), m02.MESES)
    base_c2 = m02.limpar_c2(bruto, [])
    base_lag = m02.adicionar_lag(base_c2, bruto, [])  # sem 2001 (sem safra anterior)
    zona_de = base_lag.groupby('CODE')['CLIMATE_ZONE'].first().replace(m04.AGRUPAR_ZONAS)
    return base_c2, base_lag, zona_de


def mascara_discrepantes(train, ignorar_mad0):
    """True nas linhas de treino com |YIELD − mediana do município| > 4 × 1,4826 × MAD do município."""
    y = train['YIELD'].astype(float)
    med = y.groupby(train['CODE']).transform('median')
    dev = (y - med).abs()
    mad = dev.groupby(train['CODE']).transform('median')
    fora = dev > 4 * 1.4826 * mad
    if ignorar_mad0:
        fora &= mad > 0
    return fora, mad == 0


def codificar(data):
    np.random.seed(SEMENTE)
    return m02.embaralhar_codificar(data)


def ajustar(data, cod, anos_treino, anos_teste, params, regra):
    """Treina em anos_treino (filtrando discrepantes conforme a regra) e prevê anos_teste."""
    train = cod[cod['HARVESTED'].isin(anos_treino)]
    rem = {'n_treino_antes': len(train), 'removidas': 0, 'removidas_mad0': 0, 'alvos_removidos': ''}
    if REGRAS[regra] is not None:
        fora, mad0 = mascara_discrepantes(train, REGRAS[regra])
        chaves = set(zip(train.loc[fora, 'CODE'], train.loc[fora, 'HARVESTED'].astype(int)))
        rem.update(removidas=int(fora.sum()), removidas_mad0=int((fora & mad0).sum()),
                   alvos_removidos='; '.join(n for k, n in CASOS_ALVO.items() if k in chaves),
                   anos_removidos=train.loc[fora, 'HARVESTED'].astype(int).value_counts().to_dict())
        train = train[~fora]
    test = cod[cod['HARVESTED'].isin(anos_teste)]
    X_train = train.drop(columns=orig.NAO_FEATURES).astype(float)
    X_test = test.drop(columns=orig.NAO_FEATURES).astype(float)
    est = XGBRegressor(**params, tree_method='exact', random_state=0)
    est.fit(X_train, train['YIELD_TREND_CORRECTED'].astype(float))

    meta = data.loc[data['HARVESTED'].isin(anos_teste),
                    ['CODE', 'COUNTY', 'STATE', 'HARVESTED', 'SOY_AREA', 'YIELD', 'YIELD_TREND']]
    pred = pd.DataFrame({'CODE': test['CODE'].to_numpy(), 'HARVESTED': test['HARVESTED'].astype(int).to_numpy(),
                         'PRED_ALVO': est.predict(X_test)})
    pred = pred.merge(meta, on=['CODE', 'HARVESTED'], validate='1:1')  # mantém a ordem de X_test
    pred['PRED_YIELD'] = pred['PRED_ALVO'] + pred['YIELD_TREND']
    pred['ALVO'] = pred['YIELD'] - pred['YIELD_TREND']
    return pred, est, X_test, rem


def avaliar(base_lag, base_c2, zona_de, avaliacao, params, regra, guardar=False):
    preds, rems, guardados = [], [], []
    for anos_treino, anos_teste, anos_tend in AVALIACOES[avaliacao]:
        data = m04.preparar(base_lag, base_c2, anos_tend, com_c4b=True)
        pred, est, X_test, rem = ajustar(data, codificar(data), anos_treino, anos_teste, params, regra)
        preds.append(pred)
        rems.append({'avaliacao': avaliacao, 'regra': regra, 'ano_teste': anos_teste[0], **rem})
        if guardar:
            guardados.append((anos_teste[0], est, X_test, pred))
    pred = pd.concat(preds, ignore_index=True)
    pred['ZONA'] = pred['CODE'].map(zona_de)
    return pred, rems, guardados


def metricas(pred, chave):
    agr = m04.metricas_agregadas(pred)
    return {**chave, **m03.metricas(pred), 'R2_agr': agr['R2'], 'RMSE_agr_t_ha': agr['RMSE_t_ha'],
            'rRMSE_agr_pct': agr['rRMSE_pct']}


# ----------------------------------------------------------------------------- Parte A
def parte_a(base_lag, base_c2, zona_de):
    linhas, remocoes = [], []
    for regra in REGRAS:
        for avaliacao in AVALIACOES:
            t0 = time.time()
            pred, rems, _ = avaliar(base_lag, base_c2, zona_de, avaliacao, PARAMS_ORIGINAIS, regra)
            linhas.append(metricas(pred, {'parte': 'A', 'avaliacao': avaliacao, 'regra': regra,
                                          'hiperparametros': 'originais'}))
            remocoes += rems
            print(f'  A regra={regra} {avaliacao}: {time.time() - t0:.0f}s', flush=True)
    met = pd.DataFrame(linhas)
    rmse = met[met['avaliacao'] == 'janela'].set_index('regra')['RMSE_t_ha']
    usar = bool(rmse['MAD'] <= rmse['sem'])
    return met, pd.DataFrame(remocoes), 'MAD' if usar else 'sem'


# ----------------------------------------------------------------------------- Parte B
def parte_b(base_lag, base_c2, zona_de, regra):
    dobras = []
    for k in ANOS_VALIDACAO_CV:
        data = m04.preparar(base_lag[base_lag['HARVESTED'] <= k], base_c2, list(range(2001, k)), com_c4b=True)
        dobras.append((k, data, codificar(data)))

    def rmse_cv(params):
        rmses = []
        for k, data, cod in dobras:
            pred, _, _, _ = ajustar(data, cod, list(range(2002, k)), [k], params, regra)
            rmses.append(np.sqrt(np.mean(((pred['PRED_YIELD'] - pred['YIELD']) / 1000) ** 2)))
        return rmses

    busca = []
    candidatos = [('originais', PARAMS_ORIGINAIS)] + [
        (f'busca_{i:02d}', p) for i, p in enumerate(ParameterSampler(ESPACO, n_iter=N_ITER, random_state=SEMENTE))]
    for nome, params in candidatos:
        t0 = time.time()
        rmses = rmse_cv(params)
        busca.append({'candidato': nome, 'RMSE_cv_medio': np.mean(rmses), 'RMSE_cv_dp': np.std(rmses),
                      **{f'RMSE_{k}': r for k, r in zip(ANOS_VALIDACAO_CV, rmses)}, **params})
        print(f'  B {nome}: RMSE cv {np.mean(rmses):.4f} ({time.time() - t0:.0f}s)', flush=True)
    busca = pd.DataFrame(busca).sort_values('RMSE_cv_medio').reset_index(drop=True)
    melhor = busca[busca['candidato'] != 'originais'].iloc[0]
    params_aj = {k: (int(melhor[k]) if isinstance(PARAMS_ORIGINAIS[k], int) else float(melhor[k])) for k in ESPACO}

    linhas = []
    for avaliacao in AVALIACOES:
        pred, _, _ = avaliar(base_lag, base_c2, zona_de, avaliacao, params_aj, regra)
        linhas.append(metricas(pred, {'parte': 'B', 'avaliacao': avaliacao, 'regra': regra,
                                      'hiperparametros': 'ajustados'}))
    return busca, params_aj, pd.DataFrame(linhas)


# ----------------------------------------------------------------------------- Parte C
def grupo(f):
    if f.startswith('STATE_') or f.startswith('CLIMATE_ZONE_'):
        return 'localização'
    if f.startswith('YIELD_LAG1'):
        return 'safra anterior'
    if f == 'SOY_AREA':
        return 'área'
    var = f.rsplit('_', 1)[0]
    return 'ONI' if var == 'ONI' else 'índices de vegetação' if var in orig.VEG_INDICES else 'clima'


def mes_e_variavel(f):
    var, mes = f.rsplit('_', 1)
    return (var, int(mes)) if mes.isdigit() and int(mes) in NOME_MES else (None, None)


def importancia(valores, colunas_por_rotulo):
    """Média de |soma dos SHAP do conjunto| (SHAP é aditivo, então o conjunto é tratado como um atributo)."""
    return pd.Series({r: np.abs(valores[cols].sum(axis=1)).mean() if cols else 0.0
                      for r, cols in colunas_por_rotulo.items()})


def parte_c(guardados):
    SHAP_DIR.mkdir(parents=True, exist_ok=True)
    blocos, conferencia = [], []
    for ano, est, X_test, pred in guardados:
        exp = shap.TreeExplainer(est)(X_test)
        valores = pd.DataFrame(exp.values / 1000, columns=X_test.columns)  # t/ha
        base = np.broadcast_to(np.asarray(exp.base_values, dtype=float) / 1000, len(X_test))
        conferencia.append(np.abs(base + valores.sum(axis=1) - pred['PRED_ALVO'].to_numpy() / 1000).max())
        blocos.append((valores, X_test.reset_index(drop=True), pred.reset_index(drop=True).assign(BASE_SHAP=base)))
    valores = pd.concat([b[0] for b in blocos], ignore_index=True)
    X = pd.concat([b[1] for b in blocos], ignore_index=True)
    meta = pd.concat([b[2] for b in blocos], ignore_index=True)
    feats = list(valores.columns)
    print(f'  C: {len(valores)} previsões explicadas; erro máximo de aditividade {max(conferencia):.2e} t/ha')

    glob = valores.abs().mean().sort_values(ascending=False).rename('media_abs_shap_t_ha')
    por_grupo_cols = {g: [f for f in feats if grupo(f) == g] for g in GRUPOS}
    g_geral = importancia(valores, por_grupo_cols).rename('media_abs_shap_t_ha')
    por_mes = importancia(valores, {NOME_MES[m]: [f for f in feats if mes_e_variavel(f)[1] == m]
                                    for m in MESES_ORDEM})
    variaveis = [v for v in orig.SERIES_FEATURES]
    por_var = importancia(valores, {v: [f for f in feats if mes_e_variavel(f)[0] == v] for v in variaveis})
    por_var = por_var.sort_values(ascending=False)

    linhas = []
    for estado, idx in [('TODOS', meta.index)] + list(meta.groupby('STATE').groups.items()):
        v = valores.loc[idx]
        for g, cols in por_grupo_cols.items():
            soma = v[cols].sum(axis=1) if cols else pd.Series(0.0, index=v.index)
            linhas.append({'estado': estado, 'grupo': g, 'n': len(v), 'media_abs_shap_t_ha': soma.abs().mean(),
                           'media_shap_t_ha': soma.mean(), 'n_features': len(cols)})
    g_estado = pd.DataFrame(linhas)

    glob.head(20).to_frame().assign(grupo=lambda d: d.index.map(grupo)).to_csv(SHAP_DIR / 'top20_atributos.csv')
    g_geral.to_frame().to_csv(SHAP_DIR / 'importancia_grupos.csv')
    pd.concat({'mes': por_mes, 'variavel': por_var}).rename('media_abs_shap_t_ha').to_csv(
        SHAP_DIR / 'importancia_mes_variavel.csv')
    g_estado.to_csv(SHAP_DIR / 'shap_grupo_estado.csv', index=False)

    graf_barras(glob.head(20)[::-1], 'Importância global: 20 atributos principais',
                'média de |SHAP| (t/ha), previsões fora da amostra 2011–2020', SHAP_DIR / '1_top20.png', (8, 7))
    graf_barras(g_geral.sort_values(), 'Importância por grupo de atributos',
                'média de |SHAP somado no grupo| (t/ha); "área" não é feature do modelo',
                SHAP_DIR / '2_grupos.png', (8, 4))
    graf_mes_variavel(por_mes, por_var, SHAP_DIR / '3_mes_variavel.png')
    graf_estado(g_estado, SHAP_DIR / '4_grupos_por_estado.png')
    exp_todos = shap.Explanation(values=valores.to_numpy(), base_values=meta['BASE_SHAP'].to_numpy(),
                                 data=X.to_numpy(), feature_names=feats)
    plt.figure()
    shap.plots.beeswarm(exp_todos, max_display=21, show=False)
    plt.gcf().suptitle('SHAP (t/ha) das 20 principais, fora da amostra 2011–2020', x=0.01, ha='left', fontsize=12)
    plt.gcf().savefig(SHAP_DIR / '5_beeswarm.png', dpi=150, bbox_inches='tight')
    plt.close('all')
    casos = waterfalls(exp_todos, meta)
    return glob, g_geral, g_estado, por_mes, por_var, casos


def estilo(ax):
    ax.grid(axis='x', color=m02.GRADE, lw=0.8)
    ax.set_axisbelow(True)
    for lado in ['top', 'right', 'bottom']:
        ax.spines[lado].set_visible(False)
    ax.spines['left'].set_color(m02.GRADE)
    ax.tick_params(colors=m02.TINTA_2, length=0, labelsize=9)


def graf_barras(serie, titulo, subtitulo, caminho, tamanho, ax=None):
    proprio = ax is None
    if proprio:
        fig, ax = plt.subplots(figsize=tamanho, dpi=150)
    ax.barh(serie.index.astype(str), serie.values, color=m02.AZUL, height=0.7)
    for y, v in enumerate(serie.values):
        ax.text(v, y, f' {v:.3f}', va='center', fontsize=8, color=m02.TINTA)
    ax.set_xlim(0, serie.max() * 1.15 if serie.max() > 0 else 1)
    estilo(ax)
    ax.set_title(titulo, loc='left', fontsize=12 if proprio else 11, color=m02.TINTA, weight='bold')
    if proprio:
        ax.text(0, 1.01, subtitulo, transform=ax.transAxes, fontsize=9, color=m02.TINTA_2)
        ax.figure.tight_layout()
        ax.figure.savefig(caminho)
        plt.close(ax.figure)


def graf_mes_variavel(por_mes, por_var, caminho):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5), dpi=150)
    graf_barras(por_mes[::-1], 'Por mês (todas as variáveis do mês)', '', None, None, ax=a1)
    graf_barras(por_var.sort_values(), 'Por variável (todos os meses)', '', None, None, ax=a2)
    fig.suptitle('Importância agregada, média de |SHAP somado| (t/ha)', x=0.01, ha='left', fontsize=12,
                 color=m02.TINTA, weight='bold')
    fig.tight_layout()
    fig.savefig(caminho)
    plt.close(fig)


def graf_estado(g_estado, caminho):
    tab = g_estado[(g_estado['estado'] != 'TODOS') & (g_estado['grupo'] != 'área')].pivot(
        index='estado', columns='grupo', values='media_abs_shap_t_ha')[[g for g in GRUPOS if g != 'área']]
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    im = ax.imshow(tab.to_numpy(), cmap=LinearSegmentedColormap.from_list('azul', RAMPA_AZUL), aspect='auto')
    limiar = tab.to_numpy().max() * 0.55
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            v = tab.iat[i, j]
            ax.text(j, i, f'{v:.3f}', ha='center', va='center', fontsize=9, color='white' if v > limiar else m02.TINTA)
    ax.set_xticks(range(tab.shape[1]), tab.columns)
    ax.set_yticks(range(tab.shape[0]), [NOME_ESTADO.get(e, e) for e in tab.index])
    ax.tick_params(colors=m02.TINTA_2, length=0, labelsize=9)
    for lado in ax.spines.values():
        lado.set_visible(False)
    fig.colorbar(im, ax=ax, label='média de |SHAP do grupo| (t/ha)', shrink=0.8)
    ax.set_title('Importância por grupo, separada por estado', loc='left', fontsize=12, color=m02.TINTA,
                 weight='bold')
    fig.tight_layout()
    fig.savefig(caminho)
    plt.close(fig)


def waterfalls(exp_todos, meta):
    """RS 2012, RS 2020 e PR no ano mais próximo da tendência estadual; sempre o município de maior área."""
    pr = meta[meta['STATE'] == 'PARANA']
    desvio_pr = (pr['ALVO'] * pr['SOY_AREA']).groupby(pr['HARVESTED']).sum() / pr.groupby('HARVESTED')['SOY_AREA'].sum()
    ano_normal_pr = int(desvio_pr.abs().idxmin())
    escolhas = [('RIO_GRANDE_DO_SUL', 2012, 'seca'), ('RIO_GRANDE_DO_SUL', 2020, 'seca'),
                ('PARANA', ano_normal_pr, 'ano normal')]
    casos = []
    for i, (estado, ano, rotulo) in enumerate(escolhas, start=1):
        sel = meta[(meta['STATE'] == estado) & (meta['HARVESTED'] == ano)]
        idx = sel['SOY_AREA'].idxmax()
        r = meta.loc[idx]
        plt.figure()
        shap.plots.waterfall(exp_todos[idx], max_display=12, show=False)
        sigla = {'PARANA': 'PR', 'RIO_GRANDE_DO_SUL': 'RS'}[estado]
        titulo = (f'{r["COUNTY"].replace("_", " ").title()} ({sigla}), {ano}, '
                  f'{rotulo}: observado {r["YIELD"] / 1000:.2f}, previsto {r["PRED_YIELD"] / 1000:.2f}, '
                  f'tendência {r["YIELD_TREND"] / 1000:.2f} t/ha')
        plt.gcf().suptitle(titulo + '\nSHAP em t/ha sobre o desvio da tendência', x=0.01, ha='left', fontsize=10)
        plt.gcf().savefig(SHAP_DIR / f'6_waterfall_{i}_{estado.lower()}_{ano}.png', dpi=150, bbox_inches='tight')
        plt.close('all')
        casos.append({'caso': i, 'rotulo': rotulo, 'municipio': r['COUNTY'], 'estado': estado, 'ano': ano,
                      'area_ha': r['SOY_AREA'], 'observado_t_ha': r['YIELD'] / 1000,
                      'previsto_t_ha': r['PRED_YIELD'] / 1000, 'tendencia_t_ha': r['YIELD_TREND'] / 1000,
                      'top3': ', '.join(f'{f} {v:+.2f}' for f, v in sorted(
                          zip(exp_todos.feature_names, exp_todos.values[idx]), key=lambda t: -abs(t[1]))[:3])})
    return pd.DataFrame(casos), ano_normal_pr, desvio_pr


# ----------------------------------------------------------------------------- Parte D
def parte_d(base_lag, base_c2, params, regra):
    anos_treino, anos_tend = ANOS_FINAL
    coef = m03.reta(base_c2, anos_tend)
    data = m04.preparar(base_lag, base_c2, anos_tend, com_c4b=True)
    cod = codificar(data)
    _, est, X_test, rem = ajustar(data, cod, anos_treino, [max(anos_treino)], params, regra)
    features = list(X_test.columns)
    MODELS.mkdir(exist_ok=True)
    pacote = {
        'modelo': est,
        'features': features,
        'tendencia': {'inclinacao_kg_ha_por_ano': float(coef[0]), 'intercepto_kg_ha': float(coef[1]),
                      'anos_ajuste': anos_tend, 'unidade': 'kg/ha',
                      'formula': 'tendencia(ano) = inclinacao * ano + intercepto (média nacional ponderada por área)'},
        'alvo': 'YIELD − tendencia(ano); previsão final = saída do modelo + tendencia(ano)',
        'c4b': 'YIELD_LAG1_SEM_TENDENCIA = YIELD do município na safra anterior − tendencia(ano − 1)',
        'hiperparametros': {**params, 'tree_method': 'exact', 'random_state': 0},
        'regra_discrepantes': regra,
        'linhas_treino': rem['n_treino_antes'] - rem['removidas'],
        'anos_treino': anos_treino,
        'meses': m02.MESES,
    }
    joblib.dump(pacote, MODELS / 'xgb_final.joblib')
    (MODELS / 'xgb_final.json').write_text(json.dumps({k: v for k, v in pacote.items() if k != 'modelo'},
                                                      ensure_ascii=False, indent=2), encoding='utf-8')
    return pacote


# ----------------------------------------------------------------------------- execução
def main():
    RESULTS.mkdir(exist_ok=True)
    base_c2, base_lag, zona_de = carregar()

    met_a, remocoes, regra = parte_a(base_lag, base_c2, zona_de)
    remocoes.to_csv(RESULTS / 'remocoes_discrepantes.csv', index=False)

    busca, params_aj, met_b = parte_b(base_lag, base_c2, zona_de, regra)
    busca.to_csv(RESULTS / 'busca_hiperparametros.csv', index=False)
    met = pd.concat([met_a, met_b], ignore_index=True)
    met.to_csv(RESULTS / 'metricas_modelo_final.csv', index=False)

    ref = met_a[(met_a['regra'] == regra) & (met_a['avaliacao'] == 'janela')]['RMSE_t_ha'].iat[0]
    aj = met_b[met_b['avaliacao'] == 'janela']['RMSE_t_ha'].iat[0]
    params = params_aj if aj < ref else PARAMS_ORIGINAIS
    nome_params = 'ajustados' if aj < ref else 'originais'

    _, _, guardados = avaliar(base_lag, base_c2, zona_de, 'janela', params, regra, guardar=True)
    shap_res = parte_c(guardados)
    pacote = parte_d(base_lag, base_c2, params, regra)
    relatorio(met, remocoes, regra, busca, params_aj, nome_params, shap_res, pacote)


def relatorio(met, remocoes, regra, busca, params_aj, nome_params, shap_res, pacote):
    pd.set_option('display.width', 230)
    cols = ['parte', 'avaliacao', 'regra', 'hiperparametros', 'n_teste', 'R2', 'RMSE_t_ha', 'rRMSE_pct', 'MAE_t_ha',
            'vies_t_ha', 'R2_agr', 'RMSE_agr_t_ha', 'rRMSE_agr_pct']
    print('\n=== Parte A e B: métricas (municipal; agr = zona × ano ponderado por área) ===')
    print(met[cols].sort_values(['avaliacao', 'parte', 'regra']).round(3).to_string(index=False))

    print('\n=== Parte A: linhas removidas do treino por janela ===')
    r = remocoes[(remocoes['regra'] != 'sem')]
    print(r[['avaliacao', 'regra', 'ano_teste', 'n_treino_antes', 'removidas', 'removidas_mad0', 'alvos_removidos']]
          .to_string(index=False))
    print(f'Regra mantida no modelo final: {regra}')

    print('\n=== Parte B: 5 melhores candidatos da busca + originais (RMSE médio das dobras 2006–2010, t/ha) ===')
    top = pd.concat([busca[busca['candidato'] != 'originais'].head(5), busca[busca['candidato'] == 'originais']])
    print(top[['candidato', 'RMSE_cv_medio', 'RMSE_cv_dp'] + list(ESPACO)].round(4).to_string(index=False))
    print(f'Hiperparâmetros escolhidos na busca: {params_aj}')
    print(f'Hiperparâmetros usados no modelo final: {nome_params}')

    glob, g_geral, g_estado, por_mes, por_var, (casos, ano_pr, desvio_pr) = shap_res
    print('\n=== Parte C: importância por grupo (média de |SHAP somado no grupo|, t/ha) ===')
    print(g_geral.sort_values(ascending=False).round(4).to_string())
    print('\n=== Parte C: importância por grupo e estado (t/ha) ===')
    print(g_estado[g_estado['grupo'] != 'área'].pivot(index='estado', columns='grupo', values='media_abs_shap_t_ha')
          .round(4).to_string())
    print('\n=== Parte C: 10 atributos principais (média de |SHAP|, t/ha) ===')
    print(glob.head(10).to_frame().assign(grupo=lambda d: d.index.map(grupo)).round(4).to_string())
    print('\n=== Parte C: por mês e por variável ===')
    print(por_mes.round(4).to_string()); print(por_var.round(4).to_string())
    print(f'\nPR: desvio médio ponderado da tendência por ano (t/ha): {(desvio_pr / 1000).round(3).to_dict()}; '
          f'ano normal escolhido: {ano_pr}')
    print('\n=== Parte C: casos locais ===')
    print(casos.round(3).to_string(index=False))

    print('\n=== Parte D: modelo salvo em tcc/models/xgb_final.joblib (+ xgb_final.json) ===')
    print(json.dumps({k: pacote[k] for k in ['tendencia', 'hiperparametros', 'regra_discrepantes', 'linhas_treino']},
                     ensure_ascii=False, indent=1))
    print(f'{len(pacote["features"])} features')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
