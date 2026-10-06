"""
Material para o artigo.

1. Refaz as Partes C (SHAP) e D (modelo da ferramenta) do 05_modelo_final.py com a configuração final por
   parcimônia: XGBoost exact, cenário G, C4b, tendência (b), hiperparâmetros ORIGINAIS, SEM regra de
   discrepantes. Sobrescreve tcc/results/shap/ e tcc/models/; os CSVs das alternativas não são tocados.
2. Monta tcc/results/resumo_resultados.md com todas as fases. Métricas que as fases anteriores não
   salvaram (viés e R² agregado da fase 1; R² agregado da fase 3) são calculadas a partir das previsões;
   as previsões da fase 3 (não salvas) são refeitas com os mesmos ajustes determinísticos.
3. Exporta as figuras do artigo em PDF (sem título, rótulos em português, 16,8 cm = 0,8 × largura A4).

Uso:  .venv/Scripts/python.exe tcc/06_artigo.py
"""
import importlib
import re
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import shap
from matplotlib.text import Text
from matplotlib.ticker import FixedLocator, FuncFormatter, ScalarFormatter
from shap.plots._labels import labels as SHAP_LABELS

sys.path.insert(0, str(Path(__file__).resolve().parent))
m02 = importlib.import_module('02_protocolo_corrigido')
m03 = importlib.import_module('03_janela_expansiva')
m04 = importlib.import_module('04_zonas')
m05 = importlib.import_module('05_modelo_final')
orig = m02.orig
plt = m02.plt

RESULTS = orig.RESULTS
FIGS = RESULTS / 'figuras_artigo'
PARAMS_FINAIS, REGRA_FINAL = m05.PARAMS_ORIGINAIS, 'sem'
LARGURA_POL = 0.8 * 21 / 2.54  # 16,8 cm
FONTE = 9

matplotlib.rcParams.update({'pdf.fonttype': 42, 'font.size': FONTE, 'axes.labelsize': FONTE,
                            'xtick.labelsize': FONTE - 1, 'ytick.labelsize': FONTE - 1, 'legend.fontsize': FONTE - 1})
SHAP_LABELS.update({'VALUE': 'Valor SHAP (t/ha)', 'FEATURE_VALUE_LOW': 'Baixo', 'FEATURE_VALUE_HIGH': 'Alto'})

NOME_VAR = {'MEAN_SRAD': 'Radiação solar', 'MEAN_TMIN': 'Temp. mínima', 'MEAN_TMAX': 'Temp. máxima',
            'HOT_DAYS': 'Dias quentes', 'ACC_RAINFALL': 'Precipitação acumulada', 'LOWRAIN_DAYS': 'Dias secos',
            'MEAN_NDVI': 'NDVI', 'MEAN_EVI': 'EVI', 'MEAN_CVI': 'CVI', 'MEAN_GLI': 'GLI', 'SPI1': 'SPI-1',
            'SPI3': 'SPI-3', 'STI1': 'STI-1', 'EXC': 'Excedente hídrico', 'DEF': 'Déficit hídrico',
            'ETP': 'Evapotranspiração potencial', 'ONI': 'ONI'}
NOME_GRUPO = {'clima': 'Clima', 'índices de vegetação': 'Índices de vegetação', 'safra anterior': 'Safra anterior',
              'localização': 'Localização', 'ONI': 'ONI', 'área': 'Área'}
NOME_MUNICIPIO = {'TUPANCIRETA': 'Tupanciretã'}  # o CSV original não tem acentos
CORES_GRUPO = {'Clima': '#2a78d6', 'Índices de vegetação': '#eb6834', 'Safra anterior': '#1baf7a',
               'Localização': '#eda100', 'ONI': '#e87ba4'}  # slots 1–5 da paleta categórica, ordem fixa


def rotulo(f):
    if f.startswith('YIELD_LAG1'):
        return 'Rendimento da safra anterior (sem tendência)'
    if f.startswith('STATE_'):
        return 'Estado: ' + m05.NOME_ESTADO[f[len('STATE_'):]]
    if f.startswith('CLIMATE_ZONE_'):
        return 'Zona climática ' + f[len('CLIMATE_ZONE_'):]
    var, mes = f.rsplit('_', 1)
    return f'{NOME_VAR[var]} ({m05.NOME_MES[int(mes)]})'


def milhar(v, casas=0):
    return f'{v:,.{casas}f}'.replace(',', '#').replace('.', ',').replace('#', '.').replace('-', '−')


def num(v, casas=3):
    return '' if pd.isna(v) else f'{v:.{casas}f}'.replace('.', ',').replace('-', '−')


# ----------------------------------------------------------------------------- 1. Partes C e D
def refazer_c_d(base_c2, base_lag, zona_de):
    pred, _, guardados = m05.avaliar(base_lag, base_c2, zona_de, 'janela', PARAMS_FINAIS, REGRA_FINAL, guardar=True)
    shap_res = m05.parte_c(guardados)  # sobrescreve tcc/results/shap/ (PNGs e CSVs)
    pacote = m05.parte_d(base_lag, base_c2, PARAMS_FINAIS, REGRA_FINAL)  # sobrescreve tcc/models/

    valores, X, meta = [], [], []
    for _, est, X_test, p in guardados:
        exp = shap.TreeExplainer(est)(X_test)
        valores.append(pd.DataFrame(exp.values / 1000, columns=X_test.columns))
        X.append(X_test.reset_index(drop=True))
        meta.append(p.reset_index(drop=True).assign(
            BASE_SHAP=np.broadcast_to(np.asarray(exp.base_values, dtype=float) / 1000, len(X_test))))
    return shap_res, pacote, pd.concat(valores, ignore_index=True), pd.concat(X, ignore_index=True), \
        pd.concat(meta, ignore_index=True)


# ----------------------------------------------------------------------------- 2. resumo consolidado
def linha(fase, config, modelo, avaliacao, pred, zona_de):
    pred = pred.assign(ZONA=pred['CODE'].map(zona_de))
    m, a = m03.metricas(pred), m04.metricas_agregadas(pred)
    return {'fase': fase, 'configuracao': config, 'modelo': modelo, 'avaliacao': avaliacao, 'R2': m['R2'],
            'RMSE': m['RMSE_t_ha'], 'rRMSE': m['rRMSE_pct'], 'MAE': m['MAE_t_ha'], 'vies': m['vies_t_ha'],
            'R2_agr': a['R2']}


def fase1(zona_de):
    p = pd.read_csv(RESULTS / 'predicoes_original.csv').rename(
        columns={'YIELD_TREND_CORRECTED': 'ALVO', 'PRED_TREND_CORRECTED': 'PRED_ALVO'})
    linhas = []
    for (modelo, tm, meses), g in p.groupby(['modelo', 'tree_method', 'meses'], sort=False):
        nome = ('Original, média de 5 sementes' if modelo == 'RF' else f'Original, tree_method {tm}') + f', {meses.replace("-", "–")}'
        linhas.append(linha('1 Replicação', nome, modelo, 'LOYO 20 anos', g, zona_de))
    return linhas


def fase2(zona_de):
    p = pd.read_csv(RESULTS / 'predicoes_corrigido.csv')
    nomes = {'B0': 'B0 original (LOYO), métricas em 2019–2020', 'C1': 'C1 divisão cronológica',
             'C2': 'C2 + imputação pelo ano anterior', 'C3': 'C3 + tendência ajustada só no treino',
             'C4': 'C4 + safra anterior bruta'}
    return [linha('2 Correções', nomes[c], modelo, 'fixo 2019–2020', p[(p['config'] == c) & (p['modelo'] == modelo)],
                  zona_de) for c in nomes for modelo in ['RF', 'XGB']]


def fase3(base_c2, bruto, zona_de):
    """Refaz os ajustes do 03_janela_expansiva.py (determinísticos) para obter o R² agregado."""
    semente = int(np.loadtxt(orig.ROOT / 'random_states.txt')[0])
    linhas, conferencia = [], []
    salvas = pd.read_csv(RESULTS / 'metricas_janela.csv')
    for tend, nome in [('a', 'Janela, tendência (a) do CSV'), ('b', 'Janela, tendência (b) reta no treino')]:
        for modelo in m03.MODELOS:
            preds = []
            for t in m03.ANOS_TESTE_A:
                anos_treino = list(range(2001, t))
                data = base_c2 if tend == 'a' else m02.aplicar_tendencia(base_c2, m03.reta(base_c2, anos_treino))
                preds.append(m03.ajustar(data, modelo, anos_treino, [t], semente)[0])
            linhas.append(linha('3a Robustez', nome, modelo, 'janela 2011–2020', pd.concat(preds), zona_de))
            ref = salvas[(salvas['tipo'] != 'anual') & (salvas['modelo'] == modelo) & (salvas['tendencia'] == tend)]
            conferencia.append(abs(linhas[-1]['R2'] - ref['R2'].iat[0]))
            print(f'  fase 3 janela ({tend}) {modelo} refeita', flush=True)

    coef = m03.reta(base_c2, m03.ANOS_TREINO_B)
    base_c3 = m02.aplicar_tendencia(base_c2, coef)
    base_lag = m02.adicionar_lag(base_c3, bruto, [])
    base_c4b = base_lag.assign(YIELD_LAG1=base_lag['YIELD_LAG1'] - np.polyval(coef, base_lag['HARVESTED'] - 1.0)) \
        .rename(columns={'YIELD_LAG1': 'YIELD_LAG1_SEM_TENDENCIA'})
    sem_2001 = m03.ANOS_TREINO_B[1:]
    configs = [('C3 (1 semente)', base_c3, m03.ANOS_TREINO_B), ('C3b sem a safra de 2001 no treino', base_c3, sem_2001),
               ('C4a C3b + safra anterior bruta', base_lag, sem_2001),
               ('C4b C3b + safra anterior sem tendência', base_c4b, sem_2001)]
    salvas = pd.read_csv(RESULTS / 'metricas_c4.csv')
    for nome, data, anos_treino in configs:
        for modelo in m03.MODELOS:
            pred = m03.ajustar(data, modelo, anos_treino, m03.ANOS_TESTE_B, semente)[0]
            linhas.append(linha('3a Robustez', nome, modelo, 'fixo 2019–2020', pred, zona_de))
            ref = salvas[(salvas['escopo'] == 'BRASIL') & (salvas['modelo'] == modelo) &
                         (salvas['config'] == nome.split(' ')[0])]
            conferencia.append(abs(linhas[-1]['R2'] - ref['R2'].iat[0]))
    print(f'  fase 3: diferença máxima de R² em relação aos CSVs salvos: {max(conferencia):.2e}', flush=True)
    return linhas


def fase_zonas():
    met = pd.read_csv(RESULTS / 'metricas_zonas.csv')
    linhas = []
    for (av, modelo, c4b, cen), g in met.groupby(['avaliacao', 'modelo', 'c4b', 'cenario'], sort=False):
        mun = g[g['nivel'] == 'municipal'].iloc[0]
        agr = g[g['nivel'] == 'agregado_zona_ano'].iloc[0]
        nome = f'{"G modelo geral" if cen == "G" else "Z um modelo por zona"}, {c4b} C4b'
        linhas.append({'fase': '3b Zonas', 'configuracao': nome, 'modelo': modelo,
                       'avaliacao': 'fixo 2019–2020' if av == 'fixo' else 'janela 2011–2020',
                       'R2': mun['R2'], 'RMSE': mun['RMSE_t_ha'], 'rRMSE': mun['rRMSE_pct'], 'MAE': mun['MAE_t_ha'],
                       'vies': mun['vies_t_ha'], 'R2_agr': agr['R2']})
    return linhas


def fase4():
    met = pd.read_csv(RESULTS / 'metricas_modelo_final.csv')
    nomes = {('sem', 'originais'): '**FINAL: originais, sem regra de discrepantes**',
             ('MAD', 'originais'): 'originais + regra MAD (pré-registrada)',
             ('MAD_sem_MAD0', 'originais'): 'originais + regra MAD sem municípios com MAD = 0 (sensibilidade)',
             ('MAD', 'ajustados'): 'ajustados (busca 2002–2010) + regra MAD'}
    linhas = []
    for _, r in met.iterrows():
        linhas.append({'fase': '4 Modelo final', 'configuracao': nomes[(r['regra'], r['hiperparametros'])],
                       'modelo': 'XGB', 'avaliacao': 'fixo 2019–2020' if r['avaliacao'] == 'fixo' else 'janela 2011–2020',
                       'R2': r['R2'], 'RMSE': r['RMSE_t_ha'], 'rRMSE': r['rRMSE_pct'], 'MAE': r['MAE_t_ha'],
                       'vies': r['vies_t_ha'], 'R2_agr': r['R2_agr']})
    final = [l for l in linhas if l['configuracao'].startswith('**')]
    return final + [l for l in linhas if not l['configuracao'].startswith('**')]


def tabela_md(df, colunas, cabecalho, formatos):
    linhas = ['| ' + ' | '.join(cabecalho) + ' |', '|' + '|'.join(['---'] * len(colunas)) + '|']
    for _, r in df.iterrows():
        linhas.append('| ' + ' | '.join(formatos.get(c, str)(r[c]) for c in colunas) + ' |')
    return '\n'.join(linhas)


def escrever_resumo(consolidado, shap_res, pacote, extras):
    glob, g_geral, g_estado, por_mes, por_var, (casos, ano_pr, _) = shap_res
    fmt = {'R2': num, 'RMSE': num, 'rRMSE': lambda v: num(v, 1), 'MAE': num, 'vies': lambda v: num(v, 3),
           'R2_agr': num}
    t1 = tabela_md(consolidado, ['fase', 'configuracao', 'modelo', 'avaliacao', 'R2', 'RMSE', 'rRMSE', 'MAE', 'vies',
                                 'R2_agr'],
                   ['Fase', 'Configuração', 'Modelo', 'Avaliação', 'R²', 'RMSE (t/ha)', 'rRMSE (%)', 'MAE (t/ha)',
                    'Viés (t/ha)', 'R² agregado'], fmt)

    gg = g_geral.drop('área').sort_values(ascending=False)
    t2 = tabela_md(pd.DataFrame({'g': [NOME_GRUPO[g] for g in gg.index], 'v': gg.values,
                                 'p': 100 * gg.values / gg.sum()}), ['g', 'v', 'p'],
                   ['Grupo', 'Média de \\|SHAP do grupo\\| (t/ha)', 'Participação (%)'],
                   {'v': num, 'p': lambda v: num(v, 1)})

    est = g_estado[g_estado['grupo'] != 'área'].pivot(index='estado', columns='grupo', values='media_abs_shap_t_ha')
    est = est[[g for g in gg.index]].reset_index()
    est['estado'] = est['estado'].map(lambda e: 'Todos' if e == 'TODOS' else m05.NOME_ESTADO[e])
    t3 = tabela_md(est, ['estado'] + list(gg.index), ['Estado'] + [NOME_GRUPO[g] for g in gg.index],
                   {g: num for g in gg.index})

    top = glob.head(10)
    t4 = tabela_md(pd.DataFrame({'i': range(1, 11), 'f': [rotulo(f) for f in top.index], 'c': top.index,
                                 'g': [NOME_GRUPO[m05.grupo(f)] for f in top.index], 'v': top.values}),
                   ['i', 'f', 'c', 'g', 'v'], ['#', 'Atributo', 'Coluna', 'Grupo', 'Média de \\|SHAP\\| (t/ha)'],
                   {'i': str, 'v': num})

    t5 = tabela_md(pd.DataFrame({'m': [m.capitalize() for m in por_mes.index], 'v': por_mes.values}), ['m', 'v'],
                   ['Mês', 'Média de \\|SHAP somado no mês\\| (t/ha)'], {'v': num})

    c = casos.copy()
    c['mun'] = c['municipio'].map(lambda m: NOME_MUNICIPIO.get(m, m.replace('_', ' ').title())) + ' (' + c['estado'].map(
        {'RIO_GRANDE_DO_SUL': 'RS', 'PARANA': 'PR'}) + ')'
    c['top'] = c['top3'].map(lambda s: '; '.join(
        f'{rotulo(p.rsplit(" ", 1)[0])} {num(float(p.rsplit(" ", 1)[1]), 2)}' for p in s.split(', ')))
    t6 = tabela_md(c, ['mun', 'ano', 'rotulo', 'area_ha', 'observado_t_ha', 'previsto_t_ha', 'tendencia_t_ha', 'top'],
                   ['Município', 'Safra', 'Situação', 'Área (ha)', 'Observado (t/ha)', 'Previsto (t/ha)',
                    'Tendência (t/ha)', 'Três maiores contribuições SHAP (t/ha)'],
                   {'ano': str, 'area_ha': milhar, 'observado_t_ha': lambda v: num(v, 2),
                    'previsto_t_ha': lambda v: num(v, 2), 'tendencia_t_ha': lambda v: num(v, 2)})

    tend = pacote['tendencia']
    n_shap = int(g_estado.loc[g_estado['estado'] == 'TODOS', 'n'].iat[0])
    texto = f"""# Resumo dos resultados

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
- {extras}

## Tabela consolidada

{t1}

## Modelo final

XGBoost (tree_method exact, hiperparâmetros originais: n_estimators 70, max_depth 4, learning_rate 0,1, gamma 4,5,
reg_alpha 3, reg_lambda 1,5), modelo geral, tendência (b), C4b, imputação pelo mesmo município no ano anterior, sem
regra de discrepantes. Escolhido por parcimônia: a regra MAD e os hiperparâmetros ajustados empataram na janela
expansiva (diferenças de RMSE de 0,0003 e 0,0014 t/ha) e pioraram o teste fixo e o R² agregado.

Modelo da ferramenta (`tcc/models/xgb_final.joblib`): treinado em 2002–2020 ({pacote['linhas_treino']} linhas,
{len(pacote['features'])} atributos); tendência = {num(tend['inclinacao_kg_ha_por_ano'], 2)} × ano {milhar(tend['intercepto_kg_ha'], 1)} kg/ha (ajustada em 2001–2020).

## Explicabilidade (SHAP fora da amostra, janela 2011–2020, modelo final)

Valores SHAP das previsões de cada ano t com o modelo treinado até t−1; 10 anos juntos
({milhar(n_shap)} previsões). Importância de um grupo = média de |soma dos SHAP do grupo|. O grupo "área" não aparece porque
SOY_AREA não é atributo do modelo.

### Importância por grupo

{t2}

### Importância por grupo e estado (t/ha)

{t3}

### 10 atributos principais

{t4}

### Importância por mês

{t5}

### Casos locais

Maior área plantada em cada situação; o ano "normal" do Paraná ({ano_pr}) é o de menor desvio médio ponderado
em relação à tendência.

{t6}
"""
    (RESULTS / 'resumo_resultados.md').write_text(texto, encoding='utf-8')


# ----------------------------------------------------------------------------- 3. figuras em PDF
def traduzir(s):
    """Vírgula decimal e textos fixos do shap em português."""
    s = re.sub(r'(?<=\d)\.(?=\d)', '{,}' if '$' in s else ',', s)
    s = re.sub(r'Sum of (\d+) other features', r'Soma de outros \1 atributos', s)
    return re.sub(r'(\d+) other features', r'Outros \1 atributos', s)


def decimal_virgula(fig):
    fig.canvas.draw()  # materializa os rótulos fixos (o shap usa FuncFormatter sobre listas)
    for ax in fig.axes:
        for eixo in (ax.xaxis, ax.yaxis):
            if isinstance(eixo.get_major_formatter(), ScalarFormatter):
                eixo.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ',').replace('-', '−')))
            elif isinstance(eixo.get_major_locator(), FixedLocator):
                eixo.set_ticklabels([traduzir(t.get_text()) for t in eixo.get_ticklabels()])
    for t in fig.findobj(Text):
        t.set_text(traduzir(t.get_text()))


def fontes(fig, tamanho=FONTE - 1):
    for ax in fig.axes:
        ax.tick_params(labelsize=tamanho)
    for t in fig.findobj(Text):
        if t.get_text():
            t.set_fontsize(tamanho)


def eixo_limpo(ax, grade='y'):
    ax.grid(axis=grade, color=m02.GRADE, lw=0.6)
    ax.set_axisbelow(True)
    for lado in ['top', 'right'] + (['left'] if grade == 'y' else ['bottom']):
        ax.spines[lado].set_visible(False)
    ax.spines['bottom' if grade == 'y' else 'left'].set_color(m02.GRADE)
    ax.tick_params(colors=m02.TINTA_2, length=0)


def salvar(fig, nome, ajustar_fontes=False):
    decimal_virgula(fig)
    if ajustar_fontes:  # figuras do shap, que fixam 12–13 pt
        fontes(fig)
    fig.savefig(FIGS / nome, bbox_inches='tight')
    fig.savefig(FIGS / nome.replace('.pdf', '.png'), bbox_inches='tight', dpi=110)  # prévia
    plt.close(fig)


def fig_grupos_estado(g_estado):
    est = g_estado[(g_estado['estado'] != 'TODOS') & (g_estado['grupo'] != 'área')]
    ordem = est.groupby('grupo')['media_abs_shap_t_ha'].mean().sort_values(ascending=False).index
    tab = est.pivot(index='estado', columns='grupo', values='media_abs_shap_t_ha')[ordem]
    nomes = [m05.NOME_ESTADO[e].replace(' do ', '\ndo ') for e in tab.index]
    fig, ax = plt.subplots(figsize=(LARGURA_POL, 3.1))
    larg = 0.16
    for j, g in enumerate(ordem):
        x = np.arange(len(tab)) + (j - (len(ordem) - 1) / 2) * larg
        ax.bar(x, tab[g], width=larg * 0.92, color=CORES_GRUPO[NOME_GRUPO[g]], label=NOME_GRUPO[g])
    ax.set_xticks(np.arange(len(tab)), nomes)
    ax.set_ylabel('Média de |SHAP do grupo| (t/ha)')
    eixo_limpo(ax)
    ax.legend(ncol=len(ordem), loc='lower left', bbox_to_anchor=(0, 1.0), frameon=False, handlelength=1,
              columnspacing=1.2)
    salvar(fig, 'a_importancia_grupo_estado.pdf')


def fig_meses(por_mes):
    fig, ax = plt.subplots(figsize=(LARGURA_POL, 2.4))
    ax.bar([m.capitalize() for m in por_mes.index], por_mes.values, color=m02.AZUL, width=0.6)
    for x, v in enumerate(por_mes.values):
        ax.text(x, v, num(v), ha='center', va='bottom', fontsize=FONTE - 1, color=m02.TINTA)
    ax.set_ylabel('Média de |SHAP do mês| (t/ha)')
    ax.set_ylim(0, por_mes.max() * 1.15)
    eixo_limpo(ax)
    salvar(fig, 'b_importancia_mes.pdf')


def fig_beeswarm(valores, X, meta):
    top = valores.abs().mean().sort_values(ascending=False).index[:15]
    exp = shap.Explanation(values=valores[top].to_numpy(), base_values=meta['BASE_SHAP'].to_numpy(),
                           data=X[top].to_numpy(), feature_names=[rotulo(f) for f in top])
    shap.plots.beeswarm(exp, max_display=15, show=False, plot_size=(LARGURA_POL, 5.2),
                        color_bar_label='Valor do atributo')
    salvar(plt.gcf(), 'c_beeswarm_top15.pdf', ajustar_fontes=True)


def fig_waterfall(valores, X, meta):
    sel = meta[(meta['STATE'] == 'RIO_GRANDE_DO_SUL') & (meta['HARVESTED'] == 2012)]
    i = sel['SOY_AREA'].idxmax()
    exp = shap.Explanation(values=valores.loc[i].to_numpy(), base_values=meta.at[i, 'BASE_SHAP'],
                           data=X.loc[i].round(3).to_numpy(), feature_names=[rotulo(f) for f in valores.columns])
    shap.plots.waterfall(exp, max_display=12, show=False)
    fig = plt.gcf()
    fig.set_size_inches(LARGURA_POL, 4.6)
    salvar(fig, 'd_waterfall_tupancireta_2012.pdf', ajustar_fontes=True)
    r = meta.loc[i]
    return {'municipio': r['COUNTY'], 'observado': r['YIELD'] / 1000, 'previsto': r['PRED_YIELD'] / 1000,
            'tendencia': r['YIELD_TREND'] / 1000, 'base': r['BASE_SHAP'], 'saida': r['PRED_ALVO'] / 1000}


def fig_vies():
    anual = pd.read_csv(RESULTS / 'metricas_janela.csv')
    anual = anual[anual['tipo'] == 'anual'].astype({'ano_teste': int})
    nomes = {'a': '(a) Tendência do CSV', 'b': '(b) Reta ajustada nos anos de treino'}
    cores = {'a': m02.LARANJA, 'b': m02.VERDE_AGUA}
    fig, axes = plt.subplots(1, 2, figsize=(LARGURA_POL, 2.9), sharey=True, layout='constrained')
    for ax, modelo, rot in zip(axes, ['RF', 'XGB'], ['RF', 'XGBoost']):
        ax.axhline(0, color=m02.TINTA_2, lw=0.8)
        for t in ['a', 'b']:
            g = anual[(anual['modelo'] == modelo) & (anual['tendencia'] == t)]
            ax.plot(g['ano_teste'], g['vies_t_ha'], color=cores[t], lw=1.6, marker='o', ms=4, label=nomes[t])
        ax.text(0.02, 0.97, rot, transform=ax.transAxes, va='top', fontsize=FONTE, color=m02.TINTA, weight='bold')
        ax.set_xticks(m03.ANOS_TESTE_A, [str(a) for a in m03.ANOS_TESTE_A], rotation=45)
        eixo_limpo(ax)
    axes[0].set_ylabel('Viés médio (t/ha)')
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc='outside upper left', frameon=False)
    salvar(fig, 'e_vies_janela_expansiva.pdf')


# ----------------------------------------------------------------------------- execução
def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    bruto = orig.selecionar_colunas(pd.read_csv(orig.ROOT / 'Data_cast_Paper.csv'), m02.MESES)
    base_c2, base_lag, zona_de = m05.carregar()
    zona_todos = bruto.groupby('CODE')['CLIMATE_ZONE'].first().replace(m04.AGRUPAR_ZONAS)

    t0 = time.time()
    shap_res, pacote, valores, X, meta = refazer_c_d(base_c2, base_lag, zona_de)
    print(f'  Partes C e D refeitas com a configuração final ({time.time() - t0:.0f}s)', flush=True)

    consolidado = pd.DataFrame(fase1(zona_todos) + fase2(zona_todos) + fase3(base_c2, bruto, zona_todos) +
                               fase_zonas() + fase4())
    consolidado.to_csv(RESULTS / 'resumo_resultados.csv', index=False)

    fig_grupos_estado(shap_res[2])
    fig_meses(shap_res[3])
    fig_beeswarm(valores, X, meta)
    caso = fig_waterfall(valores, X, meta)
    fig_vies()
    extras = (f'Waterfall de Tupanciretã 2012: a saída do modelo é o desvio da tendência; valor base '
              f'E[f(X)] = {num(caso["base"])} t/ha, f(x) = {num(caso["saida"])} t/ha, tendência '
              f'{num(caso["tendencia"], 2)}, previsto {num(caso["previsto"], 2)}, observado {num(caso["observado"], 2)} t/ha.')
    escrever_resumo(consolidado, shap_res, pacote, extras)
    print('\n' + (RESULTS / 'resumo_resultados.md').read_text(encoding='utf-8'))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
