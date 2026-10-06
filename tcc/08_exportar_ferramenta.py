"""
Exporta as previsões fora da amostra do modelo final para a ferramenta de apoio à decisão (tcc/app/dados/).

Protocolo: janela expansiva 2011–2020 (treino 2002…t−1, teste t), XGBoost exact, modelo geral, hiperparâmetros
originais, sem regra de discrepantes, tendência (b) e C4b. Reproduz a sequência de
07_figuras_15cm.shap_fora_da_amostra() chamando o 05 diretamente, porque importar o 07 importa o 06 (que
altera rcParams e os rótulos do shap ao ser importado).

Unidades: rendimentos em kg/ha (obs, pred, tendência, como no CSV original); saída do modelo (desvio da
tendência), valor base e SHAP em t/ha.

Saídas em tcc/app/dados/: previsoes.parquet, shap.parquet, atributos.parquet, atributos.json, metadados.json.
O script falha (AssertionError) se alguma validação não passar.

Uso:  .venv/Scripts/python.exe tcc/08_exportar_ferramenta.py
"""
import importlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import shap

sys.path.insert(0, str(Path(__file__).resolve().parent))
m05 = importlib.import_module('05_modelo_final')
m04, orig = m05.m04, m05.orig

DADOS = Path(__file__).resolve().parent / 'app' / 'dados'
PARAMS, REGRA = m05.PARAMS_ORIGINAIS, 'sem'  # configuração final (a mesma do 06)

# valores do artigo (resumo_resultados.md, modelo final, janela 2011–2020)
ARTIGO = {'R2': 0.547, 'RMSE_t_ha': 0.428, 'R2_agr': 0.768}
TUPANCIRETA_2012 = {'obs_t_ha': 1.02, 'pred_t_ha': 1.83, 'tendencia_t_ha': 2.91}

# rótulos e grupos das figuras do artigo (copiados de 06_artigo.py, que não deve ser importado)
NOME_VAR = {'MEAN_SRAD': 'Radiação solar', 'MEAN_TMIN': 'Temp. mínima', 'MEAN_TMAX': 'Temp. máxima',
            'HOT_DAYS': 'Dias quentes', 'ACC_RAINFALL': 'Precipitação acumulada', 'LOWRAIN_DAYS': 'Dias secos',
            'MEAN_NDVI': 'NDVI', 'MEAN_EVI': 'EVI', 'MEAN_CVI': 'CVI', 'MEAN_GLI': 'GLI', 'SPI1': 'SPI-1',
            'SPI3': 'SPI-3', 'STI1': 'STI-1', 'EXC': 'Excedente hídrico', 'DEF': 'Déficit hídrico',
            'ETP': 'Evapotranspiração potencial', 'ONI': 'ONI'}
NOME_GRUPO = {'clima': 'Clima', 'índices de vegetação': 'Índices de vegetação', 'safra anterior': 'Safra anterior',
              'localização': 'Localização', 'ONI': 'ONI', 'área': 'Área'}


def rotulo(f):
    if f.startswith('YIELD_LAG1'):
        return 'Rendimento da safra anterior (sem tendência)'
    if f.startswith('STATE_'):
        return 'Estado: ' + m05.NOME_ESTADO[f[len('STATE_'):]]
    if f.startswith('CLIMATE_ZONE_'):
        return 'Zona climática ' + f[len('CLIMATE_ZONE_'):]
    var, mes = f.rsplit('_', 1)
    return f'{NOME_VAR[var]} ({m05.NOME_MES[int(mes)]})'


def shap_fora_da_amostra():
    """Mesma sequência de 07_figuras_15cm.shap_fora_da_amostra(), com o mapa de zonas."""
    base_c2, base_lag, zona_de = m05.carregar()
    _, _, guardados = m05.avaliar(base_lag, base_c2, zona_de, 'janela', PARAMS, REGRA, guardar=True)
    valores, X, meta = [], [], []
    for _, est, X_test, p in guardados:
        exp = shap.TreeExplainer(est)(X_test)
        valores.append(pd.DataFrame(exp.values / 1000, columns=X_test.columns))  # kg/ha -> t/ha
        X.append(X_test.reset_index(drop=True))
        meta.append(p.reset_index(drop=True).assign(
            BASE_SHAP=np.broadcast_to(np.asarray(exp.base_values, dtype=float) / 1000, len(X_test))))
    return (pd.concat(valores, ignore_index=True), pd.concat(X, ignore_index=True),
            pd.concat(meta, ignore_index=True), zona_de)


def montar(valores, X, meta, zona_de):
    chave = meta[['CODE', 'HARVESTED']].reset_index(drop=True)
    previsoes = pd.DataFrame({
        'CODE': meta['CODE'], 'COUNTY': meta['COUNTY'], 'STATE': meta['STATE'],
        'ZONA': meta['CODE'].map(zona_de), 'HARVESTED': meta['HARVESTED'].astype(int),
        'SOY_AREA': meta['SOY_AREA'].astype(float),
        'obs_kg_ha': meta['YIELD'].astype(float), 'pred_kg_ha': meta['PRED_YIELD'].astype(float),
        'tendencia_kg_ha': meta['YIELD_TREND'].astype(float),
        'pred_desvio_t_ha': meta['PRED_ALVO'].astype(float) / 1000,  # PRED_ALVO vem em kg/ha
        'base_shap_t_ha': meta['BASE_SHAP'].astype(float),           # já em t/ha
    })
    ordem = previsoes.sort_values(['CODE', 'HARVESTED']).index
    shap_df = pd.concat([chave, valores.astype(float)], axis=1)
    atrib = pd.concat([chave, X.astype(float)], axis=1)
    return (previsoes.loc[ordem].reset_index(drop=True), shap_df.loc[ordem].reset_index(drop=True),
            atrib.loc[ordem].reset_index(drop=True))


def info_atributos(features):
    info = []
    for f in features:
        _, mes = m05.mes_e_variavel(f)  # (None, None) para atributos sem mês
        info.append({'nome': f, 'rotulo': rotulo(f), 'grupo': NOME_GRUPO[m05.grupo(f)],
                     'mes': mes, 'mes_nome': m05.NOME_MES.get(mes) if mes else None})
    return info


def metricas(prev):
    obs, pred = prev['obs_kg_ha'] / 1000, prev['pred_kg_ha'] / 1000
    r2 = 1 - ((obs - pred) ** 2).sum() / ((obs - obs.mean()) ** 2).sum()
    rmse = float(np.sqrt(((obs - pred) ** 2).mean()))
    w = prev['SOY_AREA']
    g = prev.assign(o=obs * w, p=pred * w).groupby(['ZONA', 'HARVESTED'])
    o_agr, p_agr = g['o'].sum() / g['SOY_AREA'].sum(), g['p'].sum() / g['SOY_AREA'].sum()
    r2_agr = 1 - ((o_agr - p_agr) ** 2).sum() / ((o_agr - o_agr.mean()) ** 2).sum()
    return {'R2': float(r2), 'RMSE_t_ha': rmse, 'R2_agr': float(r2_agr), 'pares_zona_ano': int(len(o_agr))}


def validar(previsoes, shap_df, atrib):
    print('=== Validações ===')
    n, dup = len(previsoes), previsoes.duplicated(['CODE', 'HARVESTED']).sum()
    print(f'linhas: {n} (esperado 12187); CODE+HARVESTED duplicados: {dup}')
    assert n == 12187 and dup == 0
    assert (shap_df[['CODE', 'HARVESTED']].to_numpy() == previsoes[['CODE', 'HARVESTED']].to_numpy()).all()
    assert (atrib[['CODE', 'HARVESTED']].to_numpy() == previsoes[['CODE', 'HARVESTED']].to_numpy()).all()

    soma = previsoes['base_shap_t_ha'] + shap_df.drop(columns=['CODE', 'HARVESTED']).sum(axis=1)
    erro = (soma - previsoes['pred_desvio_t_ha']).abs().max()
    print(f'base_shap + soma(SHAP) = pred_desvio: erro máximo {erro:.2e} t/ha (tolerância 1e-3)')
    assert erro < 1e-3
    erro_pred = ((previsoes['tendencia_kg_ha'] + 1000 * previsoes['pred_desvio_t_ha']) - previsoes['pred_kg_ha']).abs().max()
    print(f'tendência + desvio = previsão: erro máximo {erro_pred:.2e} kg/ha')
    assert erro_pred < 1e-6

    met = metricas(previsoes)
    for k, v in ARTIGO.items():
        print(f'{k}: {met[k]:.3f} (artigo {v:.3f})')
        assert round(met[k], 3) == v
    print(f'pares zona × ano no R² agregado: {met["pares_zona_ano"]}')

    t = previsoes[(previsoes['COUNTY'] == 'TUPANCIRETA') & (previsoes['STATE'] == 'RIO_GRANDE_DO_SUL') &
                  (previsoes['HARVESTED'] == 2012)]
    assert len(t) == 1
    caso = {'obs_t_ha': t['obs_kg_ha'].iat[0] / 1000, 'pred_t_ha': t['pred_kg_ha'].iat[0] / 1000,
            'tendencia_t_ha': t['tendencia_kg_ha'].iat[0] / 1000}
    print('Tupanciretã (RS) 2012: ' + ', '.join(f'{k} {v:.3f} (artigo {TUPANCIRETA_2012[k]:.2f})'
                                               for k, v in caso.items()))
    assert all(abs(caso[k] - v) <= 0.005 for k, v in TUPANCIRETA_2012.items())
    print('Todas as validações passaram.')
    return met


def main():
    valores, X, meta, zona_de = shap_fora_da_amostra()
    previsoes, shap_df, atrib = montar(valores, X, meta, zona_de)
    met = validar(previsoes, shap_df, atrib)

    DADOS.mkdir(parents=True, exist_ok=True)
    previsoes.to_parquet(DADOS / 'previsoes.parquet', index=False)
    shap_df.to_parquet(DADOS / 'shap.parquet', index=False)
    atrib.to_parquet(DADOS / 'atributos.parquet', index=False)
    features = list(valores.columns)
    (DADOS / 'atributos.json').write_text(json.dumps(info_atributos(features), ensure_ascii=False, indent=1),
                                          encoding='utf-8')
    metadados = {
        'data_geracao': datetime.now().isoformat(timespec='seconds'),
        'gerado_por': 'tcc/08_exportar_ferramenta.py',
        'protocolo': {
            'avaliacao': 'janela expansiva 2011–2020: para cada ano t, treino 2002…t−1 e teste em t',
            'modelo': 'XGBoost (tree_method exact), modelo geral (todas as zonas)',
            'hiperparametros': PARAMS,
            'regra_discrepantes': 'nenhuma',
            'tendencia': '(b) reta na média anual nacional ponderada por SOY_AREA, ajustada em 2001…t−1',
            'c4b': 'YIELD da safra anterior menos a tendência (b) daquele ano',
            'imputacao': 'mesmo município no ano anterior; 10 municípios sem índices de vegetação removidos',
            'shap': 'TreeExplainer do modelo de cada ano t sobre as previsões de t (fora da amostra)',
        },
        'n_linhas': len(previsoes), 'n_municipios': int(previsoes['CODE'].nunique()),
        'anos': sorted(int(a) for a in previsoes['HARVESTED'].unique()), 'n_atributos': len(features),
        'unidades': {'obs_kg_ha': 'kg/ha', 'pred_kg_ha': 'kg/ha', 'tendencia_kg_ha': 'kg/ha',
                     'pred_desvio_t_ha': 't/ha', 'base_shap_t_ha': 't/ha', 'shap.parquet': 't/ha',
                     'SOY_AREA': 'ha'},
        'relacoes': ['pred_kg_ha = tendencia_kg_ha + 1000 * pred_desvio_t_ha',
                     'pred_desvio_t_ha = base_shap_t_ha + soma dos SHAP da linha'],
        'zona': 'CLIMATE_ZONE com AF agrupada em AM',
        'metricas': {k: round(v, 4) if isinstance(v, float) else v for k, v in met.items()},
    }
    (DADOS / 'metadados.json').write_text(json.dumps(metadados, ensure_ascii=False, indent=1), encoding='utf-8')

    print('\n=== Arquivos em tcc/app/dados/ ===')
    for f in sorted(DADOS.iterdir()):
        print(f'{f.stat().st_size / 1024 ** 2:8.2f} MB  {f.name}')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
