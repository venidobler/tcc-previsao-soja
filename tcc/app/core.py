"""
Núcleo da ferramenta de apoio à decisão: consultas sobre as previsões fora da amostra do modelo final.

Lê os arquivos gerados por tcc/08_exportar_ferramenta.py em tcc/app/dados/ e não depende de xgboost, shap
ou interface. Todas as funções devolvem dict, list ou DataFrame com tipos nativos, prontos para JSON.

Unidades: as funções devolvem t/ha. Nos arquivos, obs/pred/tendência estão em kg/ha e desvio/base/SHAP em t/ha.
"""
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

DADOS = Path(__file__).resolve().parent / 'dados'
CHAVE = ['CODE', 'HARVESTED']
ANOS = list(range(2011, 2021))

# o CSV original não tem acentos; nomes corrigidos à mão quando conhecidos
NOMES_CORRIGIDOS = {'TUPANCIRETA': 'Tupanciretã'}
PARTICULAS = {'de', 'da', 'do', 'das', 'dos', 'e', "d'"}


@dataclass(frozen=True)
class Dados:
    previsoes: pd.DataFrame  # uma linha por município-ano
    shap: pd.DataFrame       # índice (CODE, HARVESTED), uma coluna por atributo, t/ha
    atributos: pd.DataFrame  # índice (CODE, HARVESTED), valor de cada atributo
    info: dict               # nome do atributo -> {rotulo, grupo, mes, mes_nome}
    metadados: dict


@lru_cache(maxsize=None)
def carregar(pasta=DADOS):
    """Carrega os dados uma única vez por pasta."""
    pasta = Path(pasta)
    previsoes = pd.read_parquet(pasta / 'previsoes.parquet')
    shap = pd.read_parquet(pasta / 'shap.parquet').set_index(CHAVE)
    atributos = pd.read_parquet(pasta / 'atributos.parquet').set_index(CHAVE)
    info = {a['nome']: a for a in json.loads((pasta / 'atributos.json').read_text(encoding='utf-8'))}
    metadados = json.loads((pasta / 'metadados.json').read_text(encoding='utf-8'))
    assert list(shap.columns) == list(atributos.columns) == list(info), 'atributos fora de ordem entre os arquivos'
    return Dados(previsoes, shap, atributos, info, metadados)


def nome_legivel(county):
    if county in NOMES_CORRIGIDOS:
        return NOMES_CORRIGIDOS[county]
    palavras = county.replace('_', ' ').lower().split()
    return ' '.join(p if i > 0 and p in PARTICULAS else p.capitalize() for i, p in enumerate(palavras))


def _linha(code, ano):
    d = carregar()
    sel = d.previsoes[(d.previsoes['CODE'] == code) & (d.previsoes['HARVESTED'] == int(ano))]
    if sel.empty:
        raise KeyError(f'sem previsão para {code} em {ano}')
    return sel.iloc[0]


def listar_municipios():
    """CODE, nome legível, STATE e ZONA dos municípios com previsão, ordenados por estado e nome."""
    p = carregar().previsoes
    m = p.drop_duplicates('CODE')[['CODE', 'COUNTY', 'STATE', 'ZONA']].copy()
    m['nome'] = m['COUNTY'].map(nome_legivel)
    return m[['CODE', 'nome', 'STATE', 'ZONA']].sort_values(['STATE', 'nome', 'CODE']).reset_index(drop=True)


def historico(code):
    """Observado, previsto e tendência (t/ha) de 2011 a 2020; anos sem previsão ficam com NaN."""
    p = carregar().previsoes
    h = p[p['CODE'] == code].set_index('HARVESTED')
    if h.empty:
        raise KeyError(f'município sem previsão: {code}')
    h = h.reindex(ANOS)
    return pd.DataFrame({'ano': ANOS, 'observado_t_ha': (h['obs_kg_ha'] / 1000).to_numpy(),
                         'previsto_t_ha': (h['pred_kg_ha'] / 1000).to_numpy(),
                         'tendencia_t_ha': (h['tendencia_kg_ha'] / 1000).to_numpy()})


def explicar(code, ano, top=8):
    """Decomposição SHAP da previsão: previsto = tendência + base + contribuições + outros (t/ha)."""
    d = carregar()
    r = _linha(code, ano)
    valores = d.shap.loc[(code, int(ano))]
    atributos = d.atributos.loc[(code, int(ano))]
    ordem = valores.abs().sort_values(ascending=False, kind='stable').index
    principais, resto = ordem[:top], ordem[top:]
    return {
        'code': code, 'municipio': nome_legivel(r['COUNTY']), 'estado': r['STATE'], 'zona': r['ZONA'],
        'ano': int(ano),
        'observado_t_ha': float(r['obs_kg_ha'] / 1000),
        'previsto_t_ha': float(r['pred_kg_ha'] / 1000),
        'tendencia_t_ha': float(r['tendencia_kg_ha'] / 1000),
        'previsto_desvio_t_ha': float(r['pred_desvio_t_ha']),
        'base_t_ha': float(r['base_shap_t_ha']),
        'contribuicoes': [{'atributo': f, 'rotulo': d.info[f]['rotulo'], 'grupo': d.info[f]['grupo'],
                           'valor_atributo': float(atributos[f]), 'contribuicao_t_ha': float(valores[f])}
                          for f in principais],
        'outros': {'rotulo': f'Outros {len(resto)} atributos', 'n': len(resto),
                   'contribuicao_t_ha': float(valores[resto].sum())},
    }


def contribuicao_por_grupo(code, ano):
    """Soma do SHAP por grupo de atributos (t/ha), do maior para o menor em valor absoluto."""
    d = carregar()
    _linha(code, ano)
    valores = d.shap.loc[(code, int(ano))]
    grupos = pd.Series({f: d.info[f]['grupo'] for f in valores.index})
    soma = valores.groupby(grupos).sum()
    return {g: float(v) for g, v in soma.reindex(soma.abs().sort_values(ascending=False).index).items()}


def resumo_zona_ano(zona, ano):
    """Observado, previsto e tendência agregados na zona e ano, ponderados por SOY_AREA (t/ha)."""
    p = carregar().previsoes
    s = p[(p['ZONA'] == zona) & (p['HARVESTED'] == int(ano))]
    if s.empty:
        raise KeyError(f'sem previsões para a zona {zona} em {ano}')
    w = s['SOY_AREA'].to_numpy()

    def media(col):
        return float(np.average(s[col].to_numpy(), weights=w) / 1000)

    return {'zona': zona, 'ano': int(ano), 'n_municipios': int(len(s)), 'area_ha': float(w.sum()),
            'observado_t_ha': media('obs_kg_ha'), 'previsto_t_ha': media('pred_kg_ha'),
            'tendencia_t_ha': media('tendencia_kg_ha')}
