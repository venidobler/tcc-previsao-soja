"""
Núcleo da ferramenta de apoio à decisão: consultas sobre as previsões fora da amostra do modelo final.

Lê os arquivos gerados por tcc/08_exportar_ferramenta.py em tcc/app/dados/ e não depende de xgboost, shap
ou interface. Todas as funções devolvem dict, list ou DataFrame com tipos nativos, prontos para JSON.

Unidades: as funções devolvem t/ha. Nos arquivos, obs/pred/tendência estão em kg/ha e desvio/base/SHAP em t/ha.
"""
import json
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

DADOS = Path(__file__).resolve().parent / 'dados'
CHAVE = ['CODE', 'HARVESTED']
ANOS = list(range(2011, 2021))

UF_DE_ESTADO = {'BAHIA': 'BA', 'GOIAS': 'GO', 'MATO_GROSSO': 'MT', 'MATO_GROSSO_DO_SUL': 'MS',
                'MINAS_GERAIS': 'MG', 'PARANA': 'PR', 'RIO_GRANDE_DO_SUL': 'RS'}
NOME_ESTADO = {'BAHIA': 'Bahia', 'GOIAS': 'Goiás', 'MATO_GROSSO': 'Mato Grosso', 'MATO_GROSSO_DO_SUL': 'Mato Grosso do Sul',
               'MINAS_GERAIS': 'Minas Gerais', 'PARANA': 'Paraná', 'RIO_GRANDE_DO_SUL': 'Rio Grande do Sul'}
PARTICULAS = {'de', 'da', 'do', 'das', 'dos', 'e', "d'"}
FAIXAS_PERCENTIL = [(20, 'muito baixo'), (40, 'baixo'), (60, 'médio'), (80, 'alto'), (100, 'muito alto')]


@dataclass(frozen=True)
class Dados:
    previsoes: pd.DataFrame  # uma linha por município-ano
    shap: pd.DataFrame       # índice (CODE, HARVESTED), uma coluna por atributo, t/ha
    atributos: pd.DataFrame  # índice (CODE, HARVESTED), valor de cada atributo
    info: dict               # nome do atributo -> {rotulo, grupo, mes, mes_nome}
    metadados: dict
    municipios: pd.DataFrame  # CODE, nome (do IBGE quando casa), STATE, UF, ZONA, codigo_ibge


@lru_cache(maxsize=None)
def carregar(pasta=DADOS):
    """Carrega os dados uma única vez por pasta."""
    pasta = Path(pasta)
    previsoes = pd.read_parquet(pasta / 'previsoes.parquet')
    shap = pd.read_parquet(pasta / 'shap.parquet').set_index(CHAVE)
    atributos = pd.read_parquet(pasta / 'atributos.parquet').set_index(CHAVE)
    info = {a['nome']: a for a in json.loads((pasta / 'atributos.json').read_text(encoding='utf-8'))}
    for nome, a in info.items():  # zonas na notação Köppen (Cfa, Aw...), como no resto da interface
        if nome.startswith('CLIMATE_ZONE_'):
            a['rotulo'] = 'Zona climática ' + nome_zona(nome[len('CLIMATE_ZONE_'):])
    metadados = json.loads((pasta / 'metadados.json').read_text(encoding='utf-8'))
    assert list(shap.columns) == list(atributos.columns) == list(info), 'atributos fora de ordem entre os arquivos'
    return Dados(previsoes, shap, atributos, info, metadados, _montar_municipios(previsoes, pasta))


def nome_zona(zona):
    """Código da zona (CFA, AW...) na notação Köppen (Cfa, Aw...)."""
    return zona[0] + zona[1:].lower()


def eh_dummy(atributo):
    return atributo.startswith(('STATE_', 'CLIMATE_ZONE_'))


@lru_cache(maxsize=None)
def _valores_ordenados(atributo):
    return np.sort(carregar().atributos[atributo].dropna().to_numpy())


def faixa_percentil(p):
    """<= 20 muito baixo; (20, 40] baixo; (40, 60] médio; (60, 80] alto; > 80 muito alto."""
    return next(nome for limite, nome in FAIXAS_PERCENTIL if p <= limite)


def percentil_atributo(atributo, valor):
    """Percentil (0–100) do valor entre todas as linhas de atributos.parquet daquele atributo, com empates
    contados pela metade, e a faixa correspondente. Atributos dummy (estado, zona) não têm percentil."""
    if eh_dummy(atributo):
        return {'percentil': None, 'faixa': None}
    v = _valores_ordenados(atributo)
    p = 100 * (np.searchsorted(v, valor, 'left') + np.searchsorted(v, valor, 'right')) / 2 / len(v)
    return {'percentil': float(p), 'faixa': faixa_percentil(p)}


def normalizar(nome):
    """Sem acento, minúsculo, "_" e "-" viram espaço; usado para casar o CSV com a lista do IBGE."""
    sem_acento = unicodedata.normalize('NFKD', nome).encode('ascii', 'ignore').decode()
    return ' '.join(sem_acento.lower().replace('_', ' ').replace('-', ' ').replace('’', "'").split())


def nome_legivel(county):
    """Nome do CSV em formato título, para municípios que não casam com o IBGE."""
    palavras = county.replace('_', ' ').lower().split()
    return ' '.join(p if i > 0 and p in PARTICULAS else p.capitalize() for i, p in enumerate(palavras))


def _montar_municipios(previsoes, pasta):
    m = previsoes.drop_duplicates('CODE')[['CODE', 'COUNTY', 'STATE', 'ZONA']].copy()
    m['UF'] = m['STATE'].map(UF_DE_ESTADO)
    arquivo = pasta / 'municipios_ibge.json'
    ibge = json.loads(arquivo.read_text(encoding='utf-8')) if arquivo.exists() else []
    por_chave = {(normalizar(i['nome']), i['uf']): i for i in ibge}
    casados = [por_chave.get((normalizar(c), uf)) for c, uf in zip(m['COUNTY'], m['UF'])]
    m['nome'] = [i['nome'] if i else nome_legivel(c) for i, c in zip(casados, m['COUNTY'])]
    m['codigo_ibge'] = pd.array([i['codigo_ibge'] if i else None for i in casados], dtype='Int64')
    return m.set_index('CODE', drop=False)


def _linha(code, ano):
    d = carregar()
    sel = d.previsoes[(d.previsoes['CODE'] == code) & (d.previsoes['HARVESTED'] == int(ano))]
    if sel.empty:
        raise KeyError(f'sem previsão para {code} em {ano}')
    return sel.iloc[0]


def listar_municipios():
    """Municípios com previsão: CODE, nome (com acento quando casa com o IBGE), STATE, UF, ZONA e
    codigo_ibge (vazio se não casou), ordenados por estado e nome."""
    m = carregar().municipios
    return (m[['CODE', 'nome', 'STATE', 'UF', 'ZONA', 'codigo_ibge']].reset_index(drop=True)
            .sort_values(['STATE', 'nome', 'CODE'], key=lambda s: s.map(normalizar) if s.name == 'nome' else s)
            .reset_index(drop=True))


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
        'code': code, 'municipio': d.municipios.at[code, 'nome'], 'estado': r['STATE'],
        'uf': UF_DE_ESTADO[r['STATE']], 'zona': r['ZONA'],
        'ano': int(ano),
        'observado_t_ha': float(r['obs_kg_ha'] / 1000),
        'previsto_t_ha': float(r['pred_kg_ha'] / 1000),
        'tendencia_t_ha': float(r['tendencia_kg_ha'] / 1000),
        'previsto_desvio_t_ha': float(r['pred_desvio_t_ha']),
        'base_t_ha': float(r['base_shap_t_ha']),
        'contribuicoes': [{'atributo': f, 'rotulo': d.info[f]['rotulo'], 'grupo': d.info[f]['grupo'],
                           'dummy': eh_dummy(f), 'valor_atributo': float(atributos[f]),
                           **percentil_atributo(f, float(atributos[f])),
                           'contribuicao_t_ha': float(valores[f])}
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


def metricas_gerais():
    """Métricas das previsões fora da amostra, calculadas a partir de previsoes.parquet.

    Municipal: todas as linhas. Agregado: pares zona × ano com observado e previsto em média ponderada
    por SOY_AREA.
    """
    p = carregar().previsoes
    obs, pred = p['obs_kg_ha'] / 1000, p['pred_kg_ha'] / 1000
    erro = pred - obs
    w = p['SOY_AREA']
    g = p.assign(o=obs * w, q=pred * w).groupby(['ZONA', 'HARVESTED'])
    o_agr, p_agr = g['o'].sum() / g['SOY_AREA'].sum(), g['q'].sum() / g['SOY_AREA'].sum()
    rmse = float(np.sqrt((erro ** 2).mean()))
    return {'n_linhas': int(len(p)), 'n_municipios': int(p['CODE'].nunique()),
            'anos': [int(a) for a in sorted(p['HARVESTED'].unique())],
            'R2': float(1 - (erro ** 2).sum() / ((obs - obs.mean()) ** 2).sum()),
            'RMSE_t_ha': rmse, 'rRMSE_pct': float(100 * rmse / obs.mean()),
            'MAE_t_ha': float(erro.abs().mean()), 'vies_t_ha': float(erro.mean()),
            'R2_agregado': float(1 - ((o_agr - p_agr) ** 2).sum() / ((o_agr - o_agr.mean()) ** 2).sum()),
            'pares_zona_ano': int(len(o_agr))}
