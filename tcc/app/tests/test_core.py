"""Testes do núcleo da ferramenta (tcc/app/core.py) sobre os dados exportados por 08_exportar_ferramenta.py."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core  # noqa: E402

# municípios do Data_cast_Paper.csv sem nenhum índice de vegetação, removidos na imputação (C2)
SEM_INDICES_VEGETACAO = {'L0228', 'L0518', 'L0542', 'L0925', 'L0949', 'L1197', 'L1824', 'L2311', 'L3074', 'L5069'}


@pytest.fixture(scope='module')
def tupancireta():
    m = core.listar_municipios()
    sel = m[(m['nome'] == 'Tupanciretã') & (m['STATE'] == 'RIO_GRANDE_DO_SUL')]
    assert len(sel) == 1
    return sel['CODE'].iat[0]


def test_tupancireta_2012_bate_com_o_artigo(tupancireta):
    e = core.explicar(tupancireta, 2012)
    assert e['observado_t_ha'] == pytest.approx(1.02, abs=0.005)
    assert e['previsto_t_ha'] == pytest.approx(1.83, abs=0.006)
    assert e['tendencia_t_ha'] == pytest.approx(2.91, abs=0.005)
    contrib = {c['atributo']: c['contribuicao_t_ha'] for c in e['contribuicoes']}
    assert [c['atributo'] for c in e['contribuicoes'][:2]] == ['ETP_1', 'MEAN_GLI_1']
    assert contrib['ETP_1'] == pytest.approx(-0.21, abs=0.005)
    assert contrib['MEAN_GLI_1'] == pytest.approx(-0.14, abs=0.005)
    assert e['outros']['rotulo'] == 'Outros 126 atributos'


@pytest.mark.parametrize('top', [3, 8, 20])
def test_explicar_fecha_a_soma(top):
    p = core.carregar().previsoes
    for _, r in p.sample(25, random_state=0).iterrows():
        e = core.explicar(r['CODE'], r['HARVESTED'], top=top)
        soma = e['base_t_ha'] + sum(c['contribuicao_t_ha'] for c in e['contribuicoes']) + e['outros']['contribuicao_t_ha']
        assert soma == pytest.approx(e['previsto_desvio_t_ha'], abs=1e-4)
        assert e['tendencia_t_ha'] + e['previsto_desvio_t_ha'] == pytest.approx(e['previsto_t_ha'], abs=1e-6)
        assert len(e['contribuicoes']) == top and e['outros']['n'] == 134 - top
        absolutos = [abs(c['contribuicao_t_ha']) for c in e['contribuicoes']]
        assert absolutos == sorted(absolutos, reverse=True)


def test_contribuicao_por_grupo_soma_o_desvio(tupancireta):
    e = core.explicar(tupancireta, 2012)
    grupos = core.contribuicao_por_grupo(tupancireta, 2012)
    assert set(grupos) == {'Clima', 'Índices de vegetação', 'Safra anterior', 'Localização', 'ONI'}
    assert e['base_t_ha'] + sum(grupos.values()) == pytest.approx(e['previsto_desvio_t_ha'], abs=1e-4)


def test_listar_municipios():
    """1.243 municípios no CSV menos os 10 sem índices de vegetação, removidos antes da modelagem = 1.233."""
    m = core.listar_municipios()
    assert len(m) == 1233 and m['CODE'].is_unique
    assert not set(m['CODE']) & SEM_INDICES_VEGETACAO
    assert list(m.columns) == ['CODE', 'nome', 'STATE', 'UF', 'ZONA', 'codigo_ibge']
    assert m['STATE'].is_monotonic_increasing
    assert all(g['nome'].map(core.normalizar).is_monotonic_increasing for _, g in m.groupby('STATE'))
    assert set(m['ZONA']) == {'AM', 'AW', 'CFA', 'CFB', 'CWA', 'CWB'}  # AF agrupada em AM


@pytest.mark.parametrize('nome, uf, codigo', [('Tupanciretã', 'RS', 4322202), ('Tibagi', 'PR', 4127502)])
def test_nomes_casam_com_o_ibge(nome, uf, codigo):
    m = core.listar_municipios()
    sel = m[(m['nome'] == nome) & (m['UF'] == uf)]
    assert len(sel) == 1 and sel['codigo_ibge'].iat[0] == codigo


def test_casamento_ibge_cobre_quase_todos():
    m = core.listar_municipios()
    assert m['codigo_ibge'].notna().sum() >= 1230
    assert not m['codigo_ibge'].dropna().duplicated().any()


def test_faixa_percentil_limites():
    pontos = [0, 20, 20.1, 40, 40.1, 60, 60.1, 80, 80.1, 100]
    assert [core.faixa_percentil(p) for p in pontos] == ['muito baixo', 'muito baixo', 'baixo', 'baixo', 'médio',
                                                         'médio', 'alto', 'alto', 'muito alto', 'muito alto']


def test_percentil_atributo():
    col = core.carregar().atributos['MEAN_SRAD_1']
    assert core.percentil_atributo('MEAN_SRAD_1', col.min())['percentil'] < 1
    assert core.percentil_atributo('MEAN_SRAD_1', col.max())['percentil'] > 99
    meio = core.percentil_atributo('MEAN_SRAD_1', col.median())
    assert meio['percentil'] == pytest.approx(50, abs=1) and meio['faixa'] == 'médio'
    assert core.percentil_atributo('STATE_PARANA', 1.0) == {'percentil': None, 'faixa': None}


def test_explicar_traz_percentil_e_marca_dummies(tupancireta):
    e = core.explicar(tupancireta, 2012, top=12)
    for c in e['contribuicoes']:
        if c['atributo'].startswith(('STATE_', 'CLIMATE_ZONE_')):
            assert c['dummy'] and c['percentil'] is None and c['faixa'] is None
        else:
            assert not c['dummy'] and 0 <= c['percentil'] <= 100 and c['faixa'] in dict(core.FAIXAS_PERCENTIL).values()
    assert any(c['dummy'] for c in e['contribuicoes'])  # "Estado: Rio Grande do Sul" está entre as 12


def test_zonas_em_notacao_koppen():
    assert [core.nome_zona(z) for z in ['CFA', 'CFB', 'AW', 'AM', 'CWA', 'CWB', 'AF']] == \
        ['Cfa', 'Cfb', 'Aw', 'Am', 'Cwa', 'Cwb', 'Af']
    rotulos = {a['rotulo'] for n, a in core.carregar().info.items() if n.startswith('CLIMATE_ZONE_')}
    assert {'Zona climática Cfa', 'Zona climática Aw', 'Zona climática Am'} <= rotulos


def test_metricas_gerais_batem_com_o_artigo():
    met = core.metricas_gerais()
    assert (round(met['R2'], 3), round(met['RMSE_t_ha'], 3), round(met['R2_agregado'], 3)) == (0.547, 0.428, 0.768)
    assert met['n_linhas'] == 12187 and met['n_municipios'] == 1233 and met['pares_zona_ano'] == 60


def test_historico_cobre_2011_2020(tupancireta):
    h = core.historico(tupancireta)
    assert list(h['ano']) == core.ANOS
    assert h.loc[h['ano'] == 2012, 'observado_t_ha'].iat[0] == pytest.approx(1.02, abs=0.005)


def test_resumo_zona_ano_ponderado():
    p = core.carregar().previsoes
    s = p[(p['ZONA'] == 'CFA') & (p['HARVESTED'] == 2012)]
    r = core.resumo_zona_ano('CFA', 2012)
    assert r['n_municipios'] == len(s)
    assert r['observado_t_ha'] == pytest.approx((s['obs_kg_ha'] * s['SOY_AREA']).sum() / s['SOY_AREA'].sum() / 1000)


def test_erros_para_entradas_inexistentes():
    with pytest.raises(KeyError):
        core.explicar('L9999', 2012)
    with pytest.raises(KeyError):
        core.historico('L0228')  # sem índices de vegetação, sem previsão
    with pytest.raises(KeyError):
        core.resumo_zona_ano('AF', 2012)  # AF foi agrupada em AM


def test_saidas_sao_serializaveis_em_json(tupancireta):
    import json
    json.dumps(core.explicar(tupancireta, 2012))
    json.dumps(core.contribuicao_por_grupo(tupancireta, 2012))
    json.dumps(core.resumo_zona_ano('CFA', 2012))
    json.dumps(core.historico(tupancireta).to_dict(orient='records'))
    assert isinstance(core.listar_municipios(), pd.DataFrame)
