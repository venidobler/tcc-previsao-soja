"""Testes da interface Streamlit (tcc/app/streamlit_app.py) com streamlit.testing.v1.AppTest."""
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / 'streamlit_app.py'
sys.path.insert(0, str(APP.parent))
import core  # noqa: E402


def abrir():
    return AppTest.from_file(str(APP), default_timeout=60).run()


def metricas(at):
    return {m.label: m.value for m in at.metric}


@pytest.fixture(scope='module')
def tupancireta():
    m = core.listar_municipios()
    return m.loc[(m['nome'] == 'Tupanciretã') & (m['UF'] == 'RS'), 'CODE'].iat[0]


def test_app_abre_sem_excecao():
    at = abrir()
    assert not at.exception
    assert at.title[0].value == 'Previsão Explicável da Produtividade da Soja'
    assert [t.label for t in at.tabs] == ['Município', 'Visão regional', 'Sobre o modelo']


def test_rs_tupancireta_2012_mostra_valores_do_artigo(tupancireta):
    at = abrir()
    at.selectbox(key='estado').set_value('PARANA').run()  # troca de estado e volta: testa o encadeamento
    at.selectbox(key='estado').set_value('RIO_GRANDE_DO_SUL').run()
    at.selectbox(key='municipio').set_value(tupancireta).run()
    at.selectbox(key='safra').set_value(2012).run()
    assert not at.exception
    valores = [m.value for m in at.metric]
    assert valores[:3] == ['1,02 t/ha', '1,83 t/ha', '2,91 t/ha']  # observado, previsto, tendência
    assert valores[3] == '+0,81 t/ha'
    textos = ' '.join(md.value for md in at.markdown)
    assert 'A previsão ficou 1,09 t/ha abaixo da tendência.' in textos
    assert 'evapotranspiração potencial (jan) e GLI (jan)' in textos


def test_sobre_o_modelo_mostra_metricas_do_artigo():
    at = abrir()
    m = metricas(at)
    assert m['R² municipal'] == '0,547'
    assert m['RMSE'] == '0,428 t/ha'
    assert m['R² agregado (zona × safra)'] == '0,768'
    assert any('1.233 municípios' in md.value for md in at.markdown)
