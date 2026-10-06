"""
Interface da ferramenta de apoio à decisão (Streamlit).

Só apresenta resultados: toda consulta, previsão, SHAP e métrica vem de core.py, que lê as previsões fora
da amostra exportadas por tcc/08_exportar_ferramenta.py.

Uso:  streamlit run tcc/app/streamlit_app.py
"""
import re
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402

TITULO = 'Previsão Explicável da Produtividade da Soja'
DOI = '10.1016/j.agrformet.2023.109670'
ESTADO_PADRAO, MUNICIPIO_PADRAO, SAFRA_PADRAO = 'RIO_GRANDE_DO_SUL', 'Tupanciretã', 2020

# paleta categórica (slots 1–3) para séries e par divergente para aumento/redução
COR_SERIE = {'Observado': '#2a78d6', 'Previsto': '#eb6834', 'Tendência': '#1baf7a'}
COR_EFEITO = {'Aumento': '#2a78d6', 'Redução': '#e34948'}
ZONAS = {'AM': 'AM: tropical de monção (inclui AF)', 'AW': 'AW: tropical com inverno seco',
         'CFA': 'CFA: subtropical úmido, verão quente', 'CFB': 'CFB: subtropical úmido, verão ameno',
         'CWA': 'CWA: subtropical de inverno seco, verão quente', 'CWB': 'CWB: tropical de altitude, verão ameno'}


# ----------------------------------------------------------------------------- formatação
def num(v, casas=2, sinal=False):
    texto = f'{v:+.{casas}f}' if sinal else f'{v:.{casas}f}'
    return texto.replace('.', ',').replace('-', '−')


def milhar(v):
    return f'{v:,.0f}'.replace(',', '.')


def valor_atributo(v):
    return str(int(v)) if float(v).is_integer() else num(v, 1 if abs(v) >= 100 else 3)


def eixo_decimal(casas=2):
    """Rótulos de eixo com vírgula decimal (zeros à direita removidos)."""
    return alt.Axis(labelExpr=f"replace(format(datum.value, '.{casas}~f'), '.', ',')")


def minusculo(rotulo):
    """Primeira letra minúscula, exceto siglas (GLI, NDVI, SPI-1, ONI...)."""
    letras = re.sub(r'[^A-Za-zÀ-ÿ]', '', rotulo.split(' ')[0])
    return rotulo if letras.isupper() else rotulo[0].lower() + rotulo[1:]


def tinta():
    tema = getattr(st.context, 'theme', None)
    return '#e6e6e3' if tema is not None and tema.type == 'dark' else '#3d3d3a'


# ----------------------------------------------------------------------------- dados (cache)
@st.cache_resource
def dados():
    return core.carregar()


@st.cache_data
def municipios():
    return core.listar_municipios()


@st.cache_data
def serie_zona(zona):
    return pd.DataFrame([core.resumo_zona_ano(zona, a) for a in core.ANOS])


# ----------------------------------------------------------------------------- gráficos
def grafico_series(df, ano, series):
    """Linhas por safra (df com colunas ano + uma por série, em t/ha), com a safra selecionada destacada."""
    longo = df.melt('ano', value_vars=list(series), var_name='coluna', value_name='t_ha').dropna()
    longo['serie'] = longo['coluna'].map(series)
    longo['valor'] = longo['t_ha'].map(lambda v: f'{num(v)} t/ha')
    dominio = [s for s in COR_SERIE if s in series.values()]
    base = alt.Chart(longo).encode(
        x=alt.X('ano:O', title='Safra', axis=alt.Axis(labelAngle=0)),
        y=alt.Y('t_ha:Q', title='Rendimento (t/ha)', axis=eixo_decimal(1), scale=alt.Scale(zero=False)),
        color=alt.Color('serie:N', scale=alt.Scale(domain=dominio, range=[COR_SERIE[s] for s in dominio]),
                        legend=alt.Legend(title=None, orient='top')),
        strokeDash=alt.StrokeDash('serie:N', scale=alt.Scale(domain=dominio,
                                                             range=[[5, 3] if s == 'Tendência' else [1, 0] for s in dominio]),
                                  legend=None),
        tooltip=[alt.Tooltip('ano:O', title='Safra'), alt.Tooltip('serie:N', title='Série'),
                 alt.Tooltip('valor:N', title='Valor')])
    destaque = alt.Chart(pd.DataFrame({'ano': [ano]})).mark_rule(color='#9a9a94', strokeDash=[2, 2]).encode(x='ano:O')
    linhas = base.mark_line(strokeWidth=2) + base.mark_point(filled=True, size=45)
    selecionada = base.transform_filter(alt.datum.ano == ano).mark_point(filled=True, size=160, stroke='white',
                                                                         strokeWidth=1.5)
    return (destaque + linhas + selecionada).properties(height=320)


def grafico_barras(df, titulo_x, altura):
    """Barras horizontais com sinal: df com 'rotulo', 'valor' (t/ha); ordem das linhas = ordem do df."""
    df = df.assign(efeito=['Aumento' if v >= 0 else 'Redução' for v in df['valor']],
                   texto=[num(v, 2, sinal=True) for v in df['valor']])
    ordem = list(df['rotulo'])
    base = alt.Chart(df).encode(
        y=alt.Y('rotulo:N', sort=ordem, title=None, axis=alt.Axis(labelLimit=360)),
        x=alt.X('valor:Q', title=titulo_x, axis=eixo_decimal(2)),
        tooltip=[alt.Tooltip('rotulo:N', title='Atributo'), alt.Tooltip('texto:N', title='Contribuição (t/ha)')])
    barras = base.mark_bar(height=18, cornerRadius=2).encode(
        color=alt.Color('efeito:N', scale=alt.Scale(domain=list(COR_EFEITO), range=list(COR_EFEITO.values())),
                        legend=alt.Legend(title=None, orient='top')))
    pos = base.transform_filter(alt.datum.valor >= 0).mark_text(align='left', dx=4, color=tinta()).encode(text='texto:N')
    neg = base.transform_filter(alt.datum.valor < 0).mark_text(align='right', dx=-4, color=tinta()).encode(text='texto:N')
    zero = alt.Chart(pd.DataFrame({'x': [0]})).mark_rule(color='#9a9a94').encode(x='x:Q')
    return (barras + zero + pos + neg).properties(height=altura)


def frase(e):
    """Descrição da previsão a partir de explicar(), sem linguagem causal."""
    d = e['previsto_desvio_t_ha']
    if abs(d) < 0.005:
        return 'A previsão ficou praticamente igual à tendência.'
    acima = d > 0
    texto = f'A previsão ficou {num(abs(d))} t/ha {"acima" if acima else "abaixo"} da tendência.'
    nomes = [minusculo(c['rotulo']) for c in e['contribuicoes'] if (c['contribuicao_t_ha'] > 0) == acima][:2]
    alvo = 'a esse aumento' if acima else 'a essa redução'
    if len(nomes) == 2:
        texto += f' Os atributos mais associados {alvo} foram {nomes[0]} e {nomes[1]}.'
    elif nomes:
        texto += f' O atributo mais associado {alvo} foi {nomes[0]}.'
    return texto


# ----------------------------------------------------------------------------- abas
def aba_municipio(code, nome, ano):
    st.subheader(f'{nome}, safra {ano}')
    try:
        e = core.explicar(code, ano)
    except KeyError:
        st.info('Não há rendimento observado para este município nesta safra, por isso não há previsão avaliada.')
        st.altair_chart(grafico_series(core.historico(code), ano, {'observado_t_ha': 'Observado',
                                                                   'previsto_t_ha': 'Previsto',
                                                                   'tendencia_t_ha': 'Tendência'}), width='stretch')
        return

    erro = e['previsto_t_ha'] - e['observado_t_ha']
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Observado', f'{num(e["observado_t_ha"])} t/ha')
    c2.metric('Previsto', f'{num(e["previsto_t_ha"])} t/ha')
    c3.metric('Tendência', f'{num(e["tendencia_t_ha"])} t/ha')
    c4.metric('Erro (previsto − observado)', f'{num(erro, sinal=True)} t/ha',
              delta=f'{num(100 * erro / e["observado_t_ha"], 1, sinal=True)}%', delta_color='off', delta_arrow='off')

    st.markdown('##### Histórico 2011–2020')
    st.altair_chart(grafico_series(core.historico(code), ano, {'observado_t_ha': 'Observado',
                                                               'previsto_t_ha': 'Previsto',
                                                               'tendencia_t_ha': 'Tendência'}), width='stretch')

    st.markdown('##### Por que esta previsão?')
    st.write(frase(e))
    st.caption(f'O modelo prevê o desvio em relação à tendência: previsão = tendência ({num(e["tendencia_t_ha"])}) '
               f'+ desvio ({num(e["previsto_desvio_t_ha"], sinal=True)}) t/ha. O desvio parte do valor base do modelo '
               f'({num(e["base_t_ha"], sinal=True)} t/ha) e soma as contribuições SHAP abaixo.')
    contrib = pd.DataFrame(
        [{'rotulo': f'{c["rotulo"]} = {valor_atributo(c["valor_atributo"])}', 'valor': c['contribuicao_t_ha']}
         for c in e['contribuicoes']] + [{'rotulo': e['outros']['rotulo'], 'valor': e['outros']['contribuicao_t_ha']}])
    st.altair_chart(grafico_barras(contrib, 'Contribuição para o desvio em relação à tendência (t/ha)', 330),
                    width='stretch')

    st.markdown('##### Contribuição por grupo de atributos')
    grupos = core.contribuicao_por_grupo(code, ano)
    st.altair_chart(grafico_barras(pd.DataFrame({'rotulo': list(grupos), 'valor': list(grupos.values())}),
                                   'Soma das contribuições do grupo (t/ha)', 190), width='stretch')


def aba_regional(zona_padrao, ano_padrao, zonas):
    c1, c2 = st.columns(2)
    zona = c1.selectbox('Zona climática', zonas, index=zonas.index(zona_padrao), format_func=ZONAS.get, key='zona')
    ano = c2.selectbox('Safra', core.ANOS, index=core.ANOS.index(ano_padrao), key='safra_regional')
    r = core.resumo_zona_ano(zona, ano)
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric('Observado', f'{num(r["observado_t_ha"])} t/ha')
    m2.metric('Previsto', f'{num(r["previsto_t_ha"])} t/ha')
    m3.metric('Tendência', f'{num(r["tendencia_t_ha"])} t/ha')
    m4.metric('Municípios', milhar(r['n_municipios']))
    m5.metric('Área plantada', f'{milhar(r["area_ha"])} ha')
    st.altair_chart(grafico_series(serie_zona(zona), ano, {'observado_t_ha': 'Observado', 'previsto_t_ha': 'Previsto'}),
                    width='stretch')
    st.caption('Médias da zona ponderadas pela área plantada dos municípios com previsão em cada safra. '
               'A zona AF (3 municípios) está agrupada em AM.')


def aba_sobre():
    meta = dados().metadados
    met = core.metricas_gerais()
    prot = meta['protocolo']
    hp = prot['hiperparametros']
    st.markdown('##### Protocolo')
    st.markdown(
        f'- **Avaliação:** janela expansiva 2011–2020. Para cada safra t, o modelo é treinado só com as safras '
        f'2002 a t−1 e prevê t (previsões fora da amostra).\n'
        f'- **Modelo:** XGBoost (modelo geral, todas as zonas), hiperparâmetros do artigo original: '
        f'{hp["n_estimators"]} árvores, profundidade {hp["max_depth"]}, taxa de aprendizado {num(hp["learning_rate"], 1)}.\n'
        f'- **Tendência:** reta ajustada na média anual nacional ponderada pela área, usando só as safras de treino.\n'
        f'- **Atributos:** {meta["n_atributos"]}: clima e índices de vegetação de setembro a março, ONI, estado, '
        f'zona climática e rendimento da safra anterior sem tendência.\n'
        f'- **Explicação:** valores SHAP (TreeExplainer) do modelo de cada safra sobre as suas próprias previsões.')

    st.markdown('##### Desempenho (calculado a partir das previsões)')
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('R² municipal', num(met['R2'], 3))
    c2.metric('RMSE', f'{num(met["RMSE_t_ha"], 3)} t/ha')
    c3.metric('rRMSE', f'{num(met["rRMSE_pct"], 1)}%')
    c4.metric('R² agregado (zona × safra)', num(met['R2_agregado'], 3))
    st.caption(f'{milhar(met["n_linhas"])} previsões município-safra de {met["anos"][0]} a {met["anos"][-1]}; '
               f'o R² agregado usa {met["pares_zona_ano"]} pares zona × safra com médias ponderadas pela área.')

    st.markdown('##### Cobertura')
    st.markdown(f'{milhar(met["n_municipios"])} municípios. O conjunto original tem 1.243; os 10 ausentes não têm '
                'nenhum índice de vegetação (NDVI, EVI, CVI, GLI) em nenhuma safra e foram removidos antes da '
                'modelagem, em vez de terem esses valores inventados. Safras sem área plantada informada também '
                'ficam sem previsão.')

    st.markdown('##### Limitações')
    st.markdown('- Os valores SHAP descrevem associações aprendidas pelo modelo, não relações de causa e efeito.\n'
                '- A tendência linear não acompanha saltos de produtividade (por exemplo, 2017–2018), o que gera '
                'viés nos anos de salto.\n'
                '- Os dados vão até a safra 2020.')

    st.markdown('##### Fonte dos dados')
    st.markdown(f'von Bloh, M. et al. (2023). *Machine learning for soybean yield forecasting in Brazil*. '
                f'Agricultural and Forest Meteorology. DOI: [{DOI}](https://doi.org/{DOI}). '
                f'Arquivos gerados em {meta["data_geracao"][:10]}.')


# ----------------------------------------------------------------------------- página
def main():
    st.set_page_config(page_title=TITULO, page_icon='🌱', layout='wide')
    dados()
    mun = municipios()
    estados = sorted(mun['STATE'].unique(), key=lambda e: core.NOME_ESTADO[e])

    with st.sidebar:
        st.header('Seleção')
        estado = st.selectbox('Estado', estados, index=estados.index(ESTADO_PADRAO), format_func=core.NOME_ESTADO.get,
                              key='estado', on_change=lambda: st.session_state.pop('municipio', None))
        do_estado = mun[mun['STATE'] == estado]
        rotulos = dict(zip(do_estado['CODE'], do_estado['nome'] + ' (' + do_estado['UF'] + ')'))
        codes = list(do_estado['CODE'])
        padrao = do_estado.index[do_estado['nome'] == MUNICIPIO_PADRAO]
        code = st.selectbox('Município', codes, format_func=rotulos.get, key='municipio',
                            index=codes.index(do_estado.loc[padrao[0], 'CODE']) if len(padrao) else 0)
        ano = st.selectbox('Safra', core.ANOS, index=core.ANOS.index(SAFRA_PADRAO), key='safra')
        st.caption('Previsões fora da amostra: cada safra foi prevista por um modelo treinado apenas com safras '
                   'anteriores.')

    st.title(TITULO)
    aba1, aba2, aba3 = st.tabs(['Município', 'Visão regional', 'Sobre o modelo'])
    with aba1:
        aba_municipio(code, rotulos[code], ano)
    with aba2:
        aba_regional(mun.loc[mun['CODE'] == code, 'ZONA'].iat[0], ano, sorted(mun['ZONA'].unique()))
    with aba3:
        aba_sobre()


main()
