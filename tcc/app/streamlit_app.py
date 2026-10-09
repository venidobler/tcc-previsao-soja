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
LEGENDA_TENDENCIA = ('A tendência de cada safra é ajustada só com as safras anteriores; por isso ela muda de um ano '
                     'para outro.')

# paleta categórica (slots 1–3) para séries e par divergente para aumento/redução
COR_SERIE = {'Observado': '#2a78d6', 'Previsto': '#eb6834', 'Tendência': '#1baf7a'}
COR_EFEITO = {'Aumento': '#2a78d6', 'Redução': '#e34948'}
DESCRICAO_ZONA = {'AF': 'tropical úmido', 'AM': 'tropical de monção (inclui Af)', 'AW': 'tropical com inverno seco',
                  'CFA': 'subtropical úmido, verão quente', 'CFB': 'subtropical úmido, verão ameno',
                  'CWA': 'subtropical de inverno seco, verão quente', 'CWB': 'tropical de altitude, verão ameno'}


def rotulo_zona(zona):
    """Zona na notação Köppen com descrição, ex.: "Cfa: subtropical úmido, verão quente"."""
    return f'{core.nome_zona(zona)}: {DESCRICAO_ZONA.get(zona, "")}'.rstrip(': ')


# ----------------------------------------------------------------------------- formatação
def num(v, casas=2, sinal=False):
    """Vírgula decimal e sinal de menos tipográfico; valores que arredondam para zero viram 0,00 (sem sinal)."""
    v = round(float(v), casas) + 0.0  # + 0.0 transforma −0.0 em 0.0
    texto = f'{v:+.{casas}f}' if sinal and v != 0 else f'{v:.{casas}f}'
    return texto.replace('.', ',').replace('-', '−')


def milhar(v):
    return f'{v:,.0f}'.replace(',', '.')


def rotulo_contribuicao(c):
    """Dummies só com o nome; demais com valor (2 casas), faixa e percentil calculados no core."""
    if c['dummy']:
        return c['rotulo']
    return f'{c["rotulo"]} = {num(c["valor_atributo"])} ({c["faixa"]}, p{round(c["percentil"])})'


def eixo_decimal(casas=2):
    """Rótulos de eixo com vírgula decimal (zeros à direita removidos)."""
    return alt.Axis(labelExpr=f"replace(format(datum.value, '.{casas}~f'), '.', ',')")


def minusculo(rotulo):
    """Primeira letra minúscula, exceto siglas (GLI, NDVI, SPI-1, ONI...)."""
    letras = re.sub(r'[^A-Za-zÀ-ÿ]', '', rotulo.split(' ')[0])
    return rotulo if letras.isupper() else rotulo[0].lower() + rotulo[1:]


# Cor dos valores ao lado das barras = cor dos rótulos dos eixos. O tema do Streamlit pinta os eixos com
# colors.bodyText (#31333F no tema claro, #FAFAFA no escuro) e define o fundo do gráfico com a cor do tema,
# mas não colore marcas de texto. A escolha é feita no navegador, pela luminância do fundo (sinal
# "background" do Vega), e acompanha a troca de tema sem depender de st.context no Python.
COR_TEXTO_EIXO = {'expr': "!background || luminance(background) > 0.5 ? '#31333F' : '#FAFAFA'"}
ESTILO_VALOR = {'fontSize': 12, 'color': COR_TEXTO_EIXO}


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


def grafico_barras(df, titulo_x, px_por_barra=40, limite_rotulo=560):
    """Barras horizontais com sinal: df com 'rotulo', 'valor' (t/ha); ordem das linhas = ordem do df.

    Todas as camadas usam os mesmos dados e a mesma codificação de Y (ordem explícita), para que barras e
    rótulos fiquem alinhados num único eixo; os valores positivos e negativos são texto condicional, e não
    camadas filtradas (que dariam domínios de Y diferentes por camada).

    Altura = px_por_barra × n barras na área das barras. O autosize "fit-x" é obrigatório: sem ele o Streamlit
    injeta autosize "fit", que encaixa legenda e eixos dentro da altura e encolhe as barras."""
    df = df.assign(efeito=['Aumento' if v >= 0 else 'Redução' for v in df['valor']],
                   texto=[num(v, 2, sinal=True) for v in df['valor']])
    ordem = list(df['rotulo'])
    y = alt.Y('rotulo:N', sort=ordem, scale=alt.Scale(domain=ordem), title=None,
              axis=alt.Axis(labelOverlap=False, labelLimit=limite_rotulo))
    # folga de 15% em cada lado para o texto dos valores não invadir os rótulos do eixo Y
    lo, hi = min(df['valor'].min(), 0.0), max(df['valor'].max(), 0.0)
    folga = 0.15 * ((hi - lo) or 1.0)
    base = alt.Chart(df).encode(
        y=y, x=alt.X('valor:Q', title=titulo_x, axis=eixo_decimal(2),
                     scale=alt.Scale(domain=[lo - folga, hi + folga], nice=False)),
        tooltip=[alt.Tooltip('rotulo:N', title='Atributo'), alt.Tooltip('texto:N', title='Contribuição (t/ha)')])
    barras = base.mark_bar(height=22, cornerRadius=2).encode(
        color=alt.Color('efeito:N', scale=alt.Scale(domain=list(COR_EFEITO), range=list(COR_EFEITO.values())),
                        legend=alt.Legend(title=None, orient='top')))
    # valores a 4 px da ponta da barra: à direita dos positivos, à esquerda dos negativos
    pos = base.mark_text(align='left', dx=4, **ESTILO_VALOR).encode(
        text=alt.condition(alt.datum.valor >= 0, 'texto:N', alt.value('')))
    neg = base.mark_text(align='right', dx=-4, **ESTILO_VALOR).encode(
        text=alt.condition(alt.datum.valor < 0, 'texto:N', alt.value('')))
    zero = alt.Chart(df).mark_rule(color='#9a9a94').encode(x=alt.datum(0))
    return (barras + zero + pos + neg).properties(
        height=px_por_barra * len(df), autosize=alt.AutoSizeParams(type='fit-x', contains='padding'))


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
        st.caption(LEGENDA_TENDENCIA)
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
    st.caption(LEGENDA_TENDENCIA)

    st.markdown('##### Por que esta previsão?')
    st.write(frase(e))
    st.caption(f'O modelo prevê o desvio em relação à tendência: previsão = tendência ({num(e["tendencia_t_ha"])}) '
               f'+ desvio ({num(e["previsto_desvio_t_ha"], sinal=True)}) t/ha. O desvio parte do valor base do modelo '
               f'({num(e["base_t_ha"], sinal=True)} t/ha) e soma as contribuições SHAP abaixo.')
    contrib = pd.DataFrame(
        [{'rotulo': rotulo_contribuicao(c), 'valor': c['contribuicao_t_ha']}
         for c in e['contribuicoes']] + [{'rotulo': e['outros']['rotulo'], 'valor': e['outros']['contribuicao_t_ha']}])
    st.altair_chart(grafico_barras(contrib, 'Contribuição para o desvio em relação à tendência (t/ha)'),
                    width='stretch')

    st.markdown('##### Contribuição por grupo de atributos')
    grupos = core.contribuicao_por_grupo(code, ano)
    st.altair_chart(grafico_barras(pd.DataFrame({'rotulo': list(grupos), 'valor': list(grupos.values())}),
                                   'Soma das contribuições do grupo (t/ha)', px_por_barra=45, limite_rotulo=250),
                    width='stretch')


def aba_regional(zona_padrao, ano_padrao, zonas):
    c1, c2 = st.columns(2)
    zona = c1.selectbox('Zona climática', zonas, index=zonas.index(zona_padrao), format_func=rotulo_zona, key='zona')
    ano = c2.selectbox('Safra', core.ANOS, index=core.ANOS.index(ano_padrao), key='safra_regional')
    r = core.resumo_zona_ano(zona, ano)
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric('Observado', f'{num(r["observado_t_ha"])} t/ha')
    m2.metric('Previsto', f'{num(r["previsto_t_ha"])} t/ha')
    m3.metric('Tendência (geral)', f'{num(r["tendencia_t_ha"])} t/ha')
    m4.metric('Municípios', milhar(r['n_municipios']))
    m5.metric('Área plantada', f'{milhar(r["area_ha"])} ha')
    st.altair_chart(grafico_series(serie_zona(zona), ano, {'observado_t_ha': 'Observado', 'previsto_t_ha': 'Previsto'}),
                    width='stretch')
    st.caption('Médias da zona ponderadas pela área plantada dos municípios com previsão em cada safra. '
               'A zona Af (3 municípios) está agrupada em Am.')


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
        f'- **{meta["n_atributos"]} atributos:** clima e índices de vegetação de setembro a março, ONI, estado, '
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


if __name__ == '__main__':
    main()
