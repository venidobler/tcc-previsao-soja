"""
Refaz duas figuras do artigo para a largura útil do template SBC (15 cm), com texto mínimo de 9 pt:
  c_beeswarm_top15.pdf              beeswarm das 15 principais (shap.plots.beeswarm, fontes ajustadas)
  d_waterfall_tupancireta_2012.pdf  8 maiores contribuições + "Outros N atributos"

O waterfall é desenhado direto com matplotlib seguindo a convenção do shap (parte de E[f(X)] na base e
acumula até f(x) no topo), porque shap.plots.waterfall fixa 8 polegadas e 12–13 pt e decide a posição dos
valores para esse tamanho. Os valores SHAP são os mesmos (TreeExplainer do modelo final, fora da amostra).
A largura da figura é ajustada até a caixa recortada (bbox_inches="tight") medir exatamente 15 cm.

Uso:  .venv/Scripts/python.exe tcc/07_figuras_15cm.py
"""
import importlib
import io
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from matplotlib.patches import FancyArrow
from matplotlib.text import Text

sys.path.insert(0, str(Path(__file__).resolve().parent))
m06 = importlib.import_module('06_artigo')  # rótulos em português, vírgula decimal, configuração final
m05, m02, plt = m06.m05, m06.m02, m06.plt

LARGURA_CM = 15.0
FONTE = 9
PAD_POL = 0.02
TOP_WATERFALL = 8
POSITIVO, NEGATIVO = '#ff0051', '#008bfb'  # cores do shap


def shap_fora_da_amostra():
    base_c2, base_lag, zona_de = m05.carregar()
    _, _, guardados = m05.avaliar(base_lag, base_c2, zona_de, 'janela', m06.PARAMS_FINAIS, m06.REGRA_FINAL,
                                  guardar=True)
    valores, X, meta = [], [], []
    for _, est, X_test, p in guardados:
        exp = shap.TreeExplainer(est)(X_test)
        valores.append(pd.DataFrame(exp.values / 1000, columns=X_test.columns))
        X.append(X_test.reset_index(drop=True))
        meta.append(p.reset_index(drop=True).assign(
            BASE_SHAP=np.broadcast_to(np.asarray(exp.base_values, dtype=float) / 1000, len(X_test))))
    return pd.concat(valores, ignore_index=True), pd.concat(X, ignore_index=True), pd.concat(meta, ignore_index=True)


def virgula(v, casas):
    return f'{v:.{casas}f}'.replace('.', ',').replace('-', '−')


def ajustar_largura(fig):
    """Ajusta a largura da figura até o PDF recortado (com o pad) medir LARGURA_CM."""
    alvo = LARGURA_CM / 2.54

    def largura_recortada():
        """Largura da página do PDF recortado (o backend PDF mede o texto diferente do Agg)."""
        buf = io.BytesIO()
        fig.savefig(buf, format='pdf', bbox_inches='tight', pad_inches=PAD_POL)
        caixa = re.search(rb'/MediaBox \[\s*([\d.]+) [\d.]+ ([\d.]+)', buf.getvalue())
        return (float(caixa.group(2)) - float(caixa.group(1))) / 72

    # a largura recortada cresce linearmente com a da figura (texto fixo, eixos esticam): passo da secante
    w0, b0 = fig.get_figwidth(), largura_recortada()
    fig.set_figwidth(w0 + alvo - b0)
    w1, b1 = fig.get_figwidth(), largura_recortada()
    for _ in range(8):
        if abs(b1 - alvo) < 1e-4 or b1 == b0:
            break
        w0, b0, w1 = w1, b1, w1 + (alvo - b1) * (w1 - w0) / (b1 - b0)
        fig.set_figwidth(w1)
        b1 = largura_recortada()


def menor_fonte(fig):
    return min(t.get_fontsize() for t in fig.findobj(Text) if t.get_text().strip() and t.get_visible())


def salvar(fig, nome):
    ajustar_largura(fig)
    caminho = m06.FIGS / nome
    fig.savefig(caminho, bbox_inches='tight', pad_inches=PAD_POL)
    fig.savefig(str(caminho).replace('.pdf', '.png'), bbox_inches='tight', pad_inches=PAD_POL, dpi=150)
    plt.close(fig)
    return caminho


def beeswarm(valores, X, meta):
    top = valores.abs().mean().sort_values(ascending=False).index[:15]
    exp = shap.Explanation(values=valores[top].to_numpy(), base_values=meta['BASE_SHAP'].to_numpy(),
                           data=X[top].to_numpy(), feature_names=[m06.rotulo(f) for f in top])
    shap.plots.beeswarm(exp, max_display=15, show=False, plot_size=(LARGURA_CM / 2.54, 4.2),
                        color_bar_label='Valor do atributo')
    fig = plt.gcf()
    m06.decimal_virgula(fig)
    m06.fontes(fig, FONTE)
    return fig


def waterfall(valores, X, meta):
    sel = meta[(meta['STATE'] == 'RIO_GRANDE_DO_SUL') & (meta['HARVESTED'] == 2012)]
    i = sel['SOY_AREA'].idxmax()
    v, x, base = valores.loc[i], X.loc[i], meta.at[i, 'BASE_SHAP']
    ordem = v.abs().sort_values(ascending=False).index
    top, resto = ordem[:TOP_WATERFALL], ordem[TOP_WATERFALL:]

    def valor_atributo(f):
        a = x[f]
        return str(int(a)) if float(a).is_integer() else virgula(a, 1 if abs(a) >= 100 else 3)

    # de cima para baixo: maiores contribuições e, por último, o agrupamento do resto
    linhas = [(f'{valor_atributo(f)} = {m06.rotulo(f)}', v[f]) for f in top]
    linhas.append((f'Outros {len(resto)} atributos', v[resto].sum()))
    n = len(linhas)

    fig, ax = plt.subplots(figsize=(LARGURA_CM / 2.54, 0.36 * n + 0.9))
    inicio = base
    pontas = []
    for k, (_, val) in enumerate(reversed(linhas)):  # de baixo para cima, partindo de E[f(X)]
        y = k
        pontas.append((y, inicio, val))
        inicio += val
    fx = inicio
    extremos = [base, fx] + [s for _, s, _ in pontas] + [s + d for _, s, d in pontas]
    amplitude = max(extremos) - min(extremos)

    for y, s, d in pontas:
        cor = POSITIVO if d > 0 else NEGATIVO
        cabeca = min(abs(d), 0.04 * amplitude)
        ax.add_patch(FancyArrow(s, y, d, 0, width=0.55, head_width=0.55, head_length=cabeca,
                                length_includes_head=True, color=cor, lw=0))
        ax.text(s + d + (0.01 if d > 0 else -0.01) * amplitude, y, ('+' if d > 0 else '') + virgula(d, 2),
                ha='left' if d > 0 else 'right', va='center', fontsize=FONTE, color=cor)
    for y in range(n):
        ax.axhline(y, color=m02.GRADE, lw=0.5, ls=':', zorder=0)
    # linhas de referência só na faixa das barras, para não cruzar os rótulos de f(x) e E[f(X)]
    ax.plot([base, base], [-0.5, n - 0.5], color=m02.TINTA_2, lw=0.6, ls='--', zorder=0)
    ax.plot([fx, fx], [-0.5, n - 0.5], color=m02.TINTA_2, lw=0.6, ls='--', zorder=0)
    ax.text(fx, n - 0.45, f'f(x) = {virgula(fx, 3)}', ha='center', va='bottom', fontsize=FONTE, color=m02.TINTA)
    ax.text(base, -0.55, f'E[f(X)] = {virgula(base, 3)}', ha='center', va='top', fontsize=FONTE, color=m02.TINTA)

    ax.set_yticks(range(n), [r for r, _ in reversed(linhas)], fontsize=FONTE)
    ax.set_ylim(-1.3, n + 0.15)
    ax.set_xlim(min(extremos) - 0.24 * amplitude, max(extremos) + 0.12 * amplitude)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda t, _: f'{t:g}'.replace('.', ',').replace('-', '−')))
    ax.set_xlabel('Contribuição SHAP para o desvio da tendência (t/ha)', fontsize=FONTE)
    ax.tick_params(axis='x', labelsize=FONTE, colors=m02.TINTA_2, length=0)
    ax.tick_params(axis='y', length=0, colors=m02.TINTA)
    for lado in ['top', 'right', 'left']:
        ax.spines[lado].set_visible(False)
    ax.spines['bottom'].set_color(m02.GRADE)
    r = meta.loc[i]
    resumo = {'municipio': r['COUNTY'], 'base': base, 'fx': fx, 'saida_modelo': r['PRED_ALVO'] / 1000,
              'tendencia': r['YIELD_TREND'] / 1000, 'previsto': r['PRED_YIELD'] / 1000,
              'observado': r['YIELD'] / 1000, 'outros_n': len(resto)}
    return fig, resumo


def tamanho_pdf_cm(caminho):
    caixa = re.search(rb'/MediaBox \[\s*([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+)\s*\]', caminho.read_bytes())
    larg, alt = float(caixa.group(3)) - float(caixa.group(1)), float(caixa.group(4)) - float(caixa.group(2))
    return larg / 72 * 2.54, alt / 72 * 2.54


def main():
    valores, X, meta = shap_fora_da_amostra()
    for nome, criar in [('c_beeswarm_top15.pdf', lambda: (beeswarm(valores, X, meta), None)),
                        ('d_waterfall_tupancireta_2012.pdf', lambda: waterfall(valores, X, meta))]:
        fig, info = criar()
        fonte = menor_fonte(fig)
        caminho = salvar(fig, nome)
        larg, alt = tamanho_pdf_cm(caminho)
        print(f'{nome}: {larg:.2f} × {alt:.2f} cm; menor fonte {fonte:g} pt')
        if info:
            print(f'  conferência: f(x) {info["fx"]:.4f} = saída do modelo {info["saida_modelo"]:.4f} t/ha; '
                  f'outros {info["outros_n"]} atributos; tendência {info["tendencia"]:.3f}, '
                  f'previsto {info["previsto"]:.3f}, observado {info["observado"]:.3f}')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
