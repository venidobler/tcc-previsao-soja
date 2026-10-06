"""
Baixa a lista oficial de municípios do IBGE e grava tcc/app/dados/municipios_ibge.json com
{codigo_ibge, nome, uf} por município; depois mostra o casamento com os municípios da ferramenta.

Fonte: https://servicodados.ibge.gov.br/api/v1/localidades/municipios

Uso:  .venv/Scripts/python.exe tcc/app/baixar_municipios_ibge.py
"""
import gzip
import json
import sys
import urllib.request
from pathlib import Path

import core

URL = 'https://servicodados.ibge.gov.br/api/v1/localidades/municipios'


def uf(m):
    """UF do município; alguns municípios novos vêm sem microrregião, então usa a região imediata."""
    if m.get('microrregiao'):
        return m['microrregiao']['mesorregiao']['UF']['sigla']
    return m['regiao-imediata']['regiao-intermediaria']['UF']['sigla']


def main():
    with urllib.request.urlopen(URL, timeout=60) as resp:
        conteudo = resp.read()
    if conteudo[:2] == b'\x1f\x8b':  # a API responde com gzip mesmo sem Accept-Encoding
        conteudo = gzip.decompress(conteudo)
    brutos = json.loads(conteudo.decode('utf-8'))
    municipios = sorted(({'codigo_ibge': m['id'], 'nome': m['nome'], 'uf': uf(m)} for m in brutos),
                        key=lambda m: (m['uf'], m['nome']))
    destino = core.DADOS / 'municipios_ibge.json'
    destino.write_text(json.dumps(municipios, ensure_ascii=False, indent=0), encoding='utf-8')
    print(f'{len(municipios)} municípios do IBGE gravados em {destino}')

    core.carregar.cache_clear()
    m = core.listar_municipios()
    sem = m[m['codigo_ibge'].isna()]
    print(f'Casaram com o IBGE: {len(m) - len(sem)} de {len(m)}')
    print(f'Não casaram ({len(sem)}), mantêm o nome do CSV:')
    for _, r in sem.iterrows():
        print(f'  {r["CODE"]}  {r["nome"]} ({r["UF"]})')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
