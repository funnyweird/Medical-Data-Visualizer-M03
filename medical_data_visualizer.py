import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# 1) Ler o CSV base. Quero tudo em um DF só pra facilitar a vida.
df = pd.read_csv('medical_examination.csv')

# 2) Criar coluna 'overweight' a partir do IMC.
#    IMC = peso / (altura_em_metros ** 2). Se IMC > 25 => 1 (acima do peso), senão 0.
bmi = df['weight'] / ((df['height'] / 100) ** 2)
df['overweight'] = (bmi > 25).astype(int)

# 3) Normalizar 'cholesterol' e 'gluc':
#    1 vira 0 (bom), qualquer valor >1 vira 1 (ruim). Fica binário e simples de visualizar.
df['cholesterol'] = (df['cholesterol'] > 1).astype(int)
df['gluc'] = (df['gluc'] > 1).astype(int)


# 4) Função do gráfico categórico (catplot). A ideia é: “derreter” e contar 0/1 por cardio.
def draw_cat_plot():
    # 5) Transformar em formato longo com as colunas que quero comparar (variáveis de estilo de vida).
    df_cat = pd.melt(
        df,
        id_vars=['cardio'],
        value_vars=['cholesterol', 'gluc', 'smoke', 'alco', 'active', 'overweight']
    )

    # 6) Agrupar e contar quantas ocorrências tem de cada valor (0/1) por variável e por cardio.
    df_cat = (
        df_cat
        .groupby(['cardio', 'variable', 'value'])
        .size()
        .reset_index(name='total')
    )

    # 7) Construir o catplot com barras: eixo x = variável, y = total, cor por value (0/1), colunas por cardio.
    g = sns.catplot(
        data=df_cat,
        x='variable',
        y='total',
        hue='value',
        col='cardio',
        kind='bar'
    )

    # 8) Ajustar rótulos. Quero claro e sem firula.
    g.set_axis_labels("variable", "total")
    g._legend.set_title("value")
    fig = g.fig  # pegar a figura do FacetGrid

    # 9) Salvar imagem como pede o projeto.
    fig.savefig('catplot.png')
    return fig


# 10) Função do heatmap (matriz de correlação depois de limpar dados).
def draw_heat_map():
    # 11) Limpeza:
    #     - pressão diastólica não pode ser maior que sistólica
    #     - remover outliers extremos de altura e peso (2.5% e 97.5%)
    df_heat = df[
        (df['ap_lo'] <= df['ap_hi']) &
        (df['height'] >= df['height'].quantile(0.025)) &
        (df['height'] <= df['height'].quantile(0.975)) &
        (df['weight'] >= df['weight'].quantile(0.025)) &
        (df['weight'] <= df['weight'].quantile(0.975))
    ]

    # 12) Calcular a matriz de correlação no DF já limpo.
    corr = df_heat.corr()

    # 13) Criar máscara pro triângulo superior (não preciso duplicar a informação).
    mask = np.triu(np.ones_like(corr, dtype=bool))

    # 14) Preparar figura e eixo com um tamanho confortável pra leitura.
    fig, ax = plt.subplots(figsize=(12, 8))

    # 15) Plotar o heatmap com anotações simples, centralizando em 0 e com linhas separadoras.
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".1f",
        center=0,
        square=True,
        linewidths=.5,
        cbar_kws={'shrink': .5},
        ax=ax
    )

    # 16) Salvar imagem como pede o projeto.
    fig.savefig('heatmap.png')
    return fig
