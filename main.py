# %%
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# %%
df = pd.read_csv('data/B2W-Reviews01.csv')
# %%

df.head()

df.info()

df.describe()

# %%
# Quantidade de reviews vazias
(df['review_text'].str.strip() == '').sum()
df['review_text'].isna().sum()

# Quantidade de rating vazios
print(df['overall_rating'].isnull().sum())
# %%

# Registros completamente duplicados
df.duplicated().sum()

# Textos repetidos, desconsiderando valores nulos
df['review_text'].dropna().duplicated().sum()
# %%
# Textos mesmas reviews mas com notas diferentes
conflitos = df.groupby('review_text')['overall_rating'].nunique() # Agrupa por review e pega quantidade de valores unicos

# Filtro para pegar mais de uma nota conflitantes
texto_conflitos = conflitos[conflitos > 1]

df[df['review_text'].isin(texto_conflitos.index)]

# -=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=
# ANALISE DISTRIBUICAO
# %%
freq_abs = df['overall_rating'].value_counts()
freq_acum = freq_abs.cumsum()
freq_pct = df['overall_rating'].value_counts(normalize=True)
freq_acum_pct = freq_pct.cumsum()

df_notas = pd.DataFrame(
    {
    'Notas absolutas' : freq_abs,
    'Notas acumuladas' : freq_acum,
    '%' : (freq_pct * 100).round(2),
    ' "%" acum' : (freq_acum_pct * 100).round(2)
    }
)

# %%
# Gráfico de barras para compreender sua distribuicao de frequencia de notas
df_plot = df_notas.reset_index()

sns.barplot(data= df_plot, x='overall_rating', y='Notas absolutas')
plt.show()

# %%

# Exibir exemplos de notas 1 e 5 estrelas
review_nota_1 = df[df['overall_rating'] == 1]
review_nota_1['review_text'].sample(5)

review_nota_5 = df[df['overall_rating'] == 5]
review_nota_5['review_text'].sample(5)
# %%

# -----=-=-=-=-=-=-=-=-=-=-=-=-=-= FEATURE ENGINEERING -=--=-=-=-=-=-=-=-=-=-=-=-=-=

df_nlp = df[['review_text', 'overall_rating']].copy()
# %%

# Adiconar NAN para strings vazias
df_nlp = df_nlp.replace(r'^\s*$', np.nan, regex=True).dropna()

# Remover avalicao 3
df_nlp = df_nlp[df_nlp['overall_rating'] != 3].copy()

# %%
sentiment = {
    1: 0,
    2: 0,
    4: 1,
    5: 1
}

df_nlp['sentiment'] = df_nlp['overall_rating'].map(sentiment)



# %%

# %%
freq_abs = df_nlp['sentiment'].value_counts().sort_index()
freq_pct = df_nlp['sentiment'].value_counts(normalize=True).sort_index()

df_sentiment = pd.DataFrame(
    {
    'frequencia abs' : freq_abs,
    '%' : (freq_pct * 100).round(2),
    }
)
sns.barplot(
    data=df_sentiment.reset_index(),
    x='sentiment',
    y='frequencia abs'
)

plt.xticks([0, 1], ['Negativo', 'Positivo'])
plt.xlabel('Sentimento')
plt.ylabel('Quantidade de avaliações')
plt.title('Distribuição das classes de sentimento')
plt.show()
# %%
# Investigar conflitos de classes
# Textos iguais com sentimento diferente

sentimento_diferente = df_nlp.groupby('review_text')['sentiment'].nunique()

conflito_sentimento = sentimento_diferente[sentimento_diferente > 1]

df_nlp[df_nlp['review_text'].isin(conflito_sentimento.index)]
# %% CRIANDO VARIAVEIS DE CONTAGEM DE PALAVRAS

df_nlp['char_count'] = df_nlp['review_text'].str.len()

df_nlp['word_count'] = df_nlp['review_text'].str.split().str.len()

df_nlp['avg_word_lenght'] = df_nlp['review_text'].str.split().apply(
    lambda x: sum(len(palavra) for palavra in x)/len(x)
)

df_nlp['unique_word_count'] = df_nlp['review_text'].str.split(" ").apply(
    lambda x: len(set(x)))

df_nlp
# %%
# Analise Estatistica Textual

df_nlp.groupby('sentiment')['word_count'].agg(
    ['mean', 'median', 'std', 'skew']
)
# %%
plt.xticks([0, 1], ['Negativo', 'Positivo'])
sns.histplot(df_nlp, x='sentiment', y='word_count', bins=15, kde=True)
plt.title("Sentimento X Word Count")
plt.xlabel("Sentiment")
plt.ylabel("Word count")
plt.show()

# %% BOXPLOT 
plt.xticks([0, 1], ['Negativo', 'Positivo'])
sns.boxplot(df_nlp, x='sentiment', y='word_count')
plt.title("Sentimento X Word Count")
plt.xlabel("Sentiment")
plt.ylabel("Word count")
plt.show()

