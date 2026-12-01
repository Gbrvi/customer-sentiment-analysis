# %%
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# %%
df = pd.read_csv('B2W-Reviews01.csv')
# %%

df.head()

df.info()

df.describe()

# %%
# Quantidade de reviews vazias
(df['review_text'].str.strip() == '').sum()

# Quantidade de rating vazios
print(df['overall_rating'].isnull().sum())
# %%

# Quantidade de texto duplicados
print(df['review_text'].duplicated().sum())
# %%
# Textos mesmas reviews mas com notas diferentes
conflitos = df.groupby('review_text')['overall_rating'].nunique() # Agrupa por review e pega quantidade de valores unicos

# Filtro para pegar mais de uma nota conflitantes
texto_conflitos = conflitos[conflitos > 1]

df[df['review_text'].isin(texto_conflitos.index)]

# -=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=
# ANALISE DISTRIBUICAO
# %%
freq_abs = df['overall_rating'].value_counts().sort_index()
freq_acum = freq_abs.cumsum()
freq_pct = df['overall_rating'].value_counts(normalize=True).sort_index()
freq_acum_pct = freq_pct.cumsum()

df_notas = pd.DataFrame(
    {
    'Notas absolutas' : freq_abs,
    'Notas acumuladas' : freq_acum,
    '%' : (freq_pct * 100).round(2),
    ' "%" acum' : freq_acum_pct
    }
)

# %%
df_plot = df_notas.reset_index()

sns.barplot(data= df_plot, x='overall_rating', y='Notas absolutas')
plt.plot()

# %%

review_nota_1 = df[df['overall_rating'] == 1]
review_nota_1['review_text'].sample(5)

review_nota_5 = df[df['overall_rating'] == 5]
review_nota_5['review_text'].sample(5)
# %%
