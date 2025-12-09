from sklearn.cluster import KMeans

# Intertia measures clustering quality
model = KMeans(n_clusters=3)
model.fit(samples)
print(model.intertia_)

# clustiering the wines
model = KMeans(n_clusters=3)
model.fit_predict(samples)

# CLusters vs varieties
df = pd.DataFrame({'labels': labels, 'varieties': varieties})
ct = pd.crosstab(df['labels', df['varieties']])
print(ct)

