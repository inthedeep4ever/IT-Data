from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import pandas as pd

model = KMeans(n_clusters=3)
model.fit(samples)

labels = model.predict(samples)
print(labels)

xs = samples[:,0]
ys = samples[:,2]
plt.scatter(xs, ys, c=labels)
plt.show()

print(species)

df = pd.DataFrame({'labels': labels, 'species': species})
print(df)

ct = pd.crosstab(df['labels', df['species']])
print(ct)

