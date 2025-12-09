from sklearn.neighbors import KNeighborsClassifier

X = churn_df[["total_day_charge", "total_eve_charge"]].values
y = churn_df["churn"].values
print(X.shape, y.shape)

knn = KNeighborsClassifier(n_neighbors=15)
knn.fit(X, y)

X_new = np.array([[56.8, 17.5]
                  [24.4, 24.1]
                  [50.1, 10.9]])
print(X_new.shape)

predictions = knn.predict(X_new)
print('Precitions: {}'.format(predictions))


