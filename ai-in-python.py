model = DecisionTreeClassifier(random_state=42, max_depth=2)
model.fit(X_train, y_train)

# Extract the rules
rules = export_text(model, feature_names=list(X_train.columns))
print(rules)

y_pred = model.predict(X_test)

# Compute accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.2f}")

_______________________________________

# Standardize the training data
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
model = LinearRegression()

# Fit the model h0mmmmo
model = model.fit(X_train_scaled, y_train)
# Derive coefficients
coefficients = model.coef_
feature_names = X_train.columns

# Plot coefficients
plt.bar(X_train.columns, coefficients)
plt.show()

_____________________________________

scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)

model = LogisticRegression()
model.fit(X_train_scaled, y_train)

# Derive coefficients
coefficients = model.coef_[0]
feature_names = X_train.columns

# Plot coefficients
plt.bar(feature_names, coefficients)
plt.show()

_____________________________________

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# Derive feature importances
feature_importances = model.feature_importances_
feature_names = X_train.columns

# Plot the feature importances
plt.barh(X_train.columns, model.feature_importances_)
plt.show()

_____________________________________

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Derive feature importances
feature_importances = model.feature_importances_

# Plot the feature importances
plt.bar(X_train.columns, model.feature_importances_)
plt.show()

_____________________________________

from sklearn.neural_network import MLPClassifier
from sklearn.inspection import permutation_importance

model = MLPClassifier(hidden_layer_sizes=(10), random_state=1)
model.fit(X, y)

# Compute the permutation importance
result = permutation_importance(model, X, y, n_repeats=10, random_state=1)

# Plot feature importances
plt.bar(X.columns, result.importances_mean)
plt.xticks(rotation=45)
plt.show()

_____________________________________

from sklearn.inspection import permutation_importance

# Extract and store model coefficients
coefficients = model.coef_[0]

# Compute permutation importance on the test set
perm_importance = permutation_importance(model, X, y, n_repeats=20, random_state=1)

# Compute the average permutation importance
avg_perm_importance = perm_importance.importances_mean

plot_importances(coefficients, avg_perm_importance)

_____________________________________

import shap

# Create a SHAP Tree Explainer
explainer = shap.TreeExplainer(model)

# Calculate SHAP values
shap_values = explainer.shap_values(X)

# Calculate mean absolute SHAP values
mean_abs_shap = np.abs(shap_values).mean(axis=0)

plt.bar(X.columns, mean_abs_shap)
plt.title('Mean Absolute SHAP Values for RandomForest')
plt.xticks(rotation=45)
plt.show()

_____________________________________

import shap

# Create a SHAP Tree Explainer
explainer = shap.TreeExplainer(model)

# Calculate SHAP values
shap_values = explainer.shap_values(X)

# Calculate mean absolute SHAP values
mean_abs_shap = np.abs(shap_values[:,:,1]).mean(axis=0)
plt.bar(X.columns, mean_abs_shap)
plt.title('Mean Absolute SHAP Values for RandomForest')
plt.xticks(rotation=45)
plt.show()

_____________________________________

import shap

# Create a SHAP Kernel Explainer
explainer = shap.KernelExplainer(model.predict, shap.kmeans(X, 10))

# Calculate SHAP values
shap_values = explainer.shap_values(X)

# Calculate mean absolute SHAP values
mean_abs_shap = np.abs(shap_values).mean(axis=0)

plt.bar(X.columns, mean_abs_shap)
plt.title('Mean Absolute SHAP Values for MLPRegressor')
plt.xticks(rotation=45)
plt.show()

_____________________________________

import shap

# Create a SHAP Kernel Explainer
explainer = shap.KernelExplainer(model.predict_proba, shap.kmeans(X, 10))

# Calculate SHAP values
shap_values = explainer.shap_values(X)

# Calculate mean absolute SHAP values
mean_abs_shap = np.abs(shap_values[:,:,1]).mean(axis=0)
plt.bar(X.columns, mean_abs_shap)
plt.title('Mean Absolute SHAP Values for MLPClassifier')
plt.xticks(rotation=45)
plt.show()

_____________________________________

import shap

# Extract model coefficients
coefficients = model.coef_[0]

# Compute SHAP values
explainer = shap.KernelExplainer(model.predict_proba, shap.kmeans(X, 10))
shap_values = explainer.shap_values(X)

# Calculate mean absolute SHAP values
mean_abs_shap = np.abs(shap_values[:,:,1]).mean(axis=0)

plot_importances(coefficients, mean_abs_shap)

_____________________________________

model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

# Derive shap values
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_train)

# Plot the feature importance plot
shap.summary_plot(shap_values, X_train, plot_type="bar")

_____________________________________

model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

# Derive shap values
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_train)
# Plot the beeswarm plot
shap.summary_plot(shap_values, X_train, plot_type="dot")

_____________________________________

from sklearn.ensemble import RandomForestRegressor
import shap

model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

# Generate the partial dependence plot for CGPA
shap.partial_dependence_plot('CGPA', model.predict, X_train)

_____________________________________

from sklearn.ensemble import RandomForestRegressor
import shap

model = RandomForestRegressor(random_state=42)

# Train the model
model.fit(X_train, y_train)

# Generate the partial dependence plot for University Rating
shap.partial_dependence_plot('University Rating', model.predict, X_train)

______________________________________

import shap

# Create the SHAP explainer using kmeans centroids
explainer = shap.KernelExplainer(model.predict_proba, shap.kmeans(X, 10))

# Compute SHAP values for the first instance
shap_values = explainer.shap_values(X.iloc[0:1])

print(shap_values)

______________________________________

import shap

# Create a kmeans representation of the dataset
kmeans_representation = shap.kmeans(X, 10)

# Initialize the KernelExplainer with the kmeans representation
explainer = shap.KernelExplainer(model.predict_proba, kmeans_representation)

shap_values = explainer.shap_values(X.iloc[0,:])

print(shap_values)

___________

import shap

# Create the SHAP explainer
explainer = shap.KernelExplainer(model.predict_proba, shap.kmeans(X, 10))

# Compute SHAP values for the first instance in the test dataset
shap_values = explainer.shap_values(X.iloc[0,:])

# Plot the SHAP values using a waterfall plot
shap.waterfall_plot(shap.Explanation(values=shap_values[:, 1], 
                                    base_values=explainer.expected_value[1], 
                                    data=X.iloc[0,:], 
                                    feature_names=X.columns))

______________________________________

from lime.lime_tabular import LimeTabularExplainer

sample_data_point = X.iloc[2, :]

# Create the explainer
explainer = LimeTabularExplainer(X.values, feature_names=X.columns, mode='regression')


# Generate the explanation
exp = explainer.explain_instance(sample_data_point.values, model.predict)

# Display the explanation
exp.as_pyplot_figure()
plt.show()

______________________________________

from lime.lime_tabular import LimeTabularExplainer

sample_data_point = X.iloc[2, :]

explainer = LimeTabularExplainer(X.values, feature_names=X.columns, mode='classification')

# Generate the explanation
exp = explainer.explain_instance(sample_data_point.values, model.predict_proba)

# Display the explanation
exp.as_pyplot_figure()
plt.show()

______________________________________

from lime.lime_text import LimeTextExplainer

text_instance = "Amazing battery life and the camera quality is perfect! I highly recommend this smartphone."

# Create a LIME text explainer
explainer = LimeTextExplainer()

# Generate the explanation
exp = explainer.explain_instance(text_instance, model_predict, num_features=5)

# Display the explanation
exp.as_pyplot_figure()
plt.show()

______________________________________

from lime import lime_image
np.random.seed(10)

# Create a LIME explainer
explainer = lime_image.LimeImageExplainer()

# Generate the explanation
explanation = explainer.explain_instance(image, model_predict, hide_color=0, num_samples=50)

# Display the explanation
temp, _ = explanation.get_image_and_mask(explanation.top_labels[0], hide_rest=True)
plt.imshow(temp)
plt.title('LIME Explanation')
plt.axis('off')
plt.show()

______________________________________

# Calculate SHAP values and feature importance for model1
explainer1 = shap.TreeExplainer(model1)
shap_values1 = explainer1.shap_values(X1)
feature_importance1 = np.mean(np.abs(shap_values1), axis=0)

# Calculate SHAP values and feature importance for model2
explainer2 = shap.TreeExplainer(model2)
shap_values2 = explainer2.shap_values(X2)
feature_importance2 = np.mean(np.abs(shap_values2), axis=0)

# Consistency calculation
consistency = cosine_similarity([feature_importance1], [feature_importance2])
print("Consistency between SHAP values:", consistency)

_______________________________________


original_prediction = model.predict_proba(X_instance)[0, 1]
print(f"Original prediction: {original_prediction}")

# Change the gender value to 0 
X_instance['gender'] = 0

# Generate the new prediction
new_prediction = model.predict_proba(X_instance)[0, 1]
print(f"Prediction after perturbing 'gender': {new_prediction}")

# Estimate faithfulness
faithfulness_score = np.abs(original_prediction - new_prediction)
print(f"Local Faithfulness Score: {faithfulness_score}")

_______________________________________


kmeans = KMeans(n_clusters=5, random_state=10, n_init=10).fit(X)
# Derive the original silhouette score
original_score = silhouette_score(X, kmeans.labels_)

for i in range(X.shape[1]):
  	# Remove feature at index i
    X_reduced = np.delete(X, i, axis=1)
    kmeans.fit(X_reduced)
    # Compute the new silhouette score
    new_score = silhouette_score(X_reduced, kmeans.labels_)
    # Compute the feature's impact
    impact = original_score - new_score
    print(f'Feature {column_names[i]}: Impact = {impact}')

_______________________________________

kmeans = KMeans(n_clusters=5, random_state=10, n_init=10).fit(X)
# Derive original clusters
original_clusters = kmeans.predict(X)

for i in range(X.shape[1]):
  	# Remove feature at index i
    X_reduced = np.delete(X, i, axis=1)
    # Derive reduced clusters
    reduced_clusters = kmeans.fit_predict(X_reduced)
    # Derive feature importance
    importance = 1 - adjusted_rand_score(original_clusters, reduced_clusters)
    print(f'{column_names[i]}: {importance}')

________________________________________


prompt = """Classify the following review as positive or negative. 
You should reply with either "positive" or "negative", nothing else.
Review: 'The coffee was excellent, but the service left much to be desired.'"""

responses = []
for i in range(5):
    sentiment = get_response(prompt)
    # Append the response to the responses list
    responses.append(sentiment.lower())

# Compute the confidence for each sentiment
confidence = {
    'positive': responses.count('positive') / len(responses),
    'negative': responses.count('negative') / len(responses)
}

print(confidence)

________________________________________

