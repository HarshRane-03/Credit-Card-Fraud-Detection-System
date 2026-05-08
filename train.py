# %%
#importing libraries
import numpy as np
import pandas as pd

# %%
cc_data = pd.read_csv('creditcard.csv')


# %%
#copying the data to another variable
data = cc_data.copy()

# %%

# %%

# %%
# removing duplicates
data.drop_duplicates(inplace=True)
print(data.duplicated().sum())

# %%

# %%
# standardizing the column time and amount
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
data[['Time', 'Amount']] = scaler.fit_transform(data[['Time', 'Amount']])
data.head()

# %%
#splitting the data usning train test split with straified sampling
from sklearn.model_selection import train_test_split
X = data.drop('Class', axis=1)
Y = data['Class']
print(X.shape, Y.shape)
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42, stratify=Y)
print(X_train.shape, X_test.shape, Y_train.shape, Y_test.shape)


# %%
# using smote to handle the imbalance data
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)
X_train_resampled, Y_train_resampled = smote.fit_resample(X_train, Y_train)


# %%
#checking the number of samples in each class after resampling
print(len(Y_train_resampled[Y_train_resampled==1])) # minority
print(len(Y_train_resampled[Y_train_resampled==0])) # majority


# %%
# using XGBoost Classifier
from xgboost import XGBClassifier
model = XGBClassifier(random_state=42)
model.fit(X_train_resampled, Y_train_resampled)
# making predictions
Y_pred = model.predict(X_test)

# %%
# evaluating the model
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

cfm=confusion_matrix(Y_test,Y_pred)

print("Classification report:")

print(classification_report(Y_test,Y_pred))

acc=accuracy_score(Y_test,Y_pred)
print("Accuracy of the model: ",acc)

# %%
# print the scores on training and test set
print('Training set score: {:.4f}'.format(model.score(X_train, Y_train)))

print('Test set score: {:.4f}'.format(model.score(X_test, Y_test)))

# %%
model = XGBClassifier(random_state=42)
# using hyperparameter tuning to improve the XGBoost model
from sklearn.model_selection import GridSearchCV
# defining the parameter grid for hyperparameter tuning
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [3, 5],
    'learning_rate': [0.01, 0.1]
}
grid_search = GridSearchCV(estimator=model, param_grid=param_grid, cv=3, n_jobs=-1, verbose=2)

# %%
# fitting the grid search to the training data
grid_search.fit(X_train_resampled, Y_train_resampled)

# %%
# best parameters from grid search
print("Best parameters: ", grid_search.best_params_)
# grid search best score
print("Best score: ", grid_search.best_score_)
Y_pred_grid = grid_search.predict(X_test)
print(Y_pred_grid)

# %%
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

cfm=confusion_matrix(Y_test,Y_pred_grid)


print("Classification report:")

print(classification_report(Y_test,Y_pred_grid))

acc=accuracy_score(Y_test,Y_pred_grid)
print("Accuracy of the model: ",acc)

# %%
# using Joblib grid_search and scaler to save the model and scaler
import joblib
joblib.dump(grid_search, 'xgboost_grid_search_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

# %%



