# train_iris.py (örnek)
import joblib
from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder

X, y = load_iris(return_X_y=True)

encoder = LabelEncoder()
y_enc = encoder.fit_transform(y)

model = KNeighborsClassifier(n_neighbors=3)
model.fit(X, y_enc)

joblib.dump(model, "saved_models_ml/01.knn_with_iris_dataset.pkl")
joblib.dump(encoder, "saved_models_ml/02.iris_label_encoder.pkl")
