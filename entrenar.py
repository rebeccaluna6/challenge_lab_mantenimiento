import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. Cargar y limpiar el dataset
df = pd.read_csv("sensores_planta.csv").dropna()
print(f"Registros cargados después de limpieza: {len(df)}")

# 2. Separar variables predictoras (X) y variable objetivo (y)
columnas_features = ["temperatura_c", "vibracion_mms", "horas_operacion", "presion_psi"]
X = df[columnas_features]
y = df["estado"]

# 3. Dividir 80% entrenamiento y 20% prueba (stratify mantiene proporción de clases)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 4. Entrenar modelo Random Forest
modelo = RandomForestClassifier(n_estimators=100, random_state=42)
modelo.fit(X_train, y_train)

# 5. Evaluar precisión
y_pred = modelo.predict(X_test)
precision = accuracy_score(y_test, y_pred)
print(f"🎯 Precisión del modelo (Accuracy): {precision * 100:.2f}%")

# 6. Exportar modelo entrenado
if precision >= 0.80:
    joblib.dump(modelo, "modelo_mantenimiento.pkl")
    print("✅ Modelo exportado exitosamente como 'modelo_mantenimiento.pkl'")
else:
    print("⚠️ La precisión es menor al 80%. Revisa los datos antes de exportar.")
    