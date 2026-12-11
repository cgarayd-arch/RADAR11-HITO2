"""Backend RADAR / 11 - Proyecto 11, Hito 2.

Ejecutar desde la carpeta del proyecto:
    uvicorn api:app --reload
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy.stats import randint, uniform

BASE_DIR = Path(__file__).resolve().parent
HTML_FILE = BASE_DIR / "index_hito2_actualizado.html"
SEMILLA = 42
TOTAL_REGISTROS = 15_159
TOTAL_FRAUDES = 229

VARIABLES = [
    "monto",
    "promedio_usuario",
    "relacion_monto",
    "hora",
    "comercio_nuevo",
    "cambio_ciudad",
    "pais_distinto",
    "minutos_desde_ultima",
    "compras_ultimos_10",
    "dispositivo_nuevo",
]

app = FastAPI(title="RADAR / 11 - Detección de fraude", version="2.1")

# Si frontend y API están en dominios distintos, define CORS_ORIGINS
# como una lista separada por comas con los dominios autorizados.
# Para una demo académica se permite "*" si no se configura la variable.
_origenes = [x.strip() for x in os.getenv("CORS_ORIGINS", "*").split(",") if x.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origenes,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)
app.mount("/static", StaticFiles(directory=str(BASE_DIR)), name="static")

estado: dict[str, Any] = {
    "entrenando": False,
    "listo": False,
    "error": None,
    "metricas": None,
    "modelo": None,
    "importancias": None,
}
_lock = threading.Lock()


class Transaccion(BaseModel):
    monto: float = Field(gt=0)
    promedio_usuario: float = Field(gt=0)
    hora: int = Field(ge=0, le=23)
    minutos_desde_ultima: float = Field(ge=0)
    compras_ultimos_10: int = Field(ge=0)
    comercio_nuevo: int = Field(ge=0, le=1)
    cambio_ciudad: int = Field(ge=0, le=1)
    pais_distinto: int = Field(ge=0, le=1)
    dispositivo_nuevo: int = Field(ge=0, le=1)
    umbral: float = Field(default=0.50, gt=0, lt=1)


def generar_transacciones() -> tuple[pd.DataFrame, pd.Series]:
    """Genera datos sintéticos reproducibles; no son operaciones bancarias reales."""
    rng = np.random.default_rng(SEMILLA)
    n = TOTAL_REGISTROS

    promedio = np.clip(rng.lognormal(mean=4.1, sigma=0.65, size=n), 8, 2500)
    monto = np.clip(rng.lognormal(mean=4.0, sigma=0.9, size=n), 2, 9000)
    hora = rng.integers(0, 24, size=n)
    comercio_nuevo = rng.binomial(1, 0.13, size=n)
    cambio_ciudad = rng.binomial(1, 0.09, size=n)
    pais_distinto = rng.binomial(1, 0.025, size=n)
    minutos = np.clip(rng.exponential(scale=85, size=n), 0, 720)
    compras = np.clip(rng.poisson(lam=1.1, size=n), 0, 10)
    dispositivo = rng.binomial(1, 0.12, size=n)
    relacion = monto / np.maximum(promedio, 1)

    # Puntaje de riesgo sintético para construir una clase minoritaria controlada.
    riesgo = (
        1.05 * np.log1p(relacion)
        + 1.35 * comercio_nuevo
        + 1.55 * cambio_ciudad
        + 2.05 * pais_distinto
        + 1.15 * dispositivo
        + 0.42 * (hora <= 5)
        + 0.35 * (compras >= 4)
        + 0.28 * (minutos < 5)
        + 0.20 * (monto > 800)
        + rng.normal(0, 0.55, size=n)
    )
    indices_fraude = np.argpartition(riesgo, -TOTAL_FRAUDES)[-TOTAL_FRAUDES:]
    y = np.zeros(n, dtype=int)
    y[indices_fraude] = 1

    X = pd.DataFrame({
        "monto": monto,
        "promedio_usuario": promedio,
        "relacion_monto": relacion,
        "hora": hora,
        "comercio_nuevo": comercio_nuevo,
        "cambio_ciudad": cambio_ciudad,
        "pais_distinto": pais_distinto,
        "minutos_desde_ultima": minutos,
        "compras_ultimos_10": compras,
        "dispositivo_nuevo": dispositivo,
    })
    return X[VARIABLES], pd.Series(y, name="es_fraude")


def calcular_metricas(y_real: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "precision": float(precision_score(y_real, y_pred, zero_division=0)),
        "recall": float(recall_score(y_real, y_pred, zero_division=0)),
        "f1": float(f1_score(y_real, y_pred, zero_division=0)),
    }


def entrenar_y_calcular() -> None:
    with _lock:
        estado.update(entrenando=True, listo=False, error=None)
    try:
        X, y = generar_transacciones()
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=SEMILLA, stratify=y
        )

        # DBSCAN: se ajusta con una muestra de hasta 5,000 registros de entrenamiento.
        n_muestra = min(5000, len(X_train))
        muestra_idx = X_train.sample(n=n_muestra, random_state=SEMILLA).index
        escalador_db = StandardScaler().fit(X_train.loc[muestra_idx])
        X_db_train = escalador_db.transform(X_train.loc[muestra_idx])
        dbscan = DBSCAN(eps=1.7, min_samples=10).fit(X_db_train)
        puntos_nucleo = dbscan.components_
        if len(puntos_nucleo):
            vecinos = NearestNeighbors(n_neighbors=1).fit(puntos_nucleo)
            distancias, _ = vecinos.kneighbors(escalador_db.transform(X_test))
            pred_db = (distancias[:, 0] > 1.7).astype(int)
        else:
            pred_db = np.zeros(len(X_test), dtype=int)
        metricas_db = calcular_metricas(y_test, pred_db)

        # Isolation Forest.
        escalador_if = StandardScaler().fit(X_train)
        iforest = IsolationForest(
            n_estimators=200,
            contamination=float(y_train.mean()),
            random_state=SEMILLA,
        )
        iforest.fit(escalador_if.transform(X_train))
        pred_if = (iforest.predict(escalador_if.transform(X_test)) == -1).astype(int)
        metricas_if = calcular_metricas(y_test, pred_if)

        # Random Forest + SMOTE + búsqueda aleatoria.
        pipeline = ImbPipeline(steps=[
            ("escalador", StandardScaler()),
            ("smote", SMOTE(random_state=SEMILLA, k_neighbors=5)),
            ("clasificador", RandomForestClassifier(random_state=SEMILLA, n_jobs=1)),
        ])
        parametros = {
            "clasificador__n_estimators": randint(100, 301),
            "clasificador__max_depth": [None, 8, 12, 16, 20],
            "clasificador__min_samples_split": randint(2, 12),
            "clasificador__min_samples_leaf": randint(1, 6),
            "clasificador__max_features": ["sqrt", "log2", 0.7],
            "clasificador__class_weight": [None, "balanced", "balanced_subsample"],
        }
        busqueda = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=parametros,
            n_iter=10,
            scoring="average_precision",
            cv=3,
            random_state=SEMILLA,
            n_jobs=1,
            verbose=0,
        )
        busqueda.fit(X_train, y_train)
        mejor_modelo = busqueda.best_estimator_
        probabilidades = mejor_modelo.predict_proba(X_test)[:, 1]
        pred_rf = (probabilidades >= 0.50).astype(int)
        metricas_rf = calcular_metricas(y_test, pred_rf)
        try:
            roc_auc = float(roc_auc_score(y_test, probabilidades))
        except ValueError:
            roc_auc = 0.0
        ap = float(average_precision_score(y_test, probabilidades))

        tn, fp, fn, tp = confusion_matrix(y_test, pred_rf, labels=[0, 1]).ravel()
        clasificador = mejor_modelo.named_steps["clasificador"]
        importancias = sorted(
            zip(VARIABLES, clasificador.feature_importances_.tolist()),
            key=lambda x: x[1], reverse=True
        )

        metricas = {
            "total_transacciones": int(len(X)),
            "total_fraudes": int(y.sum()),
            "porcentaje_fraude": float(y.mean() * 100),
            "dbscan": metricas_db,
            "isolation_forest": metricas_if,
            "random_forest": {
                **metricas_rf,
                "roc_auc": roc_auc,
                "average_precision": ap,
                "mejores_parametros": busqueda.best_params_,
            },
            "matriz_confusion": {
                "verdaderos_negativos": int(tn),
                "falsos_positivos": int(fp),
                "falsos_negativos": int(fn),
                "verdaderos_positivos": int(tp),
            },
            "particion": {
                "entrenamiento": int(len(X_train)),
                "prueba": int(len(X_test)),
                "fraudes_entrenamiento": int(y_train.sum()),
                "fraudes_prueba": int(y_test.sum()),
            },
            "configuracion": {
                "dbscan": {"eps": 1.7, "min_samples": 10, "muestra_entrenamiento": int(n_muestra)},
                "isolation_forest": {"n_estimators": 200, "contamination": float(y_train.mean())},
                "smote": {"k_neighbors": 5},
                "random_search": {"iteraciones": 10, "folds": 3, "scoring": "average_precision", "semilla": SEMILLA},
            },
        }
        with _lock:
            estado.update(
                entrenando=False,
                listo=True,
                error=None,
                metricas=metricas,
                modelo=mejor_modelo,
                importancias=[{"variable": k, "importancia": float(v)} for k, v in importancias],
            )
    except Exception as exc:
        with _lock:
            estado.update(entrenando=False, listo=False, error=f"Error durante el entrenamiento: {exc}")


@app.on_event("startup")
def iniciar_entrenamiento() -> None:
    hilo = threading.Thread(target=entrenar_y_calcular, daemon=True)
    hilo.start()


@app.get("/")
def inicio():
    if not HTML_FILE.exists():
        raise HTTPException(status_code=404, detail="No se encontró index_hito2_actualizado.html junto a api.py")
    return FileResponse(HTML_FILE)


@app.get("/health")
def health():
    """Comprobación sencilla para plataformas de hosting."""
    return {"ok": True, "modelo_listo": estado["listo"], "entrenando": estado["entrenando"]}


@app.get("/api/estado")
def obtener_estado():
    return {
        "entrenando": estado["entrenando"],
        "listo": estado["listo"],
        "error": estado["error"],
    }


@app.get("/api/metricas")
def obtener_metricas():
    if not estado["listo"] or estado["metricas"] is None:
        raise HTTPException(status_code=503, detail=estado["error"] or "Los modelos todavía se están entrenando")
    return {**estado["metricas"], "importancia_variables": estado["importancias"]}


@app.post("/api/evaluar")
def evaluar_transaccion(transaccion: Transaccion):
    if not estado["listo"] or estado["modelo"] is None:
        raise HTTPException(status_code=503, detail="El modelo todavía no está disponible")
    datos = transaccion.model_dump() if hasattr(transaccion, "model_dump") else transaccion.dict()
    umbral = datos.pop("umbral")
    datos["relacion_monto"] = datos["monto"] / max(datos["promedio_usuario"], 1e-9)
    fila = pd.DataFrame([[datos[v] for v in VARIABLES]], columns=VARIABLES)
    probabilidad = float(estado["modelo"].predict_proba(fila)[0, 1])
    prediccion = int(probabilidad >= umbral)
    return {
        "prediccion": prediccion,
        "probabilidad_fraude": probabilidad,
        "porcentaje_fraude": probabilidad * 100,
        "umbral": float(umbral),
        "mensaje": (
            "La operación presenta señales compatibles con un posible fraude."
            if prediccion else
            "La operación no supera el umbral de riesgo configurado."
        ),
    }


@app.get("/api/importancia")
def obtener_importancia():
    if not estado["listo"]:
        raise HTTPException(status_code=503, detail="El modelo todavía se está entrenando")
    return {"importancia_variables": estado["importancias"]}
