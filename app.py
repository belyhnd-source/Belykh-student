import random
import sqlite3
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from climate import climate_bp
from data_gen import generate_batch, random_batch_size

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "meteo.db"
MODEL_PATH = BASE_DIR / "model.pkl"

app = Flask(__name__)
app.register_blueprint(climate_bp, url_prefix="/api")


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def add_new_batch(n=None):
    """Генерация и запись в таблицу history новых показаний метеостанции.
    Студент может вызвать её из /api/train, чтобы сымитировать работу станции.
    Возвращает список добавленных строк (Temperature, Humidity).
    """
    if n is None:
        n = random_batch_size()
    rows = generate_batch(n)
    conn = get_db()
    cur = conn.cursor()
    cur.executemany(
        "INSERT INTO history (Temperature, Humidity) VALUES (?, ?)", rows
    )
    conn.commit()
    conn.close()
    return rows


@app.route("/")
def index():
    return render_template("index.html")
import pickle
from datetime import datetime
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score

def save_training_log(status, version=None, inertia=None, silhouette=None):
    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO training_logs (timestamp, model_version, status, inertia, silhouette) VALUES (?, ?, ?, ?, ?)",
        (datetime.now().isoformat(), str(version) if version is not None else "", status, inertia, silhouette),
    )
    conn.commit()
    conn.close()

@app.route("/api/train", methods=["POST"])
def train_model():
    try:
        # 1. Генерируем новую порцию данных и добавляем в БД
        add_new_batch()

        # 2. Читаем все данные из history
        conn = get_db()
        cur = conn.cursor()
        cur.execute("SELECT Temperature, Humidity FROM history")
        rows = cur.fetchall()
        conn.close()

        X = np.array([[r["Temperature"], r["Humidity"]] for r in rows], dtype=float)
        if len(X) < 5:
            raise ValueError("Недостаточно данных для обучения")

        # 3. Загружаем старую модель (или создаем новую)
        try:
            with open(MODEL_PATH, "rb") as f:
                payload = pickle.load(f)
            model = payload["model"]
            version = payload.get("version", 1) + 1
        except Exception:
            model = MiniBatchKMeans(n_clusters=5, random_state=42, batch_size=64, n_init=10)
            model.fit(X)
            version = 1

        # 4. Дообучаем
        model.partial_fit(X)

        # 5. Считаем метрики
        inertia = float(model.inertia_)
        try:
            labels = model.predict(X)
            sil = float(silhouette_score(X, labels))
        except Exception:
            sil = None

        # 6. Сохраняем модель
        with open(MODEL_PATH, "wb") as f:
            pickle.dump({"model": model, "version": version}, f)

        # 7. Пишем лог успеха
        save_training_log("success", version=version, inertia=inertia, silhouette=sil)

        return jsonify({
            "status": "ok",
            "version": version,
            "inertia": inertia,
            "silhouette": sil,
        })
    except Exception as e:
        save_training_log("error", version="", inertia=None, silhouette=None)
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route("/api/logs", methods=["GET"])
def get_logs():
    conn = get_db()
    cur = conn.cursor()
    cur.execute("SELECT timestamp, model_version, status, inertia, silhouette FROM training_logs ORDER BY id DESC LIMIT 20")
    rows = cur.fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
