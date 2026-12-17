import pickle
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template
from sklearn.metrics import silhouette_score

from climate import climate_bp
from data_gen import generate_batch, random_batch_size

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "meteo.db"
MODEL_PATH = BASE_DIR / "model.pkl"

app = Flask(__name__)
app.register_blueprint(climate_bp, url_prefix="/api")

# Состояние обучения: idle | training | done | error
TRAINING_STATE = "idle"


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def add_new_batch(n=None):
    """Генерация и запись в таблицу history новых показаний метеостанции."""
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


def write_log(conn, version, status, inertia=None, silhouette=None):
    """Запись в журнал обучения."""
    conn.execute(
        """INSERT INTO training_logs (timestamp, model_version, status, inertia, silhouette)
           VALUES (?, ?, ?, ?, ?)""",
        (datetime.now().isoformat(timespec="seconds"), str(version), status,
         None if inertia is None else float(inertia),
         None if silhouette is None else float(silhouette)),
    )
    conn.commit()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/train", methods=["POST"])
def api_train():
    global TRAINING_STATE
    TRAINING_STATE = "training"

    conn = get_db()
    try:
        # 1. Сгенерировать новые данные и записать в history
        n = random_batch_size()
        new_rows = add_new_batch(n)

        # 2. Загрузить существующую модель (состояние сохраняется!)
        with open(MODEL_PATH, "rb") as f:
            payload = pickle.load(f)
        model = payload["model"]
        prev_version = int(payload.get("version", 1))

        # 3. Дообучение: partial_fit — продолжение, а не обучение заново
        X_new = np.array(new_rows, dtype=float)
        model.partial_fit(X_new)

        # 4. Метрики: inertia_ есть у KMeans; silhouette — по новым данным
        inertia = float(model.inertia_)
        try:
            labels = model.predict(X_new)
            silhouette = float(silhouette_score(X_new, labels)) if len(set(labels)) > 1 else None
        except Exception:
            silhouette = None

        # 5. Новая версия = предыдущая + 1
        new_version = prev_version + 1

        # 6. Сохранить модель с новой версией
        payload["model"] = model
        payload["version"] = new_version
        with open(MODEL_PATH, "wb") as f:
            pickle.dump(payload, f)

        # 7. Записать успешный результат в журнал
        write_log(conn, new_version, "success", inertia, silhouette)
        TRAINING_STATE = "done"

        return jsonify({
            "status": "success",
            "version": new_version,
            "inertia": inertia,
            "silhouette": silhouette,
            "batch_size": n,
        })

    except Exception as e:
        # Ошибка тоже фиксируется в журнале обучения
        try:
            with open(MODEL_PATH, "rb") as f:
                prev_version = int(pickle.load(f).get("version", 1))
        except Exception:
            prev_version = 0
        write_log(conn, prev_version + 1, f"error: {e}")
        TRAINING_STATE = "error"
        return jsonify({"status": "error", "message": str(e)}), 500
    finally:
        conn.close()


@app.route("/api/training-logs", methods=["GET"])
def api_training_logs():
    conn = get_db()
    rows = conn.execute(
        """SELECT timestamp, model_version, status, inertia, silhouette
           FROM training_logs ORDER BY id DESC LIMIT 20"""
    ).fetchall()
    conn.close()
    return jsonify({
        "state": TRAINING_STATE,
        "logs": [dict(r) for r in rows],
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)