import os, sqlite3, uuid, pickle, logging
from datetime import datetime

import numpy as np
import pandas as pd
from flask import (Flask, request, render_template, make_response, abort)
import plotly.express as px
import plotly.graph_objects as go

import main as M  # переиспользуем helpers (recommend_for_user, predict_sentiment ...)

# ----- логирование -----
logging.basicConfig(filename="app.log", level=logging.INFO,
                    format="%(asctime)s | %(message)s", encoding="utf-8")
log = logging.getLogger()

# ----- артефакты обучения -----
with open("artifacts.pkl", "rb") as f:
    ART = pickle.load(f)

# ----- SentenceTransformer (загружается один раз) -----
from sentence_transformers import SentenceTransformer
ST = SentenceTransformer("all-MiniLM-L6-v2")

DB = "reviews.db"
PRODUCTS = ART.get("products", [])
app = Flask(__name__)


def init_db():
    conn = sqlite3.connect(DB)
    conn.execute("""CREATE TABLE IF NOT EXISTS reviews(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id TEXT, text TEXT, rating INTEGER, product TEXT,
        date TEXT, sentiment INTEGER)""")
    if conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0] == 0 \
            and os.path.exists("reviews_prepared.csv"):
        df = pd.read_csv("reviews_prepared.csv")
        rows = []
        for _, r in df.iterrows():
            s = int(r["sentiment"]) if not pd.isna(r["sentiment"]) else (
                1 if r["rating"] >= 4 else (0 if r["rating"] <= 2 else -1))
            rows.append((str(r["user_id"]), str(r["text"]), int(r["rating"]),
                         str(r["product"]), str(r["date"]), s))
        conn.executemany(
            "INSERT INTO reviews(user_id,text,rating,product,date,sentiment) "
            "VALUES (?,?,?,?,?,?)", rows)
        conn.commit()
    conn.close()


init_db()

# Кеш дорогих визуализаций. Инвалидируется при добавлении нового отзыва.
_cache = {"rating_html": None, "dyn_html": None, "wc_html": None}


def _invalidate_cache():
    for k in _cache: _cache[k] = None


def log_action(uid, action, result):
    log.info(f"user_id={uid} | action={action} | result={result}")


def get_uid():
    return request.cookies.get("user_id") or "u_" + uuid.uuid4().hex[:8]


def df_all() -> pd.DataFrame:
    return pd.read_sql("SELECT * FROM reviews", sqlite3.connect(DB))


def predict(text: str):
    emb = ST.encode([text])
    p = int(ART["best_model"].predict(emb)[0])
    proba = float(ART["best_model"].predict_proba(emb)[0][p])
    return p, proba


@app.route("/", methods=["GET", "POST"])
def index():
    uid = get_uid()
    pred = None
    if request.method == "POST":
        text = (request.form.get("text") or "").strip()
        try:
            rating = int(request.form.get("rating", 5))
        except ValueError:
            rating = 5
        product = request.form.get("product", PRODUCTS[0])
        if text:
            s, proba = predict(text)
            conn = sqlite3.connect(DB)
            conn.execute(
                "INSERT INTO reviews(user_id,text,rating,product,date,sentiment) "
                "VALUES (?,?,?,?,?,?)",
                (uid, text, rating, product,
                 datetime.now().isoformat(timespec="seconds"), s))
            conn.commit(); conn.close()
            pred = {"label": "позитивный" if s == 1 else "негативный",
                    "proba": f"{proba * 100:.1f}%"}
            log_action(uid, "add_review", f"label={pred['label']} rating={rating}")
            _invalidate_cache()

    df = df_all()
    if _cache["rating_html"] is None:
        _cache["rating_html"] = px.histogram(
            df, x="rating", nbins=5, title="Распределение оценок"
        ).to_html(full_html=False, include_plotlyjs="cdn")
        if len(df):
            df["d"] = pd.to_datetime(df["date"], errors="coerce").dt.date
            dyn = df.groupby("d").size().reset_index(name="count")
            _cache["dyn_html"] = px.line(
                dyn, x="d", y="count", title="Динамика отзывов по дням"
            ).to_html(full_html=False, include_plotlyjs=False)
        else:
            _cache["dyn_html"] = ""

        try:
            import io, base64
            from wordcloud import WordCloud
            if len(df):
                wc = WordCloud(width=800, height=300, background_color="white"
                               ).generate(" ".join(df["text"].astype(str)))
                buf = io.BytesIO(); wc.to_image().save(buf, "PNG")
                wc_b64 = base64.b64encode(buf.getvalue()).decode()
                _cache["wc_html"] = (
                    f'<img src="data:image/png;base64,{wc_b64}" '
                    'style="max-width:100%">')
            else:
                _cache["wc_html"] = ""
        except Exception:
            _cache["wc_html"] = ""

    recs = M.recommend_for_user(uid, df)
    log_action(uid, "view_index", "ok")

    resp = make_response(render_template(
        "index.html", pred=pred, recs=recs, products=PRODUCTS,
        rating_html=_cache["rating_html"], dyn_html=_cache["dyn_html"],
        wc_html=_cache["wc_html"], uid=uid))
    resp.set_cookie("user_id", uid, max_age=60 * 60 * 24 * 365)
    return resp


@app.route("/products")
def products():
    uid = get_uid()
    log_action(uid, "view_products", "ok")
    df = df_all()
    if len(df):
        g = df.groupby("product").agg(
            avg_rating=("rating", "mean"),
            count=("rating", "count"),
            positive=("sentiment", lambda s: (s == 1).mean()),
        ).reset_index()
        stats = g.to_dict("records")
    else:
        stats = []
    resp = make_response(render_template("products.html", stats=stats))
    resp.set_cookie("user_id", uid, max_age=60 * 60 * 24 * 365)
    return resp


@app.route("/compare")
def compare():
    uid = get_uid()
    log_action(uid, "view_compare", "ok")
    fig = go.Figure()
    for n, r in ART["roc_data"].items():
        fig.add_trace(go.Scatter(x=r["fpr"], y=r["tpr"], mode="lines",
                                 name=f"{n} (AUC={r['auc']:.2f})"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                             line={"dash": "dash", "color": "gray"}, name="baseline"))
    fig.update_layout(title="ROC-кривые", xaxis_title="FPR", yaxis_title="TPR")
    roc_html = fig.to_html(full_html=False, include_plotlyjs="cdn")
    resp = make_response(render_template(
        "compare.html",
        before=ART["metrics_before"], after=ART["metrics_after"],
        best=ART["best_name"], roc_html=roc_html))
    resp.set_cookie("user_id", uid, max_age=60 * 60 * 24 * 365)
    return resp


@app.route("/clusters")
def clusters_view():
    uid = get_uid()
    log_action(uid, "view_clusters", "ok")
    pca = np.array(ART["pca"])
    df = pd.DataFrame({
        "x": pca[:, 0], "y": pca[:, 1],
        "cluster": [str(c) for c in ART["kmeans_labels"]],
        "text": ART["cluster_texts"],
    })
    fig = px.scatter(df, x="x", y="y", color="cluster",
                     hover_data={"text": True, "x": False, "y": False},
                     title="Кластеры отзывов (KMeans, PCA-проекция). "
                           "Наведите на точку — увидите текст; "
                           "клик по легенде — фильтр кластера")
    plot_html = fig.to_html(full_html=False, include_plotlyjs="cdn")
    resp = make_response(render_template(
        "clusters.html", plot_html=plot_html, info=ART["cluster_info"]))
    resp.set_cookie("user_id", uid, max_age=60 * 60 * 24 * 365)
    return resp


@app.route("/logs")
def logs_view():
    if request.args.get("admin") != "dev":
        log_action(get_uid(), "view_logs", "denied")
        abort(403)
    if not os.path.exists("app.log"):
        lines = []
    else:
        with open("app.log", "r", encoding="utf-8") as f:
            lines = f.readlines()[-50:]
    log_action(get_uid(), "view_logs", "ok")
    return render_template("logs.html", lines=lines)


if __name__ == "__main__":
    app.run(debug=False, port=5000)
