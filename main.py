import os, re, random, pickle, hashlib, warnings
warnings.filterwarnings("ignore")
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_curve, auc)
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity

np.random.seed(42)
random.seed(42)

# Английские стоп-слова для англоязычного датасета
STOP = {"the","a","an","and","is","it","i","to","of","this","that","in","for","on","with",
        "but","or","as","are","was","be","have","has","had","not","so","my","me","they",
        "we","you","he","she","them","his","her","our","their","at","by","from","its","if",
        "do","does","did","just","very","also","there","here","than","then","too","what",
        "all","any","can","will","would","could","should","one","two","get","got","like"}


# ===================== 1. ЗАГРУЗКА ДАТАСЕТА =====================
def load_dataset(src: str = "Reviews.csv",
                 dst: str = "reviews_prepared.csv",
                 n: int = 2500,
                 top_products: int = 10) -> pd.DataFrame:
    df = pd.read_csv(src, usecols=["ProductId", "UserId", "ProfileName",
                                   "Score", "Time", "Text"])
    # оставляем top-N самых популярных товаров — чтобы рекомендации работали
    top = df["ProductId"].value_counts().head(top_products).index
    df = df[df["ProductId"].isin(top)]
    # стратифицированная выборка по Score (вручную — pandas 2.2 теряет колонку группировки в apply)
    per_class = max(1, n // 5)
    parts = [g.sample(min(len(g), per_class), random_state=42)
             for _, g in df.groupby("Score")]
    df = pd.concat(parts, ignore_index=True)
    df = df.sample(min(len(df), n), random_state=42).reset_index(drop=True)

    out = pd.DataFrame({
        "id": np.arange(len(df)),
        "text": df["Text"].astype(str).str.slice(0, 500),
        "rating": df["Score"].astype(int),
        "date": pd.to_datetime(df["Time"], unit="s").dt.strftime("%Y-%m-%d %H:%M:%S"),
        "product": df["ProductId"].astype(str),
        "user_id": df["UserId"].astype(str),
        "user_name": df["ProfileName"].fillna("Anonymous").astype(str),
    })
    out["sentiment"] = out["rating"].apply(
        lambda r: 1 if r >= 4 else (0 if r <= 2 else np.nan))
    # синтезируем телефон из хеша UserId — для демонстрации mask_phone
    out["phone"] = ["+7" + hashlib.md5(u.encode()).hexdigest()[:10]
                    for u in out["user_id"]]
    out = out[["id", "text", "rating", "sentiment", "date",
               "product", "user_id", "user_name", "phone"]]
    out.to_csv(dst, index=False, encoding="utf-8")
    return out


# ===================== 2. ЗАЩИТА ПД =====================
def mask_phone(phone: str) -> str:
    p = str(phone)
    return p[:4] + "***" + p[-4:] if len(p) >= 10 else p


def mask_name(name: str) -> str:
    n = str(name)
    if len(n) <= 3:
        return n[0] + "*" * (len(n) - 1)
    return n[:2] + "*" * (len(n) - 4) + n[-2:]


# ===================== 3. ФУНКЦИИ ПО ЗАДАНИЮ =====================
def predict_sentiment(text: str, model, vectorizer):
    """Возвращает ('позитивный'/'негативный', % уверенности)."""
    emb = vectorizer.encode([text])
    p = int(model.predict(emb)[0])
    proba = float(model.predict_proba(emb)[0][p])
    return ("позитивный" if p == 1 else "негативный"), round(proba * 100, 1)


def top_products_by_positive(df: pd.DataFrame) -> pd.Series:
    d = df[df["sentiment"].notna()]
    return d.groupby("product")["sentiment"].mean().sort_values(ascending=False)


def top_negative_words(df: pd.DataFrame, n: int = 5):
    text = " ".join(df[df["sentiment"] == 0]["text"].astype(str).tolist())
    words = re.findall(r"[a-zA-Zа-яА-Я]+", text.lower())
    words = [w for w in words if len(w) > 2 and w not in STOP]
    return Counter(words).most_common(n)


# ===================== 4. РЕКОМЕНДАЦИИ =====================
def recommend_for_user(uid: str, df: pd.DataFrame, top_n: int = 3):
    """User-based collaborative filtering на (user_id × product → rating)."""
    df = df[df["rating"].notna()].copy()
    df["user_id"] = df["user_id"].astype(str)
    if df["user_id"].nunique() < 2 or uid not in set(df["user_id"]):
        return (df.groupby("product")["rating"].mean()
                  .sort_values(ascending=False).head(top_n).index.tolist())
    pivot = df.pivot_table(index="user_id", columns="product",
                           values="rating", aggfunc="mean").fillna(0)
    sim = cosine_similarity(pivot.values)
    idx = list(pivot.index).index(uid)
    pred = sim[idx] @ pivot.values / (np.abs(sim[idx]).sum() + 1e-9)
    user_row = pivot.values[idx]
    cols = list(pivot.columns)
    cands = [(cols[i], pred[i]) for i in range(len(cols)) if user_row[i] == 0]
    cands.sort(key=lambda x: -x[1])
    if not cands:
        return (df.groupby("product")["rating"].mean()
                  .sort_values(ascending=False).head(top_n).index.tolist())
    return [c[0] for c in cands[:top_n]]


# ===================== 5. ОБУЧЕНИЕ =====================
def _evaluate(model, X_test, y_test):
    p = model.predict(X_test)
    return {
        "Accuracy":  float(accuracy_score(y_test, p)),
        "Precision": float(precision_score(y_test, p, zero_division=0)),
        "Recall":    float(recall_score(y_test, p, zero_division=0)),
        "F1":        float(f1_score(y_test, p, zero_division=0)),
    }


def run_training():
    print("1) Загрузка датасета Reviews.csv...")
    df = load_dataset()
    print(f"   получено {len(df)} записей -> reviews.csv")
    print(f"   маскировка ПД (демо): {df['phone'].iloc[0]} -> "
          f"{mask_phone(df['phone'].iloc[0])} | "
          f"{df['user_name'].iloc[0]} -> {mask_name(df['user_name'].iloc[0])}")

    # ---- SentenceTransformer ----
    from sentence_transformers import SentenceTransformer
    print("2) SentenceTransformer (all-MiniLM-L6-v2)...")
    st = SentenceTransformer("all-MiniLM-L6-v2")

    df_b = df[df["sentiment"].notna()].reset_index(drop=True)
    texts = df_b["text"].tolist()
    y = df_b["sentiment"].astype(int).values
    print(f"3) Векторизация {len(texts)} отзывов...")
    X_emb = st.encode(texts, show_progress_bar=False, batch_size=64)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_emb, y, test_size=0.25, random_state=42, stratify=y)

    # ---- 5 моделей + GridSearchCV ----
    from xgboost import XGBClassifier
    from catboost import CatBoostClassifier

    grids = {
        "LogReg":   (LogisticRegression(max_iter=1000),
                     {"C": [0.1, 1, 10], "solver": ["lbfgs", "liblinear"], "penalty": ["l2"]}),
        "RF":       (RandomForestClassifier(random_state=42, n_jobs=-1),
                     {"n_estimators": [50, 100, 200], "max_depth": [5, 10, None],
                      "min_samples_split": [2, 5, 10]}),
        "XGB":      (XGBClassifier(eval_metric="logloss", verbosity=0, random_state=42),
                     {"n_estimators": [50, 100], "max_depth": [3, 5, 7],
                      "learning_rate": [0.05, 0.1, 0.3]}),
        "MLP":      (MLPClassifier(max_iter=400, random_state=42),
                     {"hidden_layer_sizes": [(50,), (100,), (50, 50)],
                      "alpha": [1e-4, 1e-3, 1e-2], "learning_rate_init": [1e-3, 1e-2]}),
        "CatBoost": (CatBoostClassifier(verbose=0, random_state=42),
                     {"iterations": [50, 100], "depth": [3, 5, 7],
                      "learning_rate": [0.05, 0.1, 0.3]}),
    }

    metrics_before, metrics_after, best_models, roc_data = {}, {}, {}, {}
    print("4) Обучаем 5 моделей и подбираем гиперпараметры (GridSearchCV cv=3)...")
    for name, (model, params) in grids.items():
        base = model.__class__(**model.get_params())
        base.fit(X_tr, y_tr)
        metrics_before[name] = _evaluate(base, X_te, y_te)

        gs = GridSearchCV(model.__class__(**model.get_params()),
                          params, cv=3, scoring="f1", n_jobs=-1)
        gs.fit(X_tr, y_tr)
        metrics_after[name] = _evaluate(gs.best_estimator_, X_te, y_te)
        best_models[name] = gs.best_estimator_

        if hasattr(gs.best_estimator_, "predict_proba"):
            prob = gs.best_estimator_.predict_proba(X_te)[:, 1]
            fpr, tpr, _ = roc_curve(y_te, prob)
            roc_data[name] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(),
                              "auc": float(auc(fpr, tpr))}
        print(f"   {name:8} F1 до={metrics_before[name]['F1']:.3f}  "
              f"после={metrics_after[name]['F1']:.3f}")

    best_name = max(metrics_after, key=lambda k: metrics_after[k]["F1"])
    best_model = best_models[best_name]
    print(f"   лучшая модель: {best_name}")

    # ---- Кластеризация ----
    print("5) Кластеризация KMeans + DBSCAN...")
    km = KMeans(n_clusters=4, random_state=42, n_init=10).fit(X_emb)
    db = DBSCAN(eps=0.6, min_samples=3).fit(X_emb)
    pca_xy = PCA(n_components=2, random_state=42).fit_transform(X_emb)

    cluster_info = {}
    for c in sorted(set(km.labels_)):
        mask = km.labels_ == c
        cl_texts = [texts[i] for i in range(len(texts)) if mask[i]]
        words = re.findall(r"[a-zA-Z]+", " ".join(cl_texts).lower())
        words = [w for w in words if len(w) > 2 and w not in STOP]
        top10 = Counter(words).most_common(10)
        sent_share = float(np.mean(y[mask])) if mask.sum() else 0.0
        cluster_info[int(c)] = {
            "top_words": top10,
            "pos_share": sent_share,
            "size": int(mask.sum()),
            "examples": [t[:160] for t in cl_texts[:3]],
        }

    # ---- student_report.png ----
    print("6) Формируем student_report.png ...")
    from wordcloud import WordCloud
    fig = plt.figure(figsize=(16, 18))
    g = fig.add_gridspec(4, 3, hspace=0.5, wspace=0.3)

    ax = fig.add_subplot(g[0, 0])
    ax.hist(df["rating"], bins=5, edgecolor="black", color="royalblue")
    ax.set_title("Распределение оценок")

    ax = fig.add_subplot(g[0, 1])
    tp = top_products_by_positive(df).head(10)
    ax.barh([str(p)[:10] for p in tp.index], tp.values, color="seagreen")
    ax.set_title("Топ товаров по доле позитива")

    ax = fig.add_subplot(g[0, 2])
    nw = top_negative_words(df)
    if nw:
        w, c = zip(*nw)
        ax.bar(w, c, color="coral"); ax.tick_params(axis="x", rotation=30)
    ax.set_title("Топ-5 слов в негативе")

    ax = fig.add_subplot(g[1, :])
    names = list(metrics_after.keys()); m_list = ["Accuracy", "Precision", "Recall", "F1"]
    xpos = np.arange(len(names)); bw = 0.18
    for i, mt in enumerate(m_list):
        ax.bar(xpos + i * bw, [metrics_after[n][mt] for n in names], bw, label=mt)
    ax.set_xticks(xpos + 1.5 * bw); ax.set_xticklabels(names)
    ax.legend(); ax.set_title("Метрики моделей (после GridSearch)")

    ax = fig.add_subplot(g[2, 0])
    for n, r in roc_data.items():
        ax.plot(r["fpr"], r["tpr"], label=f"{n} AUC={r['auc']:.2f}")
    ax.plot([0, 1], [0, 1], "k--"); ax.set_title("ROC-кривые"); ax.legend()

    ax = fig.add_subplot(g[2, 1])
    ax.scatter(pca_xy[:, 0], pca_xy[:, 1], c=km.labels_, cmap="tab10", s=8)
    ax.set_title("Кластеры KMeans (PCA)")

    ax = fig.add_subplot(g[2, 2])
    ax.scatter(pca_xy[:, 0], pca_xy[:, 1], c=db.labels_, cmap="tab10", s=8)
    ax.set_title("Кластеры DBSCAN (PCA)")

    ax = fig.add_subplot(g[3, 0])
    daily = df.copy(); daily["d"] = pd.to_datetime(daily["date"]).dt.date
    dc = daily.groupby("d").size()
    ax.plot(dc.index, dc.values, color="royalblue", linewidth=0.8)
    ax.set_title("Динамика отзывов по дням")
    ax.tick_params(axis="x", rotation=45)

    ax = fig.add_subplot(g[3, 1:])
    wc = WordCloud(width=900, height=400, background_color="white",
                   stopwords=STOP).generate(" ".join(df["text"].astype(str)))
    ax.imshow(wc); ax.axis("off"); ax.set_title("Облако слов")

    plt.savefig("student_report.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    print("   student_report.png сохранён")

    # ---- Сохраняем артефакты для app.py ----
    products_list = sorted(df["product"].unique().tolist())
    artifacts = {
        "best_model": best_model,
        "best_name": best_name,
        "metrics_before": metrics_before,
        "metrics_after": metrics_after,
        "roc_data": roc_data,
        "kmeans_labels": km.labels_.tolist(),
        "dbscan_labels": db.labels_.tolist(),
        "pca": pca_xy.tolist(),
        "cluster_info": cluster_info,
        "cluster_texts": [t[:160] for t in texts],
        "products": products_list,
    }
    with open("artifacts.pkl", "wb") as f:
        pickle.dump(artifacts, f)
    print("   artifacts.pkl сохранён")

    # ---- Сводка в консоль ----
    print("\nСВОДНАЯ ТАБЛИЦА (до → после GridSearchCV):")
    print(f"{'Модель':<10}{'Acc до':>9}{'Acc после':>11}{'F1 до':>9}{'F1 после':>11}")
    for n in metrics_after:
        print(f"{n:<10}{metrics_before[n]['Accuracy']:>9.2%}"
              f"{metrics_after[n]['Accuracy']:>11.2%}"
              f"{metrics_before[n]['F1']:>9.2%}"
              f"{metrics_after[n]['F1']:>11.2%}")
    print(f"\nЛучшая модель по F1: {best_name}")
    print(f"\nТоп товаров по доле позитива:\n{top_products_by_positive(df).head().to_string()}")
    print(f"\nТоп-5 слов в негативе: {top_negative_words(df)}")
    label, conf = predict_sentiment("excellent product, highly recommend!", best_model, st)
    print(f"\nДемо predict_sentiment('excellent product, highly recommend!') -> "
          f"{label} ({conf}%)")
    print("Готово.")


if __name__ == "__main__":
    run_training()
