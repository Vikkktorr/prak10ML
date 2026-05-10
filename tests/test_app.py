import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import main as M


# 1) маскировка телефона
def test_mask_phone():
    assert M.mask_phone("+79161234567") == "+791***4567"
    assert M.mask_phone("123") == "123"  # короткий не маскируется


# 2) маскировка имени
def test_mask_name():
    assert M.mask_name("Виктор") == "Ви**ор"
    assert M.mask_name("Ив").startswith("И")


# 3) predict_sentiment отдаёт корректный формат
def test_predict_sentiment_format():
    from sklearn.linear_model import LogisticRegression

    class FakeVec:
        def encode(self, texts):
            return np.array([[len(t) * 0.1, 1.0] for t in texts])

    fv = FakeVec()
    m = LogisticRegression().fit(np.array([[1, 1], [2, 1], [10, 1], [20, 1]]),
                                 [0, 0, 1, 1])
    label, conf = M.predict_sentiment("nice product", m, fv)
    assert label in ("позитивный", "негативный")
    assert 0 <= conf <= 100


# 4) загрузка датасета: формат Amazon Reviews -> нормализованный df
def test_load_data(tmp_path):
    src = tmp_path / "Reviews.csv"
    dst = tmp_path / "reviews.csv"
    # минимальный CSV в формате Amazon Fine Food Reviews
    rows = []
    for i in range(220):
        rows.append({
            "Id": i + 1,
            "ProductId": f"P{i % 5}",
            "UserId": f"U{i % 30}",
            "ProfileName": f"User{i % 30}",
            "HelpfulnessNumerator": 0,
            "HelpfulnessDenominator": 0,
            "Score": (i % 5) + 1,
            "Time": 1303862400 + i * 86400,
            "Summary": "ok",
            "Text": "good product" if (i % 5) >= 3 else "bad product",
        })
    pd.DataFrame(rows).to_csv(src, index=False)
    df = M.load_dataset(src=str(src), dst=str(dst), n=210, top_products=5)
    assert len(df) >= 200
    for col in ["text", "rating", "product", "date", "user_id",
                "user_name", "phone", "sentiment"]:
        assert col in df.columns


# 5) метрики вычисляются корректно
def test_metrics():
    from sklearn.metrics import accuracy_score, f1_score
    y_true = [0, 1, 1, 0, 1]
    y_pred = [0, 1, 0, 0, 1]
    assert abs(accuracy_score(y_true, y_pred) - 0.8) < 1e-9
    assert 0 <= f1_score(y_true, y_pred) <= 1


# 6) рекомендации возвращают список товаров корректной длины
def test_recommendations():
    df = pd.DataFrame({
        "user_id": ["u1", "u1", "u2", "u2", "u3"],
        "product": ["A", "B", "A", "C", "B"],
        "rating":  [5, 4, 5, 2, 4],
        "sentiment": [1, 1, 1, 0, 1],
    })
    recs_known = M.recommend_for_user("u1", df, top_n=2)
    assert isinstance(recs_known, list) and len(recs_known) <= 2

    # неизвестный пользователь -> fallback
    recs_new = M.recommend_for_user("u_unknown", df, top_n=3)
    assert isinstance(recs_new, list) and len(recs_new) <= 3


# 7) топ слов в негативе и топ товаров по позитиву работают
def test_top_helpers():
    df = pd.DataFrame({
        "text": ["awful awful terrible", "great wonderful", "bad bad bad"],
        "sentiment": [0, 1, 0],
        "product": ["A", "B", "A"],
    })
    top = dict(M.top_negative_words(df, n=3))
    assert "bad" in top
    tp = M.top_products_by_positive(df)
    assert tp.iloc[0] >= tp.iloc[-1]
