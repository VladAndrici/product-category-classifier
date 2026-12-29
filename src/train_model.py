from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

CATEGORY_MAP = {
    "fridge": "Fridges",
    "cpu": "CPUs",
    "mobile phone": "Mobile Phones",
}


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    df = df.dropna(subset=["product_title", "category_label"])
    df["product_title"] = df["product_title"].astype(str).str.strip()
    df = df[df["product_title"] != ""]

    raw_cat = df["category_label"].astype(str).str.strip()
    canonical = {c.lower(): c for c in raw_cat.unique() if c.lower() not in CATEGORY_MAP}
    canonical.update({k.lower(): v for k, v in CATEGORY_MAP.items()})

    cat_lower = raw_cat.str.lower().replace(CATEGORY_MAP)
    df["category_clean"] = cat_lower.map(lambda x: canonical.get(x, x))
    return df


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_path = root / "data" / "products.csv"
    model_path = root / "models" / "product_classifier.pkl"
    model_path.parent.mkdir(parents=True, exist_ok=True)

    df = clean_dataframe(pd.read_csv(data_path))

    X = df["product_title"]
    y = df["category_clean"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            ("clf", LinearSVC(random_state=42)),
        ]
    )

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    labels = sorted(y.unique())
    print(f"Rânduri după curățare: {len(df)}")
    print(f"Accuracy: {accuracy_score(y_test, preds):.4f}")
    print(f"Macro F1: {f1_score(y_test, preds, average='macro'):.4f}")
    print(f"Weighted F1: {f1_score(y_test, preds, average='weighted'):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, preds, zero_division=0))
    print("Confusion Matrix (rows=true, cols=pred):")
    print(pd.DataFrame(confusion_matrix(y_test, preds, labels=labels), index=labels, columns=labels))

    joblib.dump(pipeline, model_path)
    print(f"\nModel salvat în: {model_path}")


if __name__ == "__main__":
    main()