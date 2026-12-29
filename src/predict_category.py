import argparse
from pathlib import Path
import joblib


def main() -> None:
    parser = argparse.ArgumentParser(description="Predicție categorie produs după titlu.")
    parser.add_argument(
        "--titles",
        nargs="+",
        help="Lista de titluri pentru testare rapidă fără mod interactiv.",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    model_path = root / "models" / "product_classifier.pkl"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Nu am găsit modelul la {model_path}. Rulează mai întâi: python src/train_model.py"
        )

    model = joblib.load(model_path)

    if args.titles:
        preds = model.predict(args.titles)
        for title, pred in zip(args.titles, preds):
            print(f"{title} -> {pred}")
        return

    print("Model încărcat. Introdu titlul produsului (sau 'exit' pentru ieșire).")
    while True:
        title = input("\nTitlu produs: ").strip()
        if not title or title.lower() in {"exit", "quit", "q"}:
            break
        pred = model.predict([title])[0]
        print(f"Categoria prezisă: {pred}")


if __name__ == "__main__":
    main()