# Product Category Classifier

Clasificator automat pentru categorisirea produselor din `products.csv` pe baza titlului (`Product Title`), folosind `TfidfVectorizer` și `LinearSVC` într-un `Pipeline` `scikit-learn`.

## Structura proiectului
- `data/products.csv` – setul de date brut
- `src/train_model.py` – curățare, split stratificat, antrenare, evaluare și salvare model
- `src/predict_category.py` – inferență interactivă sau în batch
- `models/product_classifier.pkl` – pipeline-ul antrenat (generat la rulare)
- `notebooks/` – analiză exploratorie, feature engineering și comparație modele

## Instalare
pip install -r requirements.txt
