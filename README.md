# Product Category Classifier

Clasificator automat pentru categorisirea produselor din `data/products.csv` pe baza titlului (`Product Title`), folosind `TfidfVectorizer` și `LinearSVC` într-un `Pipeline` `scikit-learn`.

## Structura proiectului
- `data/products.csv` – setul de date brut (~35.000 de produse)
- `models/product_classifier.pkl` – pipeline-ul antrenat și salvat
- `notebooks/01_product_classification_analysis.ipynb` – curățare date, comparație modele și matrice de confuzie
- `src/train_model.py` – curățare, split stratificat, antrenare, evaluare și salvare model
- `src/predict_category.py` – inferență interactivă sau în batch
- `requirements.txt` – dependențele Python

## Instalare
```bash
pip install -r requirements.txt