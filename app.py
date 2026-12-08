from flask import Flask, render_template, request
import joblib, re, string, torch
import nltk
from nltk.corpus import stopwords
from transformers import BertTokenizer, BertForSequenceClassification

nltk.download("stopwords", quiet=True)
stop_words = set(stopwords.words("english"))

app = Flask(__name__)

# Tải các mô hình đã huấn luyện
tfid = joblib.load("saved_models/tfidf.pkl")
models_ml = {
    "Logistic Regression": joblib.load("saved_models/lr.pkl"),
    "Naïve Bayes": joblib.load("saved_models/nb.pkl"),
    "Random Forest": joblib.load("saved_models/rf.pkl"),
    "SVM": joblib.load("saved_models/svm.pkl"),
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = BertTokenizer.from_pretrained("saved_models/bert_model")
bert_model = BertForSequenceClassification.from_pretrained("saved_models/bert_model").to(device)
bert_model.eval()

def cleaning(text):
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"<.*?>+", "", text)
    text = re.sub(r"[%s]" % re.escape(string.punctuation), "", text)
    text = re.sub(r"\n", " ", text)
    text = re.sub(r"\w*\d\w*", "", text)
    return " ".join([w for w in text.split() if w not in stop_words])

@app.route("/", methods=["GET", "POST"])
def index():
    results = []
    input_text = ""
    if request.method == "POST":
        input_text = request.form.get("news_text", "")
        if input_text.strip():
            cleaned = cleaning(input_text)

            # Dự đoán BERT
            encoded = tokenizer(cleaned, max_length=128, padding="max_length", truncation=True, return_tensors="pt")
            with torch.no_grad():
                logits = bert_model(encoded["input_ids"].to(device), attention_mask=encoded["attention_mask"].to(device)).logits
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
                results.append({
                    "name": "BERT (Deep Learning)",
                    "label": "Tin thật (Real)" if probs[1] >= 0.5 else "Tin giả (Fake)",
                    "is_real": bool(probs[1] >= 0.5),
                    "confidence": f"{max(probs)*100:.2f}%"
                })

            # Dự đoán 4 mô hình ML
            vec = tfid.transform([cleaned])
            for name, clf in models_ml.items():
                if hasattr(clf, "probability") and not hasattr(clf, "_effective_probability"):
                    clf._effective_probability = clf.probability
                prob = clf.predict_proba(vec)[0]
                results.append({
                    "name": name,
                    "label": "Tin thật (Real)" if prob[1] >= 0.5 else "Tin giả (Fake)",
                    "is_real": bool(prob[1] >= 0.5),
                    "confidence": f"{max(prob)*100:.2f}%"
                })

    return render_template("index.html", results=results, input_text=input_text)

if __name__ == "__main__":
    app.run(debug=True)