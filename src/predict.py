"""
predict.py — Run inference on new emails using the fine-tuned DistilBERT model.

Usage:
  python src/predict.py --text "Congratulations! You won a prize. Click here."
  python src/predict.py --input data/raw/new_emails.csv --output predictions.csv
"""

import argparse
import torch
import pandas as pd
from pathlib import Path
from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast

from config import MODEL_DIR, MAX_LENGTH, ID2LABEL
from preprocess import clean_email_text


class PhishingDetector:
    def __init__(self, model_dir: str = None):
        model_path = Path(model_dir or MODEL_DIR) / "best_model"
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {model_path}. "
                "Run train.py first."
            )

        self.device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = DistilBertTokenizerFast.from_pretrained(str(model_path))
        self.model     = DistilBertForSequenceClassification.from_pretrained(str(model_path))
        self.model.to(self.device)
        self.model.eval()

    def predict(self, text: str) -> dict:
        cleaned  = clean_email_text(text)
        encoding = self.tokenizer(
            cleaned,
            max_length=MAX_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        encoding = {k: v.to(self.device) for k, v in encoding.items()}

        with torch.no_grad():
            outputs = self.model(**encoding)
            probs   = torch.softmax(outputs.logits, dim=-1).squeeze().cpu()

        predicted_id = probs.argmax().item()
        return {
            "label":          ID2LABEL[predicted_id],
            "confidence":     round(probs[predicted_id].item(), 4),
            "score_legit":    round(probs[0].item(), 4),
            "score_phishing": round(probs[1].item(), 4),
        }

    def predict_batch(self, texts: list) -> list:
        return [self.predict(t) for t in texts]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group  = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text",  help="Single email text to classify")
    group.add_argument("--input", help="CSV file with a 'text' column")
    parser.add_argument("--output", default="predictions.csv")
    args = parser.parse_args()

    detector = PhishingDetector()

    if args.text:
        result = detector.predict(args.text)
        print(f"\nLabel      : {result['label'].upper()}")
        print(f"Confidence : {result['confidence'] * 100:.1f}%")
        print(f"  -> Phishing score : {result['score_phishing']}")
        print(f"  -> Legit score    : {result['score_legit']}")
    else:
        df      = pd.read_csv(args.input)
        results = detector.predict_batch(df["text"].tolist())
        df_out  = pd.concat([df, pd.DataFrame(results)], axis=1)
        df_out.to_csv(args.output, index=False)
        print(f"Predictions saved to {args.output}")