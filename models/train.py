import pandas as pd
from src.preprocess import clean_text

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from transformers import BertTokenizer, BertForSequenceClassification
from transformers import Trainer, TrainingArguments
import torch

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("data/labels.csv")
df = df.drop(columns=['Unnamed: 0'], errors='ignore')

# =========================
# CLEAN LABELS
# =========================
df['overall_sentiment'] = df['overall_sentiment'].astype(str).str.strip().str.lower()

df.loc[df['overall_sentiment'].str.contains('negative'), 'overall_sentiment'] = 'negative'
df.loc[df['overall_sentiment'].str.contains('positive'), 'overall_sentiment'] = 'positive'
df.loc[~df['overall_sentiment'].isin(['positive', 'negative']), 'overall_sentiment'] = 'neutral'

# =========================
# TEXT PREPROCESSING
# =========================
df['clean_text'] = df['text_corrected'].apply(clean_text)
df = df[df['clean_text'].str.split().str.len() > 3]

# =========================
# LABEL ENCODING
# =========================
label_map = {'negative': 0, 'neutral': 1, 'positive': 2}
df['label'] = df['overall_sentiment'].map(label_map)

# =========================
# SPLIT
# =========================
train_texts, test_texts, train_labels, test_labels = train_test_split(
    df['clean_text'].tolist(),
    df['label'].tolist(),
    test_size=0.2,
    stratify=df['label'],
    random_state=42
)

# =========================
# TOKENIZER
# =========================
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

train_encodings = tokenizer(train_texts, truncation=True, padding=True)
test_encodings = tokenizer(test_texts, truncation=True, padding=True)

# =========================
# DATASET CLASS
# =========================
class MemeDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

train_dataset = MemeDataset(train_encodings, train_labels)
test_dataset = MemeDataset(test_encodings, test_labels)

# =========================
# MODEL
# =========================
model = BertForSequenceClassification.from_pretrained(
    'bert-base-uncased',
    num_labels=3
)

# =========================
# TRAINING CONFIG (FIXED)
# =========================
training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=2,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    logging_dir='./logs',
    save_strategy="no"
)

# =========================
# TRAINER
# =========================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset
)

# =========================
# TRAIN
# =========================
trainer.train()

# =========================
# EVALUATE
# =========================
predictions = trainer.predict(test_dataset)
preds = predictions.predictions.argmax(axis=1)

print("\nReport:\n", classification_report(test_labels, preds))
# =========================
# SAVE MODEL & TOKENIZER
# =========================
import os

# Create folder if it doesn't exist
save_path = "model/bert_sentiment"
os.makedirs(save_path, exist_ok=True)

print(f"Saving model to {save_path}...")
model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)

print("✅ Model and tokenizer saved successfully!")
print(f"📂 You can now use this folder in your Streamlit app: {save_path}")
