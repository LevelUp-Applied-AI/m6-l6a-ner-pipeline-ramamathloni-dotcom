import pandas as pd
import spacy
from spacy.pipeline import EntityRuler
from collections import Counter

# 1. SETUP: Load Data and Model
nlp = spacy.load("en_core_web_sm")
df = pd.read_csv("data/climate_articles.csv")
gold_df = pd.read_csv("data/gold_entities.csv")

# 2. DEFINE CUSTOM PATTERNS (10 patterns, 8 concepts, 3+ labels)
patterns = [
    {"label": "POLICY", "pattern": "Paris Agreement"},
    {"label": "POLICY", "pattern": [{"LOWER": "paris"}, {"LOWER": "agreement"}]},
    {"label": "POLICY", "pattern": "Kyoto Protocol"},
    {"label": "POLICY", "pattern": "Carbon Border Adjustment Mechanism"},
    {"label": "CLIMATE_EVENT", "pattern": [{"LOWER": "cop"}, {"IS_DIGIT": True}]},
    {"label": "CLIMATE_EVENT", "pattern": "COP"},
    {"label": "CLIMATE_EVENT", "pattern": "Climate Ambition Summit"},
    {"label": "CLIMATE_EVENT", "pattern": "Bonn Climate Change Conference"},
    {"label": "REPORT", "pattern": "IPCC"},
    {"label": "THRESHOLD", "pattern": [{"TEXT": {"REGEX": r"^\d+(\.\d+)?$"}}, {"LOWER": "degrees"}, {"LOWER": "celsius"}]}
]

# 3. EVALUATION FUNCTION (The Lab 6A Logic)
def evaluate_on_standard_labels(model, df, gold_df):
    """
    Measures performance ONLY on overlapping standard labels: 
    (ORG, GPE, DATE, LAW, MONEY, PERSON, QUANTITY, LOC, EVENT, WORK_OF_ART)
    """
    standard_labels = {"ORG", "GPE", "DATE", "LAW", "MONEY", "PERSON", "QUANTITY", "LOC", "EVENT", "WORK_OF_ART"}
    
    en_df = df[df['language'] == 'en'].copy()
    preds = []
    for _, row in en_df.iterrows():
        doc = model(row['text'])
        for ent in doc.ents:
            # ONLY include standard labels for evaluation delta
            if ent.label_ in standard_labels:
                preds.append((row['id'], ent.text, ent.label_))
    
    gold_set = set(zip(gold_df['text_id'], gold_df['entity_text'], gold_df['entity_label']))
    pred_set = set(preds)
    
    tp = len(pred_set.intersection(gold_set))
    precision = tp / len(pred_set) if len(pred_set) > 0 else 0
    recall = tp / len(gold_set) if len(gold_set) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return {"precision": precision, "recall": recall, "f1": f1, "counts": dict(Counter([p[2] for p in preds]))}

# 4. BEFORE COMPARISON (Baseline)
print("--- RUNNING BASELINE (Without Custom Rules) ---")
metrics_before = evaluate_on_standard_labels(spacy.load("en_core_web_sm"), df, gold_df)

# 5. AFTER COMPARISON (With Custom Rules)
print("--- RUNNING CUSTOM RULER (With Rules Added Before NER) ---")
ruler = nlp.add_pipe("entity_ruler", before="ner")
ruler.add_patterns(patterns)
metrics_after = evaluate_on_standard_labels(nlp, df, gold_df)

# 6. OUTPUT THE EVALUATION DELTA
print("\n" + "="*40)
print("FINAL DELTA RESULTS (Standard Labels Only)")
print("="*40)
print(f"{'Metric':<12} | {'Before':<8} | {'After':<8} | {'Delta':<8}")
print("-" * 40)

for m in ['precision', 'recall', 'f1']:
    b, a = metrics_before[m], metrics_after[m]
    print(f"{m:<12} | {b:.4f} | {a:.4f} | {a-b:+.4f}")

print("="*40)
print("\nEntity Counts (Standard Labels Only):")
print(f"Before: {metrics_before['counts']}")
print(f"After:  {metrics_after['counts']}")