import sys
import re, itertools, numpy as np, pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Demonstration messages written for this project (1 = spam, 0 = ham)
def build():
    spam = []
    for a,b in itertools.product(["Congratulations!","URGENT:","Dear customer,","Hello,","Final notice:"],
        ["you won a free prize, claim now at http://win.example","your account is blocked, verify your password at www.bank.example",
         "get an instant loan of Rs 50000 with no documents, reply YES","you are selected for a cash reward of $1000, call today",
         "limited offer, buy one get one free, shop now","earn Rs 3000 daily working from home, message us",
         "share your OTP immediately to keep your SIM active","your parcel is waiting, pay the fee at http://post.example"]):
        spam.append(f"{a} {b}")
    ham = []
    for a,b in itertools.product(["Hi,","Hey,","Mom,","Sir,","Reminder:"],
        ["are we meeting for lunch today","I will reach home by 7 pm","please send me the class notes","the lab record is due on Monday",
         "can you call me when you are free","I paid Rs 200 for the tickets","check the syllabus at http://college.example","your OTP lesson is done, see you tomorrow"]):
        ham.append(f"{a} {b}")
    return pd.DataFrame({"text":spam+ham,"label":[1]*len(spam)+[0]*len(ham)})

RULES = {"L": r"http|www\.", "W": r"\b(won|prize|free|reward|offer|loan|earn)\b",
         "U": r"\b(urgent|immediately|now|today|final)\b", "M": r"rs ?\d|\$", "C": r"\b(password|otp|verify|pay)\b"}

def facts(t):
    return {k: bool(re.search(p, t.lower())) for k,p in RULES.items()}

def logic(f):          # (L ∧ (W ∨ U ∨ C)) ∨ (W ∧ (U ∨ M))
    return (f["L"] and (f["W"] or f["U"] or f["C"])) or (f["W"] and (f["U"] or f["M"]))

def hybrid(p, f):      # S ↔ R ∨ H ∨ (N ∧ E)
    R, H, N, E = logic(f), p > 0.9, p > 0.5, any(f.values())
    return R or H or (N and E)

def evaluate():
    df = build()
    groups = [i % 8 for i in range(len(df))]   # same sentence body never in both train and test
    pred = {k: np.zeros(len(df), int) for k in ["Naive Bayes","Logic rules","Hybrid"]}
    for tr, te in GroupKFold(8).split(df.text, df.label, groups):
        v = CountVectorizer()
        m = MultinomialNB().fit(v.fit_transform(df.text.iloc[tr]), df.label.iloc[tr])
        for i, p in zip(te, m.predict_proba(v.transform(df.text.iloc[te]))[:,1]):
            f = facts(df.text.iloc[i])
            pred["Naive Bayes"][i], pred["Logic rules"][i], pred["Hybrid"][i] = p>0.5, logic(f), hybrid(p,f)

    for name, y in pred.items():
        print(name, [round(s(df.label,y),3) for s in (accuracy_score,precision_score,recall_score,f1_score)], confusion_matrix(df.label,y).tolist())

def predict(message):
    df = build()
    vec = CountVectorizer()
    model = MultinomialNB().fit(vec.fit_transform(df.text), df.label)
    p = model.predict_proba(vec.transform([message]))[0, 1]
    f = facts(message)
    result = "SPAM" if hybrid(p, f) else "HAM"
    signs = [k for k, v in f.items() if v]
    print(f"{result} | Naive Bayes probability: {p:.2f} | logic facts true: {signs or 'none'}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        predict(" ".join(sys.argv[1:]))
    else:
        evaluate()
