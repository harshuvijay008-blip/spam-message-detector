# Spam Message Detector

Classifies a text message as spam or ham by combining **Naive Bayes** and **propositional logic**.

## Rule
Facts: L = link, W = prize/offer word, U = urgency, M = money, C = password/OTP/payment

- R = (L ∧ (W ∨ U ∨ C)) ∨ (W ∧ (U ∨ M))
- Spam ↔ R ∨ (p > 0.9) ∨ (p > 0.5 ∧ any fact)

## Run
    pip install -r requirements.txt
    python spam_detector.py
    python spam_detector.py "URGENT: verify your password"

## Results (synthetic demo data, 80 messages)
| Model | Accuracy | Recall |
|---|---|---|
| Naive Bayes | 81.2% | 87.5% |
| Logic rules | 93.8% | 87.5% |
| Hybrid | 87.5% | 100% |

## Author
Harshita V
