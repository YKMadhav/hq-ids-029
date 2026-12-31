"""Summarise audit/dedup_rerun_log.txt: full test (73,791) against within-test de-duplicated test (52,644)."""
import os, pandas as pd
f = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'dedup_rerun_log.txt')
d = pd.DataFrame([l.split() for l in open(f)], columns=['test', 'seed', 'model', 'n', 'acc', 'bal_acc', 'auc', 'mcc', 'fpr']).astype({k: float for k in ['acc', 'bal_acc', 'auc', 'mcc', 'fpr']})
g = d.groupby(['model', 'test'])[['acc', 'bal_acc', 'auc', 'fpr']].mean()
print('| Model | Seeds | Acc. full | Acc. dedup | Bal. acc. full / dedup | AUC full / dedup | FPR full / dedup |\n|---|---|---|---|---|---|---|')
for m in ['Majority', 'Stump', 'RandomForest', 'XGBoost', 'ClassicalMLP', 'HybridQNN', 'QNN_Bypassed', 'QNN_Frozen']:
    a, b = g.loc[(m, 'FULL')], g.loc[(m, 'DEDUP')]; n = d[(d.model == m) & (d.test == 'FULL')].seed.nunique()
    print(f'| {m} | {n} | {100*a.acc:.2f} | {100*b.acc:.2f} | {100*a.bal_acc:.2f} / {100*b.bal_acc:.2f} | {a.auc:.4f} / {b.auc:.4f} | {100*a.fpr:.1f} / {100*b.fpr:.1f} |')
