"""Table S1: baseline (2006) prevalence of each deficit (score > 0 among non-missing responses; N = 10,254),
plus the three IADL items added in the 34-item index. Usage: python3 table_s1.py DATA.pkl OUT.csv"""
import sys, pickle, pandas as pd
S = pickle.load(open(sys.argv[1], "rb"))["items_w1"]
rows = [dict(item=c, n_nonmissing=int(S[c].notna().sum()), prevalence_pct=round((S[c] > 0).sum() / S[c].notna().sum() * 100, 1))
        for c in S.columns if c != "pid"]
t = pd.DataFrame(rows); t.to_csv(sys.argv[2], index=False); print(f"N = {len(S)}"); print(t.to_string(index=False))
