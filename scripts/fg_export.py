"""Export the Model 3 analysis file for the independent Fine-Gray check in R (cmprsk::crr).
Usage: python3 fg_export.py COHORT.pkl OUT.csv   (individual-level file: keep it inside the analysis folder)"""
import sys, pandas as pd
d = pd.read_pickle(sys.argv[1])
d[["pid", "time", "event", "poor_chew", "age10", "female", "edu2", "edu3", "edu4", "fi01"]].to_csv(sys.argv[2], index=False)
print("saved", sys.argv[2], len(d))
