"""Analytic data build from the raw KLoSA files.

Frailty index: 31 items common to all 10 waves, coded in the same way at every wave
  - chronic disease: cumulative diagnosis (KEIS-derived Lt chronic_a..i); cerebrovascular code 3 (suspected stroke/TIA) -> deficit
  - ADL/IADL 14 items 1/3/5 -> 0/.5/1 ; SRH, vision, hearing 5-level -> 0/0/.5/.75/1
  - CES-D depressed-mood item 1-4 -> 0/.33/.67/1 ; vision/hearing limitation, falls: yes=1
  - fear of falling 1/3/5 -> 0/.5/1 ; 2-week depressed mood (C141) dropped (absent waves 5-10)
Variants: backbone (25 items, without the 6 sensory/fall items) and dichotomous SRH/sensory coding.
Times: years since each person's baseline interview date (actual y/m/d).
"""
import os, sys, pickle
import numpy as np, pandas as pd, pyreadstat

D, OUT = sys.argv[1], sys.argv[2]
W = range(1, 11)
# Wave 8 structured file: the version with 27 August 2026 in its name. Compared with the 13 April 2026 file,
# only w08naturalteeth differs, a variable not used here; the two chewing variables appear to be interchanged in both versions.
STR_RELEASE = {8: "20260827"}
CHRONIC = [("C006", "a"), ("C011", "b"), ("C016", "c"), ("C023", "d"), ("C028", "e"),
           ("C033", "f"), ("C038", "g"), ("C043", "h"), ("C048", "i")]
EXTRA = ["C214", "C216", "C217"]
ADL = ["C201", "C202", "C203", "C204", "C205", "C206", "C207", "C208",
       "C209", "C210", "C211", "C212", "C213", "C215"]
OTHER = [("C152", "srh"), ("C144", "g4"), ("C081", "bin"), ("C084", "bin"),
         ("C075", "sens"), ("C083", "sens"), ("C056", "bin"), ("C061", "fof")]
AUGMENT = ["C081", "C084", "C075", "C083", "C056", "C061"]
MAPS = {"bin": {1: 1.0, 5: 0.0}, "bin3": {1: 1.0, 3: 1.0, 5: 0.0}, "adl": {1: 0.0, 3: 0.5, 5: 1.0},
        "g4": {1: 0.0, 2: 1/3, 3: 2/3, 4: 1.0}, "srh": {1: 0, 2: 0, 3: .5, 4: .75, 5: 1.0},
        "sens": {1: 0, 2: 0, 3: .5, 4: .75, 5: 1.0}, "fof": {1: 0.0, 3: 0.5, 5: 1.0},
        "dich5": {1: 0, 2: 0, 3: 0, 4: 1.0, 5: 1.0}}


def sc(x, scheme):
    return x.where(x >= 0).map(MAPS[scheme])


def read(fn, wanted):
    _, m = pyreadstat.read_sav(os.path.join(D, fn), metadataonly=True)
    names = {c.lower(): c for c in m.column_names}
    use = [names[v.lower()] for v in wanted if v.lower() in names]
    df, _ = pyreadstat.read_sav(os.path.join(D, fn), usecols=use)
    return df.rename(columns={names[v.lower()]: v for v in wanted if v.lower() in names})


per_wave = []
for w in W:
    p = f"w{w:02d}"
    s = read(f"str{w:02d}_{STR_RELEASE.get(w, '20260413')}.sav", ["pid"] + [p + c for c in ADL + EXTRA] + [p + c for c, _ in OTHER]
             + [p + "C085", p + "C086", p + "C087"])
    lt = read(f"Lt{w:02d}_20260413.sav", ["pid", f"{p}mniw_y", f"{p}mniw_m", f"{p}mniw_d"]
              + [f"{p}chronic_{l}" for _, l in CHRONIC])
    s = s.merge(lt, on="pid", how="left")
    S = pd.DataFrame({"pid": s.pid})
    for c, l in CHRONIC:
        x = s[f"{p}chronic_{l}"]
        # Code 3 (suspected stroke or transient ischemic attack) exists only for cerebrovascular disease (g) and is a deficit.
        # The wave 5 value labels of chronic_g say 0/1, but the data use the same 1/3/5 codes as every other wave.
        S[c] = sc(x, "bin3" if l == "g" else "bin").values
    for c in ADL + EXTRA:
        S[c] = sc(s[p + c], "adl")
        if c in EXTRA: print(w, c, s[p + c].value_counts(dropna=False).to_dict())
    for c, sch in OTHER:
        S[c] = sc(s[p + c], sch)
    items = [c for c, _ in CHRONIC] + ADL + [c for c, _ in OTHER]
    backbone = [c for c in items if c not in AUGMENT]

    def fi(cols, frame):
        it = frame[cols]; nm = it.notna().sum(axis=1)
        v = it.sum(axis=1) / nm
        return v.where(nm >= 0.8 * len(cols))
    rec = pd.DataFrame({"pid": s.pid, "wave": w})
    rec["fi"] = fi(items, S).values
    rec["fi_backbone"] = fi(backbone, S).values
    Sd = S.copy()
    for c in ["C152", "C075", "C083"]:
        Sd[c] = sc(s[p + c], "dich5")
    rec["fi_dich"] = fi(items, Sd).values
    rec["fi_34"] = fi(items + EXTRA, S).values
    rec["fi_nooral"] = fi([c for c in items if c not in ("C202", "C204")], S).values
    rec["iw_date"] = pd.to_datetime(dict(year=s[f"{p}mniw_y"], month=s[f"{p}mniw_m"], day=s[f"{p}mniw_d"]),
                                    errors="coerce").values
    c86, c87 = s[p + "C086"].where(s[p + "C086"] > 0), s[p + "C087"].where(s[p + "C087"] > 0)
    if w == 8:   # in the wave 8 public file the two chewing variables appear to be interchanged (non-wearers answered "C086")
        c86, c87 = c87, c86
    rec["denture"] = s[p + "C085"].map({1: 1, 5: 0}).values
    rec["chew"] = c86.where(c86.notna(), c87).values          # composite (denture item if wearer)
    rec["chew_c087"] = c87.values                              # uniform item, all respondents
    rec["chew_c086"] = c86.values
    if w == 1:
        items_w1 = S.copy()
    per_wave.append(rec)
    print(f"wave {w}: n={len(rec)} FI nonmiss={rec.fi.notna().sum()} mean={rec.fi.mean():.3f}")
long = pd.concat(per_wave, ignore_index=True)

# baseline covariates and design
b = read("Lt01_20260413.sav", ["pid", "hhid", "ed", "w01wgt_c", "w01region1", "w01region2", "w01enu_type",
                                "w01A002_age", "w01gender1", "w01edu", "w01marital", "w01hhinc", "w01smoke",
                                "w01Alc", "w01bmi", "w01C108"])
base = pd.DataFrame({"pid": b.pid, "hhid": b.hhid, "ed": b.ed, "wt0": b.w01wgt_c})
base["stratum"] = (b.w01region1.astype(int).astype(str) + "_" + b.w01region2.astype(int).astype(str)
                   + "_" + b.w01enu_type.astype(int).astype(str))
base["age"] = b.w01A002_age
base["female"] = (b.w01gender1 == 5).astype(int)
base["edu"] = b.w01edu.where(b.w01edu.isin([1, 2, 3, 4]))
base["married"] = b.w01marital.where(b.w01marital > 0).map(lambda v: 1.0 if v == 1 else 0.0)
base["hhinc"] = b.w01hhinc.where(b.w01hhinc >= 0)
base["smoke"] = b.w01smoke.where(b.w01smoke >= 0)            # 0 never, 1 former, 2 current
base["alc"] = b.w01Alc.where(b.w01Alc > 0).map({3: 0, 2: 1, 1: 2})  # 0 never, 1 former, 2 current
base["bmi"] = b.w01bmi
base["exercise"] = b.w01C108.map({1: 1.0, 5: 0.0})
w1 = long[long.wave == 1].set_index("pid")
for c in ["fi", "fi_34", "fi_backbone", "fi_dich", "fi_nooral", "chew", "chew_c087", "chew_c086", "denture", "iw_date"]:
    base[c + "0"] = base.pid.map(w1[c])

# deaths
dl = []
for w in range(2, 11):
    fn = f"w{w:02d}_exit.sav" if w < 10 else "w10_exit_20260227.sav"
    cols = ["pid", f"w{w:02d}x_a010y", f"w{w:02d}x_a010m", f"w{w:02d}x_a010d"]
    x = read(fn, cols)[cols]                         # select by name: the column order in the file is not relied on
    x.columns = ["pid", "dy", "dm", "dd"]; x["exit_wave"] = w
    dl.append(x)
dth = pd.concat(dl).drop_duplicates("pid")
base = base.merge(dth, on="pid", how="left")

with open(OUT, "wb") as fh:
    pickle.dump({"base": base, "long": long, "items_w1": items_w1}, fh)
print("saved", OUT, base.shape, long.shape)
