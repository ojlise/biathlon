"""Build data/teamdays.json: team ski days and weather.

Run from the repo root after adding a race weekend:  python3 scripts/team_days.py
Needs numpy, pandas, scipy, and pdftotext (poppler) to read weather from the IBU reports.

Method (interval-start races only: sprint and individual)
  y      = 100 * ln(course_time / race median)              % slower than the field
  y      = skier's season level + race/start-order trend + residual
  resid  = how much faster or slower than their own normal the skier was that day
Team day = mean residual of a nation's starters (3 or more) in one race.
Clustering = how much bigger the spread between nations is than when nation labels are
shuffled at random within each race (1.0 = no more than chance), with a permutation p-value.
Weather comes from each race's IBU "Competition Data Summary" (report C82).
"""
import glob, json, os, re, subprocess, urllib.request
import numpy as np, pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA = os.path.join(ROOT, "data")
SEASON = "2627"
CODE = {("Men", "Individual"): "SMIN", ("Women", "Individual"): "SWIN", ("Men", "Sprint"): "SMSP",
        ("Women", "Sprint"): "SWSP", ("Men", "Pursuit"): "SMPU", ("Women", "Pursuit"): "SWPU",
        ("Men", "Mass Start"): "SMMS", ("Women", "Mass Start"): "SWMS"}
MIN_RACES, MIN_TEAM, N_PERM = 3, 3, 2000
rng = np.random.default_rng(1)

races = json.load(open(os.path.join(DATA, "races.json")))
# World Cup stop number (CP01, CP02, …) = order of locations by first race date
locs = []
for r in sorted(races, key=lambda r: r["date"]):
    if r["location"] not in locs:
        locs.append(r["location"])
CP = {l: f"CP{i + 1:02d}" for i, l in enumerate(locs)}


# ---------- weather (cached in data/weather.json) ----------
def parse_c82(text):
    def line(lbl):
        l = [x for x in text.splitlines() if x.strip().startswith(lbl) and "Conditions" not in x][0]
        return [s.strip() for s in re.split(r"\s{2,}", l.strip())[1:]]
    num = lambda xs: [float(x.replace("°C", "")) for x in xs]
    w, sc = line("Weather"), line("Snow Condition")
    snow, air = num(line("Snow Temperature")), num(line("Air Temperature"))
    hum = [int(x.rstrip("%")) for x in line("Humidity")]
    wind = line("Wind Direction/Speed")
    return dict(start=re.search(r"START TIME: (\d+:\d+)", text).group(1),
                weather=list(dict.fromkeys(w)), snow_condition=list(dict.fromkeys(sc)),
                snow_start=snow[1], snow_end=snow[3], air_start=air[1], air_end=air[3],
                humidity=round(sum(hum) / len(hum)), wind=wind[1])

wpath = os.path.join(DATA, "weather.json")
weather = json.load(open(wpath)) if os.path.exists(wpath) else {}
for r in races:
    if r["id"] in weather:
        continue
    url = f"https://ibu.blob.core.windows.net/docs/{SEASON}/BT/SWRL/{CP[r['location']]}/{CODE[(r['gender'], r['kind'])]}/C82_v1.pdf"
    try:
        pdf = urllib.request.urlopen(url, timeout=30).read()
        txt = subprocess.run(["pdftotext", "-layout", "-", "-"], input=pdf, capture_output=True).stdout.decode()
        weather[r["id"]] = dict(parse_c82(txt), report=url)
        print("weather", r["id"], weather[r["id"]]["weather"])
    except Exception as e:
        print("no weather for", r["id"], e)
json.dump(weather, open(wpath, "w"), indent=1, ensure_ascii=False)


# ---------- skier residuals ----------
rows = []
for r in races:
    if r["kind"] not in ("Sprint", "Individual"):
        continue
    for x in json.load(open(os.path.join(DATA, r["id"] + ".json"))):
        if x.get("course_time"):
            rows.append(dict(race=r["id"], gender=r["gender"], name=x["name"], nat=x["code"],
                             bib=x["bib"], course=x["course_time"]))
df = pd.DataFrame(rows)
df["y"] = 100 * np.log(df.course / df.groupby("race").course.transform("median"))


def lowess(x, y, frac=0.4):
    n = len(x); k = max(5, int(frac * n)); out = np.empty(n)
    for i in range(n):
        d = np.abs(x - x[i]); idx = np.argsort(d)[:k]; h = d[idx].max() + 1e-9
        w = (1 - (d[idx] / h) ** 3) ** 3
        A = np.c_[np.ones(k), x[idx]]; Aw = A * w[:, None]
        b = np.linalg.lstsq(A.T @ Aw, Aw.T @ y[idx], rcond=None)[0]
        out[i] = b[0] + b[1] * x[i]
    return out


def fit(d, n_iter=30):
    d = d.copy(); d["drift"] = 0.0
    for _ in range(n_iter):
        d["form"] = (d.y - d.drift).groupby(d.name).transform("mean")
        for _, g in d.groupby("race"):
            d.loc[g.index, "drift"] = lowess(g.bib.values.astype(float), (g.y - g.form).values)
    k = d.groupby("name").race.transform("count")
    d["resid"] = (d.y - d.form - d.drift) * k / (k - 1)
    return d


def spread(x, by_race=True):
    keys = ["race", "nat"] if by_race else ["nat"]
    g = x[x.groupby(keys).resid.transform("count") >= MIN_TEAM].groupby(keys).resid
    return (g.mean() ** 2 * g.count()).sum()


def perm_test(x, by_race=True):
    obs = spread(x, by_race); p = []
    for _ in range(N_PERM):
        y = x.copy()
        y["nat"] = y.groupby("race").nat.transform(lambda s: rng.permutation(s.values)) if by_race else rng.permutation(y.nat.values)
        p.append(spread(y, by_race))
    p = np.array(p)
    return obs / p.mean(), (1 + (p >= obs).sum()) / (1 + len(p))


out = dict(updated=max(r["date"] for r in races), method_races=[], races=[], cells=[], summary={})
for gender in ("Women", "Men"):
    d = df[df.gender == gender]
    d = d[d.groupby("name").race.transform("count") >= MIN_RACES].reset_index(drop=True)
    if d.race.nunique() < 2:
        continue
    d = fit(d)
    ratio, p = perm_test(d)
    out["summary"][gender] = dict(ratio=round(ratio, 2), p=round(p, 4), skiers=int(d.name.nunique()),
                                  races=int(d.race.nunique()), noise_sd=round(float(d.resid.std()), 2))
    for rid, x in d.groupby("race"):
        rr, rp = perm_test(x, by_race=False)
        g = x[x.groupby("nat").resid.transform("count") >= MIN_TEAM].groupby("nat").resid
        mean, share_slow = g.mean(), g.apply(lambda s: (s > 0).mean())
        out["races"].append(dict(race=rid, gender=gender, ratio=round(rr, 2), p=round(rp, 3),
                                 slow_days=int(((mean > 0.8) & (share_slow >= 0.75)).sum()),
                                 fast_days=int(((mean < -0.8) & (share_slow <= 0.25)).sum()),
                                 nations=int(g.ngroups), drift=round(float(x.drift.max() - x.drift.min()), 2),
                                 **weather.get(rid, {})))
        for nat, t in x.groupby("nat"):
            if len(t) < MIN_TEAM:
                continue
            out["cells"].append(dict(race=rid, gender=gender, nat=nat, n=len(t), slow=int((t.resid > 0).sum()),
                                     mean=round(float(t.resid.mean()), 2),
                                     skiers=[dict(name=s.name, bib=int(s.bib), resid=round(float(s.resid), 2))
                                             for s in t.sort_values("resid").itertuples()]))
    # does team clustering go with humidity? (only meaningful once there are more races)
rs = pd.DataFrame(out["races"])
if "humidity" in rs and len(rs) >= 6:
    out["summary"]["humidity_r"] = round(float(np.corrcoef(rs.humidity, rs.ratio)[0, 1]), 2)
    out["summary"]["air_r"] = round(float(np.corrcoef(rs.air_start, rs.ratio)[0, 1]), 2)
    out["summary"]["n_races"] = len(rs)
json.dump(out, open(os.path.join(DATA, "teamdays.json"), "w"), ensure_ascii=False, separators=(",", ":"))
print(json.dumps(out["summary"], indent=1))
