"""IBM foci v2. Futtatás: pip install streamlit pandas numpy requests
                        streamlit run ibm_foci.py
.streamlit/secrets.toml:  APP_PASSWORD="..."  FREE_WEBHOOK="..."  VIP_WEBHOOK="..." """
import csv, hmac, io, os
from datetime import date
from math import exp, factorial

import numpy as np
import pandas as pd
import requests
import streamlit as st

LEAGUES = {"Premier League": "E0", "La Liga": "SP1", "Bundesliga": "D1", "Serie A": "I1"}
LOG = "tippnaplo.csv"


def secret(key):
    try:
        return st.secrets.get(key, "")
    except Exception:
        return ""


@st.cache_data(ttl=3600)
def load(code, today):
    """Az utolsó 3 szezon eredményei a football-data.co.uk-ról."""
    start = today.year if today.month >= 7 else today.year - 1
    frames = []
    for y in range(start - 2, start + 1):
        url = f"https://www.football-data.co.uk/mmz4281/{y % 100:02d}{(y + 1) % 100:02d}/{code}.csv"
        r = requests.get(url, timeout=15)
        r.raise_for_status()
        frames.append(pd.read_csv(io.StringIO(r.content.decode("utf-8-sig", errors="replace"))))
    df = pd.concat(frames, ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed")
    return df.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG"]).sort_values("Date")


def fit(df, ref, half_life, prior=3.0):
    """Időben súlyozott támadó- és védőerő (1.0 = ligaátlag)."""
    d = df[df.Date < ref]
    w = 0.5 ** ((ref - d.Date).dt.days.to_numpy() / half_life)
    teams = sorted(set(d.HomeTeam) | set(d.AwayTeam))
    ix = {t: i for i, t in enumerate(teams)}
    h = d.HomeTeam.map(ix).to_numpy()
    a = d.AwayTeam.map(ix).to_numpy()
    hg, ag = d.FTHG.to_numpy(float), d.FTAG.to_numpy(float)
    mh, ma = np.average(hg, weights=w), np.average(ag, weights=w)
    n = len(teams)
    att, dfn = np.ones(n), np.ones(n)

    def total(i, v):
        return np.bincount(i, w * v, n)

    for _ in range(25):
        att = (total(h, hg) + total(a, ag) + prior) / (
            total(h, mh * dfn[a]) + total(a, ma * dfn[h]) + prior)
        dfn = (total(h, ag) + total(a, hg) + prior) / (
            total(h, ma * att[a]) + total(a, mh * att[h]) + prior)
        att /= att.mean()
    return {"ix": ix, "att": att, "def": dfn, "mh": mh, "ma": ma}


def matrix(m, home, away, rho=-0.08):
    """Pontos eredmény-valószínűségek (Poisson + Dixon–Coles korrekció)."""
    i, j = m["ix"][home], m["ix"][away]
    lh = m["mh"] * m["att"][i] * m["def"][j]
    la = m["ma"] * m["att"][j] * m["def"][i]
    pois = lambda lam: np.array([exp(-lam) * lam**k / factorial(k) for k in range(11)])
    p = np.outer(pois(lh), pois(la))
    p[0, 0] *= 1 - lh * la * rho
    p[0, 1] *= 1 + lh * rho
    p[1, 0] *= 1 + la * rho
    p[1, 1] *= 1 - rho
    return p / p.sum(), lh, la


def outcomes(p):
    return np.array([np.tril(p, -1).sum(), np.trace(p), np.triu(p, 1).sum()])


def devig(odds):
    inv = 1 / np.array(odds, float)
    return inv / inv.sum()


@st.cache_data
def backtest(df, half_life, n_test=200):
    """Minden meccset csak a korábbi adatokból tippel. Kisebb Brier = jobb."""
    cols = ["AvgH", "AvgD", "AvgA"]
    test = df.dropna(subset=cols).tail(n_test)
    model, market, last, m = [], [], None, None
    for r in test.itertuples():
        if r.Date != last:
            m, last = fit(df, r.Date, half_life), r.Date
        if r.HomeTeam not in m["ix"] or r.AwayTeam not in m["ix"]:
            continue
        real = np.array([r.FTHG > r.FTAG, r.FTHG == r.FTAG, r.FTHG < r.FTAG], float)
        model.append(((outcomes(matrix(m, r.HomeTeam, r.AwayTeam)[0]) - real) ** 2).sum())
        market.append(((devig([r.AvgH, r.AvgD, r.AvgA]) - real) ** 2).sum())
    return float(np.mean(model)), float(np.mean(market)), len(model)


def post(url, text):
    if not url:
        st.error("Nincs webhook beállítva a secrets.toml-ban.")
        return
    try:
        r = requests.post(url, json={"content": text[:2000]}, timeout=10)
        r.raise_for_status()
        st.success("Elküldve.")
    except requests.RequestException as e:
        st.error(f"Nem sikerült elküldeni ({type(e).__name__}).")


def main():
    st.set_page_config(page_title="I☆B☆M", layout="wide")
    st.title("I☆B☆M foci")
    password = secret("APP_PASSWORD")
    if not password:
        st.error("Állítsd be az APP_PASSWORD értéket a secrets.toml-ban.")
        st.stop()
    if not st.session_state.get("ok"):
        typed = st.text_input("Jelszó", type="password")
        if not typed or not hmac.compare_digest(typed.encode(), password.encode()):
            st.stop()
        st.session_state.ok = True
        st.rerun()

    league = st.sidebar.selectbox("Bajnokság", list(LEAGUES))
    half_life = st.sidebar.slider("Felezési idő (nap)", 60, 540, 240, 30)
    try:
        df = load(LEAGUES[league], date.today())
    except Exception as e:
        st.error(f"Nem sikerült letölteni az adatokat: {e}")
        st.stop()
    st.sidebar.caption(f"Utolsó meccs az adatokban: {df.Date.max():%Y-%m-%d}")
    model = fit(df, pd.Timestamp(date.today()) + pd.Timedelta(days=1), half_life)

    tip_tab, test_tab, log_tab = st.tabs(["Tipp", "Visszateszt", "Napló"])
    with tip_tab:
        teams = list(model["ix"])
        c1, c2 = st.columns(2)
        home = c1.selectbox("Hazai", teams)
        away = c2.selectbox("Vendég", [t for t in teams if t != home])
        cols = st.columns(3)
        names = [f"{home} győzelem", "Döntetlen", f"{away} győzelem"]
        odds = [c.number_input(f"Odds: {n}", 1.01, 100.0, v, 0.05)
                for c, n, v in zip(cols, names, [2.5, 3.3, 2.9])]
        p, lh, la = matrix(model, home, away)
        own, fair = outcomes(p), devig(odds)
        ev = own * np.array(odds) - 1
        st.write(f"Várható gólok: {lh:.2f} – {la:.2f}")
        st.dataframe(pd.DataFrame({
            "Kimenet": names, "Modell %": (own * 100).round(1),
            "Piac %": (fair * 100).round(1), "Várható hozam %": (ev * 100).round(1),
        }), hide_index=True)
        st.caption("Az alapértelmezett oddsokat írd át a valódiakra.")

        best = int(ev.argmax())
        if ev[best] < 0.05:
            st.info("Nincs elég value: ezt a meccset érdemes kihagyni.")
        else:
            if ev[best] > 0.20:
                st.warning("Gyanúsan nagy eltérés a piactól. Nézd meg a hiányzókat, "
                           "valószínűbb, hogy a modell téved.")
            msg = (f"⚽ {home} vs {away}\n🎯 {names[best]} @ {odds[best]:.2f}\n"
                   f"Modell szerinti esély: {own[best] * 100:.0f}%\n"
                   "Nem garantált tipp. 18+, csak annyit tegyél, amennyit elveszíthetsz.")
            st.code(msg, language=None)
            b1, b2, b3 = st.columns(3)
            if b1.button("Küldés: free"):
                post(secret("FREE_WEBHOOK"), msg)
            if b2.button("Küldés: VIP"):
                post(secret("VIP_WEBHOOK"), msg)
            if b3.button("Mentés a naplóba"):
                new = not os.path.exists(LOG)
                with open(LOG, "a", newline="", encoding="utf-8") as f:
                    wr = csv.writer(f)
                    if new:
                        wr.writerow(["datum", "meccs", "tipp", "odds", "eselyszazalek", "eredmeny"])
                    wr.writerow([date.today(), f"{home} - {away}", names[best],
                                 odds[best], round(own[best] * 100, 1), ""])
                st.success("Mentve.")

    with test_tab:
        if st.button("Visszateszt az utolsó 200 meccsen"):
            mb, kb, n = backtest(df, half_life)
            st.metric("Modell Brier", f"{mb:.4f}")
            st.metric("Piac Brier", f"{kb:.4f}")
            st.write(f"{n} meccs alapján. " + (
                "A modell ezen a mintán jobb volt, de ez még lehet szerencse." if mb < kb
                else "A piac pontosabb: erre a modellre ne tegyél pénzt."))

    with log_tab:
        if os.path.exists(LOG):
            st.dataframe(pd.read_csv(LOG), hide_index=True)
        else:
            st.write("Még üres. Ments el egy tippet a Tipp fülön.")


if __name__ == "__main__":
    main()
