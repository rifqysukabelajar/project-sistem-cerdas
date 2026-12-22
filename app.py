"""
app.py — Personal Financial Decision Support System (PFDS)
Knowledge-Based Reasoning dengan Forward Chaining.

Jalankan UI :  streamlit run app.py
Uji sistem  :  python app.py --selftest
"""
import sys
from datetime import date

import financial_calculator as fc
from inference_engine import forward_chaining
from knowledge_base import (CLASSIFICATIONS, FACT_INFO, G_ALERT, G_COND, G_REC, INCOME_TYPES,
                            PRIORITIES, RULES, fmt_rp)

# =============================================================================
# BAGIAN 1 — PENGUJIAN BERBASIS SKENARIO (TC01-TC10)
# Setiap kasus punya skenario POSITIF (kondisi ada -> harus terdeteksi) dan
# skenario NEGATIF (kondisi tidak ada -> tidak boleh terdeteksi).
# Positif yang gagal = false negative; negatif yang terdeteksi = false positive.
# =============================================================================
TM = "2026-12"
TREF = date(2026, 12, 31)


def _tdata(income=3_000_000, spend=(), categories=None, goals=None, records=None, **profile):
    d = fc.blank_data()
    d["profile"].update(profile)
    d["categories"] = categories if categories is not None else [
        fc.new_category("Makan", "esensial", budget=5_000_000)]
    d["income_records"] = records or []
    d["goals"] = goals or []
    if income:
        fc.add_transaction(d, f"{TM}-01", "pemasukan", "Pendapatan", income)
    for cat, amt in spend:
        fc.add_transaction(d, f"{TM}-05", "pengeluaran", cat, amt)
    return d


def _infer(d, ref=TREF):
    return forward_chaining(d, month=TM, ref_date=ref)


def _tc01(pos):
    return _infer(_tdata(spend=[("Makan", 3_200_000 if pos else 2_000_000)])).has("Financial_Deficit")


def _tc02(pos):
    cats = [fc.new_category("Makan", "esensial", budget=500_000)]
    return _infer(_tdata(spend=[("Makan", 600_000 if pos else 400_000)], categories=cats)).has("Budget_Overspending", "Makan")


def _tc03(pos):
    cats = [fc.new_category("Makan", "esensial", budget=300_000 if pos else 500_000,
                            min_need=400_000, min_need_confirmed=True)]
    return _infer(_tdata(categories=cats)).has("Minimum_Need_Risk", "Makan")


def _tc04(pos):
    cats = [fc.new_category("Makan", "esensial", budget=3_000_000 if pos else 2_000_000)]
    d = _tdata(categories=cats, records=[{"month": "2026-11", "amount": 2_500_000.0},
                                         {"month": "2026-10", "amount": 4_000_000.0}])
    return _infer(d).has("Conservative_Income_Risk")


def _tc05(pos):
    d = _tdata(income=0, opening_balance=1_000_000 if pos else 2_000_000, min_buffer=1_500_000)
    return _infer(d).has("Emergency_Buffer_Risk")


def _tc06(pos):
    g = fc.new_goal("Dana Darurat", 6_000_000, 0, "2027-06-30", "tinggi", 100_000 if pos else 1_200_000)
    return _infer(_tdata(goals=[g])).has("Goal_Delay_Risk", "Dana Darurat")


def _tc07(pos):
    goals = ([fc.new_goal("Dana Darurat", 6_000_000, 1_000_000, "2027-12-31", "tinggi"),
              fc.new_goal("Laptop", 8_000_000, 2_000_000, "2027-10-31", "sedang"),
              fc.new_goal("Liburan", 3_000_000, 0, "2027-08-31", "rendah")] if pos else [])
    d = _tdata(goals=goals)
    scs = fc.suggest_scenarios(d, 500_000, TREF)
    ok = all(fc.evaluate_scenario(d, s["allocations"], 500_000, TREF)["valid"] for s in scs)
    return len(scs) >= 2 and ok


def _tc08(pos):
    cats = [fc.new_category("Hiburan", "fleksibel", budget=300_000)]
    d = _tdata(spend=[("Hiburan", 150_000 if pos else 50_000)], categories=cats)
    return _infer(d, ref=date(2026, 12, 10)).has("Projected_Overspending", "Hiburan")


def _tc09(pos):
    cats = [fc.new_category("Hiburan", "fleksibel", 400_000, min_budget=200_000, max_change=50_000, auto_allowed=True),
            fc.new_category("Jajan", "fleksibel", 300_000, max_budget=500_000, max_change=50_000, auto_allowed=True)]
    d = _tdata(categories=cats)
    ok, _ = fc.validate_transfer(d, "Hiburan", "Jajan", 80_000 if pos else 50_000, automatic=True)
    return not ok          # True = perubahan ditolak


def _tc10(pos):
    cats = [fc.new_category("Hiburan", "fleksibel", budget=400_000)]
    d = _tdata(spend=[("Hiburan", 150_000)], categories=cats)
    before = fc.weekly_report(d, TM, "Hiburan")
    ok, _ = fc.set_weekly_budget(d, TM, "Hiburan",
                                 [50_000, 150_000, 100_000, 100_000] if pos else [200_000] * 4)
    after = fc.weekly_report(d, TM, "Hiburan")
    consistent = (after["monthly_budget"] == before["monthly_budget"]
                  and after["monthly_remaining"] == before["monthly_remaining"]
                  and abs(sum(w["aktual"] for w in after["weeks"]) - after["monthly_actual"]) < 1e-6)
    return ok and consistent   # True = perubahan diterima & total konsisten


TEST_CASES = [
    ("TC01", "Pengeluaran lebih besar dari pendapatan", "Defisit terdeteksi", _tc01),
    ("TC02", "Pengeluaran kategori melebihi anggaran", "Alert overspending", _tc02),
    ("TC03", "Kebutuhan minimum lebih besar dari alokasi", "Peringatan kecukupan (Minimum Need Risk)", _tc03),
    ("TC04", "Pendapatan konservatif < total alokasi", "Peringatan risiko", _tc04),
    ("TC05", "Saldo di bawah buffer pengguna", "Buffer belum terpenuhi", _tc05),
    ("TC06", "Target tidak tercapai dengan kontribusi saat ini", "Peringatan keterlambatan", _tc06),
    ("TC07", "Beberapa target berprioritas berbeda", "Alternatif skenario yang valid", _tc07),
    ("TC08", "Pengeluaran berjalan berpotensi melebihi anggaran", "Proyeksi overspending", _tc08),
    ("TC09", "Mode otomatis, perubahan melewati batas", "Perubahan ditolak", _tc09),
    ("TC10", "Anggaran mingguan berubah", "Total & sisa bulanan tetap konsisten", _tc10),
]


def run_test_suite():
    rows, fn, fp = [], 0, 0
    for tid, cond, expected, fn_run in TEST_CASES:
        try:
            pos, neg = bool(fn_run(True)), bool(fn_run(False))
        except Exception as exc:                       # pragma: no cover
            pos, neg, expected = False, True, f"ERROR: {exc}"
        fn += 0 if pos else 1
        fp += 1 if neg else 0
        rows.append({"ID": tid, "Kondisi pengujian": cond, "Hasil yang diharapkan": expected,
                     "Skenario positif": "LULUS" if pos else "GAGAL (false negative)",
                     "Skenario negatif": "LULUS" if not neg else "GAGAL (false positive)",
                     "Status": "LULUS" if (pos and not neg) else "GAGAL"})
    return rows, fn, fp


if "--selftest" in sys.argv:
    _rows, _fn, _fp = run_test_suite()
    for _r in _rows:
        print(f"{_r['ID']}  {_r['Status']:6}  {_r['Kondisi pengujian']}")
    print(f"\nLulus {sum(r['Status'] == 'LULUS' for r in _rows)}/{len(_rows)} | "
          f"false negative: {_fn} | false positive: {_fp}")
    sys.exit(0 if all(r["Status"] == "LULUS" for r in _rows) else 1)


# =============================================================================
# BAGIAN 2 — ANTARMUKA STREAMLIT
# =============================================================================
import pandas as pd          # noqa: E402
import streamlit as st       # noqa: E402

st.set_page_config(page_title="PFDS — Personal Financial DSS", page_icon="💰", layout="wide")

if "data" not in st.session_state:
    st.session_state.data = fc.load_data() if fc.data_exists() else fc.sample_data(date.today())
    if not fc.data_exists():
        fc.save_data(st.session_state.data)
data = st.session_state.data


def persist():
    fc.save_data(st.session_state.data)


SEV = {"danger": st.error, "warning": st.warning, "info": st.info, "ok": st.success}


def render_findings(items, empty="Tidak ada temuan."):
    if not items:
        st.caption(empty)
        return
    for it in items:
        SEV[it["severity"]](f"**{it['rule_id']}** · {it['message']}")


# ---- Sidebar -----------------------------------------------------------------
st.sidebar.title("💰 PFDS")
st.sidebar.caption("Knowledge-Based Reasoning · Forward Chaining")
PAGES = ["Dashboard & Inferensi", "Profil & Pendapatan", "Kategori & Anggaran", "Transaksi",
         "Target Keuangan", "Budget Simulation", "Knowledge Base", "Pengujian Sistem"]
page = st.sidebar.radio("Menu", PAGES)
ref_date = st.sidebar.date_input("Tanggal acuan (hari ini)", value=date.today())
months = fc.months_available(data, ref_date)
default_m = fc.default_month(data, ref_date)
month = st.sidebar.selectbox("Periode (bulan)", months, index=months.index(default_m))
st.sidebar.divider()
if st.sidebar.button("Muat data contoh"):
    st.session_state.data = fc.sample_data(ref_date)
    persist()
    st.rerun()
if st.sidebar.button("Kosongkan semua data"):
    st.session_state.data = fc.blank_data()
    persist()
    st.rerun()


def run_inference():
    return forward_chaining(data, month=month, ref_date=ref_date)


# ---- Halaman: Dashboard -------------------------------------------------------
def page_dashboard():
    st.title("Dashboard & Hasil Inferensi")
    if not data["categories"]:
        st.info("Data masih kosong. Isi profil, kategori, dan transaksi, atau klik **Muat data contoh** di sidebar.")
        return
    res = run_inference()
    wm = res.wm
    g = lambda n, s=None, d=0: wm.get(n, s, d)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pendapatan rata-rata", fmt_rp(g("income_average")))
    c2.metric("Pendapatan konservatif", fmt_rp(g("income_conservative")))
    c3.metric(f"Pemasukan {month}", fmt_rp(g("total_income")))
    c4.metric(f"Pengeluaran {month}", fmt_rp(g("total_expense")))
    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Saldo tersedia", fmt_rp(g("available_balance")))
    er, ar = wm.get("essential_runway"), wm.get("actual_runway")
    c6.metric("Essential Runway", f"{er:.1f} bulan" if er is not None else "-")
    c7.metric("Actual Spending Runway", f"{ar:.1f} bulan" if ar is not None else "-")
    c8.metric("Total anggaran", fmt_rp(g("total_budget")))
    st.caption(f"Pemasukan periode bersumber dari: {wm.fact('total_income').source}. "
               f"Inferensi selesai dalam {res.cycles} siklus, {len(res.activations)} aktivasi aturan.")

    t1, t2, t3, t4 = st.tabs(["Hasil Inferensi", "Anggaran & Pemantauan", "Mode Persetujuan Anggaran",
                              "Penjelasan & Working Memory"])
    with t1:
        st.subheader(G_COND)
        render_findings(res.conditions)
        st.subheader(G_ALERT)
        render_findings(res.alerts, "Tidak ada peringatan.")
        st.subheader(G_REC)
        if not res.recommendations:
            st.caption("Belum ada rekomendasi.")
        for r in res.recommendations:
            text = f"**{r['rule_id']}** · {r['advice'] or r['message']}"
            (st.warning if r["rule_id"] in ("R10", "R13", "KEBIJAKAN") else st.info)(text)

    with t2:
        rows = []
        for c in fc.spending_categories(data):
            n = c["name"]
            rows.append({"Kategori": n, "Klasifikasi": c["classification"], "Prioritas": c["priority"],
                         "Anggaran": g("category_budget", n), "Aktual": g("category_actual", n),
                         "Penggunaan %": round(g("budget_usage_pct", n), 1),
                         "Selisih": g("budget_diff", n), "Proyeksi": round(g("projected_spending", n)),
                         "Porsi pendapatan %": round(g("income_share_pct", n), 1),
                         "Status": ", ".join(x for x, k in (("Overspending", "Budget_Overspending"),
                                                            ("Hampir batas", "Budget_Near_Limit"),
                                                            ("Proyeksi lewat", "Projected_Overspending"),
                                                            ("Di bawah minimum", "Minimum_Need_Risk"))
                                             if wm.has(k, n)) or "Aman"})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.markdown("**Pemantauan mingguan** (bagian dari anggaran bulanan, tidak dijumlahkan dua kali)")
        names = [c["name"] for c in fc.spending_categories(data)]
        if names:
            sel = st.selectbox("Kategori", names, key="wk_cat")
            rep = fc.weekly_report(data, month, sel)
            st.dataframe(pd.DataFrame([{"Minggu": w["minggu"], "Rentang": f"{w['mulai']:%d %b} – {w['selesai']:%d %b}",
                                        "Anggaran": w["anggaran"], "Aktual": w["aktual"], "Sisa": w["sisa"]}
                                       for w in rep["weeks"]]), hide_index=True)
            m1, m2, m3 = st.columns(3)
            m1.metric("Anggaran bulanan", fmt_rp(rep["monthly_budget"]))
            m2.metric("Aktual bulanan", fmt_rp(rep["monthly_actual"]))
            m3.metric("Sisa anggaran bulanan", fmt_rp(rep["monthly_remaining"]))

    with t3:
        mode = data["profile"]["approval_mode"]
        st.write(f"Mode saat ini: **{mode}** (ubah di *Profil & Pendapatan*). Mode otomatis hanya memindahkan "
                 f"alokasi anggaran ke depan dalam batas pengguna; transaksi yang sudah terjadi tidak pernah diubah.")
        plan = fc.propose_transfers(data, wm, month)
        if not plan["targets"]:
            st.success("Tidak ada kategori yang perlu tambahan alokasi.")
        elif plan["needs_user_decision"] or not plan["proposals"]:
            st.warning("Tidak ada alternatif yang memenuhi batasan — **perlu keputusan pengguna** "
                       "(ubah batas kategori atau jalankan Budget Simulation).")
        for i, p in enumerate(plan["proposals"]):
            label = f"{fmt_rp(p['amount'])}: {p['source']} → {p['target']} (aturan {', '.join(p['rule_ids'])})"
            if not p["valid"]:
                st.error(f"Ditolak — {label}. Alasan: {'; '.join(p['reasons'])}")
                continue
            st.info(label)
            if mode == "manual":
                a, b = st.columns(2)
                if a.button("Setujui", key=f"ok{i}"):
                    ok, why = fc.apply_transfer(data, p["source"], p["target"], p["amount"], month, "manual", p["rule_ids"])
                    persist(); st.rerun()
                if b.button("Tolak", key=f"no{i}"):
                    data["budget_change_logs"].append({"month": month, "mode": "manual", "source": p["source"],
                                                       "target": p["target"], "amount": p["amount"],
                                                       "note": "ditolak pengguna", "rule_ids": p["rule_ids"]})
                    persist(); st.rerun()
        if mode == "otomatis" and any(p["valid"] for p in plan["proposals"]):
            if st.button("Jalankan mode otomatis (dalam batas pengguna)"):
                for p in plan["proposals"]:
                    if p["valid"]:
                        fc.apply_transfer(data, p["source"], p["target"], p["amount"], month, "otomatis", p["rule_ids"])
                persist(); st.rerun()
        if data["budget_change_logs"]:
            st.markdown("**Riwayat perubahan anggaran**")
            st.dataframe(pd.DataFrame(data["budget_change_logs"]).drop(columns=["before", "after"], errors="ignore"),
                         hide_index=True)

    with t4:
        st.markdown("**Penjelasan: aturan yang aktif dan fakta pemicunya**")
        for line in res.explanations:
            st.write("• " + line)
        st.markdown("**Working Memory**")
        wm_rows = [{"Jenis": f.kind, "Kode": f.code, "Fakta": FACT_INFO.get(f.name, ("", f.name, ""))[1],
                    "Subjek": f.subject or "-", "Nilai": f.display_value(), "Periode": f.period,
                    "Sumber": f.source, "Aturan pemicu": ", ".join(f.rule_ids)} for f in wm.facts()]
        kind = st.multiselect("Filter jenis fakta", ["input", "derived", "inferred"], default=["derived", "inferred"])
        st.dataframe(pd.DataFrame([r for r in wm_rows if r["Jenis"] in kind]), hide_index=True)
        if st.button("Simpan hasil inferensi ke log"):
            data["inference_logs"].append({
                "timestamp": pd.Timestamp.now().isoformat(timespec="seconds"), "month": month,
                "activated": [{"rule": a["rule_id"], "subject": a["subject"], "fact": a["produces"]}
                              for a in res.activations]})
            persist()
            st.success("Log inferensi tersimpan.")


# ---- Halaman: Profil & Pendapatan ---------------------------------------------
def page_profile():
    st.title("Profil & Pendapatan")
    p = data["profile"]
    with st.form("profile"):
        a, b = st.columns(2)
        p["income_type"] = a.selectbox("Jenis pendapatan", INCOME_TYPES, index=INCOME_TYPES.index(p["income_type"]))
        dep = b.number_input("Jumlah tanggungan", 0, 20, int(p["dependents"]))
        ob = a.number_input("Saldo awal periode (Rp)", value=float(p["opening_balance"]), step=100_000.0)
        mb = b.number_input("Buffer minimum (Rp)", 0.0, value=float(p["min_buffer"]), step=100_000.0)
        th = a.slider("Ambang peringatan anggaran (%)", 50, 100, int(round(p["warning_threshold"] * 100)))
        modes = ["manual", "otomatis"]
        mode = b.selectbox("Mode persetujuan anggaran", modes, index=modes.index(p["approval_mode"]))
        ci = st.number_input("Estimasi pendapatan konservatif (Rp) — 0 = pakai pendapatan terendah riwayat",
                             0.0, value=float(p["conservative_income"]), step=100_000.0)
        if st.form_submit_button("Simpan profil"):
            p.update({"dependents": int(dep), "opening_balance": ob, "min_buffer": mb,
                      "warning_threshold": th / 100, "approval_mode": mode, "conservative_income": ci})
            persist(); st.success("Profil tersimpan."); st.rerun()
    st.subheader("Riwayat pendapatan")
    df = pd.DataFrame(data["income_records"], columns=["month", "amount"])
    edited = st.data_editor(df, num_rows="dynamic", key="inc_editor",
                            column_config={"month": st.column_config.TextColumn("Bulan (YYYY-MM)"),
                                           "amount": st.column_config.NumberColumn("Pendapatan (Rp)", step=100_000)})
    if st.button("Simpan riwayat pendapatan"):
        data["income_records"] = fc.sanitize_income(edited.to_dict("records"))
        persist(); st.rerun()
    c1, c2 = st.columns(2)
    c1.metric("Pendapatan rata-rata", fmt_rp(fc.income_average(data)))
    c2.metric("Pendapatan konservatif", fmt_rp(fc.income_conservative(data)))


# ---- Halaman: Kategori & Anggaran ---------------------------------------------
def page_categories():
    st.title("Kategori & Anggaran Bulanan")
    st.caption("Anggaran bulanan adalah induk anggaran mingguan. Batas maksimum/perubahan = 0 berarti tidak dibatasi.")
    cols = ["name", "classification", "priority", "budget", "min_budget", "max_budget", "max_change",
            "auto_allowed", "min_need", "min_need_confirmed"]
    df = pd.DataFrame(data["categories"], columns=cols)
    num = lambda t: st.column_config.NumberColumn(t, step=10_000, min_value=0)
    edited = st.data_editor(df, num_rows="dynamic", key="cat_editor", column_config={
        "name": "Kategori",
        "classification": st.column_config.SelectboxColumn("Klasifikasi", options=CLASSIFICATIONS, required=True),
        "priority": st.column_config.SelectboxColumn("Prioritas", options=PRIORITIES, required=True),
        "budget": num("Anggaran"), "min_budget": num("Batas min"), "max_budget": num("Batas maks"),
        "max_change": num("Batas perubahan"), "auto_allowed": st.column_config.CheckboxColumn("Izin otomatis"),
        "min_need": num("Kebutuhan minimum"),
        "min_need_confirmed": st.column_config.CheckboxColumn("Min. terkonfirmasi")})
    if st.button("Simpan kategori"):
        clean, errors = fc.sanitize_categories(edited.to_dict("records"))
        for e in errors:
            st.warning(e)
        data["categories"] = clean
        persist(); st.success("Kategori tersimpan."); st.rerun()

    st.subheader("Anggaran mingguan")
    names = [c["name"] for c in fc.spending_categories(data)]
    if not names:
        return
    sel = st.selectbox("Kategori", names, key="wk_edit_cat")
    cur = fc.get_weekly_budget(data, month, sel)
    rng = fc.weekly_ranges(month)
    ws = st.columns(4)
    vals = [w.number_input(f"Minggu {i + 1} ({s:%d}–{e:%d})", 0.0, value=float(cur[i]), step=10_000.0, key=f"w{i}{sel}{month}")
            for i, (w, (s, e)) in enumerate(zip(ws, rng))]
    monthly = fc.get_category(data, sel)["budget"]
    st.caption(f"Total mingguan {fmt_rp(sum(vals))} dari anggaran bulanan {fmt_rp(monthly)}.")
    if st.button("Simpan anggaran mingguan"):
        ok, msg = fc.set_weekly_budget(data, month, sel, vals)
        (st.success if ok else st.error)(msg)
        if ok:
            persist()


# ---- Halaman: Transaksi --------------------------------------------------------
def page_transactions():
    st.title("Transaksi")
    cat_names = [c["name"] for c in data["categories"]]
    with st.form("tx", clear_on_submit=True):
        a, b, c, d_, e = st.columns([1, 1, 1, 1, 2])
        tdate = a.date_input("Tanggal", value=ref_date)
        ttype = b.selectbox("Jenis", ["pengeluaran", "pemasukan"])
        tcat = c.selectbox("Kategori", cat_names + ["Pendapatan"])
        tamt = d_.number_input("Nominal (Rp)", 0.0, step=10_000.0)
        tnote = e.text_input("Catatan")
        if st.form_submit_button("Tambah transaksi") and tamt > 0:
            fc.add_transaction(data, tdate, ttype, tcat, tamt, tnote)
            persist(); st.rerun()
    st.subheader("Semua transaksi (bisa diedit / dihapus)")
    rows = sorted(data["transactions"], key=lambda t: t["date"], reverse=True)
    df = pd.DataFrame([{**t, "date": fc.to_date(t["date"])} for t in rows],
                      columns=["date", "type", "category", "amount", "note"])
    edited = st.data_editor(df, num_rows="dynamic", key="tx_editor", column_config={
        "date": st.column_config.DateColumn("Tanggal"),
        "type": st.column_config.SelectboxColumn("Jenis", options=["pengeluaran", "pemasukan"]),
        "category": st.column_config.SelectboxColumn("Kategori", options=cat_names + ["Pendapatan"]),
        "amount": st.column_config.NumberColumn("Nominal", step=10_000, min_value=0), "note": "Catatan"})
    if st.button("Simpan perubahan transaksi"):
        data["transactions"] = fc.sanitize_transactions(edited.to_dict("records"))
        persist(); st.rerun()


# ---- Halaman: Target ------------------------------------------------------------
def page_goals():
    st.title("Target Keuangan")
    cols = ["name", "target", "saved", "deadline", "priority", "monthly_contribution"]
    df = pd.DataFrame([{**g, "deadline": fc.to_date(g["deadline"])} for g in data["goals"]], columns=cols)
    edited = st.data_editor(df, num_rows="dynamic", key="goal_editor", column_config={
        "name": "Target", "target": st.column_config.NumberColumn("Nominal target", step=100_000, min_value=0),
        "saved": st.column_config.NumberColumn("Terkumpul", step=100_000, min_value=0),
        "deadline": st.column_config.DateColumn("Tenggat"),
        "priority": st.column_config.SelectboxColumn("Prioritas", options=PRIORITIES, required=True),
        "monthly_contribution": st.column_config.NumberColumn("Kontribusi/bulan", step=10_000, min_value=0)})
    if st.button("Simpan target"):
        data["goals"] = fc.sanitize_goals(edited.to_dict("records"))
        persist(); st.rerun()
    if data["goals"]:
        st.dataframe(pd.DataFrame([{
            "Target": g["name"], "Kekurangan": m["gap"], "Sisa bulan": m["months_left"],
            "Dibutuhkan/bulan": round(m["required_monthly"]), "Kontribusi/bulan": m["contribution"],
            "Estimasi tercapai (bulan)": None if m["eta_months"] is None else round(m["eta_months"], 1),
            "Status": "Tepat waktu" if m["contribution"] + 0.5 >= m["required_monthly"] else "Berisiko terlambat"}
            for g in data["goals"] for m in [fc.goal_metrics(g, ref_date)]]), hide_index=True)


# ---- Halaman: Budget Simulation -------------------------------------------------
def page_simulation():
    st.title("Budget Simulation")
    if not data["goals"]:
        st.info("Tambahkan target keuangan terlebih dahulu.")
        return
    basis = st.radio("Dasar pendapatan", ["konservatif", "rata-rata"], horizontal=True)
    info = fc.allocatable_funds(data, month, basis)
    a, b, c, d_ = st.columns(4)
    a.metric(f"Pendapatan {basis}", fmt_rp(info["income"]))
    b.metric("Kebutuhan minimum & kewajiban", fmt_rp(info["committed"]))
    c.metric("Cicilan pemulihan buffer", fmt_rp(info["buffer_reserve"]))
    d_.metric("Dana tersedia untuk target", fmt_rp(info["allocatable"]))
    if info["allocatable"] <= 0:
        st.warning("Tidak ada dana yang benar-benar tersedia untuk target setelah kebutuhan minimum, kewajiban, dan "
                   "buffer diperhitungkan. Coba dasar pendapatan rata-rata atau tinjau anggaran.")
        return
    funds = st.number_input("Dana yang dialokasikan per bulan (Rp)", 0.0, float(info["allocatable"]),
                            float(min(500_000, info["allocatable"])), step=10_000.0)
    scenarios = fc.suggest_scenarios(data, funds, ref_date)
    scenarios.append({"name": "Kustom (sesuaikan sendiri)",
                      "allocations": {g["name"]: 0.0 for g in data["goals"]}})
    names = [s["name"] for s in scenarios]
    custom_alloc = {}
    with st.expander("Atur skenario kustom"):
        for g in data["goals"]:
            custom_alloc[g["name"]] = st.number_input(f"Alokasi {g['name']}", 0.0, step=10_000.0, key=f"cu{g['name']}")
    rows = []
    for s in scenarios:
        alloc = custom_alloc if s["name"].startswith("Kustom") else s["allocations"]
        ev = fc.evaluate_scenario(data, alloc, funds, ref_date)
        row = {"Skenario": s["name"], "Total": ev["total"], "Valid": "Ya" if ev["valid"] else "Tidak"}
        for gr in ev["goals"]:
            eta = "∞" if gr["estimasi_bulan"] is None else f"{gr['estimasi_bulan']:.1f} bln"
            row[gr["target"]] = f"{fmt_rp(gr['alokasi'])} → {eta}" + (" ✓" if gr["tepat_waktu"] else "")
        rows.append(row)
        s["_alloc"], s["_ev"] = alloc, ev
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("✓ = kontribusi cukup untuk mencapai target sebelum tenggat.")
    pick = st.selectbox("Pilih skenario", names)
    chosen = scenarios[names.index(pick)]
    for v in chosen["_ev"]["violations"]:
        st.error(v)
    col1, col2 = st.columns(2)
    if col1.button("Setujui & terapkan skenario", disabled=not chosen["_ev"]["valid"]):
        fc.apply_scenario(data, pick, chosen["_alloc"], "disetujui")
        persist(); st.success("Kontribusi bulanan target diperbarui."); st.rerun()
    if col2.button("Tolak skenario ini"):
        fc.apply_scenario(data, pick, chosen["_alloc"], "ditolak")
        persist(); st.info("Penolakan dicatat; tidak ada perubahan pada target.")


# ---- Halaman: Knowledge Base ------------------------------------------------------
def page_kb():
    st.title("Knowledge Base")
    st.subheader("Aturan IF–THEN")
    st.dataframe(pd.DataFrame([{"ID": r.id, "Kelompok": r.kb, "Nama": r.name, "IF": r.if_text, "THEN": r.then_text}
                               for r in RULES]), hide_index=True)
    st.caption("R19 adalah aturan tambahan agar INF10 (Budget Adjustment Candidate) punya penghasil.")
    st.subheader("Katalog fakta")
    st.dataframe(pd.DataFrame([{"Kode": v[0], "Nama": k, "Keterangan": v[1], "Jenis": v[2]}
                               for k, v in FACT_INFO.items()]), hide_index=True)


# ---- Halaman: Pengujian --------------------------------------------------------------
def page_tests():
    st.title("Pengujian Sistem (TC01–TC10)")
    st.caption("Setiap kasus diuji dengan skenario positif (harus terdeteksi) dan negatif (tidak boleh terdeteksi).")
    if st.button("Jalankan semua pengujian"):
        rows, fn, fp = run_test_suite()
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        passed = sum(r["Status"] == "LULUS" for r in rows)
        a, b, c = st.columns(3)
        a.metric("Lulus", f"{passed}/{len(rows)}")
        b.metric("False negative", fn)
        c.metric("False positive", fp)


{"Dashboard & Inferensi": page_dashboard, "Profil & Pendapatan": page_profile,
 "Kategori & Anggaran": page_categories, "Transaksi": page_transactions, "Target Keuangan": page_goals,
 "Budget Simulation": page_simulation, "Knowledge Base": page_kb, "Pengujian Sistem": page_tests}[page]()
