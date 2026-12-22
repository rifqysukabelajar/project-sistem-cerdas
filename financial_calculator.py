"""
financial_calculator.py
=======================
Semua perhitungan keuangan PFDS (tanpa aturan IF-THEN):

  * Input pengguna -> Input Facts & Derived Facts (build_facts)
  * Pendapatan rata-rata & konservatif
  * Periode anggaran: bulanan sebagai induk, mingguan sebagai pembagian
  * Target finansial, runway, proyeksi pengeluaran
  * Budget Simulation (skenario pembagian dana ke target)
  * Mode otomatis terbatas (validasi, usulan, dan penerapan perubahan alokasi)
  * Penyimpanan data (JSON)

Prinsip: tabel transaksi adalah satu-satunya sumber nilai aktual; anggaran
disimpan terpisah dan tidak pernah mengubah transaksi.
"""
from __future__ import annotations

import calendar
import copy
import json
import math
import os
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from knowledge_base import (
    BUFFER_REBUILD_MONTHS, DEFAULT_WARNING_THRESHOLD, FACT_INFO,
    MIN_DAYS_FOR_PROJECTION, PRIORITY_RANK, PROTECTED_CLASSES, SAVING_CLASSES,
)

DAYS_PER_MONTH = 30.4375
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "pfds_data.json")


# ---------------------------------------------------------------------------
# Util dasar
# ---------------------------------------------------------------------------
def _num(x, default: float = 0.0) -> float:
    try:
        if x is None:
            return default
        v = float(x)
        return default if math.isnan(v) else v
    except (TypeError, ValueError):
        return default


def _bool(x) -> bool:
    if isinstance(x, str):
        return x.strip().lower() in ("1", "true", "ya", "yes")
    try:
        return bool(x) and not (isinstance(x, float) and math.isnan(x))
    except Exception:
        return False


def to_date(x) -> date:
    if isinstance(x, datetime):
        return x.date()
    if isinstance(x, date):
        return x
    return datetime.strptime(str(x)[:10], "%Y-%m-%d").date()


def month_key(d: date) -> str:
    return f"{d.year:04d}-{d.month:02d}"


def month_bounds(month: str) -> Tuple[date, date]:
    y, m = (int(p) for p in month.split("-"))
    return date(y, m, 1), date(y, m, calendar.monthrange(y, m)[1])


def shift_month(month: str, delta: int) -> str:
    y, m = (int(p) for p in month.split("-"))
    idx = y * 12 + (m - 1) + delta
    return f"{idx // 12:04d}-{idx % 12 + 1:02d}"


# ---------------------------------------------------------------------------
# Struktur data & penyimpanan (JSON)
# ---------------------------------------------------------------------------
def blank_data() -> Dict[str, Any]:
    return {
        "profile": {
            "name": "Pengguna", "income_type": "tetap", "dependents": 0,
            "opening_balance": 0.0, "min_buffer": 0.0,
            "warning_threshold": DEFAULT_WARNING_THRESHOLD,
            "approval_mode": "manual",          # manual | otomatis
            "conservative_income": 0.0,         # 0 = pakai pendapatan terendah dari riwayat
        },
        "income_records": [],       # {"month": "2026-09", "amount": 3500000}
        "categories": [],           # lihat new_category()
        "transactions": [],         # lihat add_transaction()
        "goals": [],                # lihat new_goal()
        "weekly_budgets": {},       # {"2026-12": {"Hiburan": [w1, w2, w3, w4]}}
        "budget_scenarios": [],
        "inference_logs": [],
        "budget_change_logs": [],
    }


def new_category(name, classification="fleksibel", budget=0.0, priority="sedang", min_budget=0.0,
                 max_budget=0.0, max_change=0.0, auto_allowed=False, min_need=0.0,
                 min_need_confirmed=False) -> Dict[str, Any]:
    """max_budget <= 0 berarti tidak dibatasi; max_change <= 0 berarti tidak dibatasi per perubahan."""
    return {"name": name, "classification": classification, "priority": priority,
            "budget": float(budget), "min_budget": float(min_budget), "max_budget": float(max_budget),
            "max_change": float(max_change), "auto_allowed": bool(auto_allowed),
            "min_need": float(min_need), "min_need_confirmed": bool(min_need_confirmed)}


def new_goal(name, target, saved=0.0, deadline=None, priority="sedang",
             monthly_contribution=0.0) -> Dict[str, Any]:
    return {"name": name, "target": float(target), "saved": float(saved),
            "deadline": str(to_date(deadline)) if deadline else str(date.today() + timedelta(days=365)),
            "priority": priority, "monthly_contribution": float(monthly_contribution)}


def add_transaction(data, tx_date, tx_type, category, amount, note="") -> Dict[str, Any]:
    ids = [t.get("id", 0) for t in data["transactions"]]
    tx = {"id": (max(ids) + 1) if ids else 1, "date": str(to_date(tx_date)), "type": tx_type,
          "category": category, "amount": float(amount), "note": note}
    data["transactions"].append(tx)
    return tx


def load_data(path: Optional[str] = None) -> Dict[str, Any]:
    path = path or DATA_PATH
    data = blank_data()
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            stored = json.load(f)
        for k, v in stored.items():
            if k == "profile":
                data["profile"].update(v)
            else:
                data[k] = v
    return data


def save_data(data, path: Optional[str] = None) -> None:
    path = path or DATA_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def data_exists(path: Optional[str] = None) -> bool:
    return os.path.exists(path or DATA_PATH)


# ---------------------------------------------------------------------------
# Sanitasi tabel hasil edit di UI
# ---------------------------------------------------------------------------
def sanitize_categories(rows) -> Tuple[List[Dict], List[str]]:
    clean, errors, seen = [], [], set()
    for r in rows:
        name = str(r.get("name") or "").strip()
        if not name or name.lower() == "nan":
            continue
        if name in seen:
            errors.append(f"Nama kategori ganda: {name}")
            continue
        seen.add(name)
        c = new_category(
            name, r.get("classification") or "fleksibel", _num(r.get("budget")),
            r.get("priority") or "sedang", _num(r.get("min_budget")), _num(r.get("max_budget")),
            _num(r.get("max_change")), _bool(r.get("auto_allowed")), _num(r.get("min_need")),
            _bool(r.get("min_need_confirmed")))
        if c["min_budget"] > c["budget"]:
            errors.append(f"{name}: batas minimum lebih besar dari anggaran saat ini")
        if c["max_budget"] > 0 and c["budget"] > c["max_budget"]:
            errors.append(f"{name}: anggaran saat ini melebihi batas maksimum")
        clean.append(c)
    return clean, errors


def sanitize_goals(rows) -> List[Dict]:
    out = []
    for r in rows:
        name = str(r.get("name") or "").strip()
        if not name or name.lower() == "nan":
            continue
        try:
            deadline = to_date(r.get("deadline"))
        except Exception:
            deadline = date.today() + timedelta(days=365)
        out.append(new_goal(name, _num(r.get("target")), _num(r.get("saved")), deadline,
                            r.get("priority") or "sedang", _num(r.get("monthly_contribution"))))
    return out


def sanitize_income(rows) -> List[Dict]:
    out = []
    for r in rows:
        m = str(r.get("month") or "").strip()[:7]
        try:
            month_bounds(m)
        except Exception:
            continue
        out.append({"month": m, "amount": _num(r.get("amount"))})
    return sorted(out, key=lambda x: x["month"])


def sanitize_transactions(rows) -> List[Dict]:
    out = []
    for i, r in enumerate(rows, 1):
        try:
            d = to_date(r.get("date"))
        except Exception:
            continue
        amount = _num(r.get("amount"))
        cat = str(r.get("category") or "").strip()
        if amount <= 0 or not cat:
            continue
        out.append({"id": i, "date": str(d), "type": r.get("type") or "pengeluaran",
                    "category": cat, "amount": amount, "note": str(r.get("note") or "")})
    return out


# ---------------------------------------------------------------------------
# Pendapatan: rata-rata & konservatif
# ---------------------------------------------------------------------------
def income_average(data) -> float:
    amounts = [_num(r.get("amount")) for r in data["income_records"]]
    return sum(amounts) / len(amounts) if amounts else 0.0


def income_conservative(data) -> float:
    """Nilai konservatif: estimasi yang dikonfirmasi pengguna bila diisi, jika tidak
    pendapatan terendah pada riwayat yang tersedia."""
    override = _num(data["profile"].get("conservative_income"))
    if override > 0:
        return override
    amounts = [_num(r.get("amount")) for r in data["income_records"]]
    return min(amounts) if amounts else 0.0


# ---------------------------------------------------------------------------
# Transaksi & agregasi per periode
# ---------------------------------------------------------------------------
def get_category(data, name) -> Optional[Dict]:
    for c in data["categories"]:
        if c["name"] == name:
            return c
    return None


def class_of(data, name) -> Optional[str]:
    c = get_category(data, name)
    return c["classification"] if c else None


def _sum_tx(data, start: date, end: date, tx_type=None, category=None) -> float:
    total = 0.0
    for t in data["transactions"]:
        d = to_date(t["date"])
        if start <= d <= end and (tx_type is None or t["type"] == tx_type) \
                and (category is None or t["category"] == category):
            total += _num(t["amount"])
    return total


def months_with_transactions(data) -> List[str]:
    return sorted({month_key(to_date(t["date"])) for t in data["transactions"]})


def months_available(data, ref_date=None) -> List[str]:
    ref_date = to_date(ref_date) if ref_date else date.today()
    return sorted(set(months_with_transactions(data)) | {month_key(ref_date)})


def default_month(data, ref_date=None) -> str:
    ms = months_with_transactions(data)
    return ms[-1] if ms else month_key(to_date(ref_date) if ref_date else date.today())


def category_actual(data, name, month) -> float:
    s, e = month_bounds(month)
    return _sum_tx(data, s, e, "pengeluaran", name)


def spending_categories(data) -> List[Dict]:
    return [c for c in data["categories"] if c["classification"] not in SAVING_CLASSES]


def total_expense(data, month) -> float:
    """Pengeluaran operasional: transaksi kategori tabungan/target tidak dihitung sebagai pengeluaran."""
    s, e = month_bounds(month)
    total = 0.0
    for t in data["transactions"]:
        d = to_date(t["date"])
        if t["type"] == "pengeluaran" and s <= d <= e and class_of(data, t["category"]) not in SAVING_CLASSES:
            total += _num(t["amount"])
    return total


def total_income(data, month) -> Tuple[float, str]:
    """Pemasukan periode dari transaksi; jika belum ada, pakai rata-rata riwayat sebagai estimasi."""
    s, e = month_bounds(month)
    real = _sum_tx(data, s, e, "pemasukan")
    if real > 0:
        return real, "transaksi pemasukan"
    return income_average(data), "estimasi (rata-rata riwayat)"


def available_balance(data, month) -> float:
    """Saldo awal + seluruh pemasukan - seluruh pengeluaran sampai akhir periode."""
    _, end = month_bounds(month)
    bal = _num(data["profile"].get("opening_balance"))
    for t in data["transactions"]:
        if to_date(t["date"]) <= end:
            bal += _num(t["amount"]) if t["type"] == "pemasukan" else -_num(t["amount"])
    return bal


def total_budget(data) -> float:
    return sum(c["budget"] for c in spending_categories(data))


def _history_monthly_avg(data, category, month) -> Optional[float]:
    prev = [m for m in months_with_transactions(data) if m < month][-3:]
    if not prev:
        return None
    return sum(category_actual(data, category, m) for m in prev) / len(prev)


def project_spending(data, category, month, ref_date=None) -> float:
    """Proyeksi pengeluaran akhir bulan = aktual + sisa hari x laju harian.
    Laju harian = campuran laju berjalan (bobot = hari berjalan / hari bulan) dan laju histori.
    Kategori 'kewajiban' bersifat tetap (tidak diekstrapolasi)."""
    ref_date = to_date(ref_date) if ref_date else date.today()
    start, end = month_bounds(month)
    actual = category_actual(data, category, month)
    if ref_date >= end or ref_date < start or class_of(data, category) == "kewajiban":
        return actual
    dim = (end - start).days + 1
    elapsed = (ref_date - start).days + 1
    remaining = dim - elapsed
    hist = _history_monthly_avg(data, category, month)
    if elapsed < MIN_DAYS_FOR_PROJECTION:
        return max(actual, hist) if hist is not None else actual
    run_daily = actual / elapsed
    if hist is not None:
        w = elapsed / dim
        daily = run_daily * w + (hist / dim) * (1 - w)
    else:
        daily = run_daily
    return actual + daily * remaining


# ---------------------------------------------------------------------------
# Periode anggaran: bulanan (induk) -> mingguan
# ---------------------------------------------------------------------------
def weekly_ranges(month) -> List[Tuple[date, date]]:
    """4 rentang aktual: tgl 1-7, 8-14, 15-21, dan 22-akhir bulan (minggu ke-4 menyerap sisa hari)."""
    start, end = month_bounds(month)
    out = []
    for i in range(4):
        s = start + timedelta(days=7 * i)
        e = s + timedelta(days=6) if i < 3 else end
        out.append((s, e))
    return out


def default_weekly_split(total, month) -> List[float]:
    days = [(e - s).days + 1 for s, e in weekly_ranges(month)]
    dim = sum(days)
    parts = [round(total * d / dim) for d in days]
    parts[-1] = round(total) - sum(parts[:-1])
    return [float(p) for p in parts]


def get_weekly_budget(data, month, category) -> List[float]:
    cat = get_category(data, category)
    total = cat["budget"] if cat else 0.0
    stored = data.get("weekly_budgets", {}).get(month, {}).get(category)
    if stored and len(stored) == 4 and sum(stored) <= total + 0.5:
        return [float(x) for x in stored]
    return default_weekly_split(total, month)


def set_weekly_budget(data, month, category, values) -> Tuple[bool, str]:
    cat = get_category(data, category)
    if cat is None:
        return False, "Kategori tidak ditemukan."
    vals = [_num(v) for v in values]
    if len(vals) != 4 or any(v < 0 for v in vals):
        return False, "Isi 4 nilai mingguan yang tidak negatif."
    if sum(vals) > cat["budget"] + 0.5:
        return False, "Total alokasi mingguan melebihi anggaran bulanan."
    data.setdefault("weekly_budgets", {}).setdefault(month, {})[category] = vals
    return True, "Anggaran mingguan disimpan."


def weekly_report(data, month, category) -> Dict[str, Any]:
    """Laporan mingguan adalah bagian dari laporan bulanan: sisa bulanan dihitung dari
    transaksi bulan itu (tidak menjumlahkan total mingguan + bulanan -> tidak ada hitung ganda)."""
    cat = get_category(data, category)
    budgets = get_weekly_budget(data, month, category)
    rows = []
    for i, ((s, e), b) in enumerate(zip(weekly_ranges(month), budgets), 1):
        actual = _sum_tx(data, s, e, "pengeluaran", category)
        rows.append({"minggu": i, "mulai": s, "selesai": e, "anggaran": b,
                     "aktual": actual, "sisa": b - actual})
    monthly_actual = category_actual(data, category, month)
    monthly_budget = cat["budget"] if cat else 0.0
    return {"weeks": rows, "monthly_budget": monthly_budget, "monthly_actual": monthly_actual,
            "monthly_remaining": monthly_budget - monthly_actual,
            "weekly_allocated": sum(budgets), "weekly_unallocated": monthly_budget - sum(budgets)}


# ---------------------------------------------------------------------------
# Target finansial
# ---------------------------------------------------------------------------
def goal_metrics(goal, ref_date=None) -> Dict[str, Any]:
    ref_date = to_date(ref_date) if ref_date else date.today()
    gap = max(0.0, _num(goal["target"]) - _num(goal["saved"]))
    days = (to_date(goal["deadline"]) - ref_date).days
    months_left = math.ceil(days / DAYS_PER_MONTH) if days > 0 else 0
    required = gap / months_left if months_left > 0 else gap
    contribution = _num(goal.get("monthly_contribution"))
    eta = (gap / contribution) if contribution > 0 and gap > 0 else (0.0 if gap == 0 else None)
    return {"gap": gap, "months_left": months_left, "required_monthly": required,
            "contribution": contribution, "eta_months": eta, "overdue": days <= 0 and gap > 0}


# ---------------------------------------------------------------------------
# Runway
# ---------------------------------------------------------------------------
def essential_monthly_need(data) -> float:
    total = 0.0
    for c in data["categories"]:
        if c["classification"] in PROTECTED_CLASSES:
            total += c["min_need"] if (c["min_need_confirmed"] and c["min_need"] > 0) else c["budget"]
    return total


# ---------------------------------------------------------------------------
# Fakta: Input Facts + Derived Facts -> Working Memory awal
# ---------------------------------------------------------------------------
def build_facts(data, month, ref_date=None) -> List[Dict[str, Any]]:
    ref_date = to_date(ref_date) if ref_date else date.today()
    p = data["profile"]
    facts: List[Dict[str, Any]] = []

    def add(name, value, subject=None, unit="", source="", period=None):
        if value is None:
            return
        code, _label, kind = FACT_INFO[name]
        facts.append({"name": name, "value": value, "subject": subject, "kind": kind, "code": code,
                      "unit": unit, "source": source, "period": month if period is None else period})

    # --- Input facts (profil)
    add("income_history", [_num(r["amount"]) for r in data["income_records"]], unit="Rp", source="input pengguna")
    add("income_type", p["income_type"], source="input pengguna")
    add("opening_balance", _num(p["opening_balance"]), unit="Rp", source="input pengguna")
    add("dependents", int(_num(p["dependents"])), source="input pengguna")
    add("transaction_count", len(data["transactions"]), source="tabel transaksi")
    add("approval_mode", p["approval_mode"], source="pengaturan pengguna")
    add("min_buffer", _num(p["min_buffer"]), unit="Rp", source="input pengguna")
    add("warning_threshold", _num(p.get("warning_threshold"), DEFAULT_WARNING_THRESHOLD),
        source="pengaturan pengguna")

    # --- Derived facts global
    avg, cons = income_average(data), income_conservative(data)
    inc, inc_src = total_income(data, month)
    add("income_average", avg, unit="Rp", source="rata-rata riwayat")
    add("income_conservative", cons, unit="Rp", source="riwayat terendah / estimasi pengguna")
    add("total_income", inc, unit="Rp", source=inc_src)
    add("total_expense", total_expense(data, month), unit="Rp", source="tabel transaksi")
    balance = available_balance(data, month)
    add("available_balance", balance, unit="Rp", source="saldo awal + arus kas s.d. akhir periode")
    add("total_budget", total_budget(data), unit="Rp", source="jumlah anggaran kategori")

    # --- Per kategori
    projected_total = 0.0
    for c in data["categories"]:
        n = c["name"]
        actual = category_actual(data, n, month)
        add("classification", c["classification"], n, source="input pengguna")
        add("priority", c["priority"], n, source="input pengguna")
        add("category_budget", c["budget"], n, "Rp", "input pengguna (bulanan)")
        add("min_budget", c["min_budget"], n, "Rp", "pengaturan pengguna")
        add("max_budget", c["max_budget"], n, "Rp", "pengaturan pengguna")
        add("max_change", c["max_change"], n, "Rp", "pengaturan pengguna")
        add("auto_allowed", bool(c["auto_allowed"]), n, source="pengaturan pengguna")
        add("min_need", c["min_need"], n, "Rp", "estimasi, dikonfirmasi pengguna" if c["min_need_confirmed"] else "estimasi belum dikonfirmasi")
        add("min_need_confirmed", bool(c["min_need_confirmed"]), n, source="pengaturan pengguna")
        add("category_actual", actual, n, "Rp", "tabel transaksi")
        if c["classification"] in SAVING_CLASSES:
            continue
        usage = (actual / c["budget"] * 100) if c["budget"] > 0 else (999.0 if actual > 0 else 0.0)
        proj = project_spending(data, n, month, ref_date)
        projected_total += proj
        add("budget_usage_pct", usage, n, "%", "aktual / anggaran x 100%")
        add("budget_diff", c["budget"] - actual, n, "Rp", "anggaran - aktual")
        add("projected_spending", proj, n, "Rp", "laju berjalan + histori")
        if avg > 0:
            add("income_share_pct", c["budget"] / avg * 100, n, "%", "anggaran / pendapatan rata-rata")

    # --- Runway (dalam bulan)
    need = essential_monthly_need(data)
    if need > 0:
        add("essential_runway", max(balance, 0.0) / need, unit="bulan", source="saldo / kebutuhan esensial bulanan")
    if projected_total > 0:
        add("actual_runway", max(balance, 0.0) / projected_total, unit="bulan", source="saldo / laju pengeluaran")

    # --- Target finansial
    for g in data["goals"]:
        n = g["name"]
        m = goal_metrics(g, ref_date)
        add("goal_target", _num(g["target"]), n, "Rp", "input pengguna", "sampai tenggat")
        add("goal_saved", _num(g["saved"]), n, "Rp", "input pengguna", "sampai tenggat")
        add("goal_priority", g["priority"], n, source="input pengguna", period="sampai tenggat")
        add("goal_deadline", str(g["deadline"]), n, source="input pengguna", period="sampai tenggat")
        add("goal_contribution", m["contribution"], n, "Rp", "input pengguna (per bulan)", "per bulan")
        add("goal_gap", m["gap"], n, "Rp", "target - tabungan terkumpul", "sampai tenggat")
        add("goal_months_left", float(m["months_left"]), n, "bulan", "tenggat - tanggal acuan", "sampai tenggat")
        add("goal_required_monthly", m["required_monthly"], n, "Rp", "kekurangan / sisa bulan", "per bulan")
    return facts


# ---------------------------------------------------------------------------
# Mode otomatis terbatas: validasi, usulan, penerapan
# ---------------------------------------------------------------------------
def _floor(c) -> float:
    f = c["min_budget"]
    if c["min_need_confirmed"]:
        f = max(f, c["min_need"])
    return f


def validate_transfer(data, source, target, amount, automatic=True) -> Tuple[bool, List[str]]:
    """Syarat: sumber tidak di bawah batas minimum, tujuan tidak melebihi batas maksimum,
    total anggaran tetap, tidak ada kebutuhan wajib yang dikorbankan, dan (otomatis) dalam
    batas perubahan + izin kategori."""
    reasons: List[str] = []
    s, t = get_category(data, source), get_category(data, target)
    amount = _num(amount)
    if s is None or t is None or source == target:
        return False, ["Kategori sumber/tujuan tidak valid."]
    if amount <= 0:
        reasons.append("Nominal perubahan harus lebih dari nol.")
    if automatic and not (s["auto_allowed"] and t["auto_allowed"]):
        reasons.append("Salah satu kategori belum mengizinkan perubahan otomatis.")
    if automatic and s["classification"] in PROTECTED_CLASSES:
        reasons.append(f"{source} adalah kebutuhan wajib/esensial dan tidak boleh dikorbankan.")
    if s["budget"] - amount < _floor(s) - 1e-9:
        reasons.append(f"{source} akan turun di bawah batas minimum/kebutuhan minimum ({_floor(s):,.0f}).")
    if t["max_budget"] > 0 and t["budget"] + amount > t["max_budget"] + 1e-9:
        reasons.append(f"{target} akan melebihi batas maksimum ({t['max_budget']:,.0f}).")
    if automatic:
        for c in (s, t):
            if c["max_change"] > 0 and amount > c["max_change"] + 1e-9:
                reasons.append(f"Perubahan {amount:,.0f} melewati batas perubahan {c['name']} ({c['max_change']:,.0f}).")
    return (not reasons), reasons


def apply_transfer(data, source, target, amount, month, mode="manual", rule_ids=None, note="") -> Tuple[bool, List[str]]:
    """Memindahkan alokasi anggaran ke depan. Transaksi yang sudah terjadi TIDAK diubah."""
    ok, reasons = validate_transfer(data, source, target, amount, automatic=(mode == "otomatis"))
    if not ok:
        return False, reasons
    s, t = get_category(data, source), get_category(data, target)
    before = {source: s["budget"], target: t["budget"]}
    s["budget"] -= _num(amount)
    t["budget"] += _num(amount)
    data["budget_change_logs"].append({
        "timestamp": datetime.now().isoformat(timespec="seconds"), "month": month, "mode": mode,
        "source": source, "target": target, "amount": _num(amount),
        "before": before, "after": {source: s["budget"], target: t["budget"]},
        "rule_ids": rule_ids or [], "note": note})
    return True, []


def propose_transfers(data, wm, month) -> Dict[str, Any]:
    """Usulan realokasi dari hasil inferensi. Tujuan = kategori yang ditandai butuh tambahan;
    sumber = Budget Adjustment Candidate. Kebutuhan minimum tidak pernah menjadi sumber."""
    cats = {c["name"]: c for c in data["categories"]}
    ordered = list(dict.fromkeys(wm.subjects("Scenario_Evaluation_Flag") + wm.subjects("Minimum_Need_Risk")
                                 + wm.subjects("Essential_Budget_Review")))
    targets = []
    for name in ordered:
        c = cats.get(name)
        if not c:
            continue
        actual = _num(wm.get("category_actual", name, 0))
        need = max(actual - c["budget"], 0.0)
        if c["min_need_confirmed"]:
            need = max(need, c["min_need"] - c["budget"])
        if need > 0:
            targets.append((name, need))
    min_risk = set(wm.subjects("Minimum_Need_Risk"))
    # kebijakan keselamatan: kekurangan kebutuhan minimum didahulukan, lalu menurut prioritas
    targets.sort(key=lambda x: (0 if x[0] in min_risk else 1, PRIORITY_RANK.get(cats[x[0]]["priority"], 1)))

    room = {n: cats[n]["budget"] - _floor(cats[n]) for n in wm.subjects("Budget_Adjustment_Candidate") if n in cats}
    moved_from: Dict[str, float] = {}
    moved_to: Dict[str, float] = {}
    proposals = []
    for tgt, need in targets:
        t = cats[tgt]
        for src in sorted(room, key=lambda n: -room[n]):
            if need <= 0:
                break
            s = cats[src]
            caps = [need, room[src] - moved_from.get(src, 0.0)]
            if s["max_change"] > 0:
                caps.append(s["max_change"] - moved_from.get(src, 0.0))
            if t["max_change"] > 0:
                caps.append(t["max_change"] - moved_to.get(tgt, 0.0))
            if t["max_budget"] > 0:
                caps.append(t["max_budget"] - t["budget"] - moved_to.get(tgt, 0.0))
            amount = math.floor(min(caps))
            if amount <= 0:
                continue
            ok, reasons = validate_transfer(data, src, tgt, amount, automatic=True)
            rule_set = set()
            for nm, sj in (("Scenario_Evaluation_Flag", tgt), ("Minimum_Need_Risk", tgt),
                           ("Essential_Budget_Review", tgt), ("Budget_Adjustment_Candidate", src)):
                f = wm.fact(nm, sj)
                if f is not None:
                    rule_set.update(f.rule_ids)
            rule_ids = sorted(rule_set)
            proposals.append({"source": src, "target": tgt, "amount": float(amount), "valid": ok,
                              "reasons": reasons, "rule_ids": rule_ids})
            if ok:
                moved_from[src] = moved_from.get(src, 0.0) + amount
                moved_to[tgt] = moved_to.get(tgt, 0.0) + amount
                need -= amount
    return {"proposals": proposals, "targets": targets,
            "needs_user_decision": bool(targets) and not any(p["valid"] for p in proposals)}


# ---------------------------------------------------------------------------
# Budget Simulation
# ---------------------------------------------------------------------------
def allocatable_funds(data, month, basis="konservatif") -> Dict[str, float]:
    """Dana yang benar-benar tersedia untuk target = pendapatan (konservatif/rata-rata)
    - kebutuhan minimum & kewajiban - batas minimum kategori fleksibel - cicilan pemulihan buffer."""
    income = income_conservative(data) if basis == "konservatif" else income_average(data)
    committed = 0.0
    for c in spending_categories(data):
        if c["classification"] in PROTECTED_CLASSES:
            committed += max(_floor(c), 0.0) if _floor(c) > 0 else c["budget"]
        else:
            committed += _floor(c)
    balance = available_balance(data, month)
    buffer = _num(data["profile"].get("min_buffer"))
    reserve = max(0.0, buffer - balance) / BUFFER_REBUILD_MONTHS if buffer > 0 else 0.0
    return {"income": income, "committed": committed, "buffer_reserve": reserve,
            "allocatable": max(0.0, income - committed - reserve)}


def _open_goals(data, ref_date):
    goals = []
    for g in data["goals"]:
        m = goal_metrics(g, ref_date)
        if m["gap"] > 0:
            goals.append((g, m))
    goals.sort(key=lambda gm: (PRIORITY_RANK.get(gm[0]["priority"], 1), gm[0]["deadline"]))
    return goals


def _floor_1000(x) -> float:
    return float(math.floor(max(x, 0.0) / 1000.0) * 1000)


def suggest_scenarios(data, funds, ref_date=None) -> List[Dict[str, Any]]:
    ref_date = to_date(ref_date) if ref_date else date.today()
    goals = _open_goals(data, ref_date)
    funds = _num(funds)
    if not goals or funds <= 0:
        return []
    gaps = {g["name"]: m["gap"] for g, m in goals}
    req = {g["name"]: m["required_monthly"] for g, m in goals}
    order = [g["name"] for g, _ in goals]

    # A: fokus berurutan menurut prioritas
    a, left = {n: 0.0 for n in order}, funds
    for n in order:
        x = _floor_1000(min(left, gaps[n]))
        a[n], left = x, left - x

    # B: penuhi kebutuhan kontribusi bulanan (diskalakan bila dana kurang)
    total_req = sum(req.values())
    scale = min(1.0, funds / total_req) if total_req > 0 else 0.0
    b = {n: _floor_1000(min(req[n] * scale, gaps[n])) for n in order}

    # C: proporsional menurut bobot prioritas (3-2-1), dibatasi kekurangan dana
    weights = {n: {0: 3, 1: 2, 2: 1}[PRIORITY_RANK.get(next(g["priority"] for g, _ in goals if g["name"] == n), 1)]
               for n in order}
    wsum = sum(weights.values())
    c = {n: _floor_1000(min(funds * weights[n] / wsum, gaps[n])) for n in order}

    out, seen = [], set()
    for name, alloc in (("A — Fokus target prioritas tertinggi", a),
                        ("B — Penuhi kebutuhan kontribusi bulanan", b),
                        ("C — Proporsional menurut prioritas", c)):
        # sisa dana (akibat pembulatan) diberikan ke target prioritas tertinggi yang masih kurang
        leftover = funds - sum(alloc.values())
        for n in order:
            add = _floor_1000(min(leftover, gaps[n] - alloc[n]))
            alloc[n] += add
            leftover -= add
        key = tuple(round(alloc[n]) for n in order)
        if key in seen or sum(alloc.values()) <= 0:
            continue
        seen.add(key)
        out.append({"name": name, "allocations": alloc})
    return out


def evaluate_scenario(data, allocations, funds, ref_date=None) -> Dict[str, Any]:
    ref_date = to_date(ref_date) if ref_date else date.today()
    violations: List[str] = []
    rows = []
    total = 0.0
    for g in data["goals"]:
        a = _num(allocations.get(g["name"]))
        if a < 0:
            violations.append(f"Alokasi {g['name']} tidak boleh negatif.")
        total += a
        m = goal_metrics(g, ref_date)
        eta = (m["gap"] / a) if a > 0 and m["gap"] > 0 else (0.0 if m["gap"] == 0 else None)
        on_time = m["gap"] == 0 or (a + 0.5 >= m["required_monthly"] and m["months_left"] > 0)
        rows.append({"target": g["name"], "prioritas": g["priority"], "alokasi": a, "kekurangan": m["gap"],
                     "dibutuhkan_per_bulan": m["required_monthly"], "estimasi_bulan": eta,
                     "estimasi_tanggal": (ref_date + timedelta(days=eta * DAYS_PER_MONTH)) if eta is not None else None,
                     "tepat_waktu": on_time})
    if total > _num(funds) + 0.5:
        violations.append(f"Total kontribusi {total:,.0f} melebihi dana yang tersedia {_num(funds):,.0f}.")
    return {"valid": not violations, "violations": violations, "goals": rows,
            "total": total, "funds": _num(funds), "unallocated": max(0.0, _num(funds) - total)}


def apply_scenario(data, name, allocations, status="disetujui") -> None:
    """Menyimpan skenario dan (bila disetujui) menjadikannya kontribusi bulanan target."""
    data["budget_scenarios"].append({
        "timestamp": datetime.now().isoformat(timespec="seconds"), "name": name,
        "status": status, "allocations": {k: _num(v) for k, v in allocations.items()}})
    if status == "disetujui":
        for g in data["goals"]:
            if g["name"] in allocations:
                g["monthly_contribution"] = _num(allocations[g["name"]])


# ---------------------------------------------------------------------------
# Data contoh (disesuaikan dengan contoh pada spesifikasi)
# ---------------------------------------------------------------------------
def sample_data(ref_date=None) -> Dict[str, Any]:
    ref_date = to_date(ref_date) if ref_date else date.today()
    cur = month_key(ref_date)
    prev = shift_month(cur, -1)
    d = blank_data()
    d["profile"].update({"name": "Pengguna Contoh", "income_type": "tidak tetap", "dependents": 1,
                         "opening_balance": 1_350_000.0, "min_buffer": 1_300_000.0,
                         "warning_threshold": 0.9, "approval_mode": "manual", "conservative_income": 0.0})
    # riwayat 4 bulan: rata-rata Rp3,25 jt, terendah Rp2,5 jt (seperti contoh spesifikasi)
    for off, amt in zip((-4, -3, -2, -1), (3_500_000, 4_000_000, 2_500_000, 3_000_000)):
        d["income_records"].append({"month": shift_month(cur, off), "amount": float(amt)})
    d["categories"] = [
        new_category("Makan", "esensial", 1_000_000, "tinggi", 700_000, 1_200_000, 50_000, False, 700_000, True),
        new_category("Sewa Kos", "kewajiban", 800_000, "tinggi", 800_000, 800_000, 0, False, 800_000, True),
        new_category("Transport", "esensial", 300_000, "sedang", 300_000, 400_000, 50_000, True, 350_000, True),
        new_category("Tagihan", "esensial", 200_000, "sedang", 200_000, 250_000, 0, False, 200_000, True),
        new_category("Hiburan", "fleksibel", 300_000, "tinggi", 100_000, 400_000, 50_000, True),
        new_category("Jajan", "fleksibel", 300_000, "rendah", 50_000, 400_000, 50_000, True),
        new_category("Langganan", "fleksibel", 150_000, "rendah", 100_000, 200_000, 50_000, True),
    ]
    for day, typ, cat, amt, note in [
        (1, "pemasukan", "Pendapatan", 2_500_000, "Pendapatan utama"),
        (15, "pemasukan", "Pendapatan", 500_000, "Pendapatan tambahan"),
        (2, "pengeluaran", "Sewa Kos", 800_000, "Sewa bulanan"),
        (3, "pengeluaran", "Makan", 400_000, ""), (12, "pengeluaran", "Makan", 350_000, ""),
        (24, "pengeluaran", "Makan", 250_000, ""),
        (5, "pengeluaran", "Transport", 200_000, ""), (20, "pengeluaran", "Transport", 150_000, ""),
        (6, "pengeluaran", "Tagihan", 200_000, "Listrik & pulsa"),
        (8, "pengeluaran", "Hiburan", 250_000, ""), (22, "pengeluaran", "Hiburan", 150_000, ""),
        (10, "pengeluaran", "Langganan", 100_000, ""),
        (14, "pengeluaran", "Jajan", 200_000, ""), (26, "pengeluaran", "Jajan", 150_000, ""),
    ]:
        add_transaction(d, f"{prev}-{day:02d}", typ, cat, amt, note)
    d["goals"] = [
        new_goal("Dana Darurat", 6_000_000, 1_000_000, ref_date + timedelta(days=365), "tinggi", 200_000),
        new_goal("Laptop", 8_000_000, 2_000_000, ref_date + timedelta(days=300), "sedang", 100_000),
        new_goal("Liburan", 3_000_000, 0, ref_date + timedelta(days=240), "rendah", 0),
    ]
    return d
