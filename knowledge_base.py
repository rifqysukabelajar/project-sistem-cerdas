"""
knowledge_base.py
=================
Knowledge Base PFDS (Personal Financial Decision Support System).

Isi file ini murni "pengetahuan" (tidak ada loop inferensi di sini):
  1. Konstanta & konfigurasi (ambang peringatan, klasifikasi kategori, dst.)
  2. Katalog fakta: Input Facts (IF), Derived Facts (DF), Inferred Facts (INF)
  3. Aturan IF-THEN R01..R19, dibagi dalam 4 kelompok KB-01..KB-04

Semua aturan dijalankan oleh SATU mesin inferensi (inference_engine.py).
Sebuah aturan berisi: kondisi IF (fungsi Python), fakta hasil THEN,
kelompok keluaran, tingkat keparahan, teks penjelasan, dan saran.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

# ---------------------------------------------------------------------------
# 1. Konfigurasi
# ---------------------------------------------------------------------------
DEFAULT_WARNING_THRESHOLD = 0.9   # R07: 90% hanya nilai awal, bisa diubah pengguna
BUFFER_REBUILD_MONTHS = 3         # buffer yang kurang dicicil dalam N bulan (Budget Simulation)
MIN_DAYS_FOR_PROJECTION = 5       # proyeksi laju harian baru dipakai setelah N hari berjalan

CLASSIFICATIONS = ["esensial", "kewajiban", "fleksibel", "tabungan", "target"]
PROTECTED_CLASSES = ("esensial", "kewajiban")   # tidak boleh dikorbankan mode otomatis
SAVING_CLASSES = ("tabungan", "target")         # bukan "pengeluaran" untuk analisis defisit
PRIORITIES = ["tinggi", "sedang", "rendah"]
PRIORITY_RANK = {"tinggi": 0, "sedang": 1, "rendah": 2}
INCOME_TYPES = ["tetap", "tidak tetap"]

# Kelompok keluaran inferensi
G_COND = "Financial Condition"
G_ALERT = "Financial Alert"
G_REC = "Budget Recommendation"

KB1 = "KB-01 Financial Condition"
KB2 = "KB-02 Spending Behavior"
KB3 = "KB-03 Personal Context"
KB4 = "KB-04 Financial Goals"


def fmt_rp(value) -> str:
    """Format rupiah: 3250000 -> 'Rp3.250.000'."""
    try:
        v = int(round(float(value)))
    except (TypeError, ValueError):
        return str(value)
    sign = "-" if v < 0 else ""
    return f"{sign}Rp{abs(v):,}".replace(",", ".")


# ---------------------------------------------------------------------------
# 2. Katalog fakta: nama -> (kode, label, jenis)
#    IF15-IF17 dan DF14-DF15 adalah tambahan kecil di luar tabel spesifikasi
#    (dibutuhkan agar R03, R07, R16 dan perhitungan bisa dijalankan).
# ---------------------------------------------------------------------------
FACT_INFO = {
    # ---- Input Facts
    "income_history":      ("IF01", "Riwayat pendapatan", "input"),
    "income_type":         ("IF02", "Jenis pendapatan", "input"),
    "opening_balance":     ("IF03", "Saldo awal periode", "input"),
    "dependents":          ("IF04", "Jumlah tanggungan", "input"),
    "transaction_count":   ("IF05", "Jumlah data transaksi", "input"),
    "classification":      ("IF06", "Klasifikasi kategori", "input"),
    "category_budget":     ("IF07", "Anggaran kategori", "input"),
    "min_need":            ("IF08", "Estimasi kebutuhan minimum", "input"),
    "min_need_confirmed":  ("IF08", "Kebutuhan minimum terkonfirmasi", "input"),
    "priority":            ("IF09", "Prioritas kategori", "input"),
    "min_budget":          ("IF10", "Batas minimum anggaran", "input"),
    "max_budget":          ("IF10", "Batas maksimum anggaran", "input"),
    "max_change":          ("IF10", "Batas perubahan otomatis", "input"),
    "auto_allowed":        ("IF10", "Izin perubahan otomatis", "input"),
    "goal_target":         ("IF11", "Target finansial", "input"),
    "goal_saved":          ("IF11", "Tabungan terkumpul", "input"),
    "goal_priority":       ("IF12", "Prioritas target", "input"),
    "goal_deadline":       ("IF13", "Tenggat target", "input"),
    "approval_mode":       ("IF14", "Mode persetujuan anggaran", "input"),
    "min_buffer":          ("IF15", "Buffer minimum pengguna", "input"),
    "warning_threshold":   ("IF16", "Ambang peringatan anggaran", "input"),
    "goal_contribution":   ("IF17", "Kontribusi target saat ini", "input"),
    # ---- Derived Facts
    "income_average":      ("DF01", "Pendapatan rata-rata", "derived"),
    "income_conservative": ("DF02", "Pendapatan konservatif", "derived"),
    "total_expense":       ("DF03", "Total pengeluaran", "derived"),
    "category_actual":     ("DF03", "Pengeluaran aktual kategori", "derived"),
    "total_income":        ("DF04", "Total pemasukan", "derived"),
    "available_balance":   ("DF05", "Saldo tersedia", "derived"),
    "budget_usage_pct":    ("DF06", "Penggunaan anggaran", "derived"),
    "income_share_pct":    ("DF07", "Porsi pendapatan kategori", "derived"),
    "budget_diff":         ("DF08", "Selisih anggaran", "derived"),
    "projected_spending":  ("DF09", "Proyeksi pengeluaran", "derived"),
    "goal_gap":            ("DF10", "Kekurangan dana target", "derived"),
    "goal_required_monthly": ("DF11", "Kontribusi target bulanan (dibutuhkan)", "derived"),
    "essential_runway":    ("DF12", "Essential Runway", "derived"),
    "actual_runway":       ("DF13", "Actual Spending Runway", "derived"),
    "total_budget":        ("DF14", "Total anggaran", "derived"),
    "goal_months_left":    ("DF15", "Sisa bulan menuju tenggat", "derived"),
    # ---- Inferred Facts (INF) dan fakta konteks hasil aturan
    "Financial_Deficit":           ("INF01", "Financial Deficit", "inferred"),
    "Financial_Surplus":           ("INF02", "Financial Surplus", "inferred"),
    "Budget_Overspending":         ("INF03", "Budget Overspending", "inferred"),
    "Budget_Near_Limit":           ("INF04", "Budget Near Limit", "inferred"),
    "Minimum_Need_Risk":           ("INF05", "Minimum Need Risk", "inferred"),
    "Conservative_Income_Risk":    ("INF06", "Conservative Income Risk", "inferred"),
    "Emergency_Buffer_Risk":       ("INF07", "Emergency Buffer Risk", "inferred"),
    "Goal_Delay_Risk":             ("INF08", "Goal Delay Risk", "inferred"),
    "Flexible_Spending_Review":    ("INF09", "Flexible Spending Review", "inferred"),
    "Budget_Adjustment_Candidate": ("INF10", "Budget Adjustment Candidate", "inferred"),
    "Income_Uncertainty":          ("CTX01", "Income Uncertainty", "inferred"),
    "Projected_Overspending":      ("CTX02", "Projected Overspending", "inferred"),
    "Essential_Budget_Review":     ("CTX03", "Essential Budget Review", "inferred"),
    "Household_Obligation":        ("CTX04", "Household Obligation", "inferred"),
    "Conservative_Test_Priority":  ("CTX05", "Conservative Test Priority", "inferred"),
    "High_Priority_Category":      ("CTX06", "High Priority Category", "inferred"),
    "Goal_Funding_Gap":            ("CTX07", "Goal Funding Gap", "inferred"),
    "Scenario_Evaluation_Flag":    ("CTX08", "Scenario Evaluation Flag", "inferred"),
}


# ---------------------------------------------------------------------------
# 3. Struktur aturan
# ---------------------------------------------------------------------------
@dataclass
class Rule:
    id: str
    kb: str
    name: str
    scope: str                      # "global" | "category" | "goal"
    if_text: str                    # kondisi IF (teks, untuk penjelasan)
    then_text: str                  # kesimpulan THEN (teks)
    condition: Callable             # (wm, subject) -> bool
    produces: str                   # nama fakta hasil (kunci FACT_INFO)
    groups: Tuple[str, ...]         # kelompok keluaran
    severity: str                   # danger | warning | info | ok
    message: Callable               # (wm, subject) -> str
    advice: Optional[Callable] = None     # (wm, subject) -> str | None
    evidence: Tuple[str, ...] = ()        # fakta yang ditampilkan di penjelasan


# ---- helper kecil untuk kondisi ------------------------------------------
def _gv(wm, name, subject=None, default=0):
    v = wm.get(name, subject, default)
    return default if v is None else v


def _is_spending(wm, s) -> bool:
    return wm.get("classification", s) not in SAVING_CLASSES


def _floor(wm, s) -> float:
    """Batas bawah anggaran yang tidak boleh ditembus (minimum / kebutuhan terkonfirmasi)."""
    floor = _gv(wm, "min_budget", s, 0)
    if wm.get("min_need_confirmed", s, False):
        floor = max(floor, _gv(wm, "min_need", s, 0))
    return floor


def _room(wm, s) -> float:
    return _gv(wm, "category_budget", s, 0) - _floor(wm, s)


# ---------------------------------------------------------------------------
# 4. Aturan IF-THEN
# ---------------------------------------------------------------------------
RULES = [
    # ======================= KB-01 Financial Condition =======================
    Rule(
        id="R01", kb=KB1, name="Defisit arus kas", scope="global",
        if_text="Total pengeluaran > total pendapatan (periode yang sama)",
        then_text="INF01: Financial Deficit",
        condition=lambda wm, s: _gv(wm, "total_expense") > _gv(wm, "total_income"),
        produces="Financial_Deficit", groups=(G_COND, G_ALERT), severity="danger",
        message=lambda wm, s: (
            f"Defisit pada {wm.period}: pengeluaran {fmt_rp(_gv(wm, 'total_expense'))} "
            f"melebihi pendapatan {fmt_rp(_gv(wm, 'total_income'))} "
            f"(selisih {fmt_rp(_gv(wm, 'total_expense') - _gv(wm, 'total_income'))})."),
        advice=lambda wm, s: ("Tinjau pengeluaran fleksibel lebih dulu dan jalankan Budget Simulation; "
                              "jangan memotong kebutuhan pokok secara otomatis."),
        evidence=("total_expense", "total_income"),
    ),
    Rule(
        id="R02", kb=KB1, name="Surplus arus kas", scope="global",
        if_text="Total pendapatan > total pengeluaran (periode yang sama)",
        then_text="INF02: Financial Surplus",
        condition=lambda wm, s: _gv(wm, "total_income") > _gv(wm, "total_expense"),
        produces="Financial_Surplus", groups=(G_COND,), severity="ok",
        message=lambda wm, s: (
            f"Surplus pada {wm.period}: pendapatan {fmt_rp(_gv(wm, 'total_income'))} "
            f"melebihi pengeluaran {fmt_rp(_gv(wm, 'total_expense'))} "
            f"(sisa {fmt_rp(_gv(wm, 'total_income') - _gv(wm, 'total_expense'))})."),
        evidence=("total_income", "total_expense"),
    ),
    Rule(
        id="R03", kb=KB1, name="Buffer darurat kurang", scope="global",
        if_text="Saldo tersedia < buffer minimum pengguna",
        then_text="INF07: Emergency Buffer Risk",
        condition=lambda wm, s: (_gv(wm, "min_buffer") > 0
                                 and _gv(wm, "available_balance") < _gv(wm, "min_buffer")),
        produces="Emergency_Buffer_Risk", groups=(G_COND, G_ALERT), severity="warning",
        message=lambda wm, s: (
            f"Saldo tersedia {fmt_rp(_gv(wm, 'available_balance'))} di bawah buffer minimum "
            f"{fmt_rp(_gv(wm, 'min_buffer'))}."),
        advice=lambda wm, s: "Prioritaskan membangun kembali buffer sebelum menambah alokasi ke target lain.",
        evidence=("available_balance", "min_buffer"),
    ),
    Rule(
        id="R04", kb=KB1, name="Anggaran tidak aman pada pendapatan konservatif", scope="global",
        if_text="Total anggaran > pendapatan konservatif",
        then_text="INF06: Conservative Income Risk",
        condition=lambda wm, s: (_gv(wm, "income_conservative") > 0
                                 and _gv(wm, "total_budget") > _gv(wm, "income_conservative")),
        produces="Conservative_Income_Risk", groups=(G_COND, G_ALERT), severity="warning",
        message=lambda wm, s: (
            f"Total anggaran {fmt_rp(_gv(wm, 'total_budget'))} melebihi pendapatan konservatif "
            f"{fmt_rp(_gv(wm, 'income_conservative'))}; anggaran tidak aman bila pendapatan turun."),
        advice=lambda wm, s: ("Turunkan total anggaran (mulai dari kategori fleksibel) atau perbarui "
                              "estimasi pendapatan konservatif bila memang sudah berubah."),
        evidence=("total_budget", "income_conservative", "income_average"),
    ),
    Rule(
        id="R05", kb=KB1, name="Pendapatan tidak tetap", scope="global",
        if_text="Jenis pendapatan = tidak tetap",
        then_text="Tambahkan fakta Income Uncertainty",
        condition=lambda wm, s: wm.get("income_type") == "tidak tetap",
        produces="Income_Uncertainty", groups=(G_COND,), severity="info",
        message=lambda wm, s: "Pendapatan tidak tetap: ada ketidakpastian pendapatan pada perencanaan.",
        evidence=("income_type",),
    ),

    # ======================= KB-02 Spending Behavior =========================
    Rule(
        id="R06", kb=KB2, name="Overspending kategori", scope="category",
        if_text="Pengeluaran aktual kategori > anggaran kategori",
        then_text="INF03: Budget Overspending",
        condition=lambda wm, s: (_is_spending(wm, s)
                                 and _gv(wm, "category_actual", s) > _gv(wm, "category_budget", s)),
        produces="Budget_Overspending", groups=(G_ALERT,), severity="danger",
        message=lambda wm, s: (
            f"{s} melebihi anggaran: terpakai {fmt_rp(_gv(wm, 'category_actual', s))} dari "
            f"{fmt_rp(_gv(wm, 'category_budget', s))} (lebih {fmt_rp(_gv(wm, 'category_actual', s) - _gv(wm, 'category_budget', s))})."),
        evidence=("category_actual", "category_budget"),
    ),
    Rule(
        id="R07", kb=KB2, name="Anggaran mendekati batas", scope="category",
        if_text="Penggunaan anggaran >= ambang peringatan (default 90%, bisa diubah)",
        then_text="INF04: Budget Near Limit",
        condition=lambda wm, s: (_is_spending(wm, s) and _gv(wm, "category_budget", s) > 0
                                 and _gv(wm, "budget_usage_pct", s)
                                 >= _gv(wm, "warning_threshold", None, DEFAULT_WARNING_THRESHOLD) * 100),
        produces="Budget_Near_Limit", groups=(G_ALERT,), severity="warning",
        message=lambda wm, s: (
            f"Penggunaan anggaran {s} mencapai {_gv(wm, 'budget_usage_pct', s):.0f}% "
            f"(ambang {_gv(wm, 'warning_threshold', None, DEFAULT_WARNING_THRESHOLD) * 100:.0f}%)."),
        evidence=("budget_usage_pct", "warning_threshold"),
    ),
    Rule(
        id="R08", kb=KB2, name="Pengeluaran fleksibel melebihi anggaran", scope="category",
        if_text="Kategori fleksibel DAN Budget Overspending",
        then_text="INF09: Flexible Spending Review",
        condition=lambda wm, s: (wm.get("classification", s) == "fleksibel"
                                 and wm.has("Budget_Overspending", s)),
        produces="Flexible_Spending_Review", groups=(G_REC,), severity="warning",
        message=lambda wm, s: f"Pengeluaran fleksibel {s} melebihi anggaran dan perlu ditinjau.",
        advice=lambda wm, s: f"Kurangi pengeluaran {s} atau simulasikan perubahan alokasinya.",
        evidence=("classification", "category_actual", "category_budget"),
    ),
    Rule(
        id="R09", kb=KB2, name="Proyeksi melebihi anggaran", scope="category",
        if_text="Proyeksi pengeluaran > anggaran kategori",
        then_text="Tambahkan fakta Projected Overspending",
        condition=lambda wm, s: (_is_spending(wm, s)
                                 and _gv(wm, "projected_spending", s) > _gv(wm, "category_budget", s)),
        produces="Projected_Overspending", groups=(G_ALERT,), severity="warning",
        message=lambda wm, s: (
            f"Proyeksi pengeluaran {s} akhir periode {fmt_rp(_gv(wm, 'projected_spending', s))} "
            f"melebihi anggaran {fmt_rp(_gv(wm, 'category_budget', s))}."),
        evidence=("projected_spending", "category_budget"),
    ),
    Rule(
        id="R10", kb=KB2, name="Kategori esensial melebihi anggaran", scope="category",
        if_text="Kategori esensial DAN Budget Overspending",
        then_text="Tambahkan fakta Essential Budget Review",
        condition=lambda wm, s: (wm.get("classification", s) == "esensial"
                                 and wm.has("Budget_Overspending", s)),
        produces="Essential_Budget_Review", groups=(G_ALERT, G_REC), severity="warning",
        message=lambda wm, s: f"Kategori esensial {s} melebihi anggaran; penyebabnya perlu diperiksa.",
        advice=lambda wm, s: (f"Jangan langsung memotong {s}. Periksa apakah penyebabnya kenaikan "
                              f"kebutuhan, perubahan harga, atau anggaran awal yang terlalu rendah."),
        evidence=("classification", "category_actual", "category_budget"),
    ),

    # ======================= KB-03 Personal Context ==========================
    Rule(
        id="R11", kb=KB3, name="Memiliki tanggungan", scope="global",
        if_text="Jumlah tanggungan > 0",
        then_text="Tambahkan konteks Household Obligation",
        condition=lambda wm, s: _gv(wm, "dependents") > 0,
        produces="Household_Obligation", groups=(G_COND,), severity="info",
        message=lambda wm, s: (f"Pengguna memiliki {int(_gv(wm, 'dependents'))} tanggungan: "
                               f"kewajiban rumah tangga menjadi konteks perencanaan."),
        evidence=("dependents",),
    ),
    Rule(
        id="R12", kb=KB3, name="Prioritaskan uji anggaran konservatif", scope="global",
        if_text="Income Uncertainty (pendapatan tidak tetap)",
        then_text="Prioritaskan pengujian anggaran konservatif",
        condition=lambda wm, s: wm.has("Income_Uncertainty"),
        produces="Conservative_Test_Priority", groups=(G_REC,), severity="info",
        message=lambda wm, s: "Karena pendapatan tidak tetap, anggaran diprioritaskan diuji dengan pendapatan konservatif.",
        advice=lambda wm, s: "Pastikan estimasi pendapatan konservatif sudah dikonfirmasi dan dipakai sebagai dasar anggaran.",
        evidence=("income_type",),
    ),
    Rule(
        id="R13", kb=KB3, name="Alokasi di bawah kebutuhan minimum", scope="category",
        if_text="Kebutuhan minimum terkonfirmasi DAN anggaran kategori < kebutuhan minimum",
        then_text="INF05: Minimum Need Risk",
        condition=lambda wm, s: (bool(wm.get("min_need_confirmed", s, False))
                                 and _gv(wm, "category_budget", s) < _gv(wm, "min_need", s)),
        produces="Minimum_Need_Risk", groups=(G_ALERT, G_REC), severity="danger",
        message=lambda wm, s: (
            f"Alokasi {s} {fmt_rp(_gv(wm, 'category_budget', s))} berada di bawah kebutuhan minimum "
            f"terkonfirmasi {fmt_rp(_gv(wm, 'min_need', s))}."),
        advice=lambda wm, s: (f"Kebutuhan minimum tidak boleh dikurangi otomatis. Naikkan alokasi {s} "
                              f"atau perbarui estimasi kebutuhannya."),
        evidence=("category_budget", "min_need"),
    ),
    Rule(
        id="R14", kb=KB3, name="Kategori prioritas tinggi", scope="category",
        if_text="Prioritas kategori = tinggi",
        then_text="Tambahkan konteks High Priority Category (bukan peringatan)",
        condition=lambda wm, s: wm.get("priority", s) == "tinggi",
        produces="High_Priority_Category", groups=(), severity="info",
        message=lambda wm, s: f"{s} berprioritas tinggi (konteks untuk aturan lain).",
        evidence=("priority",),
    ),

    # ======================= KB-04 Financial Goals ===========================
    Rule(
        id="R15", kb=KB4, name="Target punya kekurangan dana", scope="goal",
        if_text="Kekurangan dana target > 0",
        then_text="Tambahkan fakta Goal Funding Gap",
        condition=lambda wm, s: _gv(wm, "goal_gap", s) > 0,
        produces="Goal_Funding_Gap", groups=(G_COND,), severity="info",
        message=lambda wm, s: f"Target {s} masih kurang {fmt_rp(_gv(wm, 'goal_gap', s))}.",
        evidence=("goal_gap",),
    ),
    Rule(
        id="R16", kb=KB4, name="Kontribusi tidak cukup untuk tenggat", scope="goal",
        if_text="Goal Funding Gap DAN kontribusi saat ini < kontribusi bulanan yang dibutuhkan",
        then_text="INF08: Goal Delay Risk",
        condition=lambda wm, s: (wm.has("Goal_Funding_Gap", s)
                                 and _gv(wm, "goal_contribution", s) + 0.5 < _gv(wm, "goal_required_monthly", s)),
        produces="Goal_Delay_Risk", groups=(G_ALERT,), severity="warning",
        message=lambda wm, s: (
            f"Target {s} berisiko terlambat: kontribusi {fmt_rp(_gv(wm, 'goal_contribution', s))}/bulan "
            f"< kebutuhan {fmt_rp(_gv(wm, 'goal_required_monthly', s))}/bulan."),
        advice=lambda wm, s: f"Naikkan kontribusi untuk {s} atau bandingkan skenario di Budget Simulation.",
        evidence=("goal_gap", "goal_required_monthly", "goal_contribution"),
    ),
    Rule(
        id="R17", kb=KB4, name="Pengeluaran fleksibel berlebih saat target terancam", scope="category",
        if_text="Kategori fleksibel berlebih (overspending / proyeksi melebihi anggaran) DAN ada target berisiko tertunda",
        then_text="INF09: Flexible Spending Review",
        condition=lambda wm, s: (wm.get("classification", s) == "fleksibel"
                                 and (wm.has("Budget_Overspending", s) or wm.has("Projected_Overspending", s))
                                 and wm.any("Goal_Delay_Risk")),
        produces="Flexible_Spending_Review", groups=(G_REC,), severity="warning",
        message=lambda wm, s: f"Pengeluaran fleksibel {s} berlebih saat ada target yang berisiko tertunda.",
        advice=lambda wm, s: f"Tinjau {s}; dana yang dihemat dapat dialihkan untuk mengejar target.",
        evidence=("classification", "category_actual", "category_budget"),
    ),
    Rule(
        id="R18", kb=KB4, name="Prioritas tinggi overspending vs risiko target", scope="category",
        if_text="Kategori prioritas tinggi DAN Budget Overspending DAN ada Goal Delay Risk",
        then_text="Tandai untuk evaluasi skenario anggaran (jangan langsung mengubah anggaran)",
        condition=lambda wm, s: (wm.has("High_Priority_Category", s) and wm.has("Budget_Overspending", s)
                                 and wm.any("Goal_Delay_Risk")),
        produces="Scenario_Evaluation_Flag", groups=(G_ALERT, G_REC), severity="danger",
        message=lambda wm, s: (f"{s} (prioritas tinggi) melebihi anggaran saat target terancam: "
                               f"perlu evaluasi skenario anggaran."),
        advice=lambda wm, s: ("Jalankan simulasi perubahan alokasi untuk melihat dampaknya ke target. "
                              "Anggaran tidak diubah sebelum disetujui atau di luar batas yang Anda tetapkan."),
        evidence=("priority", "category_actual", "category_budget"),
    ),
    # R19 = tambahan: menghasilkan INF10 (ada di tabel fakta, tetapi belum punya aturan di spesifikasi)
    Rule(
        id="R19", kb=KB4, name="Kandidat sumber realokasi", scope="category",
        if_text=("Kategori fleksibel, izin otomatis aktif, punya ruang di atas batas minimum, tidak overspending, "
                 "DAN ada kategori yang perlu tambahan (Scenario Evaluation Flag / Essential Budget Review / Minimum Need Risk)"),
        then_text="INF10: Budget Adjustment Candidate",
        condition=lambda wm, s: (wm.get("classification", s) == "fleksibel"
                                 and bool(wm.get("auto_allowed", s, False))
                                 and _room(wm, s) > 0
                                 and not wm.has("Budget_Overspending", s)
                                 and (wm.any("Scenario_Evaluation_Flag") or wm.any("Essential_Budget_Review")
                                      or wm.any("Minimum_Need_Risk"))),
        produces="Budget_Adjustment_Candidate", groups=(G_REC,), severity="info",
        message=lambda wm, s: (f"{s} punya ruang {fmt_rp(_room(wm, s))} di atas batas minimum dan boleh diubah "
                               f"otomatis: layak disimulasikan sebagai sumber realokasi."),
        evidence=("category_budget", "min_budget", "auto_allowed"),
    ),
]

RULES_BY_ID = {r.id: r for r in RULES}
