"""
inference_engine.py
===================
Mesin inferensi Forward Chaining untuk PFDS. Mengikuti pseudocode:

  1. Ambil seluruh input pengguna
  2. Hitung fakta turunan                      -> financial_calculator.build_facts
  3. Masukkan seluruh fakta ke Working Memory  -> WorkingMemory
  4. Inisialisasi daftar aturan yang sudah dijalankan  (`fired`)
  5. ULANGI: periksa tiap aturan; jika belum dijalankan DAN seluruh kondisi IF
     terpenuhi -> aktifkan, hasilkan fakta baru, simpan ID aturan pemicu
  6. BERHENTI jika tidak ada fakta baru
  7. Kelompokkan hasil: Financial Condition / Financial Alert /
     Budget Recommendation / Explanation

Ketentuan teknis (spesifikasi bagian 5):
  * fakta tidak terduplikasi (kunci = nama fakta + subjek)
  * setiap fakta punya periode, satuan, dan sumber
  * hasil inferensi menyimpan ID aturan pemicu -> rekomendasi bisa dijelaskan
  * konflik aturan tidak saling membatalkan; keduanya tetap muncul
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, List, Optional

import financial_calculator as fc
from knowledge_base import FACT_INFO, G_ALERT, G_COND, G_REC, RULES, fmt_rp

MAX_CYCLES = 100
SEVERITY_RANK = {"danger": 0, "warning": 1, "info": 2, "ok": 3}
SAFETY_RULES = ("R10", "R13")   # kebutuhan pokok/minimum didahulukan dalam rekomendasi


# ---------------------------------------------------------------------------
# Fakta & Working Memory
# ---------------------------------------------------------------------------
@dataclass
class Fact:
    name: str
    value: Any = True
    subject: Optional[str] = None
    kind: str = "derived"           # input | derived | inferred
    period: str = ""
    unit: str = ""
    source: str = ""
    code: str = ""
    rule_ids: List[str] = field(default_factory=list)

    @property
    def key(self):
        return (self.name, self.subject)

    def display_value(self) -> str:
        v = self.value
        if isinstance(v, bool):
            return "ya" if v else "tidak"
        if isinstance(v, list):
            return f"{len(v)} data"
        if isinstance(v, (int, float)):
            if self.unit == "Rp":
                return fmt_rp(v)
            if self.unit == "%":
                return f"{v:.1f}%" if self.name != "warning_threshold" else f"{v * 100:.0f}%"
            if self.unit == "bulan":
                return f"{v:.1f} bulan"
            if self.name == "warning_threshold":
                return f"{v * 100:.0f}%"
            return f"{v:g}"
        return str(v)


class WorkingMemory:
    """Menyimpan fakta input, fakta turunan, dan fakta hasil inferensi."""

    def __init__(self, period: str = ""):
        self._facts: Dict[tuple, Fact] = {}
        self.period = period

    def add(self, fact: Fact) -> bool:
        """True jika fakta baru. Fakta yang sudah ada tidak diduplikasi,
        tetapi ID aturan pemicunya tetap dicatat."""
        existing = self._facts.get(fact.key)
        if existing is not None:
            for r in fact.rule_ids:
                if r not in existing.rule_ids:
                    existing.rule_ids.append(r)
            return False
        self._facts[fact.key] = fact
        return True

    def has(self, name, subject=None) -> bool:
        return (name, subject) in self._facts

    def fact(self, name, subject=None) -> Optional[Fact]:
        return self._facts.get((name, subject))

    def get(self, name, subject=None, default=None):
        f = self._facts.get((name, subject))
        return default if f is None else f.value

    def any(self, name) -> bool:
        return any(k[0] == name for k in self._facts)

    def subjects(self, name) -> List[Optional[str]]:
        return [k[1] for k in self._facts if k[0] == name]

    def facts(self, kind: Optional[str] = None) -> List[Fact]:
        return [f for f in self._facts.values() if kind is None or f.kind == kind]

    def __len__(self):
        return len(self._facts)


# ---------------------------------------------------------------------------
# Hasil inferensi
# ---------------------------------------------------------------------------
@dataclass
class InferenceResult:
    month: str
    wm: WorkingMemory
    cycles: int
    activations: List[Dict[str, Any]]
    conditions: List[Dict[str, Any]]
    alerts: List[Dict[str, Any]]
    recommendations: List[Dict[str, Any]]
    explanations: List[str]

    def has(self, name, subject=None) -> bool:
        return self.wm.has(name, subject)

    def fired_rule_ids(self) -> List[str]:
        return sorted({a["rule_id"] for a in self.activations})


# ---------------------------------------------------------------------------
# Mesin inferensi
# ---------------------------------------------------------------------------
class InferenceEngine:
    def __init__(self, rules=None):
        self.rules = list(rules or RULES)

    @staticmethod
    def _subjects(rule, wm) -> List[Optional[str]]:
        if rule.scope == "category":
            return wm.subjects("classification")
        if rule.scope == "goal":
            return wm.subjects("goal_target")
        return [None]

    @staticmethod
    def _evidence(rule, wm, subject) -> List[tuple]:
        ev = []
        for name in rule.evidence:
            f = wm.fact(name, subject) or wm.fact(name, None)
            if f is not None:
                ev.append((FACT_INFO[name][1], f.display_value()))
        return ev

    def run(self, base_facts: List[Dict[str, Any]], month: str = "") -> InferenceResult:
        # 3. Working Memory
        wm = WorkingMemory(month)
        for f in base_facts:
            wm.add(Fact(**f))

        # 4. daftar aturan yang sudah dijalankan
        fired = set()
        activations: List[Dict[str, Any]] = []
        cycle = 0

        # 5-6. ulangi sampai tidak ada fakta baru
        while cycle < MAX_CYCLES:
            cycle += 1
            new_fact = False                                   # 5a
            for rule in self.rules:                            # 5b
                for subject in self._subjects(rule, wm):
                    key = (rule.id, subject)
                    if key in fired:                           # 5c: belum dijalankan
                        continue
                    if not rule.condition(wm, subject):        # 5c: kondisi IF terpenuhi
                        continue
                    fired.add(key)                             # 5d: tandai sudah dijalankan
                    code = FACT_INFO[rule.produces][0]
                    is_new = wm.add(Fact(
                        name=rule.produces, value=True, subject=subject, kind="inferred",
                        period=month, source=f"Aturan {rule.id}", code=code, rule_ids=[rule.id]))
                    new_fact = new_fact or is_new
                    activations.append({
                        "order": len(activations) + 1, "cycle": cycle, "rule_id": rule.id,
                        "kb": rule.kb, "name": rule.name, "subject": subject,
                        "if_text": rule.if_text, "then_text": rule.then_text,
                        "produces": rule.produces, "code": code, "new_fact": is_new,
                        "evidence": self._evidence(rule, wm, subject),
                        "message": rule.message(wm, subject),
                        "advice": rule.advice(wm, subject) if rule.advice else None,
                        "severity": rule.severity, "groups": rule.groups})
            if not new_fact:                                   # 6
                break

        return self._group(month, wm, cycle, activations)

    # 7. kelompokkan hasil inferensi
    @staticmethod
    def _group(month, wm, cycles, activations) -> InferenceResult:
        def finding(a):
            return {"rule_id": a["rule_id"], "subject": a["subject"], "fact": a["produces"],
                    "code": a["code"], "severity": a["severity"], "message": a["message"],
                    "advice": a["advice"]}

        order = lambda a: (SEVERITY_RANK[a["severity"]], a["rule_id"])
        conditions = [finding(a) for a in sorted(activations, key=order) if G_COND in a["groups"]]
        alerts = [finding(a) for a in sorted(activations, key=order) if G_ALERT in a["groups"]]

        recs = [finding(a) for a in activations
                if (G_REC in a["groups"] or a["advice"]) and a["advice"]]
        recs.sort(key=lambda r: (0 if r["rule_id"] in SAFETY_RULES else 1,
                                 SEVERITY_RANK[r["severity"]], r["rule_id"]))
        # kebijakan keselamatan: kebutuhan minimum tidak boleh otomatis dikurangi
        if wm.any("Minimum_Need_Risk") or wm.any("Essential_Budget_Review"):
            recs.insert(0, {"rule_id": "KEBIJAKAN", "subject": None, "fact": "Safety Policy",
                            "code": "-", "severity": "info",
                            "message": "Kebijakan keselamatan: kebutuhan minimum dan kewajiban tidak boleh "
                                       "dikurangi secara otomatis; konflik aturan tetap ditampilkan seluruhnya.",
                            "advice": None})

        explanations = []
        for a in activations:
            subj = f" [{a['subject']}]" if a["subject"] else ""
            ev = "; ".join(f"{k} = {v}" for k, v in a["evidence"]) or "-"
            explanations.append(
                f"{a['rule_id']}{subj} aktif pada siklus {a['cycle']} karena {ev} "
                f"=> {a['code']} {a['produces'].replace('_', ' ')}")

        return InferenceResult(month, wm, cycles, activations, conditions, alerts, recs, explanations)


# ---------------------------------------------------------------------------
# Fungsi utama sesuai pseudocode: INPUT user_data, knowledge_base
# ---------------------------------------------------------------------------
def forward_chaining(user_data, knowledge_base=None, month: Optional[str] = None,
                     ref_date: Optional[date] = None) -> InferenceResult:
    ref_date = fc.to_date(ref_date) if ref_date else date.today()
    month = month or fc.default_month(user_data, ref_date)
    base_facts = fc.build_facts(user_data, month, ref_date)      # langkah 1-2
    return InferenceEngine(knowledge_base or RULES).run(base_facts, month)
