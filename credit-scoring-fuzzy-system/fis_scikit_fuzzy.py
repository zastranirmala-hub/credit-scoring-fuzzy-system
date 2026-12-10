
import argparse
import csv

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# ============================ KONFIGURASI ==================================
DURATION_UNIVERSE = (4, 72)          # bulan
DURATION_MF = {
    "Short":  ("trapmf", [4, 4, 12, 18]),
    "Medium": ("trimf",  [12, 18, 24]),
    "Long":   ("trapmf", [18, 24, 72, 72]),
}

AMOUNT_UNIVERSE = (250, 18500)       # DM
AMOUNT_MF = {
    "Small":  ("trapmf", [250, 250, 1365, 2320]),
    "Medium": ("trimf",  [1365, 2320, 3972]),
    "Large":  ("trapmf", [2320, 3972, 18500, 18500]),
}

RISK_UNIVERSE = (0.0, 1.0)
RISK_MF = {
    "Low":    ("trimf", [0.0, 0.0, 0.5]),
    "Medium": ("trimf", [0.0, 0.5, 1.0]),
    "High":   ("trimf", [0.5, 1.0, 1.0]),
}

# Status rekening giro dikodekan A..D menjadi 0..3 dengan segitiga sempit,
# sehingga masukan bulat hanya mengaktifkan satu kelompok.
CHECKING_CODE = {"A": 0, "B": 1, "C": 2, "D": 3}

# Pemetaan kode asli German Credit (atribut 1) ke kelompok A..D.
CHECKING_FROM_GERMAN = {"A11": "A", "A12": "B", "A13": "C", "A14": "D"}
# ===========================================================================


def load_rules(path):
    """Membaca CSV (duration, credit_amount, checking_status, credit_risk)."""
    rules = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            key = (row["duration"].strip(), row["credit_amount"].strip(),
                   row["checking_status"].strip())
            rules[key] = row["credit_risk"].strip()
    if len(rules) != 36:
        raise ValueError(f"Diharapkan 36 aturan, ditemukan {len(rules)} di {path}")
    return rules


def _mf(universe, spec):
    kind, params = spec
    return getattr(fuzz, kind)(universe, params)


def build_fis(rules):
    dur_u = np.arange(DURATION_UNIVERSE[0], DURATION_UNIVERSE[1] + 1, 1.0)
    amt_u = np.arange(AMOUNT_UNIVERSE[0], AMOUNT_UNIVERSE[1] + 1, 5.0)
    chk_u = np.arange(-0.5, 3.5 + 1e-9, 0.01)
    risk_u = np.arange(RISK_UNIVERSE[0], RISK_UNIVERSE[1] + 1e-9, 0.001)

    duration = ctrl.Antecedent(dur_u, "duration")
    amount = ctrl.Antecedent(amt_u, "credit_amount")
    checking = ctrl.Antecedent(chk_u, "checking_status")
    risk = ctrl.Consequent(risk_u, "credit_risk", defuzzify_method="centroid")

    for name, spec in DURATION_MF.items():
        duration[name] = _mf(dur_u, spec)
    for name, spec in AMOUNT_MF.items():
        amount[name] = _mf(amt_u, spec)
    for name, code in CHECKING_CODE.items():
        checking[name] = fuzz.trimf(chk_u, [code - 0.4, code, code + 0.4])
    for name, spec in RISK_MF.items():
        risk[name] = _mf(risk_u, spec)

    rule_objects = [
        ctrl.Rule(duration[d] & amount[a] & checking[c], risk[r])
        for (d, a, c), r in rules.items()
    ]
    return ctrl.ControlSystem(rule_objects)


def make_predictor(rules):
    """Mengembalikan fungsi predict(duration, amount, checking) -> skor risiko 0-1."""
    sim = ctrl.ControlSystemSimulation(build_fis(rules))

    def predict(duration, amount, checking):
        if checking in CHECKING_FROM_GERMAN:       # terima juga kode asli A11..A14
            checking = CHECKING_FROM_GERMAN[checking]
        sim.input["duration"] = float(np.clip(duration, *DURATION_UNIVERSE))
        sim.input["credit_amount"] = float(np.clip(amount, *AMOUNT_UNIVERSE))
        sim.input["checking_status"] = float(CHECKING_CODE[checking])
        sim.compute()
        return float(sim.output["credit_risk"])

    return predict


def main():
    ap = argparse.ArgumentParser(description="Bangun FIS Mamdani dari aturan bersih")
    ap.add_argument("--rules", required=True, help="CSV aturan, mis. hasil/rules_clean/consensus.csv")
    args = ap.parse_args()

    predict = make_predictor(load_rules(args.rules))
    contoh = [
        (6, 800, "C"), (12, 2300, "B"), (24, 3500, "A"),
        (48, 9000, "A14"), (60, 15000, "D"),
    ]
    print(f"Aturan: {args.rules}")
    print("durasi | jumlah (DM) | rekening | skor risiko")
    for d, a, c in contoh:
        print(f"{d:>6} | {a:>11} | {c:>8} | {predict(d, a, c):.3f}")


if __name__ == "__main__":
    main()
