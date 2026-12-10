import argparse
import csv
import hashlib
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

DURATIONS = ["Short", "Medium", "Long"]
AMOUNTS = ["Small", "Medium", "Large"]
CHECKS = ["A", "B", "C", "D"]
RISKS = ["Low", "Medium", "High"]
RANK = {r: i for i, r in enumerate(RISKS)}
CELLS = [(d, a, c) for d in DURATIONS for a in AMOUNTS for c in CHECKS]  # urutan R01..R36
N_CELLS = len(CELLS)
MAX_WORDS = 15
HEADER_5 = ["id", "duration", "credit_amount", "checking_status", "credit_risk"]


# --------------------------------------------------------------------------
# Utilitas
# --------------------------------------------------------------------------
def rid(cell):
    return f"R{CELLS.index(cell) + 1:02d}"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def fmt(x, nd=3):
    return "tidak terdefinisi" if x is None else f"{x:.{nd}f}"


# --------------------------------------------------------------------------
# Membaca dan memvalidasi
# --------------------------------------------------------------------------
def check_terms(dur, amt, chk, risk):
    problems = []
    if dur not in DURATIONS:
        problems.append(f"duration='{dur}' tidak valid")
    if amt not in AMOUNTS:
        problems.append(f"credit_amount='{amt}' tidak valid")
    if chk not in CHECKS:
        problems.append(f"checking_status='{chk}' tidak valid")
    if risk not in RISKS:
        problems.append(f"credit_risk='{risk}' tidak valid")
    return problems


def parse_generation(path):
    """Mengembalikan (rules, issues, warnings, info). rules: {(dur, amt, chk): risk}."""
    text = Path(path).read_text(encoding="utf-8-sig")
    issues, warnings, rules = [], [], {}
    header_seen = False
    n_rows = 0
    max_words = 0
    id_count = Counter()

    for no, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if not s or s.startswith("```"):
            continue
        if "|" not in s:
            warnings.append(f"baris {no}: teks di luar tabel")
            continue
        parts = [p.strip() for p in s.split("|")]
        if parts[0].lower() == "id":
            if header_seen:
                warnings.append(f"baris {no}: header ganda")
            header_seen = True
            if [p.lower() for p in parts[:5]] != HEADER_5:
                warnings.append(f"baris {no}: header tidak sesuai format")
            continue

        n_rows += 1
        if len(parts) < 6:
            issues.append(f"baris {no}: jumlah kolom {len(parts)} (seharusnya 6)")
            continue
        rule_id, dur, amt, chk, risk = parts[:5]
        rationale = " | ".join(parts[5:])
        id_count[rule_id] += 1
        if not re.fullmatch(r"R\d{2}", rule_id):
            warnings.append(f"baris {no}: format ID '{rule_id}' tidak biasa")

        problems = check_terms(dur, amt, chk, risk)
        if problems:
            issues.append(f"baris {no} ({rule_id}): " + "; ".join(problems))
            continue

        words = len(rationale.split())
        max_words = max(max_words, words)
        if words == 0:
            warnings.append(f"baris {no} ({rule_id}): rationale kosong")
        elif words > MAX_WORDS:
            warnings.append(f"baris {no} ({rule_id}): rationale {words} kata (> {MAX_WORDS})")

        cell = (dur, amt, chk)
        if cell in rules:
            issues.append(f"baris {no} ({rule_id}): kombinasi {cell} duplikat")
            continue
        rules[cell] = risk

    if not header_seen:
        warnings.append("header tidak ditemukan")
    if n_rows != N_CELLS:
        issues.append(f"jumlah baris aturan {n_rows} (seharusnya {N_CELLS})")
    for rule_id, n in id_count.items():
        if n > 1:
            warnings.append(f"ID {rule_id} muncul {n} kali")
    missing = [c for c in CELLS if c not in rules]
    if missing:
        issues.append(f"{len(missing)} kombinasi hilang, contoh: {missing[0]}")
    return rules, issues, warnings, {"rows": n_rows, "max_words": max_words}


def load_rule_csv(path):
    """Membaca CSV dengan kolom duration, credit_amount, checking_status, credit_risk."""
    rules, issues = {}, []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for i, row in enumerate(csv.DictReader(f), 2):
            dur = row["duration"].strip()
            amt = row["credit_amount"].strip()
            chk = row["checking_status"].strip()
            risk = row["credit_risk"].strip()
            problems = check_terms(dur, amt, chk, risk)
            if problems:
                issues.append(f"baris {i}: " + "; ".join(problems))
                continue
            if (dur, amt, chk) in rules:
                issues.append(f"baris {i}: kombinasi duplikat")
                continue
            rules[(dur, amt, chk)] = risk
    missing = [c for c in CELLS if c not in rules]
    if missing:
        issues.append(f"{len(missing)} kombinasi hilang")
    return rules, issues


# --------------------------------------------------------------------------
# Metrik
# --------------------------------------------------------------------------
def n_equal(r1, r2):
    return sum(r1[c] == r2[c] for c in CELLS)


def cohen_kappa(r1, r2, weights="linear"):
    """weights: 'none' (kappa biasa) atau 'linear' (kappa berbobot linear)."""
    k = len(RISKS)
    obs = [[0] * k for _ in range(k)]
    for c in CELLS:
        obs[RANK[r1[c]]][RANK[r2[c]]] += 1
    row = [sum(obs[i]) for i in range(k)]
    col = [sum(obs[i][j] for i in range(k)) for j in range(k)]

    def w(i, j):
        return (0 if i == j else 1) if weights == "none" else abs(i - j) / (k - 1)

    d_obs = sum(w(i, j) * obs[i][j] for i in range(k) for j in range(k)) / N_CELLS
    d_exp = sum(w(i, j) * row[i] * col[j] for i in range(k) for j in range(k)) / (N_CELLS ** 2)
    return None if d_exp == 0 else 1 - d_obs / d_exp


def fleiss_kappa(gens):
    n = len(gens)
    if n < 2:
        return None
    k = len(RISKS)
    p_i, totals = [], [0] * k
    for c in CELLS:
        counts = [0] * k
        for g in gens:
            counts[RANK[g[c]]] += 1
        p_i.append((sum(x * x for x in counts) - n) / (n * (n - 1)))
        for j in range(k):
            totals[j] += counts[j]
    p_bar = sum(p_i) / N_CELLS
    p_e = sum((t / (N_CELLS * n)) ** 2 for t in totals)
    return None if p_e == 1 else (p_bar - p_e) / (1 - p_e)


def consensus_median(gens):
    out, tie = {}, {}
    for c in CELLS:
        vals = sorted(RANK[g[c]] for g in gens)
        n = len(vals)
        if n % 2 == 1:
            m, t = vals[n // 2], False
        else:
            lo, hi = vals[n // 2 - 1], vals[n // 2]
            m, t = lo, lo != hi
        out[c], tie[c] = RISKS[m], t
    return out, tie


def distribution(rules):
    cnt = Counter(rules.values())
    return [cnt.get(r, 0) for r in RISKS]


def direction_vs(rules, ref):
    higher = sum(RANK[rules[c]] > RANK[ref[c]] for c in CELLS)
    lower = sum(RANK[rules[c]] < RANK[ref[c]] for c in CELLS)
    max_step = max(abs(RANK[rules[c]] - RANK[ref[c]]) for c in CELLS)
    return higher, lower, max_step


def mean_sd(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return None, None
    return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)


# --------------------------------------------------------------------------
# Program utama
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Validasi dan analisis basis aturan hasil LLM")
    ap.add_argument("--data", default="data", help="folder berisi genNN_output.txt dan expert_rules.csv")
    ap.add_argument("--out", default="hasil", help="folder keluaran")
    ap.add_argument("--expert", default="expert_rules.csv", help="nama berkas aturan pakar di folder data")
    ap.add_argument("--prompt", default="prompt_v1.txt", help="nama berkas prompt (opsional, untuk hash)")
    ap.add_argument("--include-invalid", action="store_true",
                    help="ikutkan berkas yang tidak valid (hanya jika kombinasinya lengkap)")
    args = ap.parse_args()

    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = []

    def say(line=""):
        print(line)
        log.append(line)

    gen_files = sorted(data.glob("gen*_output.txt"))
    if not gen_files:
        sys.exit(f"Tidak ada berkas gen*_output.txt di {data}")
    expert_path = data / args.expert
    if not expert_path.exists():
        sys.exit(f"Berkas aturan pakar tidak ditemukan: {expert_path}")

    say("=== BERKAS DAN VALIDASI ===")
    prompt_path = data / args.prompt
    if prompt_path.exists():
        say(f"Prompt {args.prompt}: SHA-256 {sha256(prompt_path)}")

    gens, report_rows = {}, []
    for p in gen_files:
        rules, issues, warns, info = parse_generation(p)
        valid = not issues
        report_rows.append([p.name, sha256(p), info["rows"], info["max_words"],
                            "ya" if valid else "TIDAK", " ; ".join(issues), " ; ".join(warns)])
        status = "valid" if valid else "TIDAK VALID"
        say(f"{p.name}: {status} | baris={info['rows']} | rationale terpanjang={info['max_words']} kata")
        for m in issues:
            say(f"    CACAT: {m}")
        for m in warns:
            say(f"    peringatan: {m}")
        if valid or (args.include_invalid and len(rules) == N_CELLS):
            gens[p.stem.replace("_output", "")] = rules
    write_csv(out / "validation_report.csv",
              ["berkas", "sha256", "baris_aturan", "rationale_terpanjang", "valid", "cacat", "peringatan"],
              report_rows)

    expert, e_issues = load_rule_csv(expert_path)
    if e_issues:
        for m in e_issues:
            say(f"CACAT aturan pakar: {m}")
        sys.exit("Aturan pakar tidak valid. Perbaiki dulu expert_rules.csv.")
    say(f"{args.expert}: valid ({N_CELLS} aturan)")

    excluded = [p.stem.replace("_output", "") for p in gen_files
                if p.stem.replace("_output", "") not in gens]
    if excluded:
        say(f"PERINGATAN: dikeluarkan dari analisis: {', '.join(excluded)}")
    if len(gens) < 2:
        sys.exit("Kurang dari 2 generasi valid; analisis kesepakatan tidak dapat dilakukan.")
    names = list(gens)
    G = [gens[n] for n in names]

    consensus, tie = consensus_median(G)
    n_ties = sum(tie.values())

    # ---- aturan bersih
    clean = out / "rules_clean"
    def rule_rows(r):
        return [[rid(c), *c, r[c]] for c in CELLS]
    for n in names:
        write_csv(clean / f"{n}.csv", HEADER_5, rule_rows(gens[n]))
    write_csv(clean / "consensus.csv", HEADER_5, rule_rows(consensus))
    write_csv(clean / "expert.csv", HEADER_5, rule_rows(expert))

    # ---- sebaran
    dist_rows = [[n, *distribution(gens[n])] for n in names]
    dist_rows += [["consensus_median", *distribution(consensus)], ["expert", *distribution(expert)]]
    write_csv(out / "distribution.csv", ["basis_aturan", *RISKS], dist_rows)

    say()
    say(f"=== SEBARAN KELUARAN (Low / Medium / High) dari {N_CELLS} aturan ===")
    for r in dist_rows:
        say(f"{r[0]:<18} {r[1]:>3} / {r[2]:>3} / {r[3]:>3}")

    # ---- kesepakatan antar generasi
    say()
    say(f"=== KESEPAKATAN ANTAR GENERASI (n generasi = {len(names)}) ===")
    matrix = [[n_equal(gens[a], gens[b]) for b in names] for a in names]
    write_csv(out / "pairwise_agreement.csv", [""] + names,
              [[names[i], *matrix[i]] for i in range(len(names))])
    pair_vals = [matrix[i][j] for i in range(len(names)) for j in range(i + 1, len(names))]
    pm, ps = mean_sd(pair_vals)
    say(f"Rata-rata kesepakatan berpasangan: {pm:.2f} dari {N_CELLS} sel ({100 * pm / N_CELLS:.1f}%), "
        f"SD {ps:.2f}, rentang {min(pair_vals)}-{max(pair_vals)}")
    say(f"Fleiss' kappa ({len(names)} generasi): {fmt(fleiss_kappa(G))}")
    distinct = len({tuple(g[c] for c in CELLS) for g in G})
    say(f"Jumlah basis aturan berbeda: {distinct}")

    var_rows = []
    for c in CELLS:
        vals = [g[c] for g in G]
        if len(set(vals)) > 1:
            var_rows.append([rid(c), *c, *vals, expert[c], consensus[c]])
    write_csv(out / "cell_variation.csv",
              ["id", "duration", "credit_amount", "checking_status", *names, "expert", "consensus_median"],
              var_rows)
    say(f"Sel yang berbeda antar generasi: {len(var_rows)} dari {N_CELLS} (lihat cell_variation.csv)")
    for r in var_rows:
        say(f"    {r[0]} ({r[1]}, {r[2]}, {r[3]}): " + ", ".join(f"{n}={v}" for n, v in zip(names, r[4:4 + len(names)])))
    if n_ties:
        say(f"Catatan: {n_ties} sel seri pada median (jumlah generasi genap); dipakai median bawah.")

    # ---- kesepakatan dengan pakar
    say()
    say("=== KESEPAKATAN DENGAN ATURAN PAKAR ===")
    exp_rows, pcts, wks = [], [], []
    subjects = [(n, gens[n]) for n in names] + [("consensus_median", consensus)]
    for n, r in subjects:
        eq = n_equal(r, expert)
        wk = cohen_kappa(r, expert, "linear")
        k0 = cohen_kappa(r, expert, "none")
        hi, lo, step = direction_vs(r, expert)
        exp_rows.append([n, eq, f"{100 * eq / N_CELLS:.1f}", fmt(k0), fmt(wk), hi, lo, step])
        say(f"{n:<18} sama={eq:>2}/{N_CELLS} ({100 * eq / N_CELLS:.1f}%)  kappa={fmt(k0)}  "
            f"kappa berbobot={fmt(wk)}  lebih tinggi dari pakar={hi}  lebih rendah={lo}  selisih maks={step} tingkat")
        if n != "consensus_median":
            pcts.append(100 * eq / N_CELLS)
            wks.append(wk)
    write_csv(out / "agreement_vs_expert.csv",
              ["basis_aturan", "sel_sama", "persen_sama", "kappa", "kappa_berbobot_linear",
               "lebih_tinggi_dari_pakar", "lebih_rendah_dari_pakar", "selisih_maks_tingkat"], exp_rows)
    pm2, ps2 = mean_sd(pcts)
    wm, ws = mean_sd(wks)
    say(f"Rata-rata antar generasi: sama {pm2:.1f}% (SD {ps2:.1f}), kappa berbobot {fmt(wm)} (SD {fmt(ws)})")

    # ---- sel yang berbeda dari pakar pada konsensus
    diff_rows = [[rid(c), *c, expert[c], consensus[c]] for c in CELLS if expert[c] != consensus[c]]
    write_csv(out / "consensus_vs_expert_cells.csv",
              ["id", "duration", "credit_amount", "checking_status", "expert", "consensus_median"], diff_rows)
    say(f"Sel konsensus yang berbeda dari pakar: {len(diff_rows)} (lihat consensus_vs_expert_cells.csv)")

    (out / "summary.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    print(f"\nSelesai. Semua keluaran ada di folder: {out.resolve()}")


if __name__ == "__main__":
    main()
