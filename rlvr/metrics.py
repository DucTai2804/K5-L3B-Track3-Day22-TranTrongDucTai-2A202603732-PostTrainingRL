"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, and k must be ints")
    if not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Must satisfy 1 <= k <= n and 0 <= c <= n")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, and families must be dicts")
    if not _is_int(iters) or iters <= 0:
        raise ValueError("iters must be a positive int")
    if not _is_int(seed):
        raise ValueError("seed must be an int")

    keys = set(a.keys())
    if not keys or keys != set(b.keys()) or keys != set(families.keys()):
        raise ValueError("a, b, and families must have identical non-empty key sets")

    by_family: dict[str, list[tuple[str, float]]] = {}
    all_deltas: list[float] = []
    for rid in sorted(keys):
        if not _is_nonempty_str(rid):
            raise ValueError("IDs must be non-empty strings")
        va = a[rid]
        vb = b[rid]
        fam = families[rid]
        if not (_is_finite_number(va) and _is_finite_number(vb)):
            raise ValueError("Values in a and b must be finite numbers")
        if not _is_nonempty_str(fam):
            raise ValueError("Family names must be non-empty strings")
        delta = float(va) - float(vb)
        all_deltas.append(delta)
        by_family.setdefault(fam, []).append((rid, delta))

    point_est = float(sum(all_deltas) / len(all_deltas))
    fam_deltas = [[d for _, d in by_family[fam]] for fam in sorted(by_family.keys())]
    total_ids = len(all_deltas)

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for deltas in fam_deltas:
            m = len(deltas)
            for _ in range(m):
                total += deltas[rng.randrange(m)]
        boot_means.append(total / total_ids)

    boot_means.sort()
    lo_idx = max(0, math.ceil(0.025 * iters) - 1)
    hi_idx = max(0, math.ceil(0.975 * iters) - 1)
    return (point_est, float(boot_means[lo_idx]), float(boot_means[hi_idx]))


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    try:
        k_seq = list(k_list)
    except TypeError as err:
        raise ValueError("k_list must be an iterable of positive ints") from err
    if not k_seq or not all(_is_int(k) and k > 0 for k in k_seq) or len(set(k_seq)) != len(k_seq):
        raise ValueError("k_list must contain unique positive ints")

    if not rows:
        return {}

    by_ckpt: dict[str, dict[str, list[dict]]] = {}
    seen_sample_idx: dict[tuple[str, str], set[int]] = {}
    pair_family: dict[tuple[str, str], str] = {}

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        rid = row.get("id")
        sidx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not (_is_nonempty_str(ckpt) and _is_nonempty_str(fam) and _is_nonempty_str(rid)):
            raise ValueError("checkpoint, family, and id must be non-empty strings")
        if not _is_int(sidx) or sidx < 0:
            raise ValueError("sample_idx must be a non-negative int")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted, and truncated must be bools")
        if not _is_int(correct) or correct not in (0, 1):
            raise ValueError("correct must be int 0 or 1")
        if not _is_int(length) or length < 0:
            raise ValueError("length must be a non-negative int")

        pair = (ckpt, rid)
        if pair in pair_family and pair_family[pair] != fam:
            raise ValueError(f"Conflicting families for {pair}")
        pair_family[pair] = fam

        idx_set = seen_sample_idx.setdefault(pair, set())
        if sidx in idx_set:
            raise ValueError(f"Duplicate sample_idx {sidx} for {pair}")
        idx_set.add(sidx)

        by_ckpt.setdefault(ckpt, {}).setdefault(rid, []).append(row)

    max_k = max(k_seq)
    for ckpt, id_map in by_ckpt.items():
        for rid, id_rows in id_map.items():
            num_greedy = sum(1 for r in id_rows if r["greedy"])
            num_sampled = len(id_rows) - num_greedy
            if num_greedy != 1 or num_sampled < 1:
                raise ValueError(f"Pair ({ckpt}, {rid}) must have 1 greedy and >= 1 sampled rows")
            if max_k > num_sampled:
                raise ValueError(f"k={max_k} exceeds sampled count {num_sampled} for ({ckpt}, {rid})")

    def _summarize_group(id_map: dict[str, list[dict]]) -> dict:
        id_keys = sorted(id_map.keys())
        all_rows = [r for rid in id_keys for r in id_map[rid]]
        summary: dict = {}
        for k in k_seq:
            vals = []
            for rid in id_keys:
                sampled = [r for r in id_map[rid] if not r["greedy"]]
                c = sum(r["correct"] for r in sampled)
                vals.append(pass_at_k(len(sampled), c, k))
            summary[f"pass_at_{k}"] = float(sum(vals) / len(vals))

        greedy_rows = [r for r in all_rows if r["greedy"]]
        summary["greedy_accuracy"] = float(sum(r["correct"] for r in greedy_rows) / len(greedy_rows))
        summary["format_rate"] = float(sum(1.0 for r in all_rows if r["formatted"]) / len(all_rows))
        summary["truncation_rate"] = float(sum(1.0 for r in all_rows if r["truncated"]) / len(all_rows))
        summary["mean_length"] = float(sum(r["length"] for r in all_rows) / len(all_rows))
        return summary

    result: dict = {}
    for ckpt in sorted(by_ckpt.keys()):
        id_map = by_ckpt[ckpt]
        ckpt_summary = _summarize_group(id_map)
        by_family_ids: dict[str, dict[str, list[dict]]] = {}
        for rid, id_rows in id_map.items():
            fam = pair_family[(ckpt, rid)]
            by_family_ids.setdefault(fam, {})[rid] = id_rows
        ckpt_summary["by_family"] = {
            fam: _summarize_group(by_family_ids[fam]) for fam in sorted(by_family_ids.keys())
        }
        result[ckpt] = ckpt_summary

    return result
