"""Split tasks and calibrate offline group sampling."""

import json
import math

from rlvr.prompting import prompt_hash


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr must be a str")

    n = len(expr)
    pos = 0

    def skip_ws() -> None:
        nonlocal pos
        while pos < n and expr[pos].isspace():
            pos += 1

    def parse_expr():
        nonlocal pos
        node = parse_term()
        while True:
            skip_ws()
            if pos < n and expr[pos] in ("+", "-"):
                op = expr[pos]
                pos += 1
                right = parse_term()
                node = (op, node, right)
            else:
                break
        return node

    def parse_term():
        nonlocal pos
        node = parse_atom()
        while True:
            skip_ws()
            if pos < n and expr[pos] == "*":
                pos += 1
                right = parse_atom()
                node = ("*", node, right)
            else:
                break
        return node

    def parse_atom():
        nonlocal pos
        skip_ws()
        if pos >= n:
            raise ValueError("Unexpected end of expression")
        ch = expr[pos]
        if ch == "(":
            pos += 1
            node = parse_expr()
            skip_ws()
            if pos >= n or expr[pos] != ")":
                raise ValueError("Missing closing parenthesis")
            pos += 1
            return node
        neg = False
        if ch == "-":
            if pos + 1 >= n or not ("0" <= expr[pos + 1] <= "9"):
                raise ValueError("Unary minus must immediately precede an ASCII digit")
            neg = True
            pos += 1
        start = pos
        while pos < n and "0" <= expr[pos] <= "9":
            pos += 1
        if pos == start:
            raise ValueError(f"Expected integer or '(', got {expr[pos]!r}")
        val = int(expr[start:pos])
        if neg:
            val = -val
        return val

    tree = parse_expr()
    skip_ws()
    if pos != n:
        raise ValueError(f"Unexpected trailing character {expr[pos]!r}")

    def canonical(node) -> str:
        if isinstance(node, int):
            return str(node)
        op, left, right = node
        l_str = canonical(left)
        r_str = canonical(right)
        if op in ("+", "*") and l_str > r_str:
            l_str, r_str = r_str, l_str
        return f"({l_str}{op}{r_str})"

    return canonical(tree)


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if not isinstance(heldout_families, (tuple, list, set, frozenset)) or not all(
        _is_nonempty_str(f) for f in heldout_families
    ):
        raise ValueError("heldout_families must contain non-empty strings")

    heldout_set = set(heldout_families)
    valid_splits = {"train_pool", "dev", "heldout"}
    split_priority = {"heldout": 0, "dev": 1, "train_pool": 2}

    prepared = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        rid = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        orig_split = row.get("split")

        if not _is_nonempty_str(rid) or not _is_nonempty_str(family):
            raise ValueError("id and family must be non-empty strings")
        if not isinstance(expr, str):
            raise ValueError("expr must be a str")
        if not isinstance(prompt, list) or not all(isinstance(m, dict) for m in prompt):
            raise ValueError("prompt must be a list of message dicts")
        if orig_split not in valid_splits:
            raise ValueError(f"Invalid split: {orig_split!r}")

        target_split = "heldout" if family in heldout_set else orig_split
        if family not in heldout_set and target_split == "heldout":
            raise ValueError("Non-heldout family cannot have split='heldout'")

        fp = expr_fingerprint(expr)
        ph = prompt_hash(prompt)
        canon_row = json.dumps(row, ensure_ascii=False, sort_keys=True)
        prepared.append((rid, split_priority[target_split], canon_row, target_split, ph, fp, row))

    prepared.sort(key=lambda item: (item[0], item[1], item[2]))

    result: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()

    for rid, _, _, target_split, ph, fp, row in prepared:
        if rid in seen_ids or ph in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(rid)
        seen_prompts.add(ph)
        seen_fps.add(fp)
        result[target_split].append(row)

    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if not _is_finite_number(p) or p < 0.0 or p > 1.0:
        raise ValueError("p must be a finite number in [0, 1]")
    if not _is_int(G) or G < 1:
        raise ValueError("G must be an int >= 1")
    p_f = float(p)
    return float((p_f ** G) + ((1.0 - p_f) ** G))


def _validate_passrate_rows(passrates: list[dict]) -> list[dict]:
    if not isinstance(passrates, list):
        raise ValueError("passrates must be a list")
    seen_ids: set[str] = set()
    validated = []
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Each passrate row must be a dict")
        rid = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not _is_nonempty_str(rid) or not _is_nonempty_str(family):
            raise ValueError("id and family must be non-empty strings")
        if rid in seen_ids:
            raise ValueError(f"Duplicate id in passrates: {rid!r}")
        seen_ids.add(rid)
        if not _is_int(c) or c < 0 or c > 8:
            raise ValueError("c must be an int in [0, 8]")
        if "n" in row:
            n_val = row["n"]
            if not _is_int(n_val) or n_val != 8:
                raise ValueError("n, if present, must be 8")
        validated.append(row)
    return validated


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_int(n) or n < 0:
        raise ValueError("n must be a non-negative int")
    if not _is_int(lo) or not _is_int(hi) or not (0 <= lo <= hi <= 8):
        raise ValueError("lo and hi must be ints with 0 <= lo <= hi <= 8")
    if not isinstance(per_family, bool):
        raise ValueError("per_family must be a bool")

    rows = _validate_passrate_rows(passrates)
    eligible = [r for r in rows if lo <= r["c"] <= hi]
    eligible.sort(key=lambda r: (abs(r["c"] - 4), r["id"]))

    if len(eligible) < n:
        raise ValueError("Not enough eligible rows to select n IDs")
    if n == 0:
        return []
    if not per_family:
        return [r["id"] for r in eligible[:n]]

    by_family: dict[str, list[str]] = {}
    for r in eligible:
        by_family.setdefault(r["family"], []).append(r["id"])

    family_names = sorted(by_family.keys())
    indices = {fam: 0 for fam in family_names}
    selected: list[str] = []
    while len(selected) < n:
        progressed = False
        for fam in family_names:
            idx = indices[fam]
            if idx < len(by_family[fam]):
                selected.append(by_family[fam][idx])
                indices[fam] = idx + 1
                progressed = True
                if len(selected) == n:
                    break
        if not progressed:
            break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if not _is_int(G) or G < 1:
        raise ValueError("G must be an int >= 1")
    if not isinstance(ids, list):
        raise ValueError("ids must be a list")

    rows = _validate_passrate_rows(passrates)
    c_by_id = {r["id"]: r["c"] for r in rows}

    seen_req: set[str] = set()
    for rid in ids:
        if not _is_nonempty_str(rid):
            raise ValueError("Requested id must be a non-empty str")
        if rid in seen_req:
            raise ValueError(f"Duplicate id in ids: {rid!r}")
        if rid not in c_by_id:
            raise ValueError(f"Missing id in passrates: {rid!r}")
        seen_req.add(rid)

    if not ids:
        return 0.0

    total = sum(zero_std_prob(c_by_id[rid] / 8.0, G) for rid in ids)
    return float(total / len(ids))
