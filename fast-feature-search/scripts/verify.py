import sys

def load_results(path):
    rows = []
    with open(path, 'r', encoding='utf-8') as f:
        header = f.readline().strip()
        assert header == "query_id\trank\tref_id\toverlap", f"Bad header: {header}"
        for line in f:
            qid, rank, rid, ov = line.strip().split('\t')
            rows.append((qid, int(rank), rid, int(ov)))
    return rows

def check_rules(rows, k):
    by_q = {}
    for qid, rank, rid, ov in rows:
        assert ov > 0, f"Non-positive overlap found: {qid} {rid} {ov}"
        by_q.setdefault(qid, []).append((rank, rid, ov))
    for qid, items in by_q.items():
        assert len(items) <= k, f"More than k={k} items for {qid}"
        for idx, (rank, rid, ov) in enumerate(items, 1):
            assert rank == idx, f"Bad rank for {qid}: expected {idx}, got {rank}"
            if idx > 1:
                _, prev_rid, prev_ov = items[idx - 2]
                assert (prev_ov > ov) or (prev_ov == ov and prev_rid < rid), \
                    f"Sort violation in {qid}: ({prev_rid},{prev_ov}) before ({rid},{ov})"

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python scripts/verify.py <res_a.tsv> <res_b.tsv> [k=4]")
        sys.exit(1)
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    ra = load_results(sys.argv[1])
    rb = load_results(sys.argv[2])
    check_rules(ra, k)
    check_rules(rb, k)
    assert ra == rb, f"MISMATCH! len(a)={len(ra)}, len(b)={len(rb)}"
    print(f"[PASS] Exact Match! ({len(ra)} rows, rules & tie-breaking 100% verified)")