#include "common.hpp"
#include "metrics.hpp"
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

struct RunStats {
    double prep_ms = 0.0;
    double query_ms = 0.0;
    double index_mb = 0.0;
    uint64_t postings_visited = 0;
    uint64_t candidates_created = 0;
};

inline void push_topk(std::priority_queue<Hit, std::vector<Hit>, MinHeapCmp>& pq,
                      uint32_t score, uint32_t ref_idx, size_t k) {
    if (score == 0 || k == 0) return;
    Hit h{score, ref_idx};
    if (pq.size() < k) {
        pq.push(h);
    } else if (hit_better(h, pq.top())) {
        pq.pop();
        pq.push(h);
    }
}

inline std::vector<Hit> drain_topk(std::priority_queue<Hit, std::vector<Hit>, MinHeapCmp>& pq) {
    std::vector<Hit> res;
    res.reserve(pq.size());
    while (!pq.empty()) {
        res.push_back(pq.top());
        pq.pop();
    }
    std::sort(res.begin(), res.end(), hit_better);
    return res;
}

inline uint64_t fnv1a_64(const char* s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<unsigned char>(s[i]);
        h *= 1099511628211ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h;
}

// ============================================================
// V1: 暴力扫描基线（哈希集合求交）
// ============================================================
std::vector<std::vector<Hit>> run_v1_scan(
    std::vector<Record>& refs, const std::vector<Record>& queries,
    size_t k, RunStats& st) {

    Timer t;
    std::sort(refs.begin(), refs.end(),
              [](const Record& a, const Record& b) { return a.id < b.id; });
    for (auto& r : refs) {
        std::unordered_set<std::string> s(r.features.begin(), r.features.end());
        r.features.assign(s.begin(), s.end());
    }
    st.prep_ms = t.elapsed_ms();
    st.index_mb = 0.0;

    t.reset();
    std::vector<std::vector<Hit>> all_res(queries.size());
    for (size_t qi = 0; qi < queries.size(); ++qi) {
        std::unordered_set<std::string> qset(queries[qi].features.begin(),
                                             queries[qi].features.end());
        std::priority_queue<Hit, std::vector<Hit>, MinHeapCmp> pq;
        for (uint32_t ri = 0; ri < refs.size(); ++ri) {
            uint32_t overlap = 0;
            for (const auto& f : refs[ri].features) {
                ++st.postings_visited;
                if (qset.count(f)) ++overlap;
            }
            if (overlap > 0) ++st.candidates_created;
            push_topk(pq, overlap, ri, k);
        }
        all_res[qi] = drain_topk(pq);
    }
    st.query_ms = t.elapsed_ms();
    return all_res;
}

// ============================================================
// V2: 分而治之（手写归并排序 + 双指针归并 / 二分查找求交）
// ============================================================
std::vector<std::vector<Hit>> run_v2_sort(
    std::vector<Record>& refs, const std::vector<Record>& queries,
    size_t k, bool use_bsearch, RunStats& st) {

    Timer t;
    std::sort(refs.begin(), refs.end(),
              [](const Record& a, const Record& b) { return a.id < b.id; });
    for (auto& r : refs) {
        merge_sort_and_dedup(r.features);
    }
    st.prep_ms = t.elapsed_ms();
    st.index_mb = 0.0;

    t.reset();
    std::vector<std::vector<Hit>> all_res(queries.size());
    for (size_t qi = 0; qi < queries.size(); ++qi) {
        auto qf = queries[qi].features;
        merge_sort_and_dedup(qf);
        std::priority_queue<Hit, std::vector<Hit>, MinHeapCmp> pq;

        for (uint32_t ri = 0; ri < refs.size(); ++ri) {
            const auto& rf = refs[ri].features;
            uint32_t overlap = 0;
            if (use_bsearch) {
                const auto& small = (qf.size() <= rf.size()) ? qf : rf;
                const auto& large = (qf.size() <= rf.size()) ? rf : qf;
                for (const auto& key : small) {
                    size_t lo = 0, hi = large.size();
                    while (lo < hi) {
                        ++st.postings_visited;
                        size_t mid = lo + (hi - lo) / 2;
                        if (large[mid] < key) lo = mid + 1;
                        else hi = mid;
                    }
                    if (lo < large.size() && large[lo] == key) ++overlap;
                }
            } else {
                size_t i = 0, j = 0;
                while (i < qf.size() && j < rf.size()) {
                    ++st.postings_visited;
                    if (qf[i] == rf[j]) { ++overlap; ++i; ++j; }
                    else if (qf[i] < rf[j]) { ++i; }
                    else { ++j; }
                }
            }
            if (overlap > 0) ++st.candidates_created;
            push_topk(pq, overlap, ri, k);
        }
        all_res[qi] = drain_topk(pq);
    }
    st.query_ms = t.elapsed_ms();
    return all_res;
}

// ============================================================
// V3: 标准倒排索引（unordered_map<string, vector<uint32_t>> + 小顶堆）
// ============================================================
std::vector<std::vector<Hit>> run_v3_inverted(
    std::vector<Record>& refs, const std::vector<Record>& queries,
    size_t k, RunStats& st) {

    Timer t;
    std::sort(refs.begin(), refs.end(),
              [](const Record& a, const Record& b) { return a.id < b.id; });

    std::unordered_map<std::string, std::vector<uint32_t>> inv;
    inv.reserve(refs.size() * 4);
    for (uint32_t ri = 0; ri < refs.size(); ++ri) {
        for (const auto& f : refs[ri].features) {
            auto& pl = inv[f];
            if (pl.empty() || pl.back() != ri) {
                pl.push_back(ri);
            }
        }
    }
    st.prep_ms = t.elapsed_ms();

    size_t bytes = inv.bucket_count() * sizeof(void*);
    for (const auto& kv : inv) {
        bytes += sizeof(void*) * 2 + sizeof(std::string) + sizeof(std::vector<uint32_t>);
        if (kv.first.capacity() > 15) bytes += kv.first.capacity() + 1;
        bytes += kv.second.capacity() * sizeof(uint32_t) + 16;
    }
    st.index_mb = static_cast<double>(bytes) / (1024.0 * 1024.0);

    t.reset();
    std::vector<std::vector<Hit>> all_res(queries.size());
    for (size_t qi = 0; qi < queries.size(); ++qi) {
        std::unordered_set<std::string> qset(queries[qi].features.begin(),
                                             queries[qi].features.end());
        std::unordered_map<uint32_t, uint32_t> scores;
        scores.reserve(1024);
        for (const auto& f : qset) {
            auto it = inv.find(f);
            if (it == inv.end()) continue;
            const auto& pl = it->second;
            st.postings_visited += pl.size();
            for (uint32_t doc : pl) {
                ++scores[doc];
            }
        }
        st.candidates_created += scores.size();

        std::priority_queue<Hit, std::vector<Hit>, MinHeapCmp> pq;
        for (const auto& kv : scores) {
            push_topk(pq, kv.second, kv.first, k);
        }
        all_res[qi] = drain_topk(pq);
    }
    st.query_ms = t.elapsed_ms();
    return all_res;
}

struct PostingSpan {
    uint32_t beg;
    uint32_t end;
    uint32_t len() const { return end - beg; }
};

// ============================================================
// V4-BSearch: CSR 紧凑倒排 + 排序字符池二分字典（极低索引内存）
// ============================================================
struct RawEntry {
    const char* ptr;
    uint32_t len;
    uint32_t ref_idx;
};

std::vector<std::vector<Hit>> run_v4_bsearch(
    std::vector<Record>& refs, const std::vector<Record>& queries,
    size_t k, RunStats& st) {

    Timer t;
    std::sort(refs.begin(), refs.end(),
              [](const Record& a, const Record& b) { return a.id < b.id; });

    size_t total_raw = 0;
    for (const auto& r : refs) total_raw += r.features.size();
    std::vector<RawEntry> raw;
    raw.reserve(total_raw);
    for (uint32_t ri = 0; ri < refs.size(); ++ri) {
        for (const auto& f : refs[ri].features) {
            raw.push_back({f.data(), static_cast<uint32_t>(f.size()), ri});
        }
    }
    std::sort(raw.begin(), raw.end(), [](const RawEntry& a, const RawEntry& b) {
        int c = std::memcmp(a.ptr, b.ptr, a.len < b.len ? a.len : b.len);
        if (c != 0) return c < 0;
        if (a.len != b.len) return a.len < b.len;
        return a.ref_idx < b.ref_idx;
    });

    std::string char_pool;
    std::vector<uint32_t> dict_offsets, csr_offsets, csr_postings;
    csr_postings.reserve(total_raw);

    const char* prev_ptr = nullptr;
    uint32_t prev_len = 0, prev_ref = UINT32_MAX;
    for (const auto& e : raw) {
        bool same = (prev_ptr && e.len == prev_len && std::memcmp(e.ptr, prev_ptr, e.len) == 0);
        if (same) {
            if (e.ref_idx == prev_ref) continue;
            csr_postings.push_back(e.ref_idx);
            prev_ref = e.ref_idx;
        } else {
            dict_offsets.push_back(static_cast<uint32_t>(char_pool.size()));
            char_pool.append(e.ptr, e.len);
            csr_offsets.push_back(static_cast<uint32_t>(csr_postings.size()));
            csr_postings.push_back(e.ref_idx);
            prev_ptr = e.ptr; prev_len = e.len; prev_ref = e.ref_idx;
        }
    }
    dict_offsets.push_back(static_cast<uint32_t>(char_pool.size()));
    csr_offsets.push_back(static_cast<uint32_t>(csr_postings.size()));
    char_pool.shrink_to_fit();
    csr_postings.shrink_to_fit();
    std::vector<RawEntry>().swap(raw);

    const size_t vocab_size = csr_offsets.size() - 1;
    std::vector<uint32_t> scores(refs.size(), 0), seen_stamp(refs.size(), 0);
    uint32_t cur_stamp = 0;

    st.prep_ms = t.elapsed_ms();
    size_t idx_bytes = char_pool.capacity() +
                       (dict_offsets.capacity() + csr_offsets.capacity() +
                        csr_postings.capacity() + scores.capacity() + seen_stamp.capacity()) *
                           sizeof(uint32_t);
    st.index_mb = static_cast<double>(idx_bytes) / (1024.0 * 1024.0);

    auto lookup_feature = [&](std::string_view key) -> int32_t {
        size_t lo = 0, hi = vocab_size;
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2;
            std::string_view sv(char_pool.data() + dict_offsets[mid],
                                dict_offsets[mid + 1] - dict_offsets[mid]);
            if (sv < key) lo = mid + 1;
            else hi = mid;
        }
        if (lo < vocab_size) {
            std::string_view sv(char_pool.data() + dict_offsets[lo],
                                dict_offsets[lo + 1] - dict_offsets[lo]);
            if (sv == key) return static_cast<int32_t>(lo);
        }
        return -1;
    };

    t.reset();
    std::vector<std::vector<Hit>> all_res(queries.size());
    std::vector<uint32_t> touched;
    touched.reserve(2048);

    for (size_t qi = 0; qi < queries.size(); ++qi) {
        if (++cur_stamp == 0) {
            std::fill(seen_stamp.begin(), seen_stamp.end(), 0);
            cur_stamp = 1;
        }
        auto qf = queries[qi].features;
        merge_sort_and_dedup(qf);
        touched.clear();
        for (const auto& f : qf) {
            int32_t fid = lookup_feature(f);
            if (fid < 0) continue;
            uint32_t beg = csr_offsets[fid], end = csr_offsets[fid + 1];
            st.postings_visited += (end - beg);
            for (uint32_t p = beg; p < end; ++p) {
                uint32_t doc = csr_postings[p];
                if (seen_stamp[doc] != cur_stamp) {
                    seen_stamp[doc] = cur_stamp;
                    scores[doc] = 1;
                    touched.push_back(doc);
                } else {
                    ++scores[doc];
                }
            }
        }
        st.candidates_created += touched.size();
        std::priority_queue<Hit, std::vector<Hit>, MinHeapCmp> pq;
        for (uint32_t doc : touched) push_topk(pq, scores[doc], doc, k);
        all_res[qi] = drain_topk(pq);
    }
    st.query_ms = t.elapsed_ms();
    return all_res;
}

// ============================================================
// V4-Fast / V4-Prune: 两遍计数排序 CSR + 紧凑开放寻址哈希字典 + 时间戳数组 + 可选上界精确剪枝
// ============================================================
class V4Index {
public:
    V4Index(std::vector<Record>& refs, bool use_prune, RunStats& st);
    std::vector<Hit> search(const std::vector<std::string>& features, size_t k, RunStats& st);
    int32_t lookup_feature(const std::string& feature) const;

    size_t vocabulary_size() const { return dict_offsets.size() - 1; }
    size_t posting_count() const { return csr_postings.size(); }

private:
    bool use_prune;
    std::string char_pool;
    std::vector<uint32_t> ht, dict_offsets, csr_offsets, csr_postings;
    std::vector<uint32_t> scores, seen_stamp, topk_stamp, alive_stamp;
    uint32_t cur_stamp = 0;
    std::vector<uint32_t> q_fids, touched, active_cands;
    std::vector<PostingSpan> spans;
    std::vector<Hit> topk;
};

V4Index::V4Index(std::vector<Record>& refs, bool prune, RunStats& st)
    : use_prune(prune) {
    Timer t;
    std::sort(refs.begin(), refs.end(),
              [](const Record& a, const Record& b) { return a.id < b.id; });

    const size_t n_refs = refs.size();
    size_t total_raw = 0;
    for (const auto& r : refs) total_raw += r.features.size();

    size_t hcap = 1024;
    size_t target_cap = std::max<size_t>(1024, n_refs * 10);
    while (hcap < target_cap) hcap <<= 1;

    ht.assign(hcap, UINT32_MAX);
    char_pool.reserve(std::min<size_t>(total_raw * 2, 16 * 1024 * 1024));
    dict_offsets.reserve(hcap / 2);
    dict_offsets.push_back(0);

    std::vector<uint32_t> df;
    std::vector<uint32_t> last_ref;
    df.reserve(hcap / 2);
    last_ref.reserve(hcap / 2);
    uint32_t vocab_size = 0;

    auto rehash = [&](size_t new_cap) {
        std::vector<uint32_t> new_ht(new_cap, UINT32_MAX);
        size_t mask = new_cap - 1;
        for (uint32_t fid = 0; fid < vocab_size; ++fid) {
            uint32_t off = dict_offsets[fid];
            size_t len = dict_offsets[fid + 1] - off;
            size_t slot = static_cast<size_t>(fnv1a_64(char_pool.data() + off, len)) & mask;
            while (new_ht[slot] != UINT32_MAX) slot = (slot + 1) & mask;
            new_ht[slot] = fid;
        }
        ht.swap(new_ht);
    };

    auto intern_feature = [&](const std::string& s) -> uint32_t {
        if ((static_cast<size_t>(vocab_size) + 1) * 10 >= ht.size() * 6) {
            rehash(ht.size() * 2);
        }
        size_t mask = ht.size() - 1;
        size_t slot = static_cast<size_t>(fnv1a_64(s.data(), s.size())) & mask;
        while (ht[slot] != UINT32_MAX) {
            uint32_t fid = ht[slot];
            uint32_t off = dict_offsets[fid];
            uint32_t len = dict_offsets[fid + 1] - off;
            if (len == s.size() && std::memcmp(char_pool.data() + off, s.data(), len) == 0) {
                return fid;
            }
            slot = (slot + 1) & mask;
        }
        uint32_t fid = vocab_size++;
        char_pool.append(s.data(), s.size());
        dict_offsets.push_back(static_cast<uint32_t>(char_pool.size()));
        df.push_back(0);
        last_ref.push_back(UINT32_MAX);
        ht[slot] = fid;
        return fid;
    };

    // Pass 1: 特征整数化 + 统计各特征文档频次 DF + 扁平暂存去重后的 (doc -> fids)
    std::vector<uint32_t> doc_offsets(n_refs + 1, 0);
    std::vector<uint32_t> flat_fids;
    flat_fids.reserve(total_raw);
    for (uint32_t ri = 0; ri < n_refs; ++ri) {
        for (const auto& f : refs[ri].features) {
            uint32_t fid = intern_feature(f);
            if (last_ref[fid] != ri) {
                last_ref[fid] = ri;
                ++df[fid];
                flat_fids.push_back(fid);
            }
        }
        doc_offsets[ri + 1] = static_cast<uint32_t>(flat_fids.size());
    }

    // Pass 2: 前缀和构造 CSR offsets，线性散布生成严格有序的 CSR postings
    csr_offsets.resize(vocab_size + 1);
    for (uint32_t fid = 0; fid < vocab_size; ++fid) {
        csr_offsets[fid + 1] = csr_offsets[fid] + df[fid];
    }
    std::vector<uint32_t> write_pos = csr_offsets;
    csr_postings.resize(csr_offsets[vocab_size]);
    for (uint32_t ri = 0; ri < n_refs; ++ri) {
        for (uint32_t p = doc_offsets[ri]; p < doc_offsets[ri + 1]; ++p) {
            uint32_t fid = flat_fids[p];
            csr_postings[write_pos[fid]++] = ri;
        }
    }

    // 释放所有构建期临时数组
    std::vector<uint32_t>().swap(flat_fids);
    std::vector<uint32_t>().swap(doc_offsets);
    std::vector<uint32_t>().swap(df);
    std::vector<uint32_t>().swap(last_ref);
    std::vector<uint32_t>().swap(write_pos);
    char_pool.shrink_to_fit();
    dict_offsets.shrink_to_fit();

    scores.resize(n_refs);
    seen_stamp.resize(n_refs);
    topk_stamp.resize(use_prune ? n_refs : 0);
    alive_stamp.resize(use_prune ? n_refs : 0);
    st.prep_ms = t.elapsed_ms();
    size_t idx_bytes = char_pool.capacity() +
                       (dict_offsets.capacity() + ht.capacity() +
                        csr_offsets.capacity() + csr_postings.capacity() +
                        scores.capacity() + seen_stamp.capacity() +
                        topk_stamp.capacity() + alive_stamp.capacity()) *
                           sizeof(uint32_t);
    st.index_mb = static_cast<double>(idx_bytes) / (1024.0 * 1024.0);
    q_fids.reserve(128);
    touched.reserve(2048);
    active_cands.reserve(256);
    spans.reserve(128);
}

int32_t V4Index::lookup_feature(const std::string& s) const {
    const size_t ht_mask = ht.size() - 1;
    size_t slot = static_cast<size_t>(fnv1a_64(s.data(), s.size())) & ht_mask;
    while (ht[slot] != UINT32_MAX) {
        uint32_t fid = ht[slot];
        uint32_t off = dict_offsets[fid];
        uint32_t len = dict_offsets[fid + 1] - off;
        if (len == s.size() && std::memcmp(char_pool.data() + off, s.data(), len) == 0) {
            return static_cast<int32_t>(fid);
        }
        slot = (slot + 1) & ht_mask;
    }
    return -1;
}

std::vector<Hit> V4Index::search(
    const std::vector<std::string>& features, size_t k, RunStats& st) {
    if (++cur_stamp == 0) {
        std::fill(seen_stamp.begin(), seen_stamp.end(), 0);
        if (use_prune) {
            std::fill(topk_stamp.begin(), topk_stamp.end(), 0);
            std::fill(alive_stamp.begin(), alive_stamp.end(), 0);
        }
        cur_stamp = 1;
    }

    // O(1) 哈希字典定位 + 整数级 O(|q| log |q|) 去重
    q_fids.clear();
    for (const auto& f : features) {
        int32_t fid = lookup_feature(f);
        if (fid >= 0) q_fids.push_back(static_cast<uint32_t>(fid));
    }
    std::sort(q_fids.begin(), q_fids.end());
    q_fids.erase(std::unique(q_fids.begin(), q_fids.end()), q_fids.end());

    if (!use_prune || k == 0 || k > 64) {
        touched.clear();
        for (uint32_t fid : q_fids) {
            uint32_t beg = csr_offsets[fid], end = csr_offsets[fid + 1];
            st.postings_visited += (end - beg);
            for (uint32_t p = beg; p < end; ++p) {
                uint32_t doc = csr_postings[p];
                if (seen_stamp[doc] != cur_stamp) {
                    seen_stamp[doc] = cur_stamp;
                    scores[doc] = 1;
                    touched.push_back(doc);
                } else {
                    ++scores[doc];
                }
            }
        }
        st.candidates_created += touched.size();
        std::priority_queue<Hit, std::vector<Hit>, MinHeapCmp> pq;
        for (uint32_t doc : touched) push_topk(pq, scores[doc], doc, k);
        return drain_topk(pq);
    }

    // 上界精确剪枝模式
    spans.clear();
    for (uint32_t fid : q_fids) {
        spans.push_back({csr_offsets[fid], csr_offsets[fid + 1]});
    }
    std::sort(spans.begin(), spans.end(),
              [](const PostingSpan& a, const PostingSpan& b) { return a.len() < b.len(); });

    touched.clear();
    active_cands.clear();
    topk.clear();
    topk.reserve(k);

    auto update_topk = [&](uint32_t doc, uint32_t sc) {
        if (topk_stamp[doc] == cur_stamp) {
            size_t pos = 0;
            while (pos < topk.size() && topk[pos].ref_idx != doc) ++pos;
            topk[pos].score = sc;
            while (pos > 0 && hit_better(topk[pos], topk[pos - 1])) {
                std::swap(topk[pos], topk[pos - 1]);
                --pos;
            }
        } else if (topk.size() < k) {
            topk.push_back({sc, doc});
            topk_stamp[doc] = cur_stamp;
            size_t pos = topk.size() - 1;
            while (pos > 0 && hit_better(topk[pos], topk[pos - 1])) {
                std::swap(topk[pos], topk[pos - 1]);
                --pos;
            }
        } else if (hit_better({sc, doc}, topk.back())) {
            topk_stamp[topk.back().ref_idx] = 0;
            topk.back() = {sc, doc};
            topk_stamp[doc] = cur_stamp;
            size_t pos = topk.size() - 1;
            while (pos > 0 && hit_better(topk[pos], topk[pos - 1])) {
                std::swap(topk[pos], topk[pos - 1]);
                --pos;
            }
        }
    };

    bool cand_mode = false;
    const size_t m = spans.size();
    for (size_t i = 0; i < m; ++i) {
        const uint32_t rem = static_cast<uint32_t>(m - 1 - i);
        uint32_t theta = (topk.size() == k) ? topk.back().score : 0;
        uint32_t worst_doc = (topk.size() == k) ? topk.back().ref_idx : UINT32_MAX;

        if (!cand_mode && topk.size() == k && (1u + rem) < theta) {
            cand_mode = true;
            active_cands.clear();
            for (uint32_t d : touched) {
                uint32_t ub = scores[d] + 1u + rem;
                if (topk_stamp[d] == cur_stamp || ub > theta ||
                    (ub == theta && d < worst_doc)) {
                    active_cands.push_back(d);
                    alive_stamp[d] = cur_stamp;
                }
            }
        }

        const auto& sp = spans[i];
        if (!cand_mode) {
            st.postings_visited += sp.len();
            for (uint32_t p = sp.beg; p < sp.end; ++p) {
                uint32_t doc = csr_postings[p];
                uint32_t sc;
                if (seen_stamp[doc] != cur_stamp) {
                    seen_stamp[doc] = cur_stamp;
                    sc = scores[doc] = 1;
                    touched.push_back(doc);
                } else {
                    sc = ++scores[doc];
                }
                if (topk.size() < k || sc > theta || (sc == theta && doc < worst_doc)) {
                    update_topk(doc, sc);
                    if (topk.size() == k) {
                        theta = topk.back().score;
                        worst_doc = topk.back().ref_idx;
                    }
                }
            }
        } else {
            const uint32_t* pl_beg = csr_postings.data() + sp.beg;
            const uint32_t* pl_end = csr_postings.data() + sp.end;
            if (active_cands.size() < sp.len()) {
                st.postings_visited += active_cands.size();
                for (uint32_t d : active_cands) {
                    if (std::binary_search(pl_beg, pl_end, d)) {
                        uint32_t sc = ++scores[d];
                        update_topk(d, sc);
                    }
                }
            } else {
                st.postings_visited += sp.len();
                for (uint32_t p = sp.beg; p < sp.end; ++p) {
                    uint32_t doc = csr_postings[p];
                    if (alive_stamp[doc] == cur_stamp) {
                        uint32_t sc = ++scores[doc];
                        update_topk(doc, sc);
                    }
                }
            }
            theta = topk.back().score;
            worst_doc = topk.back().ref_idx;
            size_t w = 0;
            for (uint32_t d : active_cands) {
                uint32_t ub = scores[d] + rem;
                if (topk_stamp[d] == cur_stamp || ub > theta ||
                    (ub == theta && d < worst_doc)) {
                    active_cands[w++] = d;
                } else {
                    alive_stamp[d] = 0;
                }
            }
            active_cands.resize(w);
        }
    }
    st.candidates_created += touched.size();
    return topk;
}

std::vector<std::vector<Hit>> run_v4_fast(
    std::vector<Record>& refs, const std::vector<Record>& queries,
    size_t k, bool use_prune, RunStats& st) {
    V4Index index(refs, use_prune, st);
    Timer t;
    std::vector<std::vector<Hit>> results;
    results.reserve(queries.size());
    for (const auto& query : queries) {
        results.push_back(index.search(query.features, k, st));
    }
    st.query_ms = t.elapsed_ms();
    return results;
}

// Local demo protocol. Each request is K followed by tab-separated features.
int serve_v4(const std::string& db_path) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    Timer timer;
    auto refs = load_tsv(db_path);
    const double io_ms = timer.elapsed_ms();
    RunStats startup;
    V4Index index(refs, false, startup);
    std::cout << std::fixed << std::setprecision(3) << "READY\t" << refs.size() << '\t'
              << index.vocabulary_size() << '\t' << index.posting_count() << '\t'
              << io_ms << '\t' << startup.prep_ms << '\t' << startup.index_mb << std::endl;

    std::string line, feature;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream request(line);
        std::string k_text;
        std::getline(request, k_text, '\t');
        if (k_text.empty() || k_text.size() > 2 ||
            k_text.find_first_not_of("0123456789") != std::string::npos) {
            std::cout << "ERROR\tInvalid K" << std::endl;
            continue;
        }
        const size_t k = std::stoul(k_text);
        std::vector<std::string> features;
        while (std::getline(request, feature, '\t')) {
            if (!feature.empty()) features.push_back(feature);
        }

        RunStats stats;
        timer.reset();
        const auto hits = index.search(features, k, stats);
        const double query_us = timer.elapsed_ms() * 1000.0;

        std::cout << "RESULT\t" << query_us << '\t' << stats.postings_visited << '\t'
                  << stats.candidates_created << '\t' << hits.size();
        std::unordered_set<std::string> known;
        for (const auto& token : features) {
            if (index.lookup_feature(token) >= 0 && known.insert(token).second) {
                std::cout << '\t' << token;
            }
        }
        std::cout << '\n';

        for (const auto& hit : hits) {
            const auto& ref = refs[hit.ref_idx];
            const std::unordered_set<std::string> ref_features(ref.features.begin(), ref.features.end());
            std::unordered_set<std::string> emitted;
            std::cout << ref.id << '\t' << hit.score;
            for (const auto& token : features) {
                if (ref_features.count(token) && emitted.insert(token).second) std::cout << '\t' << token;
            }
            std::cout << '\n';
        }
        std::cout << std::flush;
    }
    return 0;
}

int main(int argc, char** argv) {
    std::string db_path, query_path, out_path = "results/results.tsv", algo = "v4_fast";
    size_t k = 4, max_queries = 0;
    bool serve = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--serve-v4") serve = true;
        else if (arg == "--db" && i + 1 < argc) db_path = argv[++i];
        else if (arg == "--query" && i + 1 < argc) query_path = argv[++i];
        else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (arg == "--algo" && i + 1 < argc) algo = argv[++i];
        else if (arg == "--k" && i + 1 < argc) k = std::stoul(argv[++i]);
        else if (arg == "--max-queries" && i + 1 < argc) max_queries = std::stoul(argv[++i]);
    }
    if (serve && !db_path.empty()) {
        try {
            return serve_v4(db_path);
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
    if (db_path.empty() || query_path.empty()) {
        std::cerr << "Usage: search_engine --db <ref.tsv> --query <q.tsv> "
                     "--k 4 --algo <v1|v2|v2_bsearch|v3|v4_bsearch|v4_fast|v4_prune> "
                     "[--max-queries Q] --out <results.tsv>\n"
                     "       search_engine --serve-v4 --db <ref.tsv>\n";
        return 1;
    }

    Timer t_io;
    auto refs = load_tsv(db_path);
    auto queries = load_tsv(query_path);
    if (max_queries > 0 && max_queries < queries.size()) {
        queries.resize(max_queries);
    }
    double io_ms = t_io.elapsed_ms();

    RunStats st;
    std::vector<std::vector<Hit>> results;

    if (algo == "v1")               results = run_v1_scan(refs, queries, k, st);
    else if (algo == "v2")          results = run_v2_sort(refs, queries, k, false, st);
    else if (algo == "v2_bsearch")  results = run_v2_sort(refs, queries, k, true, st);
    else if (algo == "v3")          results = run_v3_inverted(refs, queries, k, st);
    else if (algo == "v4_bsearch")  results = run_v4_bsearch(refs, queries, k, st);
    else if (algo == "v4_fast")     results = run_v4_fast(refs, queries, k, false, st);
    else if (algo == "v4_prune")    results = run_v4_fast(refs, queries, k, true, st);
    else {
        std::cerr << "Unknown algo: " << algo << "\n";
        return 1;
    }

    std::filesystem::path out_p(out_path);
    if (out_p.has_parent_path()) {
        std::filesystem::create_directories(out_p.parent_path());
    }
    std::ofstream out(out_p, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot open output file: " + out_path);

    out << "query_id\trank\tref_id\toverlap\n";
    for (size_t qi = 0; qi < queries.size(); ++qi) {
        for (size_t r = 0; r < results[qi].size(); ++r) {
            out << queries[qi].id << '\t'
                << (r + 1) << '\t'
                << refs[results[qi][r].ref_idx].id << '\t'
                << results[qi][r].score << '\n';
        }
    }

fprintf(stderr,
            "{\"algo\":\"%s\",\"refs\":%zu,\"queries\":%zu,\"k\":%zu,"
            "\"io_ms\":%.2f,\"prep_ms\":%.2f,\"query_ms\":%.2f,"
            "\"total_ms\":%.2f,\"index_mb\":%.2f,\"peak_rss_mb\":%.2f,"
            "\"postings_visited\":%llu,\"candidates_created\":%llu}\n",
            algo.c_str(), refs.size(), queries.size(), k,
            io_ms, st.prep_ms, st.query_ms, st.prep_ms + st.query_ms,
            st.index_mb, get_peak_rss_mb(),
            static_cast<unsigned long long>(st.postings_visited),
            static_cast<unsigned long long>(st.candidates_created));
    return 0;
}
