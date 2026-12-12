#pragma once
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>

struct Record {
    std::string id;
    std::vector<std::string> features;
};

struct Hit {
    uint32_t score;
    uint32_t ref_idx; // 引用已按 ref_id 升序排列后的下标
};

// 小顶堆比较器：堆顶为当前 Top-K 中最弱者（分数最小；同分则 ref_idx 最大）
struct MinHeapCmp {
    bool operator()(const Hit& a, const Hit& b) const {
        if (a.score != b.score) return a.score > b.score;
        return a.ref_idx < b.ref_idx;
    }
};

inline bool hit_better(const Hit& a, const Hit& b) {
    if (a.score != b.score) return a.score > b.score;
    return a.ref_idx < b.ref_idx;
}

// 课程核心：手写归并排序（分而治之）
template <typename T>
void merge_sort_rec(std::vector<T>& arr, std::vector<T>& buf, size_t l, size_t r) {
    if (r - l <= 1) return;
    size_t mid = l + (r - l) / 2;
    merge_sort_rec(arr, buf, l, mid);
    merge_sort_rec(arr, buf, mid, r);
    size_t i = l, j = mid, k = l;
    while (i < mid && j < r) {
        if (arr[i] <= arr[j]) buf[k++] = std::move(arr[i++]);
        else                  buf[k++] = std::move(arr[j++]);
    }
    while (i < mid) buf[k++] = std::move(arr[i++]);
    while (j < r)   buf[k++] = std::move(arr[j++]);
    for (size_t p = l; p < r; ++p) arr[p] = std::move(buf[p]);
}

template <typename T>
void merge_sort_and_dedup(std::vector<T>& arr) {
    if (arr.size() <= 1) return;
    std::vector<T> buf(arr.size());
    merge_sort_rec(arr, buf, 0, arr.size());
    size_t w = 1;
    for (size_t i = 1; i < arr.size(); ++i) {
        if (arr[i] != arr[w - 1]) {
            if (w != i) arr[w] = std::move(arr[i]);
            ++w;
        }
    }
    arr.resize(w);
}

inline std::vector<Record> load_tsv(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open file: " + path);
    std::vector<Record> recs;
    std::string line;
    if (!std::getline(in, line)) return recs; // 跳过表头

    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        size_t tab = line.find('\t');
        if (tab == std::string::npos) continue;

        Record rec;
        rec.id = line.substr(0, tab);
        size_t pos = tab + 1;
        while (pos < line.size()) {
            size_t comma = line.find(',', pos);
            if (comma == std::string::npos) {
                if (pos < line.size()) rec.features.emplace_back(line.substr(pos));
                break;
            }
            if (comma > pos) rec.features.emplace_back(line.substr(pos, comma - pos));
            pos = comma + 1;
        }
        recs.push_back(std::move(rec));
    }
    return recs;
}