# Fast Feature-Set Top-K Retrieval Engine (01_search)

《高级算法设计与分析》课程大作业——大规模特征集合重合度 Top-K 快速检索工具（C++17 核心引擎 + Python 自动化评测与交互演示）。

## 1. 算法演进与设计

本项目在同一 C++17 二进制引擎中实现了从课程基线到系统级优化的完整演进路线，所有版本均严格保证去重、`overlap > 0` 过滤及 `(overlap DESC, ref_id ASC)` 精确排序：

- **`v1`（暴力扫描基线）**：哈希集合求交，全表扫描，作为正确性标杆（Oracle）。
- **`v2` / `v2_bsearch`（分而治之：归并排序 + 双指针/二分求交）**：预处理阶段手写归并排序去重，查询阶段采用双指针归并或二分查找求交，零额外索引内存。
- **`v3`（标准倒排索引）**：基于 `unordered_map<string, vector<uint32_t>>` 构建倒排表，配合大小为 $k$ 的小顶堆维护 Top-K。
- **`v4_bsearch`（CSR 紧凑倒排 + 排序字符池二分字典）**：将全部特征字符串压入连续字符池，查询时二分定位特征 ID，索引内存降至最低。
- **`v4_fast`（改进主力方案：两遍计数排序 CSR + 紧凑开放寻址哈希字典 + 时间戳数组）**：消除哈希表与离散 `vector` 碎片，使用线性两遍扫描建库与 $O(1)$ 时间戳数组复位计分，实现预处理、查询与内存三项全面突破。
- **`v4_prune`（上界精确剪枝消融版）**：按倒排链长度升序扫描，当未见文档理论最高分 $1 + \text{rem} < \theta_k$ 时切入候选集合二分校验模式，数学上严格无损。

## 2. 环境与编译

- 编译器：支持 C++17 的 `g++`（GCC 9+ / MinGW-w64）
- Python 3.8+（仅用于评测校验、绘图与交互演示，绘图需 `matplotlib`）

```bash
# Windows (MinGW g++)
g++ -O3 -std=c++17 -Wall src/main.cpp -o search_engine.exe -lpsapi

# Linux / macOS
g++ -O3 -std=c++17 -Wall src/main.cpp -o search_engine

```

## 3. 答辩网页

Windows 解压后双击根目录的 `start_demo.cmd`。压缩包已包含支持网页的 64 位 Windows 引擎，安装 Python 3.8+ 即可启动。Linux / macOS 请先按上面命令编译，再从项目根目录运行 `python3 scripts/web_demo.py`。

网页会打开 [本地演示](http://127.0.0.1:8765/)，全程可离线运行。端口被占用时可运行 `python scripts/web_demo.py --port 8766`。按 Ctrl+C 关闭服务。

| 页面 | 答辩操作 |
| --- | --- |
| 怎么算分 | 点击「只查 a」，再点击「再加 b」，看 R02 为什么变成第一名。恢复示例后改 K，观察重复、未知特征和同分排序的处理。 |
| 现场搜索 | 选择课程查询，展开一条结果检查共同特征。点击「加入重复词和未知词」验证排名是否变化。 |
| 速度对比 | 选数据集查看历史实测，点击「重跑 V3 和 V4」与保存的 V1 答案逐行对照。核对后可切换展示前 5 行或前 10 行。 |

「纯查询」不含文件读写、建库或浏览器通信。「总耗时」为预处理加查询。现场复核使用临时文件，结束后自动清理。

## 4. 文件与命令

- `src/` 存放 C++ 算法，`web/` 存放演示页面。网页由 `scripts/web_demo.py` 提供服务。
- `student_data/01_search/` 存放两个课程数据集，`data/sample/` 存放命令行测试样本。
- `results/benchmark_summary.csv` 和 `results/<数据集>_<算法>.tsv` 存放历史评测和输出，`results/figures/` 存放图表。

在项目根目录运行以下命令可以直接复核已保存的结果，无须启动网页。

```powershell
python scripts/verify.py results/large_100k_v1.tsv results/large_100k_v4_fast.tsv
```

重新评测可运行 `python scripts/benchmark.py`。该脚本会更新 `results/` 中的标准评测文件。想保留原答辩数据时，请先备份该目录。
