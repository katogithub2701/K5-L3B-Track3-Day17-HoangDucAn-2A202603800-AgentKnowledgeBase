# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Hoàng Đức An · **MSSV:** 2A202603800 · **Provider / model:** `LLM_PROVIDER=openai` (Gemini OpenAI-compatible endpoint), `MODEL_STRONG=gemini-3.5-flash-lite`, `MODEL_FAST=gemini-3.1-flash-lite`

## 0. Đọc repo (mục 0.1)

1. Benchmark công bằng vì cả 6 hệ thống đều đi qua cùng một hàm chat() (cùng model, client, max_tokens), chỉ khác phần ngữ cảnh; cache hit vẫn cộng lại token và latency gốc (sec). Mỗi thread có Usage riêng trong threading.local(), khi chạy song song qua imap(), worker trả Usage cục bộ rồi dùng _lock + _merge() cộng dồn vào bộ đếm Usage của thread cha.
2. Metadata gồm: url, title, section, prev, next, links, symbols (khi đọc lên thêm slug, markdown). prev/next → cạnh NEXT (Part 5); links → tool follow_links (Part 3) và cạnh LINKS_TO (Part 5); symbols → node sym:/obj: và cạnh MENTIONS, MEMBER_OF (Part 5).
3. 6 loại câu hỏi (25 câu): single_hop (13), multi_hop (4), cross_component (3), aggregation (2), unanswerable (2), conflict (1). Dự đoán flat RAG sẽ thua ở loại conflict (cụ thể q11): vì truy hồi top-k chunk một lần dễ chỉ lấy được các đoạn khớp từ khóa trực tiếp ở một trang (như trang PDF Export) mà bỏ sót các trang nêu ý kiến trái ngược.

## 1. Khám phá corpus

| Section | Số trang |
|---|---:|
| `timeline-js` | 24 |
| `timeline-react` | 21 |
| `examples` | 13 |
| `features` | 12 |
| `installing` | 10 |
| `basics` | 8 |
| `best-practices` | 7 |
| `integrations` | 6 |
| `about` | 5 |
| `graph-nexus` | 3 |
| `site` | 1 |

Trang dài nhất / ngắn nhất: `graph-nexus-timeline-js-api` (41.246 ký tự) / `examples-teammessages` (105 ký tự) · Số cặp gần trùng: 16 cặp (`timeline-js` ↔ `timeline-react`, 5-shingle Jaccard ≥ 0.5) · Top symbol: `Chart.load` (12 trang), `Chart.layout` (10), `Chart.foreground` (8), `Chart.expand` / `Chart.merge` / `Chart.options` / `Chart.setProperties` / `Graph.neighbours` (6).

Nhận xét (2–4 câu): Corpus có độ trùng lặp cao giữa hai bộ tài liệu song song `timeline-js` và `timeline-react` (16 cặp gần giống nhau), khiến top-k chunk dễ bị chiếm chỗ bởi các đoạn lặp nội dung. Bên cạnh đó, độ dài trang rất chênh lệch (từ 105 đến 41.246 ký tự) nên cắt chunk cứng dễ làm mất ngữ cảnh heading cha ở các trang API dài. Cuối cùng, nhiều sự thật liên thành phần hoặc mâu thuẫn (như thư viện xuất PDF) nằm rải ở nhiều section khác nhau, khiến truy hồi chunk một lần khó gom đủ ngữ cảnh.

## 2. Chunking, BM25, flat RAG

Thống kê chunk trên toàn corpus (110 trang): `fixed` tạo **499 chunk** (trung vị 1.200 ký tự, tối đa 1.200); `heading` tạo **808 chunk** (trung vị 386 ký tự, tối đa 3.577). Đo trên cả 23 câu hỏi có `gold_pages` trong `data/questions.json`, `heading` đạt mean gold-page recall **0,935** (trúng đủ gold 20/23 câu), nhỉnh hơn `fixed` (**0,920**, trúng đủ 19/23 câu) và thường đưa đúng section chứa đáp án lên rank #1.

| Câu hỏi | Gold page | `fixed` top-6 có gold? | `heading` top-6 có gold? |
|---|---|---|---|
| `q01` (WebGL support) | `graph-nexus-integrations-webgl` | Có (1/1) | Có (1/1) |
| `q04` (open combo arrangement) | `graph-nexus-basics-combos`, `graph-nexus-basics-layout-basics` | Có (2/2) | Có (2/2) |
| `q09` (combos in map mode) | `graph-nexus-basics-combos`, `graph-nexus-basics-map-mode` | Một phần (1/2, `map-mode` #2) | Một phần (1/2, `map-mode` #1) |
| `q10` (3D view + map mode) | `graph-nexus-basics-map-mode`, `graph-nexus-features-3d-view` | Một phần (1/2, `3d-view` #3) | Một phần (1/2, `3d-view` #1) |
| `q11` (PDF export 3rd-party lib) | `graph-nexus-about-security`, `graph-nexus-features-pdf-export`, `graph-nexus-integrations-third-party-libraries` | **Thiếu (2/3, sót `pdf-export`)** | **Đủ (3/3, `pdf-export` #6)** |
| `q18` (deprecation timeline) | `graph-nexus-about-deprecation-process`, `graph-nexus-installing-upgrading` | Một phần (1/2) | Một phần (1/2) |
| `q22` (`chart.getAggregateInfo()`) | `graph-nexus-features-aggregate-links` | Có (1/1) | Có (1/1) |

**Vì sao breadcrumb và tokenizer tách `camelCase` giúp BM25?**
- **Breadcrumb (`Title > H2 > H3`)**: Nhiều tiểu mục ngắn chỉ viết *"None. The PDF writer is built into Nexus..."* mà không lặp lại tên tính năng; gắn breadcrumb giúp mọi chunk đều mang ngữ cảnh chủ đề cha để BM25 khớp được truy vấn (ví dụ ở `q11`, chunk `PDF Export > Introduction` ngắn và chứa từ khóa `PDF Export` nên lọt top-6 nhờ mật độ từ cao và chuẩn hóa độ dài của BM25, trong khi `fixed` cắt thành đoạn 1.200 ký tự bị loãng điểm).
- **Tokenizer tách `camelCase` và tên có dấu chấm (`dotted.names`)**: Truy vấn người dùng thường viết bằng ngôn ngữ tự nhiên (*"WebGL support"*, *"aggregate info"*, *"map mode"*), còn tài liệu API viết dạng định danh (`GraphNexus.webGLSupport`, `chart.getAggregateInfo`, `setMapMode`). Việc giữ đồng thời token gốc (`graphnexus.webglsupport`) và các thành phần tách nhỏ (`graphnexus`, `web`, `gl`, `support`) giúp BM25 khớp chính xác cả khi người dùng gõ đúng tên hàm lẫn khi diễn đạt bằng từ rời.

## 3. Agentic loop

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---:|---|---|
| `q01` (dừng ngay bước 1) | 1 | `answer()` | `sufficient=True` ngay sau `tool_search` ban đầu |
| `q07` (mở rộng ngữ cảnh; trong 25 câu không có câu nào gọi `follow_links`, judge ưu tiên `open_page`/`search`) | 2 | `open_page(graph-nexus-features-graph-centrality)` → `answer()` | `sufficient=True` sau khi đọc đủ cả trang centrality (nhờ đó nâng điểm từ 0,5 ở `flat` lên 1,0) |
| `q24` (unanswerable — commercial pricing) | 4 | `search("...pricing per seat")` (+2) → `search("...pricing")` (+1) → `search("...sales contact...")` (+4) → `search("...pricing plans")` (+0) | Đạt `max_steps=4` và bước 4 không thêm bằng chứng mới (`added=0`, `sufficient=False`), generator từ chối trả lời chính xác |

**Chi phí Agentic so với Flat:** Trung bình trên 25 câu, `agentic` gọi **2,3 lời gọi LLM/câu** (+1,3 lời gọi so với `1,0` của `flat`) và dùng **2.224 token vào / 134 token ra** (~2,1× tổng token của `flat`: 1.051 / 66). Tuy nhiên, chi phí ước tính của `agentic` (**\$0,0025/câu**) lại hơi thấp hơn `flat` (**\$0,0028/câu**) theo bảng giá placeholder vì các bước `judge` chạy trên tầng `fast` (rẻ hơn 20× so với `strong`), còn `tool_search` khởi đầu lấy `k=4` chunk (nhỏ hơn `k=6` của `flat`) nên lượt gọi `strong` cuối cùng ít token hơn ở các câu đơn giản. Đổi lại, độ trễ tăng mạnh từ **4,31s → 58,45s** do nhiều vòng gọi tuần tự và rate-limit/503 từ API.

## 4. Compiled wiki

- **Dòng `CONFLICT:` tìm được** (trích nguyên văn từ `data/wiki/_lint.md`, tổng 21 dòng trên 22 trang chủ đề):
  - `dependencies-security`: *"CONFLICT: PDF chart export requires the PDFKit and optionally SVG-to-PDFKit third-party plugins [graph-nexus-about-security] vs Nexus PDF export requires no external dependencies [graph-nexus-features-pdf-export]."*
  - `export`: *"CONFLICT: Nexus PDF export requires no external dependencies [graph-nexus-features-pdf-export] vs PDF export requires PDFKit [graph-nexus-integrations-third-party-libraries]."*
  - **Kiểm chứng trên 3 trang gốc:** Hoàn toàn chính xác. `graph-nexus-features-pdf-export.md` (mục *Dependencies*) viết *"None. The PDF writer is built into Nexus, so there is nothing extra to install, import or load with a script tag."*; trong khi `graph-nexus-about-security.md` (dòng 27) viết *"Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit as third-party plugins."* và `graph-nexus-integrations-third-party-libraries.md` (dòng 25) viết *"PDF export uses PDFKit and can also use SVG-to-PDFKit."*
- **Chi phí index wiki (`out/index_costs.json`):** **132 lời gọi** (110 `fast` + 22 `strong`, phát hiện 16 trang gần trùng), **186.329 token vào / 45.195 token ra**, thời gian LLM **476,6s**, chi phí ước tính **\$0,3718**.

## 5. Knowledge graph

Tổng cộng **641 node** và **2.371 cạnh** (chi phí build lớp LLM: 110 lời gọi `strong`, 123.925 token vào / 25.918 token ra, 188,3s, **\$0,5070**):

| Loại node / quan hệ | Số lượng | Lớp |
|---|---:|---|
| Node `Symbol` / `Page` / `Section` / `Object` | 266 / 110 / 11 / 11 (tổng 398) | `deterministic` |
| Node `Option` / `Feature` / `Method` / `Library` / `Value` / `Component` / `Event` / `Mode` | 77 / 54 / 33 / 24 / 22 / 19 / 9 / 5 (tổng 243) | `llm` |
| Cạnh `MENTIONS` / `LINKS_TO` / `MEMBER_OF` / `IN_SECTION` / `NEXT` | 434 / 347 / 256 / 110 / 95 (tổng 1.242) | `deterministic` |
| Cạnh `CONFIGURED_BY` / `REQUIRES` / `PART_OF` / `DEFAULT_IS` / `ALTERNATIVE_TO` / `INCOMPATIBLE_WITH` / `REPLACED_BY` / `IGNORES` | 115 / 73 / 72 / 39 / 8 / 7 / 5 / 4 (tổng 323) | `llm` |
| Cạnh `MENTIONED_IN` / `RELATED` | 460 / 346 (tổng 806) | `derived` |

*(Stretch: đã cài đặt `similar_layer()` trong `kb/graph_build.py`; khi chạy thử trên đồ thị tạo thêm **112 cặp / 224 cạnh `SIMILAR_TO`** cùng loại với Jaccard ≥ 0,5, ví dụ `Chart.animateProperties ↔ Combo.open/close/combine/transfer`.)*

- **Tỉ lệ triple bị loại** (trong 331 triple thô trích từ 110 trang): sai ontology **0,0%** (0/331), sai evidence **2,4%** (8/331), giữ lại **323 triple**.
- **3 triple hữu ích nhất:**
  1. `3D View -[INCOMPATIBLE_WITH]-> map mode` [`graph-nexus-features-3d-view`] (*"Map mode is always 2D: `view3d` is ignored while a map is shown."*) — trả lời trực tiếp `q10`.
  2. `bind() -[REPLACED_BY]-> on()` [`graph-nexus-basics-events-basics`] — bắt chính xác API đã thay thế.
  3. `map mode -[IGNORES]-> extents` [`graph-nexus-features-chart-export`] — làm rõ giới hạn khi xuất ảnh ở chế độ bản đồ.
- **1 triple sai lọt qua bộ lọc, và vì sao lọt:** `timeNanoseconds -[REQUIRES]-> Time Zones` [`graph-nexus-timeline-react-time-zones`] với evidence *"If you are using timeNanoseconds, the value will remain the same regardless of the time zone."* Câu gốc nói `timeNanoseconds` **độc lập** với múi giờ, không phải phụ thuộc (`REQUIRES`). Triple lọt qua vì `REQUIRES` hợp lệ theo ontology và `evidence_ok()` chỉ kiểm tra trùng lặp từ vựng (≥ 70% từ xuất hiện trên trang) chứ không kiểm tra đúng chiều ngữ nghĩa của quan hệ.

## 6. GraphRAG

- **`q11` (mâu thuẫn PDF):** Seed gồm `ent:pdf export`, `ent:library`, `ent:export`, `ent:nexus` và 3 trang BM25; với `HUB_DEGREE=40`, subgraph chứa **142 node / 339 cạnh**. Top-6 trang vào ngữ cảnh là `graph-nexus`, `site`, `graph-nexus-features-pdf-export`, `examples`, `graph-nexus-features-chart-export`, `graph-nexus-about-security` (**2/3 trang gold**: có `pdf-export` và `about-security`, thiếu `third-party-libraries` do các trang hub như `graph-nexus`, `site`, `examples` có nhiều cạnh hơn nên chiếm chỗ). So với `flat` top-6 (lấy đủ **3/3 trang gold**), GraphRAG bị loãng ngữ cảnh bởi các trang tổng quan ít liên quan.
- **Bỏ hub cut-off (`HUB_DEGREE = ∞`):** Trên `q11`, subgraph phình từ **142 → 223 node (+57%)** và **339 → 528 cạnh (+56%)**; trung bình trên cả 25 câu tăng gần gấp đôi từ **186,2 node / 487,5 cạnh → 357,3 node / 913,7 cạnh (+92% node)**. Khi bỏ cắt hub, các node bậc cao (`graph-nexus`, `site`, `Chart.load`) kéo theo hàng trăm node nhiễu làm tăng chi phí xếp hạng cạnh mà không cải thiện được danh sách top-6 trang của `q11`.

## 7. Benchmark

Dán bảng chính từ `out/benchmark.md` (25 câu · generator & judge = `gemini-3.5-flash-lite` · giá placeholder USD/1M token: `strong` 2/10, `fast` 0,1/0,5):

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 36% | 0% | 1.48 | 1.0 | 41 / 75 | 0.0008 | 0 |
| flat | 96% | 93% | 4.31 | 1.0 | 1051 / 66 | 0.0028 | 0 |
| agentic | 98% | 92% | 58.45 | 2.3 | 2224 / 134 | 0.0025 | 0 |
| wiki | 66% | 96% | 2.88 | 1.0 | 2275 / 41 | 0.0050 | 0 |
| graph | 64% | 65% | 4.13 | 1.0 | 2598 / 37 | 0.0056 | 0 |
| hybrid | 80% | 98% | 4.35 | 1.0 | 2847 / 47 | 0.0062 | 0 |

1. **Hệ thống thắng ở từng loại câu:**
   - `single_hop` (n=13), `multi_hop` (n=4), `cross_component` (n=3): `flat` và `agentic` cùng đạt **100%** (`hybrid` đạt 100% ở `multi_hop` nhưng tụt xuống 81% ở `single_hop` và 67% ở `cross_component`).
   - `aggregation` (n=2): **`agentic` thắng (100%)** so với `flat` (75%) nhờ ở `q07` agentic gọi `open_page(graph-nexus-features-graph-centrality)` đọc đủ cả 3 độ đo centrality (PageRank, EigenCentrality, Betweenness), trong khi `flat` thiếu đoạn Betweenness.
   - `conflict` (n=1, `q11`): **`wiki` là hệ thống duy nhất đạt 100%** vì bước biên dịch trước đã gom fact từ 3 trang và viết tường minh dòng `CONFLICT:`; cả `flat`, `agentic`, `graph`, `hybrid` đều chỉ đạt 50% vì chọn một phía (nói cần PDFKit) thay vì chỉ ra mâu thuẫn.
   - `unanswerable` (n=2, `q24`, `q25`): Cả 5 hệ thống có retrieval đều đạt **100%**.
2. **Recall có giải thích được accuracy không?** **Không hoàn toàn.** `hybrid` đạt recall cao nhất (**98%**) và `wiki` đạt **96%**, nhưng accuracy chỉ **80%** và **66%** — thấp hơn nhiều so với `flat` (**96%** accuracy dù recall 93%). Trường hợp recall = 100% mà vẫn sai:
   - `hybrid` trên `q03`, `q07`, `q13`, `q14` (đều recall 1,0 nhưng điểm 0,0): `textualize()` chỉ chọn 1 chunk tốt nhất mỗi trang cộng thêm 40 dòng triple làm ngữ cảnh dài (2.847 token) và bỏ lỡ đúng tiểu mục chứa đáp án, khiến generator từ chối *"The documentation does not cover this"*.
   - `wiki` trên `q04`, `q08`, `q09`, `q15`, `q21`, `q22` (recall 1,0 nhưng điểm 0,0): trang wiki đã nén thông tin xuống tối đa 10 fact/trang gốc nên làm rơi mất các chi tiết cụ thể (tên option, hàm trả về của `chart.getAggregateInfo()`, danh sách ngôn ngữ không hỗ trợ).
3. **Điểm hoà vốn của wiki / graph:** Chi phí mỗi câu của `wiki` (\$0,0050/q) và `graph` (\$0,0056/q) đều **đắt hơn** `flat` (\$0,0028/q) do lượng token đầu vào lớn hơn gấp ~2,2–2,5× (2.275 và 2.598 so với 1.051 token). Vì $\Delta\text{cost/q} = \text{cost}_{\text{flat}} - \text{cost}_{\text{wiki/graph}} < 0$, **không tồn tại điểm hoà vốn** về chi phí token: cả chi phí index ban đầu (\$0,3718 cho wiki, \$0,5070 cho graph) lẫn chi phí mỗi lượt hỏi đều cao hơn `flat`.
4. **Kiểm tra tay 5 câu của judge:** Đã đối chiếu trực tiếp `expected`, câu trả lời và điểm/lý do của judge trên 5 ca (`flat/q07` = 0,5; `flat/q11` = 0,5; `wiki/q11` = 1,0; `hybrid/q03` = 0,0; `hybrid/q14` = 0,0) → **đồng ý 5/5 (100%)**. Tuy vậy, dùng cùng model (`gemini-3.5-flash-lite`) làm generator và judge vẫn tiềm ẩn thiên lệch tự ưu tiên văn phong của chính mình (self-preference) và thiên lệch độ dài (verbosity bias; Zheng et al. 2023, Panickssery et al. 2024).
5. **Bootstrap 95% CI (1.000 lần lấy mẫu lại có hoàn lại trên 25 câu):**
   - `agentic − flat`: **+2,0 đ%**, 95% CI `[+0,0, +6,0]` (chứa 0 → chưa đủ bằng chứng thống kê `agentic` hơn `flat`).
   - `flat − hybrid`: **+16,0 đ%**, 95% CI `[+4,0, +30,0]` (có ý nghĩa thống kê).
   - `flat − wiki`: **+30,0 đ%**, 95% CI `[+12,0, +50,0]` (có ý nghĩa thống kê).
   - `flat − graph`: **+32,0 đ%**, 95% CI `[+16,0, +52,0]` (có ý nghĩa thống kê).
   - `hybrid − graph`: **+16,0 đ%**, 95% CI `[+4,0, +32,0]` (có ý nghĩa thống kê).

**Giới hạn của kết quả:** Cỡ mẫu nhỏ (25 câu, nhóm `conflict` chỉ có 1 câu và `aggregation`/`unanswerable` mỗi nhóm 2 câu nên mỗi câu đổi 4 đ% tổng thể); chạy 1 lần duy nhất; judge cùng model với generator; bảng giá trong `.env` là giá placeholder của Anthropic (2/10 và 0,10/0,50 USD/1M token) chứ chưa phải giá thực tế của Gemini Flash Lite; độ trễ wall-time bị ảnh hưởng bởi giới hạn 15 RPM và lỗi 503 tạm thời của Free Tier.

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn **`flat` RAG (dùng `heading_chunks` + BM25 tách `camelCase`), kết hợp chạy kiểm tra `wiki` lint định kỳ cho đội viết tài liệu** vì trên 25 câu hỏi thực nghiệm, `flat` đạt **96% accuracy** với chi phí thấp (**\$0,0028/câu**), không tốn phí index LLM và nhanh hơn `agentic` hơn 13 lần (4,31s so với 58,45s), trong khi chênh lệch +2 đ% của `agentic` chưa có ý nghĩa thống kê (95% CI `[0, +6]` đ%). `graph` (64%) và `wiki` (66%) làm mất chi tiết API khi tóm tắt/trích triple nên thua `flat` đáng kể về accuracy lẫn chi phí (không bao giờ hòa vốn). Tuy nhiên, pipeline `wiki` lại là hệ thống duy nhất phát hiện được mâu thuẫn giữa các trang tài liệu (`q11`: 100% và 21 dòng `CONFLICT` trong `_lint.md`), nên rất đáng chạy offline mỗi đợt release để rà soát lỗi tài liệu thay vì dùng trực tiếp cho QA thời gian thực."*
