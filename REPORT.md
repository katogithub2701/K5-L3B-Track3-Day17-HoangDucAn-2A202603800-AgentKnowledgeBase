# Báo cáo Lab Day 17 — Agent Knowledge Base

> Sao chép tệp này thành `REPORT.md` ở gốc repo. Tối đa 4 trang. Mỗi nhận định nên dẫn về một con số hoặc một câu hỏi cụ thể (`q11`, `q14`…).

**Họ tên:** Hoàng Đức An · **MSSV:** 2A202603800 · **Provider / model:** `LLM_PROVIDER=google`, `MODEL_STRONG=gemini-3.5-flash`, `MODEL_FAST=gemini-3.5-flash-lite`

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
|---|---|---|---|
| (dừng ngay bước 1) | | | |
| (phải `follow_links`) | | | |
| q24 hoặc q25 | | | |

Agentic tốn thêm bao nhiêu lời gọi LLM / token so với flat?

## 4. Compiled wiki

- Dòng `CONFLICT:` tìm được (trích nguyên văn) và kết quả kiểm tra trên trang gốc: …
- Chi phí index wiki (`out/index_costs.json`): … lời gọi, … token vào / … token ra.

## 5. Knowledge graph

| Loại node / quan hệ | Số lượng | Lớp |
|---|---|---|
| … | … | … |

- Tỉ lệ triple bị loại: sai ontology …%, sai evidence …%.
- 3 triple hữu ích nhất: …
- 1 triple sai lọt qua bộ lọc, và vì sao lọt: …

## 6. GraphRAG

- q11: trang nào lọt vào subgraph? So với top-6 của flat: …
- Bỏ hub cut-off thì sao (số node, chất lượng câu trả lời): …

## 7. Benchmark

Dán bảng chính từ `out/benchmark.md`:

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|

1. Hệ thống thắng ở từng loại câu, và vì sao (1–2 câu cụ thể làm dẫn chứng): …
2. Recall có giải thích được accuracy không? Trường hợp recall cao mà vẫn sai: …
3. Điểm hoà vốn của wiki / graph (cách tính và kết quả): …
4. Kiểm tra tay 5 câu: đồng ý với judge …/5. Thiên lệch có thể có khi judge cùng model với generator: …

Giới hạn của kết quả (cỡ mẫu, số lần chạy, giá token có thật hay placeholder): …

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn … vì …"*

(3–5 câu, dựa trên số liệu ở mục 7.)
