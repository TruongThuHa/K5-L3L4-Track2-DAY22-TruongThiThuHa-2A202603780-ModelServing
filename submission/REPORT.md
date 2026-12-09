# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Trương Thị Thu Hà (2A202603780) · Máy: MacBook Air 15" Apple M2 (8 nhân), 8 GB RAM, macOS 26.2, không GPU rời · Engine + phiên bản: llama.cpp 1.1.1 (build 12977, commit 1579b0254), cài bằng Homebrew, chạy Metal
Model: Qwen3-1.7B (Q4_K_M và Q8_0; bản gốc BF16 để tính KLD). Đề dùng Qwen3-8B, nhưng máy 8 GB RAM nên chọn tier `8gb` theo README · Ngày đo: 08–09/12/2026

## Khuyến nghị

Trên MacBook Air M2 8 GB này, chúng tôi khuyến nghị **llama.cpp (llama-server) + Qwen3-1.7B-Q4_K_M + `-np 1`**, prompt theo bố cục A (khối cố định ở đầu). Bản Q4_K_M **qua gate** (mean KLD 0,0181; trùng token đầu 90,9 %; 21/30 câu tiếng Việt, tụt 3,33 điểm so với Q8_0, sát ngưỡng 3,4) và decode nhanh hơn Q8_0 16 %. Với `-np 1`, knee dưới SLO là **0,15 req/s** (p95 TTFT 1,72 s, ITL p50 41 ms, goodput 0,142 req/s); thêm slot (`-np 2`, `-np 4`) làm knee tụt xuống 0,1 req/s trên máy 8 GB này.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-1.7B-Q4_K_M (QUA gate) | `results/quant.json` |
| Số slot (-np) | 1 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 0,15 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms | |

## 1 · KV calculator

**Công thức.** Mỗi token, mỗi layer lưu một vector K và một vector V cho mỗi KV head:
bytes/token = số layer × số KV head × head_dim × 2 (K và V) × số byte mỗi phần tử.
Tham số đọc từ `data/configs/*.json` (`num_hidden_layers`, `num_key_value_heads`, `head_dim`).

| Config | Layer | KV head | head_dim | Bytes/token (f16) | MiB ở `-c 4096` |
|---|---|---|---|---|---|
| Qwen3-0.6B | 28 | 8 | 128 | 114688 | 448,0 |
| Qwen3-1.7B | 28 | 8 | 128 | 114688 | 448,0 |
| Qwen3-4B | 36 | 8 | 128 | 147456 | 576,0 |
| Qwen3-8B | 36 | 8 | 128 | 147456 | 576,0 |
| Qwen3-14B | 40 | 8 | 128 | 163840 | 640,0 |

Ví dụ Qwen3-1.7B: 28 × 8 × 128 × 2 × 2 = 114688 byte = 112 KiB mỗi token; nhân 4096 token = 448 MiB. 0.6B và 1.7B có KV/token bằng nhau vì cùng số layer, số KV head và head_dim; hai model khác nhau ở weights (hidden size, FFN), không khác ở KV. Tương tự cho 4B và 8B.

**Đối chiếu với server** (Qwen3-1.7B-Q4_K_M, `-c 4096`, `-np 1`, dòng `llama_kv_cache: size = …` trong log, lấy lần in thứ hai):

| Kiểu KV | Tính | Server báo | Lệch |
|---|---|---|---|
| f16 | 448,00 MiB | 448,0 MiB | +0,00 % |
| q8_0 | 238,00 MiB | 238,0 MiB | +0,00 % |

Hai số khớp hoàn toàn. KV q8_0 không đúng bằng một nửa f16 (224 MiB) vì q8_0 lưu theo khối 32 phần tử: 32 byte giá trị + 2 byte scale = 34 byte cho 32 phần tử, nên 448 × 34/64 = 238 MiB. Đổi `-np` không đổi tổng KV, chỉ chia `-c` cho các slot. Công thức chỉ đúng với attention chuẩn (GQA): model hybrid (Qwen3.5/Qwen4) hoặc MLA (DeepSeek) cho số sai, nên `servekit/kv.py` từ chối thay vì trả số.

## 2 · Thứ tự prompt

**Dự đoán (ghi lúc 22:35 ngày 08/12, trước khi chạy):** A lấy lại gần hết ~3.000 token từ cache, TTFT khoảng 0,1–0,3 s; B có giờ ở đầu nên token đầu đã khác lượt trước, phải prefill lại gần như toàn bộ, chậm hơn A khoảng 10–50 lần; `--cache-reuse 256` không cứu được B vì chỗ khác nằm ngay đầu prompt.

Kết quả (Qwen3-1.7B-Q4_K_M, `-np 1`, 20 lượt mỗi biến thể, `--n-predict 8`):

| Biến thể | TTFT trung vị | prompt_n trung vị | cache_n trung vị |
|---|---|---|---|
| A · reuse 0 | 276 ms | 42 | 2990 |
| B · reuse 0 | 11789 ms | 3018 | 14 |
| B · reuse 256 | 15614 ms | 3018 | 14 |

Kết quả khớp dự đoán. Ở A, 2990 token lấy từ cache, chỉ 42 token (giờ + câu hỏi) phải tính lại. Ở B chỉ 14 token đầu (phần mở đầu của chat template, trước chỗ ghi giờ) còn khớp, nên 3018 token phải prefill lại: B chậm hơn A khoảng 43 lần. Prefill trên máy này khoảng 3018 / 11,8 s ≈ 256 token/s. `--cache-reuse 256` không đổi `cache_n` (vẫn 14): vòng reuse của llama-server chỉ bỏ qua token thừa trong cache, không bỏ qua token mới chen vào prompt, nên một token giờ đã đổi chặn mọi khớp phía sau. B·256 chậm hơn B·0 thêm khoảng 3,8 s trong khi số token tính lại như nhau, nên chênh lệch này là nhiễu (máy không quạt nóng dần), không phải do reuse. Bài học: phần cố định (system, luật, 18 tool) để đầu prompt, phần thay đổi (giờ, câu hỏi) để cuối. Chưa chạy `--trim-demo`.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (ghi trong `submission/gate.json` lúc 22:48:14, trước khi đo lúc 22:52:16): **mean KLD ≤ 0,10 · trùng token đầu ≥ 85 % · tụt điểm tiếng Việt ≤ 3,4 điểm** so với Q8_0. Lý do: trợ lý vận hành trả lời tài xế về giờ, mã đơn, tuyến đường, sai một chi tiết là giao nhầm hoặc trễ, nên chỉ cho bản nén tụt tối đa 1/30 câu; KLD và top-1 theo mức GV dùng cho model nhỏ, vì 1.7B nhạy với lượng tử hoá hơn 8B.

Base logits tự tính từ Qwen3-1.7B-BF16 (`--base-model`, `-c 512`, 8 chunk × 512 token của `kld_text.txt`), vì file GV phát là của 8B. Tốc độ: `llama-bench` pp512 / tg128, lặp 5 lần, mean ± stddev.

| Bản | GiB | tg t/s (decode) | pp t/s (prefill) | Mean KLD | Trùng token đầu | PPL(Q)/PPL(base) | Tiếng Việt | Gate |
|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B-Q4_K_M | 1,03 | 22,4 ± 1,3 | 304 ± 116,6 | 0,0181 | 90,9 % | 1,014 | 21/30 | QUA |
| Qwen3-1.7B-Q8_0 | 1,71 | 19,3 ± 0,1 | 421 ± 49,3 | 0,0012 | 98,1 % | 1,002 | 22/30 | QUA |

Cả hai bản qua gate; Q4_K_M qua sát nút ở cửa 3 (kém Q8_0 đúng 1 câu = 3,33 điểm ≤ 3,4). Quant **tăng tốc decode**: Q4_K_M nhanh hơn 16 % (22,4 so với 19,3 t/s) vì mỗi bước decode phải đọc lại toàn bộ weights, file nhỏ hơn (1,03 so với 1,71 GiB) thì đọc ít byte hơn. Quant **không tăng tốc prefill**: trên máy này Q4_K_M còn chậm hơn (304 so với 421 t/s), vì prefill bị giới hạn bởi phép tính và Q4_K phải giải nén trọng số trước khi nhân ma trận. Độ lệch chuẩn của pp lớn (±116,6 và ±49,3), nên mức chênh prefill chỉ là xu hướng; mức chênh decode thì rõ hơn (stddev ≤ 1,3).

![Quant ladder](../results/quant.svg)

## 4 · Knee

SLO ghi trước khi đo: TTFT p95 ≤ 2 s, ITL ≤ 100 ms. Tải open-loop (Poisson, cùng seed 22 ở mọi mức), 20 request mỗi mức, `--n-predict 32`, prefix chung, warm-up mọi slot, `-c = 4096 × -np`. Bản đo: Qwen3-1.7B-Q4_K_M. Số dưới đây là lần chạy cuối (`results/sweep.json`, `--rates 0.1 0.15 0.2 0.25`).

| Rate (req/s) | -np 1: p95 TTFT / ITL p50 | -np 2: p95 TTFT / ITL p50 | -np 4: p95 TTFT / ITL p50 |
|---|---|---|---|
| 0,10 | 1,34 s / 41 ms | 0,81 s / 47 ms | 0,53 s / 43 ms |
| 0,15 | **1,72 s** / 41 ms | 2,03 s / 54 ms | 15,0 s / 91 ms |
| 0,20 | 2,1 s / 41 ms | 6,31 s / 70 ms | 9,98 s / 52 ms |
| 0,25 | 6,2 s / 52 ms | 6,89 s / 74 ms | 26,48 s / 110 ms (8 lỗi) |
| **Knee** | **0,15** | **0,1** | **0,1** |

Một request chạy một mình: `-np 1` TTFT 0,27 s, cả request 1,60 s; `-np 2` TTFT 0,78 s, cả request 6,08 s; `-np 4` TTFT 0,73 s, cả request 2,50 s.

Trên máy 8 GB này, thêm slot **không dời knee lên mà còn kéo xuống** (0,15 → 0,1 req/s). Ở tải rất nhẹ (0,1 req/s), thêm slot có giúp p95 TTFT (1,34 → 0,81 → 0,53 s) vì request ít phải xếp hàng. Nhưng giá của slot là mỗi bước decode chậm đi: ở 0,15 req/s ITL p50 tăng từ 41 ms (`-np 1`) lên 54 ms (`-np 2`) và 91 ms (`-np 4`); ở 0,25 req/s `-np 4` vượt cả SLO ITL (110 ms) và có 8 request lỗi (quá 30 s). Các bước nhảy p95 lên 6–15 s với `-np 2/4` gần bằng thời gian prefill lại 3k token (≈ 11,8 s ở task 2), cho thấy một số request không dùng được prefix cache (mỗi slot có cache riêng) và máy 8 GB bị áp lực bộ nhớ khi chạy nhiều slot.

Các lần chạy trước được giữ lại: `results/sweep-auto-rates.json` (rate tự chọn 0,319–1,914: `-np 1` và `-np 2` vượt SLO ngay ở mức thấp nhất, `-np 4` knee 0,319 nhưng lỗi ở 0,478), `results/sweep-run2.json` và `results/sweep-run3.json` (rate 0,15–0,4: knee 0,15 cho cả ba `-np`). Knee của `-np 1` ổn định ở 0,15 req/s qua ba lần chạy cuối; knee của `-np 2` và `-np 4` dao động giữa các lần (0,1–0,319), nên không đáng tin để khuyến nghị.

![Knee](../results/sweep.svg)

## Giới hạn

- Model 1.7B thay cho 8B của đề (máy chỉ 8 GB RAM); số ở đây không áp dụng trực tiếp cho 8B.
- Base logits KLD tự tính từ bản BF16 trên chỉ 8 chunk × 512 token; 30 task tiếng Việt là ít: 1 câu = 3,33 điểm, và Q4_K_M qua gate chỉ nhờ cách ngưỡng 0,07 điểm.
- Mỗi mức rate chỉ 20 request nên p95 nhiễu: các lần chạy cho knee `-np 2/4` khác nhau, có điểm "răng cưa" (ví dụ `-np 4` ở 0,20 req/s tốt hơn ở 0,15).
- MacBook Air không quạt nóng dần qua nhiều giờ đo (08/12 22:30 → 09/12 10:00); có thể có app khác chạy nền (VS Code, trình duyệt). Độ lệch chuẩn prefill lớn (±116,6 t/s).
- Sweep chỉ đo bản Q4_K_M; chưa đo Q8_0 (prefill nhanh hơn, có thể giúp khi request trượt cache) và chưa thử KV q8_0 để giảm áp lực bộ nhớ khi thêm slot.
- Chỉ một máy, một engine (llama.cpp); chưa thử cửa 2 (needle ở context dài).

## Ghi chú dùng AI

Dùng Claude để giải thích đề, khái niệm và hướng dẫn chạy lệnh, và hỗ trợ soạn câu chữ báo cáo. Mọi số liệu do tôi đo trên máy của mình bằng các script trong `steps/`, và đã kiểm lại với `results/*.json` bằng `verify.py`.