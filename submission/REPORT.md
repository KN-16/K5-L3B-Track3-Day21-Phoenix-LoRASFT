# LAB 21 · Báo cáo (1 trang)

Nhóm: Phoenix (Lê Nguyễn Anh Khôi, Lê Nguyễn Anh Nhân) · Máy: Kaggle GPU T4 x2 (2 × NVIDIA Tesla T4 15GB, CUDA fp16) · Adapter: live do nhóm train (`adapters/n21-lora`)
Đường: LogiX · Model: `Qwen/Qwen3-0.6B`
Repo: `K5-L3B-Track3-Day21-Phoenix-LoRASFT` · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: https://drive.google.com/drive/folders/1SB4-Bqb5uqluWA5-GjenAHThItSSbJJ-?usp=sharing (gồm thư mục `n21-lora/` và 3 file `n21-f16.gguf`, `n21-Q8_0.gguf`, `n21-Q4_K_M.gguf`) · Công cụ AI đã dùng: Claude Code, Google Antigravity (hỗ trợ đọc mã nguồn, tự động hoá notebook chạy thực nghiệm và đối chiếu số liệu)

## 1 · Mask audit
Trên dòng kiểm toán mẫu `A-0002` (quyết định `3/4`), ở chế độ `decision`, chỉ đúng `37 / 1,194` token (`3.1%`) thuộc quyết định cuối `<tool_call>{"name": "assign_vehicle", "arguments": {"shipment_id": "LX-0260", "vehicle_id": "XL-89"}}</tool_call><|im_end|>` được tính vào hàm loss; toàn bộ `1,157` token ngữ cảnh đứng trước (system prompt chứa 5 luật + 6 tool schema, yêu cầu người dùng, hai lượt gọi tool trước đó, các khối `<tool_response>` và khối `<think>\n\n</think>\n\n` rỗng của generation prompt) đều bị gán nhãn `-100` để loại khỏi loss. Phần `<tool_response>` bắt buộc phải loại khỏi loss vì đó là dữ liệu quan sát do môi trường SQLite trả về chứ không phải quyết định của model — nếu tính loss lên nó (hoặc dùng mode `everything` với `1,194 / 1,194` token = `100%`) sẽ lãng phí ~`97%` gradient vào ngữ cảnh tĩnh và dạy model tự bịa (hallucinate) kết quả thực thi tool khi suy luận. Đồng thời, do chat template của `Qwen3` chỉ chèn khối `<think>\n\n</think>\n\n` ở lượt assistant cuối (khiến render cả trajectory ở `all-assistant` với `106` token chỉ có `1/4` lượt khớp prefix), việc tách mỗi quyết định thành một dòng riêng với mask theo khoảng ký tự giúp bảo toàn tuyệt đối tính chất prompt lúc inference là prefix của văn bản lúc train (`prompt_alignment_ok = True`).

## 2 · Train
Config: `r=16, α=32, dropout=0.05, target_modules=all-linear (q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj), lr=2e-4 (cosine, warmup 10 steps), epochs=1.0, effective_batch=8 (2-GPU DDP: per_device=2, grad_accum=2, fp16, max_length=1536, seed=21)` · rows: `1040` · thời gian: `6.0` phút (`360.6` giây, `130` bước cập nhật, `10,092,544 / 606,142,464` tham số = `1.67%`).
Phễu dữ liệu LogiX đi từ `1,058` trajectory N19 → lọc `verdict.ok == True` còn `782` → khử trùng SHA-1 còn `727` → lấy riêng Contract A (`tool`) gồm `360` trajectory rồi tách mỗi quyết định một dòng thành `1,040` dòng SFT (`34,400 / 1,118,648` token mang loss = `3.08%`), tách chặt theo `task_id` giữa `360` train task và `60` held-out dev task (`assert_no_leak`: `0` overlap). Train loss giảm nhanh từ `0.6454` (step 5) xuống `0.0112` (step 30) và `0.0046` (step 130, đáy `0.0014` ở step 105), nhưng con số này chỉ đo cross-entropy trên `3.08%` token `<tool_call>` của tập train chứ không đảm bảo chuỗi gọi tool nhiều bước khi thực thi thật trên SQLite ở tập dev thoả mãn đủ 5 quy tắc nghiệp vụ, nên nhóm không dùng train loss để chọn hay kết luận chất lượng adapter.

## 3 · Base vs adapted trên cùng dev task / benchmark item IDs (k = 3)

| | prompt | pass^k | tokens / solved |
|---|---|---|---|
| base (prompt tốt nhất) | `many` (12-shot, `live`) | `0.28` (`0.2833` · 17/60) | `27569` |
| adapted (`adapters/n21-lora`) | `zero` (`live`) | `0.90` (`0.9000` · 54/60) | `3585` |
| regression: contract còn lại (`sql`, cùng prompt `few`) | base → adapted (`live`) | `0.17` → `0.25` (`0.1667` → `0.2500`, `Δ = +0.0833`) | `1744` → `1479` |

Chi tiết toàn bộ 6 lượt đo `live` trên cùng `60` held-out dev `task_id` mỗi contract (`k = 3, T = 0.7`, `format = 1.00` ở mọi lượt `tool`): trên Contract A (`tool`), base tăng dần từ `zero` (`pass^1 = 0.10, pass^3 = 0.07 [0.0667], 4/60 task, 947 prompt tok/call, 17727 tok/solved`) lên `few` 4-shot (`pass^1 = 0.28 [0.2833], pass^3 = 0.27 [0.2667], 16/60 task, 1917 prompt tok/call, 13929 tok/solved`) và đạt đỉnh ở `many` 12-shot (`pass^1 = 0.33 [0.3278], pass^3 = 0.28 [0.2833], 17/60 task, 4087 prompt tok/call, 27569 tok/solved`), trong khi `adapted-tool-zero` đạt `pass^1 = 0.93 [0.9278], pass^3 = 0.90 [0.9000]` (`54/60` task, chỉ `1053` prompt tok/call và `3585` tok/solved).

Kết luận: LoRA SFT thắng áp đảo baseline prompt mạnh nhất của chính `Qwen3-0.6B` (`many` 12-shot) trên Contract A (`tool`), nâng `pass^3` thêm `+61.67` điểm phần trăm (`0.2833 → 0.9000`, gấp `3.18×` số task giải ổn định cả 3 lượt) đồng thời cắt giảm `87.0%` chi phí `tokens / solved` (`27569 → 3585`, nhẹ hơn `7.69×`; và vẫn tiết kiệm `74.3%` so với mức `13929` tok/solved của `base-tool-few`) nhờ khắc phục triệt để các lỗi bỏ bước nghiệp vụ của base (như gán xe không đổi state `32 → 4` lượt, quên gửi thông báo `21 → 0` lượt, tạo thiếu ticket `9 → 3` lượt). Trên Contract B (`sql` — không có trong dữ liệu train), adapter không gây suy thoái mà còn cải thiện nhẹ `pass^3` từ `0.1667` (`10/60`) lên `0.2500` (`15/60`, `Δ = +0.0833`, `pass^1: 0.2889 → 0.3444`) nhờ rèn kỷ luật xuất đúng khuôn dạng một khối ```` ```sql``` ```` (`format` tăng từ `0.6556` với `62` lỗi sai format lên `0.9833`, chỉ còn các lỗi ngữ nghĩa SQL như thiếu `LIMIT` trả về `30 vs 3 dòng`); đổi lại, nhóm phải đầu tư chi phí chuẩn bị phễu dữ liệu có checker kiểm chứng, ~`6.0` phút train GPU và duy trì thêm bộ trọng số adapter (`10.09M` tham số) gắn với quy tắc vận hành hiện hành của LogiX-VN.

## 4 · Export
| file | MB | pass^k |
|---|---|---|
| trước export (HF · cùng 30 task) | — | `0.93` (`0.9333` · 28/30, `pass^1 = 0.9556`, `format = 1.00`) |
| `n21-f16.gguf` | `1198.2` | `0.93` (`0.9333` · 28/30, `pass^1 = 0.9333`, `format = 1.00`, `3062` tok/solved) |
| `n21-Q8_0.gguf` | `639.4` | `0.93` (`0.9333` · 28/30, `pass^1 = 0.9333`, `format = 1.00`, `3062` tok/solved) |
| `n21-Q4_K_M.gguf` | `396.7` | `0.80` (`0.8000` · 24/30, `pass^1 = 0.9222`, `format = 1.00`, `3114` tok/solved) |

Cả 3 file GGUF đều nhúng sẵn bản chat template Jinja riêng trong metadata (`template_in_gguf = true`, `4,168` ký tự) và được `llama-server --jinja` (`llama.cpp b12977`) áp dụng trực tiếp kèm `enable_thinking=false` trên đúng cùng `30` dev `task_id` đầu của Contract A (`same_task_ids = true`, `k = 3, T = 0.7`, nhãn `live`). Quá trình gộp trọng số (`W + (α/r)·B·A`) sang `n21-f16.gguf` và lượng tử hoá 8-bit `n21-Q8_0.gguf` (giảm `46.6%` dung lượng) bảo toàn nguyên vẹn `pass^3 = 0.9333` (`28/30` task) và `format = 1.00`; riêng khi nén sâu xuống 4-bit `n21-Q4_K_M.gguf` (`396.7 MB`, giảm `66.9%` so với `f16`), dù `pass^1` chỉ giảm nhẹ (`0.9556 → 0.9222`), độ ổn định nghiêm ngặt qua cả 3 lượt `pass^3` giảm `-13.33` điểm phần trăm xuống `0.8000` (`24/30` task) do model nhỏ `0.6B` nhạy cảm với nhiễu lượng tử hoá 4-bit ở các quyết định chọn loại xe (`truck` vs `van`) và thứ tự gọi `get_shipment`, vì vậy `n21-Q8_0.gguf` là cấu hình triển khai cân bằng nhất.

## 5 · Điều chúng tôi chưa chắc
Thứ nhất, cỡ mẫu đánh giá còn hữu hạn (`60` dev task mỗi contract ở CP3 và `30` dev task đầu ở CP4), nên mỗi `1` task chênh lệch tương ứng bước nhảy `1.67` điểm phần trăm trên dev (`3.33` điểm phần trăm trên lát cắt export) — chưa đủ hẹp khoảng tin cậy thống kê để khẳng định chắc chắn các khác biệt nhỏ cỡ `1–2` task (như giữa `0.8667` và `0.9000` trong bảng sweep). Thứ hai, chỉ số `pass^3` ở `temperature = 0.7` chịu phương sai lấy mẫu ngẫu nhiên (chỉ `1/3` lượt trượt là cả task tính FAIL), đồng thời mọi lượt train mới thực hiện trên một `seed = 21` duy nhất nên chưa tách biệt được phương sai khởi tạo LoRA và thứ tự minibatch. Thứ ba, phần cứng train/chấm HF trên `Tesla T4` chạy `fp16` (kiến trúc Turing `sm_75 < 8.0` không có `bf16` gốc) còn `llama-server` dùng nhân lượng tử hoá C++/CUDA riêng, và bản thân `LogiX-VN` là môi trường SQLite tổng hợp (synthetic) có cấu trúc sạch nên mức `pass^3 = 0.9000` chưa đảm bảo mô hình `0.6B` giữ nguyên độ bền vững khi gặp câu hỏi thực tế nhiều nhiễu ngoài phân phối hoặc hệ thống hàng chục tool schema chồng chéo.

## 6 · Thí nghiệm mở rộng (Bonus)

### 6.1 · Micro-sweep `rank × learning rate` (đổi từng biến một quanh baseline, `60` dev task/contract, `k = 3, T = 0.7`, `live`)

| Cấu hình (`all-linear`, `α = 32`, `1.0` epoch) | Biến thay đổi | Trainable params | Loss cuối (step 130) | `tool` `pass^1` | `tool` `pass^3` | `tool` tok/solved | `sql` reg `pass^3` (`format`) |
|---|---|---|---|---|---|---|---|
| `r = 4, lr = 2e-4` | `r: 16 → 4` | `2,523,136` (`0.42%`) | `0.0065` | `0.89` (`0.8944`) | `0.87` (`0.8667` · 52/60) | `3624` | `0.08` (`0.0833` · fmt `0.47`) |
| **`r = 16, lr = 2e-4` (Baseline CP2)** | **—** | **`10,092,544` (`1.67%`)** | **`0.0046`** | **`0.93` (`0.9278`)** | **`0.90` (`0.9000` · 54/60)** | **`3585`** | **`0.25` (`0.2500` · fmt `0.98`)** |
| `r = 64, lr = 2e-4` | `r: 16 → 64` | `40,370,176` (`6.34%`) | `0.0058` | `0.98` (`0.9833`) | `0.97` (`0.9667` · 58/60) | `3437` | `0.20` (`0.2000` · fmt `0.78`) |
| `r = 16, lr = 5e-5` | `lr: 2e-4 → 5e-5` | `10,092,544` (`1.67%`) | `0.0052` | `0.90` (`0.9000`) | `0.87` (`0.8667` · 52/60) | `3817` | `0.05` (`0.0500` · fmt `0.52`) |
| `r = 16, lr = 5e-4` | `lr: 2e-4 → 5e-4` | `10,092,544` (`1.67%`) | `0.0059` | `0.89` (`0.8889`) | `0.87` (`0.8667` · 52/60) | `3847` | `0.23` (`0.2333` · fmt `1.00`) |

Nhận xét: Cả 5 lượt train đều hội tụ về `loss` cuối gần như trùng nhau (`0.0046 – 0.0065`), nhưng `tool pass^3` trên tập dev chênh tới `10.0` điểm phần trăm (`0.8667 → 0.9667`) — tiếp tục củng cố nguyên tắc không chọn adapter theo train loss. Theo trục `lr`, mức `2e-4` cân bằng tốt nhất (`5e-5` hội tụ chậm trong 130 bước sinh ra `6` lượt thiếu câu trả lời chốt; `5e-4` cập nhật quá gắt làm tăng lỗi báo "đã gán" dù state chưa đổi). Theo trục `r`, ngay cả `r = 4` (`2.52M` tham số) đã đạt `0.8667`, còn nâng lên `r = 64` (`40.37M` tham số) đẩy `tool pass^3` đạt đỉnh `0.9667` (`58/60` task, chỉ còn `3/180` lượt lỗi, `3437` tok/solved) đổi lại kích thước adapter gấp 4× và điểm SQL thấp hơn nhẹ so với `r = 16` (`0.2000` vs `0.2500`).

### 6.2 · So sánh `--target q_proj,v_proj` với `all-linear` ở quy mô tham số tương đương (~`10.0M` tham số, `60` dev task, `k = 3`)

| Cấu hình (`lr = 2e-4, 1.0` epoch, `α/r = 2.0`) | Target modules | Trainable params | `tool` `pass^1` | `tool` `pass^3` | `tool` tok/solved | `sql` reg `pass^3` (`format`) |
|---|---|---|---|---|---|---|
| `r = 16, α = 32` (Baseline CP2) | `all-linear` (Attention + MLP, 7 lớp) | `10,092,544` (`1.67%`) | `0.93` (`0.9278`) | `0.90` (`0.9000` · 54/60) | `3585` | `0.25` (`0.2500` · fmt `0.98`) |
| `r = 70, α = 140` (Đẳng tham số, lệch `0.57%`) | `q_proj,v_proj` (chỉ Attention, 2 lớp) | `10,035,200` (`1.66%`) | `0.91` (`0.9056`) | `0.87` (`0.8667` · 52/60) | `3684` | `0.22` (`0.2167` · fmt `0.97`) |

Nhận xét: Ở cùng ngân sách ~`10.0M` tham số và cùng hệ số tỉ lệ `α/r = 2.0`, `all-linear` (`r = 16`) vượt `q_proj,v_proj` (`r = 70`) trên cả `tool pass^3` (`0.9000` vs `0.8667`, giảm lỗi không đổi trạng thái xe từ `13` xuống `4` lượt) lẫn `sql` regression (`0.2500` vs `0.2167`). Kết quả này khớp trực tiếp với phát hiện của *LoRA Without Regret*: phân bổ rank vừa phải phủ khắp cả các tầng MLP (`gate_proj, up_proj, down_proj`) giúp mô hình hấp thụ luật nghiệp vụ và ràng buộc đối số JSON hiệu quả hơn việc dồn rank rất cao vào riêng hai phép chiếu truy vấn/giá trị của Attention.

### 6.3 · Export Round-Trip với `--no-template-kwargs` (không gửi `enable_thinking=false`, cùng `30` dev task, `k = 3`)

| File GGUF (`llama-server --jinja`) | Có `enable_thinking=false` (`pass^1` / `pass^3` / `format` / tok/solved) | `--no-template-kwargs` (`pass^1` / `pass^3` / `format` / tok/solved) | Độ sụt giảm `pass^3` |
|---|---|---|---|
| `n21-f16.gguf` (`1198.2 MB`) | `0.9333` / `0.9333` (28/30) / `1.0000` / `3062` | `0.3889` / `0.2667` (8/30) / `0.8947` / `4759` | `-0.6666` (`-66.7` đpt) |
| `n21-Q4_K_M.gguf` (`396.7 MB`) | `0.9222` / `0.8000` (24/30) / `1.0000` / `3114` | `0.3889` / `0.3000` (9/30) / `0.9329` / `5110` | `-0.5000` (`-50.0` đpt) |

Giải thích: Lúc huấn luyện ở CP2, mọi dòng SFT đều được render với `enable_thinking=False` nên mô hình học phát `<tool_call>` ngay sau khối rỗng `<|im_start|>assistant\n<think>\n\n</think>\n\n`. Khi bật `--no-template-kwargs`, Jinja template nhúng trong GGUF của `Qwen3` mặc định kích hoạt chế độ suy nghĩ (`enable_thinking=true`, chỉ mở `<think>\n`, làm prompt ngắn đi từ `1026` xuống `960` token/call) khiến mô hình tự sinh chuỗi lập luận dài bên trong `<think>…</think>` và đụng trần `max_new_tokens = 256` trước khi kịp đóng `</think>` để hoàn thành vòng gọi tool và câu trả lời cuối (gây ra `48` lượt lỗi `"không có câu trả lời cuối"` ở `f16` và `36` lượt ở `Q4_K_M`, đồng thời đẩy chi phí token vọt lên `4759 – 5110` tok/solved). Thí nghiệm chứng minh rằng cấu hình render chat template lúc serve phải khớp tuyệt đối với hợp đồng tiền tố lúc train.
