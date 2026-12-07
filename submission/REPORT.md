# LAB 21 · Báo cáo (1 trang)

Nhóm: Phoenix (Lê Nguyễn Anh Khôi, Lê Nguyễn Anh Nhân) · Máy: Kaggle GPU T4 x2 (2 × NVIDIA Tesla T4 15GB, CUDA fp16) · Adapter: live do nhóm train (`adapters/n21-lora`)
Đường: LogiX · Model: `Qwen/Qwen3-0.6B`
Repo: `K5-L3B-Track3-Day21-Phoenix-LoRASFT` · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: [điền link HF hoặc Drive] · Công cụ AI đã dùng: Claude Code, Google Antigravity (hỗ trợ đọc mã nguồn, tự động hoá notebook chạy thực nghiệm và đối chiếu số liệu)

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
| trước export (HF) | — | [số] |
| [điền file] | [số] | [số] |

[viết 1–2 câu: export có làm mất gì không? template có nằm trong GGUF không?]

## 5 · Điều chúng tôi chưa chắc
[viết: giới hạn của phép đo: số task, k, một seed, máy khác nhau …]
