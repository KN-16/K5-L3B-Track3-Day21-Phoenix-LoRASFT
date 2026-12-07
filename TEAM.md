# LAB 21 · Nhóm

Tên nhóm: Phoenix · Lớp: L3B · Repo: K5-L3B-Track3-Day21-Phoenix-LoRASFT

| STT | Họ và tên | MSSV | Vai trò | Đã nộp link LMS |
|---|---|---|---|---|
| 1 | Lê Nguyễn Anh Khôi (trưởng nhóm) | 2A202603755 | Trưởng nhóm · Phụ trách CP1, CP2, CP3 & REPORT §1–§3 | có |
| 2 | Lê Nguyễn Anh Nhân | 2A202603838 | Thành viên · Phụ trách CP4, Bonus & REPORT §4–§6 | có |

# Cá nhân

## LeNguyenAnhKhoi-2A202603755

- Checkpoint đã làm: CP1 / CP2 / CP3
- Đã làm gì: Thực hiện kiểm toán loss mask ở CP1 trên mẫu `A-0002` (`37 / 1,194` token = `3.1%` mang loss ở chế độ `decision`, loại hoàn toàn `<tool_response>` và xác nhận `prompt_alignment_ok = True`), kèm nhận xét kỹ thuật trong `submission/mask_audit.md`. Kiểm tra phễu dữ liệu LogiX ở CP2 (`1,058 → 782 PASS → 727 dedupe → 1,040` dòng SFT tách chặt theo `task_id` giữa `360` train và `60` dev không rò rỉ) và huấn luyện adapter LoRA `adapters/n21-lora` (`r=16, α=32, all-linear`, `10,092,544` tham số = `1.67%`, `lr=2e-4`, `1.0` epoch, `effective_batch=8`) trên `Kaggle GPU T4 x2` trong `6.0` phút (`360.6` giây). Thiết lập phép đo đối chứng công bằng ở CP3 trên `60` held-out dev task (`k = 3, T = 0.7`, nhãn `live`) giữa `Qwen/Qwen3-0.6B` base (`zero`, `few`, `many`) với model gắn LoRA (`pass^3` tăng từ `0.2833` lên `0.9000`, giảm `87.0%` `tokens_per_solved`), đo regression trên `60` dev task Contract B (`sql`: `0.1667 → 0.2500`, `Δ = +0.0833`) và biên soạn Header cùng các mục `§1–§3` của `submission/REPORT.md`.
- Đóng góp: 50%

## LeNguyenAnhNhan-2A202603838

- Checkpoint đã làm: CP4 / Bonus
- Đã làm gì: Thực hiện quy trình gộp trọng số LoRA (`W + (α/r)·B·A`), chuyển đổi sang `n21-f16.gguf` (`1,198.2 MB`), lượng tử hoá `n21-Q8_0.gguf` (`639.4 MB`) và `n21-Q4_K_M.gguf` (`396.7 MB`) bằng `llama.cpp b12977`, xác nhận chat template Jinja nhúng trong GGUF (`template_in_gguf = True`) và chấm lại round-trip qua `llama-server --jinja` trên cùng `30` dev task ở CP4 (`f16` và `Q8_0` giữ nguyên `pass^3 = 0.9333`, `Q4_K_M` đạt `0.8000`). Triển khai trọn bộ 3 thí nghiệm mở rộng (Bonus): micro-sweep đổi từng biến `rank × learning rate` (`r ∈ {4, 16, 64}`, `lr ∈ {5e-5, 2e-4, 5e-4}`, đạt đỉnh `pass^3 = 0.9667` tại `r = 64`), đối sánh đẳng tham số ~`10.0M` giữa `--target q_proj,v_proj` (`r = 70, α = 140`, `pass^3 = 0.8667`) với `all-linear` (`r = 16, α = 32`, `pass^3 = 0.9000`), và thực nghiệm `--no-template-kwargs` giải thích hiện tượng lệch tiền tố `<think>` làm `pass^3` giảm xuống `0.2667 – 0.3000`. Lưu trữ trọn bộ adapter + 3 file GGUF lên thư mục Google Drive công khai, hoàn thiện các mục `§4–§6` của `submission/REPORT.md` và kiểm định tổng thể toàn bộ bài nộp qua `verify.py` (`0 FAIL`).
- Đóng góp: 50%
