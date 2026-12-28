# Nén KV cache cho LLM

Khi sinh văn bản, LLM lưu lại Key và Value của mọi token đã đọc, gọi là **KV cache**.
Văn bản càng dài thì cache càng lớn. Dự án này nén cache từ 16-bit xuống 4-bit và 2-bit,
rồi đo xem tiết kiệm được bao nhiêu bộ nhớ và mất bao nhiêu chất lượng.

Các phương pháp được so sánh:

- **KIVI** ([paper](https://arxiv.org/abs/2402.02750))
- **TurboQuant** ([paper](https://arxiv.org/abs/2504.19874))
- **Trừ bias của Key trước khi nén**: thử nghiệm của nhóm, không tốn thêm bộ nhớ cache. Chỉ
  dùng được với model có bias trong Key, như Qwen2.5

Model dùng để so sánh là **Qwen2.5** (Key có bias) và **Qwen3** (Key không có bias).

## Cách làm việc

Viết code và chạy test trên máy cá nhân. Thí nghiệm cần GPU thì chạy trên Kaggle.

## 1. Cài đặt trên máy cá nhân

Cần có [Git](https://git-scm.com) và [uv](https://docs.astral.sh/uv/). Trên Windows, cài uv
bằng PowerShell rồi mở lại cửa sổ PowerShell:

```powershell
winget install astral-sh.uv
```

Tải code và cài thư viện (uv tự cài Python 3.12 nếu máy chưa có):

```bash
git clone https://github.com/HoangTuBangGia/llm-quantization.git
cd llm-quantization
uv sync
```

Kiểm tra mọi thứ hoạt động. Test dùng một model tí hon nên không cần GPU:

```bash
uv run pytest
```

Xem ví dụ một số quá lớn (outlier) làm hỏng việc nén như thế nào:

```bash
uv run python scripts/demo_outlier.py
```

## 2. Chạy thí nghiệm trên Kaggle

1. Đăng nhập [Kaggle](https://www.kaggle.com) và xác minh số điện thoại để dùng được GPU
   và Internet.
2. Tạo notebook mới, chọn **File → Import Notebook** và tải lên file
   `notebooks/kaggle_eval.ipynb`.
3. Ở cột bên phải, chọn **Accelerator: GPU T4 x2** và bật **Internet**.
4. Để `QUICK = True` rồi bấm **Run All** để chạy thử.
5. Nếu ổn, đổi thành `QUICK = False`, rồi bấm **Save Version → Save & Run All**. Kaggle
   chạy ở chế độ nền nên có thể đóng trình duyệt.
6. Khi xong, tải `results.zip` ở mục **Output**, giải nén vào thư mục `results/` rồi commit.

Notebook lấy code từ GitHub, nên nhớ **push code trước khi chạy**. Repo cần để public; nếu
để private thì phải thêm GitHub token qua Kaggle Secrets, không ghi token vào notebook.

## 3. Chạy từng phương pháp

Dùng khi máy có GPU NVIDIA. Các lệnh này mặc định đo model Qwen2.5-0.5B:

```bash
# Bản gốc, chưa nén
uv run python scripts/run_eval.py

# KIVI: Key 4-bit, Value 2-bit
uv run python scripts/run_eval.py --method kivi-orig --bits 4 --value-bits 2

# TurboQuant cho Qwen2.5: trừ bias của Key
uv run python scripts/run_eval.py --method turbo --bits 4 --value-bits 2 --remove-bias

# TurboQuant cho Qwen3: giữ 8 cột Key lớn nhất ở 8-bit
uv run python scripts/run_eval.py --model Qwen/Qwen3-0.6B --method turbo --bits 4 --value-bits 2 --outliers 8

# Xem tất cả lựa chọn
uv run python scripts/run_eval.py --help
```

Kết quả in ra màn hình và lưu vào `results/`:

| Cột | Ý nghĩa | Tốt khi |
|---|---|---|
| `context` | Số token model đọc trước khi chấm điểm | |
| `perplexity` | Model phân vân nhiều hay ít khi đoán từ tiếp theo | Thấp |
| `needle` | Tỉ lệ tìm đúng mã số giấu trong văn bản dài | Cao |
| `cache MiB` | Bộ nhớ KV cache, tính cả dữ liệu phụ dùng để giải nén | Thấp |
| `token/s` | Tốc độ sinh văn bản | Cao |

## Kết quả ban đầu

Qwen2.5-0.5B, context 2048, WikiText-2:

| Phương pháp | Key / Value | Perplexity | Needle | Cache |
|---|---|---|---|---|
| Bản gốc | 16 / 16 bit | 10.72 | 100% | 24.0 MiB |
| KIVI | 4 / 4 bit | 10.79 | 100% | 7.8 MiB |
| KIVI | 4 / 2 bit | 11.58 | 100% | 6.3 MiB |
| KIVI | 2 / 2 bit | 15.93 | 20% | 4.8 MiB |
| KIVI + trừ bias | 2 / 2 bit | 14.37 | 60% | 4.8 MiB |
| TurboQuant + 8 cột ở 8-bit | 4 / 2 bit | 34.05 | 40% | 5.6 MiB |
| **TurboQuant + trừ bias** | 4 / 2 bit | **11.71** | 100% | **5.2 MiB** |
| TurboQuant + trừ bias + 8 cột ở 8-bit | 3 / 2 bit | 12.29 | 100% | 5.0 MiB |

Qwen3-0.6B, context 2048, WikiText-2:

| Phương pháp | Key / Value | Perplexity | Needle | Cache |
|---|---|---|---|---|
| Bản gốc | 16 / 16 bit | 16.36 | 100% | 224.0 MiB |
| KIVI | 4 / 2 bit | 16.63 | 100% | 58.6 MiB |
| KIVI | 2 / 2 bit | 18.95 | 90% | 44.8 MiB |
| **TurboQuant + 8 cột ở 8-bit** | 4 / 2 bit | **16.20** | 100% | **48.8 MiB** |
| TurboQuant + 8 cột ở 8-bit | 3 / 2 bit | 17.02 | 100% | 42.3 MiB |

TurboQuant hỏng nếu dùng trực tiếp, vì gần như toàn bộ độ lớn của Key dồn vào một vài cột.
Ở Qwen2.5, phần này đến từ bias nên trừ đi được. Với Qwen3 thì cần giữ riêng 8 cột lớn nhất
ở 8-bit, theo ý tưởng của [scos-lab](https://github.com/scos-lab/turboquant).

Đây mới là model nhỏ và mỗi ô needle chỉ có 10 lần thử, nên chưa phải kết luận cuối.

## Cấu trúc code

| File | Nội dung |
|---|---|
| `src/kvcache_quant/quant.py` | Nén, giải nén và đóng gói bit |
| `src/kvcache_quant/cache.py` | KV cache nén, KIVI |
| `src/kvcache_quant/turbo.py` | TurboQuant, tách cột outlier |
| `src/kvcache_quant/bias.py` | Trừ bias của Key |
| `src/kvcache_quant/evaluate.py` | Các phép đo |
| `scripts/run_eval.py` | Đo một phương pháp |
| `scripts/run_all.sh` | Đo các phương pháp chính cho một model |
| `notebooks/kaggle_eval.ipynb` | Chạy thí nghiệm trên Kaggle |

## Quy ước chung

- Code, comment và tên hàm viết bằng tiếng Anh.
- Thêm thư viện bằng `uv add <tên>`, không dùng `pip install`, rồi commit cả
  `pyproject.toml` và `uv.lock`.
- Sau mỗi lần `git pull`, chạy lại `uv sync`.
- Chạy `uv run pytest` trước khi push.
