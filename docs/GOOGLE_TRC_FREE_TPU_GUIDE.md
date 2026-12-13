# Google TRC（TPU Research Cloud）免費 32~64 顆 TPU 超級電腦申請與訓練指南

想在 **$0 花費** 下從零訓練十億級（1.2B ~ 3B 參數）端到端波形/潛空間音樂大模型到逼近或超越 Suno 的等級，單靠一張筆電 GPU 算力物理上不夠。**Google TRC（TPU Research Cloud）** 是 Google 官方提供給研究與獨立開發者的免費算力計畫：**不扣信用卡、審核通過直接給 30 天免費 TPU v4 / v5e / v6e 叢集（例如 32 顆 TPU v4 ≈ 8,800 TFLOPS BF16）**。

---

## 申請步驟（3 分鐘完成）

1. 前往官方申請表單：https://sites.research.google/trc/about/ （點擊 **Apply for TRC**）。
2. 填寫你的 Google Cloud Project ID（例如你剛建好的專案 ID）。
3. 申請用途與建議填寫的英文研究說明（可直接複製貼上）：
   > **Project Title**: OmniSonic: Open-Source 100% From-Scratch Multilingual Music & Beat-Synced Sound Effects Generation via Rectified Flow Transformers
   > **Technical Summary**: We are building an open-source, strictly zero-pretrained-weights 44.1kHz stereo music generation architecture (`SnakeAudioVAE` + 1.2B–3B `OmniSonicFlowDiT`) capable of multilingual singing (`zh/en/ja/vocalise`), multi-instrument composition, and frame-accurate Foley/SFX synthesis. We use PyTorch/XLA FSDP across TPU v4-32 / v5e-64 pods to benchmark Proportional-RoPE flow-matching convergence on procedurally mixed open-license datasets (ESC-50, VocalSet, FMA) and publish reproducible checkpoints and code on GitHub (`lijingyan1020227-cell/aisong`).
4. GPU/TPU 類型建議勾選：**`v4-32`（`us-central2-b`）** 與 **`v5litepod-32` / `v5e-64`**。

---

## 拿到免費 TPU 配額後，一鍵開跑訓練

打開瀏覽器 **Google Cloud Shell**，執行本專案已內建的啟動腳本：
```bash
git clone https://github.com/lijingyan1020227-cell/aisong.git
cd aisong
bash scripts/trc_tpu_launch.sh omnisonic-pod us-central2-b v4-32 <你的_GCS_BUCKET>
```
訓練程式 [train_tpu_xla.py](file:///c:/Users/jimmy/Desktop/音樂/omnisonic/train/train_tpu_xla.py) 會自動透過 `torch_xla` XLA FSDP 分片跑起 [ultra_3b_tpu.yaml](file:///c:/Users/jimmy/Desktop/音樂/configs/ultra_3b_tpu.yaml)（3.1B 參數），並將 `flow_dit_ema.safetensors` 權重持續存進你的 GCS Bucket。
