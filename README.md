# OmniSonic

100% 從零打造（Zero-Pretrained Weights）的 **44.1kHz 雙聲道多語人聲 + 時間軸音效 + 多樂器** 音樂生成 AI。支援兩種運行模式：
1. **\$0 零花費本機 RTX 5060 + Cloudflare 免費公網 HTTPS（免綁信用卡）**
2. **GitHub Actions CI/CD + GCP（Vertex AI 多卡 FSDP + Cloud Run L4）**

---

## 模式一：\$0 零花費本機 GPU 訓練 + Cloudflare 公網出歌（推薦）

1. **啟動公網 HTTPS API（會自動綁定 `.omnisonic_url`）**：
   ```powershell
   .\start_public_api.ps1
   ```
2. **啟動背景持續訓練（支援自動熱重載進線中 API）**：
   ```powershell
   .\start_training.ps1
   ```
3. **終端機一行指令做歌**：
   ```powershell
   .\song "中日雙語燃系女聲搖滾，前奏雷雨和武士刀拔刀音效，電吉他搭配古箏與大提琴，副歌爆發" -o song.wav
   ```

---

## 架構總覽

- **Stage 1 — `SnakeAudioVAE` (`omnisonic/models/vae.py`)**：44.1kHz Stereo 連續潛空間編解碼器（`Snake1d` + 精確 `hop=2048` 雙射 + MPD/MRD GAN + Mid/Side 多尺度 STFT 損失），完整保留音效瞬態與人聲氣音。
- **Stage 2 — `OmniSonicFlowDiT` (`omnisonic/models/flow_dit.py`, ~1.22B 參數)**：26 層 DiT（QK-RMSNorm + Proportional 1D RoPE + SwiGLU + Bottlenecked AdaLN-Zero）+ 1-Rectified Flow + APG（Adaptive Projected Guidance）。
- **零外部權重多語與事件條件 (`omnisonic/models/conditioners.py`, `omnisonic/conditioners_utils/`)**：
  - 支援 **中文 (`zh`)、英文 (`en`)、日文 (`ja`)、無詞吟唱 (`vocalise`)、純音樂 (`instrumental`) 與混唱 (`mixed`)** 的音素 + UTF-8 Byte 混合編碼器。
  - 支援 **96 種中西日樂器**、**80 種時間軸立體聲定位音效 (SFX/Foley)** 與 **24 種唱腔**。
- **動態分軌混音管線 (`omnisonic/data/mixer_dataset.py`)**：自動採集開源語音/吟唱/樂器/音效庫，在 DataLoader 即時做調性對齊、立體聲擺位、Sidechain 閃避與空間殘響混音。

---

## 從零上雲四步驟（GitHub 部署 -> GCP）

### 1. 在 Google Cloud Shell 初始化 GCP 專案與 OIDC 授權
打開瀏覽器上的 **Google Cloud Shell**，執行一次：
```bash
git clone https://github.com/lijingyan1020227-cell/aisong.git
cd aisong
bash scripts/gcp_bootstrap.sh <GCP_PROJECT_ID> lijingyan1020227-cell/aisong us-central1
```
腳本會自動啟用 API、建立 GCS Bucket、Artifact Registry 與 GitHub OIDC Workload Identity，並印出兩組設定值。

### 2. 設定 GitHub Repo Variables 與 Secrets
進入 GitHub Repository -> **Settings -> Secrets and variables -> Actions**：

- **Variables**:
  - `GCP_PROJECT_ID`
  - `GCP_REGION`（例：`us-central1`）
  - `GCP_BUCKET`
- **Secrets**:
  - `GCP_WORKLOAD_IDENTITY_PROVIDER`
  - `GCP_SERVICE_ACCOUNT`

### 3. Push 上 GitHub 即自動驗證並佈署公網 API + 啟動 8x H100 Spot 訓練
```bash
git init -b main
git add .
git commit -m "feat: OmniSonic-1.2B from-scratch music AI"
git remote add origin https://github.com/lijingyan1020227-cell/aisong.git
git push -u origin main
```
`deploy-gcp-public.yml` 會自動跑 `pytest`、透過 Cloud Build 打包 `Dockerfile.serve`，並將公網 HTTPS API 部署到 **Cloud Run GPU (L4, Scale-to-Zero)**，在 GitHub Actions Summary 直接印出你的公網網址。

### 4. 在 GitHub Actions 啟動從零訓練（Vertex AI 多卡 FSDP）
前往 GitHub Repo -> **Actions -> `Train OmniSonic-1.2B on GCP Vertex AI (Multi-GPU FSDP)` -> Run workflow**：
- `stage`: 選 `all`（自動依序執行開源資料採集 -> 轉 WebDataset 分片 -> Stage 1 VAE 訓練 -> Stage 2 1.2B FSDP FlowDiT 訓練 -> 自動發佈到 `gs://<BUCKET>/production/`）
- `gpu_type`: `NVIDIA_H100_80GB`（或 `NVIDIA_A100_80GB`）
- `gpu_count`: `8`
- `use_spot`: `true`（支援 GCP Spot 搶佔自動斷點續訓）

---

## 本地一行指令出歌（免裝 Python 即可執行）

先把部署出來的公網網址存起來（或每次帶 `-Endpoint`）：
```powershell
"https://omnisonic-api-xxxxx.a.run.app" | Out-File -Encoding utf8 .omnisonic_url
```

之後直接在 Windows 終端機一行指令做歌：
```powershell
.\song "中日雙語燃系女聲搖滾，前奏雷雨和武士刀拔刀音效，電吉他搭配古箏與大提琴，副歌爆發" -o battle.wav
```

進階指定歌詞與精確時間軸音效：
```powershell
.\song "史詩交響女高音吟唱" -Lang vocalise -Inst "string_ensemble,timpani,guzheng" -Sfx "0:00-0:06:rain@pan=-0.4,0:03:thunder,0:12:sword_unsheathe@pan=0.5" -Duration 60 -o epic.wav
```
