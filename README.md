# VoiceStudio-Colab — 全自動 Google Colab 專屬聲音建模與中英雙語配音工具組

[![Open 01 建模工作室 In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/brentbiotech/voice-studio-colab/blob/main/notebooks/01_%E8%81%B2%E9%9F%B3%E5%BB%BA%E6%A8%A1%E5%B7%A5%E4%BD%9C%E5%AE%A4_Colab.ipynb)
[![Open 02 配音工作室 In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/brentbiotech/voice-studio-colab/blob/main/notebooks/02_%E4%B8%AD%E8%8B%B1%E6%89%B9%E6%AC%A1%E9%85%8D%E9%9F%B3%E5%B7%A5%E4%BD%9C%E5%AE%A4_Colab.ipynb)
[![Open Phase 0 Smoke Test In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/brentbiotech/voice-studio-colab/blob/main/notebooks/00_Phase0_%E5%BA%95%E5%BA%A7%E5%86%92%E7%85%99%E6%B8%AC%E8%A9%A6_Colab.ipynb)

> **零本機安裝・免費版 Google Colab T4 GPU 可跑・個人錄音與模型 100% 存於個人 Google Drive**  
> 基於 `GPT-SoVITS v2Pro+` 打造，內建廣播級 `-16 LUFS` 溫和降噪母帶處理、雙模式智慧切片、中文 4 語氣切換、全英文零錄音熱切換、品質守衛自動重抽與 `.srt` 字幕產出。

---

## ⚠️ 使用與聲紋授權聲明（請務必遵守）

1. 本專案僅提供開源自動化工作流與教學工具，**不包含任何個人聲紋權重或錄音語料**。
2. 使用者訓練之所有音檔與模型權重僅儲存於**使用者本人的 Google Drive**，本專案作者無法存取。
3. **嚴禁未經本人明確書面授權**使用他人聲音進行訓練或合成，嚴禁將本工具用於冒充他人、詐騙、偽造證據或任何違法用途；使用者須自行承擔生成內容之全部法律責任。

---

## 架構特色

- **跨平台零安裝**：Windows、Mac（Apple Silicon）、平板瀏覽器皆可直接開啟 Google Colab 使用。
- **免費版 Colab T4（15 GB VRAM）最佳化**：
  - 完整建模（15 分鐘有效錄音）：約 **22～31 分鐘**（支援四階段 Google Drive 斷點續傳）。
  - 配音引擎二次冷啟動（Drive 底模快取）：約 **1.5～2 分鐘**；產出 1 分鐘短影音＋SRT 約 **15～25 秒**。
- **中英文雙語熱切換**：僅需錄製中文語料，即可同時擁有中文 4 段式語氣與自然英文口播能力（原生多語 `s1v3.ckpt` ＋ 個人 SoVITS 聲紋）。

---

## 開發進度（Roadmap）

- [x] **Phase 0**：獨立 Public Repo 骨架、Colab 鎖版安裝器（`bootstrap.py`）、Google Drive 底模快取、跨平台音訊前處理與健檢（`audio_prep.py`）、跨平台雙語批次配音引擎（`batch_tts.py`）與免費版 T4 實測過關。
- [x] **Phase 1**：`02_中英批次配音工作室_Colab.ipynb`（個人模型掃描／一鍵匯入 `model_registry.py` ＋ Colab 原生試聽、單句 `--reroll` 重抽與 WAV+SRT 打包下載 `colab_ui.py`）。
- [x] **Phase 2**：`01_聲音建模工作室_Colab.ipynb`（雙模式自動切片 `dataset_builder.py`、4 風格參考音自動推薦 `ref_selector.py`、依 VRAM 調優與四階段斷點續訓 `trainer.py`）。
- [ ] **Phase 3**：通用 10～15 分鐘黃金錄音腳本、GitHub Pages 免費線上提詞機與素人新手圖文手冊。

---

## 目錄結構

```text
VoiceStudio-Colab/
├── voice_studio/              # 跨平台核心套件（Windows / macOS / Linux Colab 共碼）
│   ├── paths.py               # 環境偵測與標準化 Google Drive 目錄管理
│   ├── bootstrap.py           # Colab GPU 檢查、鎖版安裝、Drive 底模快取、api_v2 啟動器
│   ├── constraints_colab.txt  # 經實測驗證之相容套件鎖版清單
│   ├── audio_prep.py          # 多格式轉檔、錄音健康度體檢、80Hz HPF、-9.5dB 溫和降噪、-16 LUFS
│   └── batch_tts.py           # 跨平台中英雙語批次配音、品質守衛自動重抽、母帶化與 SRT 字幕
├── templates/                 # 中英文預設配音範本與 api_v2 YAML 範本
├── notebooks/                 # Google Colab Notebook
└── tests/                     # 本機自動化單元與整合測試
```
