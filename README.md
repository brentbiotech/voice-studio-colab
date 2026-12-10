# 🎙️ VoiceStudio-Colab — 零安裝・免費 Google Colab 專屬 AI 聲音建模與雙語配音工作室

[![免費線上提詞機](https://img.shields.io/badge/🌐_步驟0：開啟免費線上提詞機-GitHub_Pages-0EA5E9?style=for-the-badge)](https://brentbiotech.github.io/voice-studio-colab/)
[![Open 01 建模工作室 In Colab](https://img.shields.io/badge/🧬_步驟1：開啟_01_聲音建模工作室-Google_Colab-2563EB?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/brentbiotech/voice-studio-colab/blob/main/notebooks/01_%E8%81%B2%E9%9F%B3%E5%BB%BA%E6%A8%A1%E5%B7%A5%E4%BD%9C%E5%AE%A4_Colab.ipynb)
[![Open 02 配音工作室 In Colab](https://img.shields.io/badge/🎧_步驟2：開啟_02_中英批次配音工作室-Google_Colab-16A34A?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/brentbiotech/voice-studio-colab/blob/main/notebooks/02_%E4%B8%AD%E8%8B%B1%E6%89%B9%E6%AC%A1%E9%85%8D%E9%9F%B3%E5%B7%A5%E4%BD%9C%E5%AE%A4_Colab.ipynb)

> **免買高階顯卡・免安裝任何軟體・Windows / Mac / 平板瀏覽器即開即用・你的錄音與模型 100% 留存個人 Google Drive**  
> 基於 `GPT-SoVITS v2Pro+` 打造，完整內建廣播級 `-16 LUFS` 溫和母帶降噪、雙模式智慧切片、4 種情緒語氣切換、**全英文零錄音熱切換**、吞字拖拍品質守衛、單句重抽（`--reroll`）與自動對齊 `.srt` 字幕！

---

## ⚠️ 聲紋合法授權與免責聲明（使用前必讀）

1. 本專案僅提供開源自動化腳本與雲端工作流教學，**不包含任何個人聲紋權重或錄音語料**。
2. 所有錄音素材、訓練權重與成品皆僅存放於**使用者本人的 Google Drive**，本專案作者無法取得或存取。
3. **嚴禁未經本人明確書面授權**使用他人聲音進行訓練或合成，嚴禁將本工具用於冒充他人、詐騙、偽造證據或任何不法用途；使用者須對所產出之音訊負完全法律責任。

---

## 🚀 3 分鐘上手：完全不懂程式也能跑通的 4 個步驟

```text
[步驟 0] 開啟線上提詞機，用手機錄 10~15 分鐘（或直接拿現有 Podcast / 影片）
    │
    ▼ 上傳至個人 Google Drive：MyDrive/VoiceStudio_Colab/01_raw_audio/<你的聲音名>/
[步驟 1] 開啟 01_聲音建模工作室 (Colab T4) → 依序按 Step 1 ~ Step 5（全自動訓練＋挑參考音＋現場試聽）
    │
    ▼ 模型自動永久歸檔至個人 Google Drive：MyDrive/VoiceStudio_Colab/02_models/<你的聲音名>/
[步驟 2] 開啟 02_中英批次配音工作室 (Colab T4) → 貼上中/英文稿 → 幾十秒產出 WAV ＋ SRT 字幕！
    │
    ▼ 不滿意某幾句？輸入句號一鍵「單句重抽」→ 一鍵下載 ZIP 直接丟進剪輯軟體上片！
```

### 步驟 0：準備 10～15 分鐘乾淨人聲素材（二選一）
- **方法 A（品質最穩・免校稿推薦）**：
  1. 用電腦打開 **[免費線上提詞機](https://brentbiotech.github.io/voice-studio-colab/)**（內建 90 句通用台灣口語黃金腳本，涵蓋 4 種語氣、中英夾雜與數字節奏）。
  2. 關閉冷氣與電風扇，用手機內建「語音備忘錄」距離嘴巴 15～20 公分直接開錄；提詞機支援 **3 秒預備倒數**與**全自動定速**（零按鍵雜音），吃螺絲只需停 2 秒重唸即可！
- **方法 B（零錄音門檻）**：
  - 直接拿你現有乾淨無背景音樂的 Podcast、課程錄音或口播影片（支援 `.wav` / `.m4a` / `.mp3` / `.flac` / `.mp4` / `.mov`），建模時選 `SLICE_MODE = "free"` 即可自動切片！

### 步驟 1：免費雲端建立你的專屬聲音模型
1. 點擊上方 **「🧬 開啟 01_聲音建模工作室」**，在 Colab 上方選單確認：**執行階段 → 變更執行階段類型 → `T4 GPU`**。
2. 執行 **Step 1**：填寫英文聲音名稱（例如 `my_voice_v1`），授權掛載 Google Drive，系統會自動建立好資料夾並將底模快取至你的雲端硬碟（約 2.5 GB，僅首次下載）。
3. 將剛錄好的音檔上傳到 Google Drive：`我的雲端硬碟 / VoiceStudio_Colab / 01_raw_audio / my_voice_v1 /`。
4. 依序執行 **Step 2（轉檔體檢降噪）→ Step 3（智慧切片與斷點備份）→ Step 4（自適應硬體微調訓練）→ Step 5（自動挑 4 組參考音＋新模型現場試聽）**。
5. 完成後記得點選 Colab：**「執行階段 → 中斷連線並刪除執行階段」** 歸還免費 GPU 額度！

### 步驟 2：隨時開啟中英文批次配音工作室
1. 點擊上方 **「🎧 開啟 02_中英批次配音工作室」**，確認選用 **`T4 GPU`**。
2. 執行 **Step 1**（有 Drive 快取二次開啟僅約 1.5～2 分鐘）→ **Step 2**（選擇你的聲音與 `zh` 中文 / `en` 全英文 B 組）→ **Step 3**（貼上腳本一鍵配音）→ **Step 4**（全片與逐句試聽、輸入編號一鍵單句重抽、一鍵下載 WAV + SRT 成品包）。
3. 想讓 AI 唸得更像真人？請參考 **[中英文寫稿與發音避坑指南](docs/寫稿與發音避坑指南.md)**！

---

## ⚡ 硬體自適應效能與 Google Drive 空間試算

系統內建三級硬體自動探測（`FREE_LOW_RAM` / `PRO_BALANCED` / `ULTRA_WORKSTATION`），會依你當下分配到的免費 T4、Colab Pro L4 或 A100 自動調整最佳 `batch_size`、`num_workers` 與存檔策略：

| 情境 | 免費版 Colab T4（$0） | Colab Pro L4 | 備註 |
| :--- | :---: | :---: | :--- |
| **建模全程（10~15 分鐘語料）** | 約 15 ～ 25 分鐘 | 約 8 ～ 14 分鐘 | 支援四階段 Drive 斷點續傳 |
| **配音引擎二次啟動** | 約 1.5 ～ 2 分鐘 | 約 1.5 分鐘 | 開一次可連續配 20+ 支片 |
| **產出 1 分鐘短影音＋SRT** | 約 20 ～ 30 秒 | 約 10 ～ 15 秒 | 含 `-16 LUFS` 母帶與品質守衛 |
| **Google Drive 空間佔用** | 約 3.2 GB（含共用底模） | 同左 | 每多建 1 組聲音僅增 ~260 MB |

---

## ❓ 常見問題排解（FAQ）

<details>
<summary><b>Q1：免費版 Colab 建模跑到一半不小心斷線了怎麼辦？</b></summary>
完全不用重頭來！系統在「切片完成」、「四連特徵完成」、「SoVITS 訓練完成」、「GPT 訓練完成」四個節點都會自動備份至你的 Google Drive。重連後只要保持 <code>RESUME_FROM_CHECKPOINT = True</code>，系統會自動跳過已完成階段直接接續！
</details>

<details>
<summary><b>Q2：Step 1 提示找不到 CUDA GPU 怎麼辦？</b></summary>
請先確認上方選單「執行階段 → 變更執行階段類型」是否已選 <code>T4 GPU</code>。若仍無法選用，代表該 Google 帳號今日免費 GPU 配額已用完，隔日恢復或切換另一個 Google 帳號即可。
</details>

<details>
<summary><b>Q3：錄音健檢（Step 2）亮紅燈怎麼辦？</b></summary>
通常是因為房間開了冷氣／電風扇（底噪高於 -35 dB）或嘴巴離麥克風太近爆音。建議關掉電器、在有床墊或窗簾的房間距離嘴巴 15～20 公分重錄，建模音色會瞬間升級一個檔次！
</details>

<details>
<summary><b>Q4：我只錄了中文，真的可以直接配全英文嗎？</b></summary>
可以！在 <code>02_中英批次配音工作室</code> Step 2 將 <code>LANGUAGE</code> 改為 <code>en</code>，系統會自動熱切換為「原生多語 <code>s1v3.ckpt</code> 韻律 ＋ 你個人的 SoVITS 聲紋」，無須重錄任何英文語料即可口播自然英文。
</details>

<details>
<summary><b>Q5：某幾個台灣用詞或破音字唸得怪怪的怎麼改？</b></summary>
不要改你的腳本原文（才能保持 <code>.srt</code> 字幕正確！），只要在 <code>02_配音工作室</code> Step 2 的 <code>CUSTOM_PRONUNCIATION_FIXES</code> 填入 <code>原詞=同音字</code>（例如 <code>重複=重覆, 給付=幾付</code>）即可即時修正。
</details>

---

## 📂 專案目錄結構

```text
VoiceStudio-Colab/
├── README.md                                  # 新手圖文總指南（含一鍵 Colab 與線上提詞機入口）
├── docs/
│   ├── index.html                             # GitHub Pages 免費線上提詞機（純靜態單檔）
│   ├── universal_script_zh_tw.md              # 通用 10~15 分鐘 90 句台灣口語黃金錄音腳本庫
│   └── 寫稿與發音避坑指南.md                   # 中文 4 語氣與全英文 B 組寫稿避坑速查
├── notebooks/
│   ├── 01_聲音建模工作室_Colab.ipynb           # 全自動建模（健檢降噪 → 雙模式切片 → 自適應訓練 → 試聽驗收）
│   ├── 02_中英批次配音工作室_Colab.ipynb       # 雙語批次配音（中英熱切換 → 試聽與單句重抽 → WAV+SRT 下載）
│   └── 00_Phase0_底座冒煙測試_Colab.ipynb      # 開發者環境冒煙測試本
├── voice_studio/                              # 跨平台核心套件（Windows / macOS / Linux Colab 共碼）
├── scripts/build_teleprompter.py              # 提詞機單一真相來源建置器
├── templates/                                 # 中英文預設配音與 api_v2 設定範本
└── tests/                                     # 全套自動化單元與整合測試
```
