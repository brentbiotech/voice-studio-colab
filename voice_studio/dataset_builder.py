"""
VoiceStudio-Colab 雙模式智慧切片與台灣繁體 ASR 引擎（承襲 brent_voice_v3 核心演算法）
====================================================================================
支援兩種模式，全面相容不同使用者之錄音素材：
- 模式 A（`mode="script"`，提詞腳本精準對齊）：
  使用 48 kHz 雙閾值 RMS 聲學能量 VAD 找出真實發聲島，透過 Faster-Whisper 詞級時間戳映射
  通用／自訂提詞腳本，自動剔除吃螺絲重錄前段並直接採用腳本正確繁體文字（省 90% 校稿）。
- 模式 B（`mode="free"`，任意自由錄音／Podcast 模式）：
  不需任何對照腳本！結合聲學能量 VAD ＋ Faster-Whisper Large-v3 詞級完整句尾（。！？）切分，
  自動濾除太短（<2.2s）、太長（>11.5s）、卡詞長停頓（>0.85s）與異常語速幻覺段。

輸出：
- `sliced_wavs/*.wav`（48 kHz / 24-bit Mono，前後保留自然氣口 ＋ 15ms 淡入淡出）
- `dataset.list`（標準 GPT-SoVITS 清單：`<wav_path>|<voice_name>|ZH|<text>`）
- `slices_meta.json`（每條切片之聲學指標，供 `ref_selector.py` 自動推薦黃金參考音）
- `checkpoints/phase_slices_checkpoint.zip`（可選同步回 Google Drive 實現免費版斷點續傳）
"""

from __future__ import annotations

import difflib
import json
import re
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from voice_studio.audio_prep import measure_floor_db, read_wav_float, write_wav_24bit_mono

# 通用台灣繁體用語還原表（修補 OpenCC s2twp 過度轉換與 Whisper 常見台灣口語同音字）
GENERAL_TW_FIXES: List[Tuple[str, str]] = [
    ("指令碼", "腳本"),
    ("視訊記憶體", "顯存"),
    ("視訊", "影片"),
    ("視頻", "影片"),
    ("公裡", "公里"),
    ("中臺", "中台"),
    ("後臺", "後台"),
    ("一臺", "一台"),
    ("臺灣", "台灣"),
    ("賬戶", "帳戶"),
    ("沒關系", "沒關係"),
    ("十分鍾", "十分鐘"),
    ("五分鍾", "五分鐘"),
    ("兩周", "兩週"),
    ("按贊", "按讚"),
    ("輕松", "輕鬆"),
    ("軟体", "軟體"),
    ("硬体", "硬體"),
    ("網络", "網路"),
    ("麥克風", "麥克風"),
    ("環境抵造", "環境底噪"),
    ("環境抵照", "環境底噪"),
    ("很友善", "很友善"),
    ("很有善", "很友善"),
    ("採坑", "踩坑"),
    ("重採雷", "重踩雷"),
    ("GoogleColab", "Google Colab"),
    ("GoogleDrive", "Google Drive"),
    ("Chat GPT", "ChatGPT"),
]

SENTENCE_END_CHARS = set("。！？!?")
CLAUSE_PUNCT_CHARS = set("，,、；;：:")


@dataclass
class SliceRecord:
    slice_id: str
    wav_filename: str
    wav_path: str
    source_file: str
    start_sec: float
    end_sec: float
    duration_sec: float
    text: str
    floor_db: float
    rms_db: float
    chars_per_sec: float
    max_internal_silence_sec: float
    match_score: float = 1.0
    ref_tag: Optional[str] = None


# ==================== 台灣繁體文字標準化 ====================


def _make_opencc_converter():
    try:
        from opencc import OpenCC  # type: ignore

        return OpenCC("s2twp")
    except Exception:
        return None


def to_tw_traditional(text: str, converter=None) -> str:
    """將辨識結果轉為自然台灣繁體中文並修正 OpenCC 過度轉換與中英間距。"""
    t = text.strip()
    if not t:
        return ""
    if converter is not None:
        t = converter.convert(t)
    for src, dst in GENERAL_TW_FIXES:
        t = t.replace(src, dst)
    # 清理全形／半形雜訊空白與常見口播多餘符號
    t = re.sub(r"[「」『』\"\"()（）\[\]【】]", "", t)
    t = re.sub(r"([\u4e00-\u9fff])([A-Za-z0-9])", r"\1 \2", t)
    t = re.sub(r"([A-Za-z0-9])([\u4e00-\u9fff])", r"\1 \2", t)
    t = re.sub(r"\s+", " ", t).strip()
    # 確保不以逗號結尾
    if t and t[-1] in CLAUSE_PUNCT_CHARS:
        t = t[:-1] + "。"
    elif t and t[-1] not in SENTENCE_END_CHARS:
        t += "。"
    return t


def normalize_for_match(text: str) -> str:
    """移除標點空白並轉小寫，供腳本相似度對齊使用。"""
    return re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", text).lower()


def text_similarity(a: str, b: str) -> float:
    na, nb = normalize_for_match(a), normalize_for_match(b)
    if not na or not nb:
        return 0.0
    return difflib.SequenceMatcher(None, na, nb).ratio()


def count_effective_chars(text: str) -> int:
    cjk = len(re.findall(r"[\u4e00-\u9fff0-9]", text))
    eng = len(re.findall(r"[A-Za-z]+", text))
    return cjk + eng


# ==================== 提詞腳本解析器（支援 .md 與 .txt） ====================


def parse_reference_script(script_path: Path) -> List[Dict[str, Any]]:
    """
    解析通用／自訂提詞腳本（.md 或 .txt），擷取所有訓練句子與可選 `★ 參考音：語氣名` 標記。
    支援格式：
      - Markdown 編號行：`01. 句子內容 `★ 參考音：輕鬆聊天``
      - 純文字逐行稿（自動忽略 `#` 開頭與空白行）
    """
    lines = Path(script_path).read_text(encoding="utf-8").splitlines()
    sents: List[Dict[str, Any]] = []
    idx = 0
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith(">") or line.startswith("---") or line.startswith("|"):
            continue
        m_num = re.match(r"^(?:\d{1,3})[.)、]\s+(.+)$", line)
        body = m_num.group(1).strip() if m_num else line
        # 略過 Markdown 純清單說明行（如 `- **說明**...`）
        if body.startswith("- ") or body.startswith("* "):
            continue
        ref_tag = None
        m_ref = re.search(r"`?★\s*參考音\s*[:：]\s*([^`\n]+)`?", body)
        if m_ref:
            ref_tag = m_ref.group(1).strip()
            body = re.sub(r"\s*`?★\s*參考音\s*[:：]\s*[^`\n]+`?\s*", "", body).strip()
        if count_effective_chars(body) >= 5:
            idx += 1
            sents.append({"idx": idx, "text": body, "ref_tag": ref_tag})
    return sents


# ==================== 48 kHz 雙閾值 RMS 聲學能量 VAD ====================


def detect_speech_islands(
    audio: np.ndarray,
    sr: int,
    min_silence_sec: float = 0.42,
    min_island_sec: float = 0.35,
) -> List[Tuple[float, float]]:
    """
    在已清理正規化波形上以雙閾值 Hysteresis RMS 偵測真實發聲島 [(t_start, t_end), ...]，
    保留句首輕子音與句尾輕聲，只在 >= min_silence_sec 句間靜默處分島。
    """
    hop = max(1, int(round(0.010 * sr)))
    win = max(1, int(round(0.025 * sr)))
    if len(audio) < win:
        return []
    n_frames = (len(audio) - win) // hop + 1
    sq = audio * audio
    cs = np.concatenate([[0.0], np.cumsum(sq)])
    starts = np.arange(n_frames) * hop
    rms = np.sqrt((cs[starts + win] - cs[starts]) / win + 1e-18)
    db = 20.0 * np.log10(rms)

    valid_db = db[db > -85.0]
    noise_p10 = float(np.percentile(valid_db, 10)) if len(valid_db) > 10 else -60.0
    high_th = min(-33.0, max(-44.0, noise_p10 + 16.0))
    low_th = min(-40.0, max(-50.0, noise_p10 + 10.0))

    active_high = db > high_th
    active_low = db > low_th

    active = active_high.copy()
    for i in range(1, n_frames):
        if active_low[i] and active[i - 1]:
            active[i] = True
    for i in range(n_frames - 2, -1, -1):
        if active_low[i] and active[i + 1]:
            active[i] = True

    min_sil_frames = int(round(min_silence_sec / 0.010))
    idx_on = np.where(active)[0]
    if len(idx_on) == 0:
        return []

    islands: List[Tuple[float, float]] = []
    cur_s = int(idx_on[0])
    cur_e = int(idx_on[0])
    total_dur = len(audio) / float(sr)
    for idx in idx_on[1:]:
        iv = int(idx)
        if iv - cur_e <= min_sil_frames:
            cur_e = iv
        else:
            t0 = cur_s * 0.010
            t1 = min(total_dur, cur_e * 0.010 + 0.025)
            if t1 - t0 >= min_island_sec:
                islands.append((t0, t1))
            cur_s = iv
            cur_e = iv
    t0 = cur_s * 0.010
    t1 = min(total_dur, cur_e * 0.010 + 0.025)
    if t1 - t0 >= min_island_sec:
        islands.append((t0, t1))
    return islands


def max_internal_silence_in_span(audio: np.ndarray, sr: int, t0: float, t1: float) -> float:
    """量測單一片段內部最長靜默秒數（偵測不自然卡頓）。"""
    seg = audio[int(round(t0 * sr)) : int(round(t1 * sr))]
    hop = max(1, int(round(0.010 * sr)))
    nf = len(seg) // hop
    if nf <= 20:
        return 0.0
    frames = seg[: nf * hop].reshape(nf, hop)
    db = 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1)) + 1e-18)
    mid_db = db[8:-8]
    th = max(-48.0, float(np.percentile(mid_db, 85)) - 22.0)
    is_sil = mid_db < th
    best = cur = 0
    for v in is_sil:
        if v:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best * 0.010


def _words_in_span(words: List[Dict[str, Any]], t0: float, t1: float) -> List[Dict[str, Any]]:
    out = []
    for w in words:
        mid = 0.5 * (float(w["start"]) + float(w["end"]))
        if (t0 - 0.08) <= mid <= (t1 + 0.08):
            out.append(w)
    return out


# ==================== 雙模式切分核心邏輯（純函數可離線單元測試） ====================


def slice_free_mode_from_words(
    audio: np.ndarray,
    sr: int,
    words: List[Dict[str, Any]],
    converter=None,
    min_dur: float = 2.2,
    max_dur: float = 11.5,
    max_internal_gap: float = 0.85,
) -> List[Tuple[float, float, str, float, Optional[str]]]:
    """
    模式 B（自由錄音／Podcast 模式）：
    以詞級時間戳優先於完整句尾（。！？）切分，並與真實聲學邊界對齊，自動濾除瑕疵段。
    回傳：[(t0, t1, tw_text, match_score=1.0, ref_tag=None), ...]
    """
    if not words:
        return []

    total_dur = len(audio) / float(sr)
    # 1. 將詞串依「完整句尾標點」或「詞間停頓 >= 0.65s」聚合成候選完整句
    groups: List[List[Dict[str, Any]]] = []
    buf: List[Dict[str, Any]] = []
    for i, w in enumerate(words):
        buf.append(w)
        wtxt = str(w.get("word", "")).strip()
        next_gap = (
            float(words[i + 1]["start"]) - float(w["end"])
            if i + 1 < len(words)
            else 99.0
        )
        cur_dur = float(buf[-1]["end"]) - float(buf[0]["start"])
        ends_sent = bool(wtxt) and (wtxt[-1] in SENTENCE_END_CHARS)
        ends_clause_long = bool(wtxt) and (wtxt[-1] in CLAUSE_PUNCT_CHARS) and cur_dur >= 7.5 and next_gap >= 0.30
        if ends_sent or next_gap >= 0.65 or ends_clause_long or cur_dur >= max_dur:
            groups.append(buf)
            buf = []
    if buf:
        groups.append(buf)

    # 2. 若相鄰極短句（< 2.2s）且間隔小於 0.45s、合併後 <= 9.5s，自動合併成自然雙句
    merged: List[List[Dict[str, Any]]] = []
    for g in groups:
        if not merged:
            merged.append(g)
            continue
        prev = merged[-1]
        prev_dur = float(prev[-1]["end"]) - float(prev[0]["start"])
        gap = float(g[0]["start"]) - float(prev[-1]["end"])
        comb_dur = float(g[-1]["end"]) - float(prev[0]["start"])
        if prev_dur < min_dur and gap <= 0.45 and comb_dur <= 9.5:
            merged[-1] = prev + g
        else:
            merged.append(g)

    # 3. 嚴格品質濾波（時長、有效字數、語速、句內停頓）
    results: List[Tuple[float, float, str, float, Optional[str]]] = []
    for g in merged:
        t0 = max(0.0, float(g[0]["start"]) - 0.16)
        t1 = min(total_dur, float(g[-1]["end"]) + 0.22)
        dur = t1 - t0
        if dur < min_dur or dur > max_dur:
            continue
        raw_text = "".join(str(w.get("word", "")) for w in g).strip()
        tw_text = to_tw_traditional(raw_text, converter=converter)
        n_chars = count_effective_chars(tw_text)
        if n_chars < 6:
            continue
        cps = n_chars / max(dur, 0.1)
        if cps < 1.8 or cps > 8.5:
            continue
        gap_in = max_internal_silence_in_span(audio, sr, t0, t1)
        if gap_in > max_internal_gap:
            continue
        results.append((t0, t1, tw_text, 1.0, None))
    return results


def slice_script_aligned_mode(
    audio: np.ndarray,
    sr: int,
    words: List[Dict[str, Any]],
    ref_sents: List[Dict[str, Any]],
    converter=None,
    min_similarity: float = 0.52,
    min_dur: float = 1.8,
    max_dur: float = 12.0,
) -> List[Tuple[float, float, str, float, Optional[str]]]:
    """
    模式 A（提詞腳本精準對齊模式）：
    先在 48 kHz 波形找出真實發聲島，再將 1~3 相鄰島組合對齊至標準腳本，
    同一句重錄吃螺絲時自動保留最後最流暢的一次，並直接輸出腳本正確文字！
    """
    islands = detect_speech_islands(audio, sr, min_silence_sec=0.42, min_island_sec=0.35)
    islands = [(t0, t1) for (t0, t1) in islands if _words_in_span(words, t0, t1)]
    if not islands or not ref_sents:
        return []

    total_dur = len(audio) / float(sr)
    n_isl = len(islands)
    matched_by_idx: Dict[int, Tuple[float, float, str, float, Optional[str]]] = {}

    i = 0
    while i < n_isl:
        best_choice = None
        best_score = -1.0
        for span_k in (1, 2, 3):
            if i + span_k > n_isl:
                break
            # 若相鄰兩島間隔 > 0.85s（明顯為重錄停頓或下一句），禁止跨大停頓硬合併
            if span_k >= 2 and (islands[i + span_k - 1][0] - islands[i + span_k - 2][1]) > 0.85:
                break
            t0 = islands[i][0]
            t1 = islands[i + span_k - 1][1]
            if (t1 - t0) > max_dur:
                break
            span_words = _words_in_span(words, t0, t1)
            raw_asr = "".join(str(w.get("word", "")) for w in span_words).strip()
            tw_asr = to_tw_traditional(raw_asr, converter=converter)
            for s in ref_sents:
                sim = text_similarity(tw_asr, s["text"])
                if sim > best_score:
                    best_score = sim
                    best_choice = (span_k, t0, t1, s, sim)

        if best_choice is not None and best_score >= min_similarity:
            span_k, t0, t1, s, sim = best_choice
            s0 = max(0.0, t0 - 0.18)
            s1 = min(total_dur, t1 + 0.22)
            dur = s1 - s0
            if min_dur <= dur <= max_dur:
                # 同一句若前面吃螺絲重錄，較後段（或分數大幅勝出）將覆蓋舊段
                prev = matched_by_idx.get(s["idx"])
                if prev is None or sim >= prev[3] - 0.08:
                    matched_by_idx[s["idx"]] = (s0, s1, s["text"], round(sim, 3), s.get("ref_tag"))
            i += span_k
        else:
            i += 1

    # 依音檔實際時間順序排列輸出
    return sorted(matched_by_idx.values(), key=lambda x: x[0])


# ==================== Faster-Whisper 辨識與端到端建集入口 ====================


def resample_to_16k_float32(mono: np.ndarray, sr: int) -> np.ndarray:
    """
    將任意取樣率單聲道陣列抗混疊重採樣為 16,000 Hz float32，供 Faster-Whisper 直接推論。
    直接傳入 NumPy 陣列可完全繞過 PyAV (`av.open(metadata_errors=...)`) 在 Python 3.13 / PyAV 14+ 的相容錯誤。
    """
    target_sr = 16000
    x = np.asarray(mono, dtype=np.float64)
    if len(x) == 0:
        return np.zeros(0, dtype=np.float32)
    if sr == target_sr:
        return np.ascontiguousarray(x, dtype=np.float32)

    # 低通抗混疊濾波（截止頻率 7,500 Hz，保護 16 kHz Nyquist 8,000 Hz）
    if sr > target_sr:
        n = len(x)
        nfft = 1 << (n - 1).bit_length()
        freqs = np.fft.rfftfreq(nfft, d=1.0 / sr)
        H = 1.0 / np.sqrt(1.0 + (freqs / 7500.0) ** 8)
        x = np.fft.irfft(np.fft.rfft(x, n=nfft) * H, n=nfft)[:n]

    if sr % target_sr == 0:
        step = sr // target_sr
        out = x[::step]
    else:
        out_len = max(1, int(round(len(x) * target_sr / float(sr))))
        src_idx = np.linspace(0.0, len(x) - 1, out_len)
        out = np.interp(src_idx, np.arange(len(x)), x)
    return np.ascontiguousarray(out, dtype=np.float32)


def transcribe_wav_words(
    audio_mono: np.ndarray,
    sr: int,
    whisper_model,
    language: str = "zh",
    device: str = "cuda",
) -> List[Dict[str, Any]]:
    """呼叫 PyTorch 原生 OpenAI Whisper（直接送 16k float32 陣列，完全相容 CUDA 13.0 且免 PyAV）產出詞級時間戳。"""
    audio_16k = resample_to_16k_float32(audio_mono, sr)
    result = whisper_model.transcribe(
        audio_16k,
        language=language,
        word_timestamps=True,
        fp16=(device == "cuda"),
        condition_on_previous_text=False,
        initial_prompt="以下是台灣繁體中文口語錄音，包含自然標點符號。",
    )
    words: List[Dict[str, Any]] = []
    for seg in result.get("segments", []):
        seg_words = seg.get("words") or []
        if seg_words:
            for w in seg_words:
                words.append({"start": float(w["start"]), "end": float(w["end"]), "word": str(w["word"])})
        else:
            words.append({"start": float(seg["start"]), "end": float(seg["end"]), "word": str(seg.get("text", ""))})
    return words


def save_slice_wav(audio: np.ndarray, sr: int, t0: float, t1: float, dst_wav: Path) -> Tuple[float, float, float]:
    """切出音訊段、套用 15ms 餘弦淡入淡出並輸出 24-bit Mono WAV，回傳 (時長, 底噪 dB, RMS dB)。"""
    s0 = max(0, int(round(t0 * sr)))
    s1 = min(len(audio), int(round(t1 * sr)))
    seg = audio[s0:s1].copy()
    fn = min(int(round(0.015 * sr)), len(seg) // 4)
    if fn > 0:
        w = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fn)))
        seg[:fn] *= w
        seg[-fn:] *= w[::-1]
    write_wav_24bit_mono(dst_wav, seg, sr)
    dur = len(seg) / float(sr)
    fl = measure_floor_db(seg, sr)
    rms_db = float(20.0 * np.log10(np.sqrt(np.mean(seg * seg)) + 1e-18))
    return dur, fl, rms_db


def build_dataset_from_clean_dir(
    clean_dir: Path,
    work_dir: Path,
    voice_name: str,
    mode: str = "free",
    script_path: Optional[Path] = None,
    whisper_model_size: str = "large-v3",
    device: str = "cuda",
    compute_type: str = "float16",
    whisper_cache_dir: Optional[Path] = None,
    precomputed_words: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> Tuple[Path, Path, List[SliceRecord]]:
    """
    從已清理的 48 kHz WAV 目錄建置完整訓練集：
    - `mode="script"`：搭配 `script_path` 做提詞腳本精準對齊（若部分音檔未對齊成功可自動降級自由模式）。
    - `mode="free"`：任意自由錄音／Podcast 模式。
    - `whisper_cache_dir`：可指向 Google Drive 快取目錄避免重複下載 Whisper 權重。
    - `precomputed_words`：供單元測試或斷點快取直接注入詞級時間戳，免重跑 Whisper。
    回傳：(list_path, meta_json_path, records)
    """
    clean_dir = Path(clean_dir)
    work_dir = Path(work_dir)
    sliced_dir = work_dir / "sliced_wavs"
    sliced_dir.mkdir(parents=True, exist_ok=True)

    wavs = sorted(clean_dir.glob("*.wav"))
    if not wavs:
        raise FileNotFoundError(f"在 {clean_dir} 找不到任何已清理的 .wav 音檔")

    ref_sents: List[Dict[str, Any]] = []
    if mode == "script":
        if script_path is None or not Path(script_path).exists():
            raise FileNotFoundError(f"選擇提詞對齊模式但找不到腳本檔案：{script_path}")
        ref_sents = parse_reference_script(Path(script_path))
        print(f"[提詞對齊模式] 已載入標準腳本共 {len(ref_sents)} 句：{Path(script_path).name}", flush=True)
    elif mode != "free":
        raise ValueError(f"不支援的切片模式：{mode}（請選 'script' 或 'free'）")

    whisper_model = None
    if precomputed_words is None:
        import whisper  # type: ignore

        dl_root = None
        if whisper_cache_dir is not None:
            Path(whisper_cache_dir).mkdir(parents=True, exist_ok=True)
            dl_root = str(whisper_cache_dir)
        print(f"[ASR 載入] 啟動 PyTorch 原生 OpenAI Whisper `{whisper_model_size}` ({device} / {compute_type})...", flush=True)
        whisper_model = whisper.load_model(whisper_model_size, device=device, download_root=dl_root)

    converter = _make_opencc_converter()
    records: List[SliceRecord] = []
    list_lines: List[str] = []
    seq = 0

    for wp in wavs:
        samples, sr, _, _ = read_wav_float(wp)
        mono = samples[:, 0]
        words = (
            precomputed_words[wp.name]
            if precomputed_words is not None
            else transcribe_wav_words(mono, sr, whisper_model, device=device)
        )

        if mode == "script":
            spans = slice_script_aligned_mode(mono, sr, words, ref_sents, converter=converter)
            # 若此檔（例如自由口說附加檔）對齊結果為空，自動改用自由模式切分
            if not spans:
                print(f"  [自動切換自由模式] {wp.name} 非標準提詞內容，改用完整句尾自由切分。", flush=True)
                spans = slice_free_mode_from_words(mono, sr, words, converter=converter)
        else:
            spans = slice_free_mode_from_words(mono, sr, words, converter=converter)

        for t0, t1, txt, score, ref_tag in spans:
            seq += 1
            slice_id = f"{wp.stem}_{seq:03d}"
            wav_name = f"{slice_id}.wav"
            dst_wav = sliced_dir / wav_name
            dur, fl_db, rms_db = save_slice_wav(mono, sr, t0, t1, dst_wav)
            gap_in = max_internal_silence_in_span(mono, sr, t0, t1)
            cps = count_effective_chars(txt) / max(dur, 0.1)

            rec = SliceRecord(
                slice_id=slice_id,
                wav_filename=wav_name,
                wav_path=str(dst_wav.resolve()),
                source_file=wp.name,
                start_sec=round(t0, 2),
                end_sec=round(t1, 2),
                duration_sec=round(dur, 2),
                text=txt,
                floor_db=round(fl_db, 1),
                rms_db=round(rms_db, 1),
                chars_per_sec=round(cps, 2),
                max_internal_silence_sec=round(gap_in, 2),
                match_score=score,
                ref_tag=ref_tag,
            )
            records.append(rec)
            list_lines.append(f"{dst_wav.resolve()}|{voice_name}|ZH|{txt}")

        print(f"  [切片完成] {wp.name:20s} -> 保留 {len(spans):3d} 條乾淨完整句", flush=True)

    list_path = work_dir / "dataset.list"
    list_path.write_text("\n".join(list_lines) + ("\n" if list_lines else ""), encoding="utf-8")

    meta_path = work_dir / "slices_meta.json"
    meta_path.write_text(
        json.dumps([asdict(r) for r in records], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    total_min = sum(r.duration_sec for r in records) / 60.0
    print(f"\n[建集完成] 共保留 {len(records)} 條 100% 完整句（有效總長 {total_min:.2f} 分鐘）", flush=True)

    # 釋放 Whisper 佔用的 GPU 顯存，保留完整 VRAM 給後續特徵提取與微調
    if whisper_model is not None:
        del whisper_model
        try:
            import gc, torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    return list_path, meta_path, records


def save_slices_checkpoint(work_dir: Path, checkpoint_zip: Path) -> Path:
    """將切片音檔、dataset.list 與 slices_meta.json 打包回存 Google Drive（防免費版斷線）。"""
    work_dir = Path(work_dir)
    checkpoint_zip = Path(checkpoint_zip)
    checkpoint_zip.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(checkpoint_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for fname in ("dataset.list", "slices_meta.json"):
            p = work_dir / fname
            if p.exists():
                zf.write(p, arcname=fname)
        sliced_dir = work_dir / "sliced_wavs"
        if sliced_dir.exists():
            for wp in sorted(sliced_dir.glob("*.wav")):
                zf.write(wp, arcname=f"sliced_wavs/{wp.name}")
    print(f"[斷點已備份] 切片與標註清單已同步至 Drive：{checkpoint_zip.name}", flush=True)
    return checkpoint_zip


def restore_slices_checkpoint(checkpoint_zip: Path, work_dir: Path, voice_name: str) -> Tuple[Path, Path]:
    """從 Google Drive 斷點還原切片至本地 SSD，並自動重寫 dataset.list 內的本地路徑。"""
    checkpoint_zip = Path(checkpoint_zip)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(checkpoint_zip, "r") as zf:
        zf.extractall(work_dir)

    sliced_dir = work_dir / "sliced_wavs"
    list_path = work_dir / "dataset.list"
    meta_path = work_dir / "slices_meta.json"

    # 重寫清單內音檔路徑為目前本地 work_dir 路徑（確保跨執行階段 100% 有效）
    fixed_lines: List[str] = []
    if list_path.exists():
        for ln in list_path.read_text(encoding="utf-8").splitlines():
            if "|" not in ln:
                continue
            parts = ln.split("|", 3)
            if len(parts) == 4:
                fname = parts[0].replace("\\", "/").split("/")[-1]
                wav_p = sliced_dir / fname
                if wav_p.exists():
                    fixed_lines.append(f"{wav_p.resolve()}|{voice_name}|{parts[2]}|{parts[3]}")
        list_path.write_text("\n".join(fixed_lines) + "\n", encoding="utf-8")

    if meta_path.exists():
        metas = json.loads(meta_path.read_text(encoding="utf-8"))
        for m in metas:
            m["wav_path"] = str((sliced_dir / m["wav_filename"]).resolve())
        meta_path.write_text(json.dumps(metas, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"[斷點還原成功] 已從 Drive 還原 {len(fixed_lines)} 條切片至本地 SSD：{work_dir}", flush=True)
    return list_path, meta_path
