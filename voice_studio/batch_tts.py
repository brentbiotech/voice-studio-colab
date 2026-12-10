"""
VoiceStudio-Colab 跨平台中英雙語批次配音引擎（Windows 本機 / Linux Google Colab 共用）
========================================================================================
核心特性（承襲 brent_voice_v3 C 版與全英文 B 組實戰驗證）：
1. 路徑完全跨平台：自動相容 POSIX（Colab）與 Windows 路徑，無任何硬編碼本機路徑。
2. 支援雙輸入形態：直接傳入腳本文字（Colab 表單貼稿）或 `.txt` 檔案路徑，皆可呼叫。
3. 支援中文 4 段式語氣切換與全英文 B 組零錄音熱切換（原生多語 s1v3.ckpt ＋ 個人 SoVITS 聲紋）。
4. 智慧中英文斷句、詞邊界破音字替換（不污染 `.srt` 字幕）、吞字／拖拍／長停頓品質守衛自動重抽。
5. 每句獨立存檔支援 `--reroll 2,5` 單句重抽並無縫重組全片 `-16 LUFS` 廣播母帶 WAV 與 `.srt` 字幕。
6. 回傳結構化 `BatchResult`，供 Colab Notebook 原生互動播放器與重抽面板直接渲染。
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import re
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from voice_studio.paths import StudioPaths, normalize_rel_path

TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "templates"


@dataclass
class SegmentTask:
    index: int
    kind: str  # "speech" | "pause"
    raw_text: str
    tts_text: str
    profile: str
    speed: float
    pause_after: float


@dataclass
class SegmentResult:
    index: int
    kind: str
    raw_text: str
    tts_text: str
    profile: str
    speed: float
    duration_sec: float
    wav_path: Optional[Path] = None
    reused: bool = False
    retry_note: str = ""


@dataclass
class BatchResult:
    job_name: str
    output_dir: Path
    master_wav_path: Optional[Path]
    srt_path: Optional[Path]
    sample_rate: int
    total_duration_sec: float
    output_lufs: float
    elapsed_sec: float
    dry_run: bool = False
    segments: List[SegmentResult] = field(default_factory=list)


# ==================== 音訊讀寫、品質守衛與廣播母帶化（零外部依賴） ====================


def read_wav_bytes_to_float(wav_bytes: bytes) -> Tuple[np.ndarray, int]:
    """解析 WAV 二進位串流為 float64 單聲道陣列與取樣率。"""
    if wav_bytes[:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
        raise ValueError("API 回傳內容不是合法的 WAV 音檔")
    pos = 12
    fmt_tag = ch = sr = bits = None
    pcm = None
    while pos + 8 <= len(wav_bytes):
        cid = wav_bytes[pos : pos + 4]
        csz = struct.unpack_from("<I", wav_bytes, pos + 4)[0]
        cdata = wav_bytes[pos + 8 : pos + 8 + csz]
        if cid == b"fmt ":
            fmt_tag, ch, sr, _, _, bits = struct.unpack_from("<HHIIHH", cdata, 0)
            if fmt_tag == 0xFFFE and len(cdata) >= 40:
                fmt_tag = struct.unpack_from("<H", cdata, 24)[0]
        elif cid == b"data":
            pcm = cdata
        pos += 8 + csz + (csz % 2)
    if pcm is None or sr is None or ch is None or bits is None:
        raise ValueError("WAV 缺少 fmt 或 data 區塊")

    if fmt_tag == 1:
        if bits == 16:
            arr = np.frombuffer(pcm, dtype="<i2").astype(np.float64) / 32768.0
        elif bits == 24:
            raw = np.frombuffer(pcm, dtype=np.uint8).reshape(-1, 3)
            ints = (
                raw[:, 0].astype(np.int32)
                | (raw[:, 1].astype(np.int32) << 8)
                | (raw[:, 2].astype(np.int32) << 16)
            )
            ints = np.where(ints >= 0x800000, ints - 0x1000000, ints)
            arr = ints.astype(np.float64) / 8388608.0
        elif bits == 32:
            arr = np.frombuffer(pcm, dtype="<i4").astype(np.float64) / 2147483648.0
        else:
            raise ValueError(f"不支援的 PCM 位元深度：{bits}")
    elif fmt_tag == 3 and bits == 32:
        arr = np.frombuffer(pcm, dtype="<f4").astype(np.float64)
    else:
        raise ValueError(f"不支援的 WAV 格式：{fmt_tag}/{bits}")

    n_frames = len(arr) // ch
    arr = arr[: n_frames * ch].reshape(n_frames, ch)
    mono = arr.mean(axis=1) if ch > 1 else arr[:, 0]
    return mono, sr


def write_wav_24bit_mono(path: Path, x: np.ndarray, sr: int) -> None:
    """輸出 24-bit PCM Mono WAV。"""
    x_c = np.clip(x, -1.0, 1.0 - 1.0 / 8388608.0)
    ints = np.round(x_c * 8388607.0).astype(np.int32)
    pcm = np.stack(
        [
            (ints & 0xFF).astype(np.uint8),
            ((ints >> 8) & 0xFF).astype(np.uint8),
            ((ints >> 16) & 0xFF).astype(np.uint8),
        ],
        axis=1,
    ).tobytes()
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(pcm),
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        sr,
        sr * 3,
        3,
        24,
        b"data",
        len(pcm),
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + pcm)


def trim_segment_edges(
    x: np.ndarray,
    sr: int,
    lead_pad_ms: float = 60.0,
    tail_pad_ms: float = 130.0,
) -> Tuple[np.ndarray, float]:
    """溫和修除 API 生成首尾多餘空白（保護輕聲尾音），並收斂句內異常 > 1.05s 死寂停頓。"""
    if len(x) < int(0.1 * sr):
        return x, 0.0
    fl = max(1, int(0.02 * sr))
    nf = len(x) // fl
    rms = np.sqrt(np.mean(x[: nf * fl].reshape(nf, fl) ** 2, axis=1) + 1e-18)
    db = 20.0 * np.log10(rms)

    speech_ref = float(np.percentile(db, 90))
    nz = db[db > -80.0]
    noise_floor = float(np.percentile(nz, 5)) if len(nz) > 10 else -60.0
    edge_thresh = min(max(noise_floor + 3.0, -50.0), speech_ref - 16.0)
    inner_thresh = min(max(noise_floor + 2.5, -50.0), speech_ref - 18.0)

    active = np.where(db > edge_thresh)[0]
    if len(active) == 0:
        return x, 0.0
    lead_pad = int(round((lead_pad_ms / 1000.0) * sr))
    tail_pad = int(round((tail_pad_ms / 1000.0) * sr))
    s0 = max(0, active[0] * fl - lead_pad)
    s1 = min(len(x), (active[-1] + 1) * fl + tail_pad)
    y = x[s0:s1].copy()

    max_raw_gap_sec = 0.0
    nf2 = len(y) // fl
    if nf2 > 55:
        rms2 = np.sqrt(np.mean(y[: nf2 * fl].reshape(nf2, fl) ** 2, axis=1) + 1e-18)
        db2 = 20.0 * np.log10(rms2)
        is_sil = db2 < inner_thresh
        gaps = []
        in_s = False
        st = 0
        for i, s in enumerate(is_sil):
            if s and not in_s:
                in_s = True
                st = i
            elif not s and in_s:
                in_s = False
                dur = (i - st) * 0.02
                if st > 3 and i < nf2 - 3:
                    if dur > max_raw_gap_sec:
                        max_raw_gap_sec = dur
                    if dur > 1.05:
                        gaps.append((st * fl, i * fl))
        fade_n = int(round(0.025 * sr))
        keep_n = int(round(0.55 * sr))
        for g0, g1 in reversed(gaps):
            if (g1 - g0) > keep_n + fade_n:
                c0 = g0 + keep_n // 2
                c1 = g1 - keep_n // 2
                left = y[: c0 + fade_n // 2]
                right = y[c1 - fade_n // 2 :]
                t = np.linspace(0.0, np.pi / 2.0, fade_n)
                ov = left[-fade_n:] * np.cos(t) + right[:fade_n] * np.sin(t)
                y = np.concatenate([left[:-fade_n], ov, right[fade_n:]])

    fn = min(int(0.012 * sr), len(y) // 4)
    if fn > 0:
        w = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fn)))
        y[:fn] *= w
        y[-fn:] *= w[::-1]
    return y, max_raw_gap_sec


def count_spoken_units(text: str) -> float:
    """估算有效發音音節數（中文與數字計 1，英文單字計 1.5），供品質守衛判定。"""
    cjk_or_num = len(re.findall(r"[\u4e00-\u9fff0-9]", text))
    eng_words = len(re.findall(r"[A-Za-z]+", text))
    return float(cjk_or_num) + 1.5 * float(eng_words)


def evaluate_segment_quality(
    tts_text: str,
    dur_sec: float,
    speed: float,
    max_raw_gap_sec: float,
) -> Tuple[Optional[str], float]:
    """檢查單句是否疑似吞字、拖拍或異常長停頓，回傳 (異常原因或 None, 越低越佳的偏差分)。"""
    units = count_spoken_units(tts_text)
    eff_speed = max(0.5, float(speed))
    expected_dur = max(0.6, units / (4.5 * eff_speed))
    score = abs(dur_sec - expected_dur) / expected_dur + max(0.0, max_raw_gap_sec - 0.85) * 1.5

    if units >= 10 and dur_sec < (units / (8.2 * eff_speed)):
        return f"疑似提早切字／漏唸（{units:.0f} 音節僅 {dur_sec:.2f}s）", score + 10.0
    if units >= 6 and dur_sec > max(2.5, (units / (2.0 * eff_speed)) + 2.5):
        return f"疑似拖拍過長（{units:.0f} 音節達 {dur_sec:.2f}s）", score + 5.0
    if max_raw_gap_sec > 1.35:
        return f"句內異常長停頓（{max_raw_gap_sec:.2f}s）", score + 5.0
    return None, score


def highpass_zero_phase(x: np.ndarray, sr: int, cutoff: float = 80.0) -> np.ndarray:
    n = len(x)
    nfft = 1 << (n - 1).bit_length()
    freqs = np.fft.rfftfreq(nfft, d=1.0 / sr)
    H = np.zeros_like(freqs)
    nz = freqs > 0
    H[nz] = 1.0 / np.sqrt(1.0 + (cutoff / freqs[nz]) ** 4)
    return np.fft.irfft(np.fft.rfft(x, n=nfft) * H, n=nfft)[:n]


def measure_lufs_generic(x: np.ndarray, sr: int) -> float:
    """泛用取樣率（32 kHz / 48 kHz）近似 K-weighting 雙閘門積分響度。"""
    n = len(x)
    nfft = 1 << (n - 1).bit_length()
    freqs = np.fft.rfftfreq(nfft, d=1.0 / sr)
    f = np.maximum(freqs, 1e-6)
    hp = (f / 38.0) ** 2 / np.sqrt(1.0 + (f / 38.0) ** 4)
    shelf_boost = 10.0 ** (4.0 / 20.0)
    shelf = np.sqrt((1.0 + (shelf_boost * (f / 1680.0)) ** 2) / (1.0 + (f / 1680.0) ** 2))
    H = hp * shelf
    H[0] = 0.0
    y = np.fft.irfft(np.fft.rfft(x, n=nfft) * H, n=nfft)[:n]

    block_len = int(round(0.400 * sr))
    hop_len = int(round(0.100 * sr))
    if len(y) < block_len:
        return -0.691 + 10.0 * np.log10(max(float(np.mean(y**2)), 1e-18))

    sq = y * y
    cs = np.concatenate([[0.0], np.cumsum(sq)])
    n_blocks = (len(y) - block_len) // hop_len + 1
    starts = np.arange(n_blocks) * hop_len
    z_blocks = (cs[starts + block_len] - cs[starts]) / block_len
    l_blocks = -0.691 + 10.0 * np.log10(np.maximum(z_blocks, 1e-18))
    abs_m = l_blocks > -70.0
    if not np.any(abs_m):
        return -70.0
    z_abs = float(np.mean(z_blocks[abs_m]))
    gamma_r = -0.691 + 10.0 * np.log10(max(z_abs, 1e-18)) - 10.0
    rel_m = abs_m & (l_blocks > gamma_r)
    z_rel = float(np.mean(z_blocks[rel_m])) if np.any(rel_m) else z_abs
    return -0.691 + 10.0 * np.log10(max(z_rel, 1e-18))


def master_audio(
    x: np.ndarray,
    sr: int,
    hpf_hz: float,
    target_lufs: float,
    peak_db: float,
) -> Tuple[np.ndarray, float]:
    """母帶鏈：移除直流 -> 80 Hz 高通 -> -16 LUFS 正規化 -> 透明峰值限制器。"""
    y = x - np.mean(x)
    if hpf_hz > 0:
        y = highpass_zero_phase(y, sr, cutoff=hpf_hz)
    cur_lufs = measure_lufs_generic(y, sr)
    y = y * (10.0 ** ((target_lufs - cur_lufs) / 20.0))

    ceiling = 10.0 ** (peak_db / 20.0)
    if float(np.max(np.abs(y))) > ceiling:
        win = max(1, int(round(0.001 * sr)))
        n = len(y)
        nw = (n + win - 1) // win
        pad = np.pad(np.abs(y), (0, nw * win - n))
        w_pk = np.max(pad.reshape(nw, win), axis=1)
        req = np.minimum(1.0, (ceiling * 0.96) / np.maximum(w_pk, 1e-18))
        mg = req.copy()
        for s in range(1, 6):
            mg[:-s] = np.minimum(mg[:-s], req[s:])
        env = np.ones_like(mg)
        cur = 1.0
        rel = np.exp(-1.0 / 60.0)
        for i in range(nw):
            cur = mg[i] if mg[i] < cur else mg[i] + (cur - mg[i]) * rel
            env[i] = cur
        g = np.interp(np.arange(n), (np.arange(nw) + 0.5) * win, env)
        y = np.clip(y * g, -ceiling, ceiling)

    return y, measure_lufs_generic(y, sr)


# ==================== 腳本解析、雙語斷句與設定動態組裝 ====================

TAG_TONE_RE = re.compile(r"^\[(?:語氣|tone)\s*[:：]\s*(.+?)\]$", re.IGNORECASE)
TAG_SPEED_RE = re.compile(r"^\[(?:語速|speed)\s*[:：]\s*([0-9.]+)\]$", re.IGNORECASE)
TAG_PAUSE_RE = re.compile(r"^\[(?:停頓|pause)\s*[:：]\s*([0-9.]+)\]$", re.IGNORECASE)


def apply_pronunciation_fixes(text: str, fixes: dict) -> str:
    out = text
    for src, dst in fixes.items():
        if not src:
            continue
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9\s\-'.]*[A-Za-z0-9.]?", src):
            pattern = r"(?<![A-Za-z0-9])" + re.escape(src) + r"(?![A-Za-z0-9])"
            out = re.sub(pattern, dst, out, flags=re.IGNORECASE)
        else:
            out = out.replace(src, dst)
    return out


def _join_text_parts(a: str, b: str) -> str:
    if not a:
        return b
    if not b:
        return a
    if a[-1].isascii() and b[0].isascii() and not a[-1].isspace() and not b[0].isspace():
        return a + " " + b
    return a + b


def split_paragraph(text: str, max_chars: int) -> List[str]:
    """依中英文句末標點優先斷句，過長則於逗號處安全切分，確保每塊 <= max_chars。"""
    text = text.strip()
    if len(text) <= max_chars:
        return [text]

    sentences = [
        s.strip()
        for s in re.split(r"(?<=[。！？!?；;])|(?<!\b[A-Za-z])(?<=\.)(?=\s|$)", text)
        if s.strip()
    ]
    chunks: List[str] = []
    buf = ""

    def flush_long_sentence(sent: str) -> None:
        sub_parts = [p.strip() for p in re.split(r"(?<=[，,、：:])", sent) if p.strip()]
        sbuf = ""
        for sp in sub_parts:
            cand = _join_text_parts(sbuf, sp)
            if len(cand) <= max_chars:
                sbuf = cand
            else:
                if sbuf:
                    chunks.append(sbuf)
                sbuf = sp
        if sbuf:
            chunks.append(sbuf)

    for sent in sentences:
        if len(sent) > max_chars:
            if buf:
                chunks.append(buf)
                buf = ""
            flush_long_sentence(sent)
        else:
            cand = _join_text_parts(buf, sent)
            if len(cand) <= max_chars:
                buf = cand
            else:
                if buf:
                    chunks.append(buf)
                buf = sent
    if buf:
        chunks.append(buf)
    return chunks


def parse_script_text(script_text: str, cfg: dict) -> List[SegmentTask]:
    """解析腳本純文字（支援行內語氣／語速／停頓標籤與 # 註解），回傳排程清單。"""
    profiles = cfg["ref_profiles"]
    cur_profile = cfg.get("default_profile", next(iter(profiles.keys())))
    cur_speed: Optional[float] = None
    max_chars = int(cfg["chunking"].get("max_chars_per_request", 58))
    comma_pause = float(cfg["chunking"].get("comma_pause_sec", 0.06))
    sent_pause = float(cfg["chunking"].get("sentence_pause_sec", 0.22))
    para_pause = float(cfg["chunking"].get("paragraph_pause_sec", 0.42))
    fixes = cfg.get("pronunciation_fixes", {})
    is_en_mode = str(cfg.get("inference_params", {}).get("text_lang", "zh")).lower() == "en"

    tasks: List[SegmentTask] = []
    idx = 0

    for raw_line in script_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        m_tone = TAG_TONE_RE.match(line)
        if m_tone:
            name = m_tone.group(1).strip()
            if name not in profiles:
                raise ValueError(f"腳本指定了未定義的語氣標籤「{name}」，可用選項：{list(profiles.keys())}")
            cur_profile = name
            continue

        m_spd = TAG_SPEED_RE.match(line)
        if m_spd:
            cur_speed = float(m_spd.group(1))
            continue

        m_pause = TAG_PAUSE_RE.match(line)
        if m_pause:
            idx += 1
            tasks.append(
                SegmentTask(
                    index=idx,
                    kind="pause",
                    raw_text=line,
                    tts_text="",
                    profile=cur_profile,
                    speed=1.0,
                    pause_after=float(m_pause.group(1)),
                )
            )
            continue

        chunks = split_paragraph(line, max_chars=max_chars)
        eff_speed = (
            cur_speed
            if cur_speed is not None
            else float(profiles[cur_profile].get("speed_factor", cfg["inference_params"].get("speed_factor", 1.0)))
        )
        for ci, ch_txt in enumerate(chunks):
            idx += 1
            is_last_in_para = ci == len(chunks) - 1
            ends_with_clause_punct = ch_txt[-1] in "，,、：:"
            tts_txt = apply_pronunciation_fixes(ch_txt, fixes)
            if tts_txt and tts_txt[-1] not in "。！？!?，,、：:.;；":
                tts_txt += "." if is_en_mode else "。"
            if is_last_in_para:
                p_after = para_pause
            elif ends_with_clause_punct:
                p_after = comma_pause
            else:
                p_after = sent_pause
            tasks.append(
                SegmentTask(
                    index=idx,
                    kind="speech",
                    raw_text=ch_txt,
                    tts_text=tts_txt,
                    profile=cur_profile,
                    speed=eff_speed,
                    pause_after=p_after,
                )
            )
    return tasks


def parse_script(script_path: Path, cfg: dict) -> List[SegmentTask]:
    """解析 `.txt` 腳本檔案，回傳排程清單。"""
    return parse_script_text(Path(script_path).read_text(encoding="utf-8"), cfg)


def build_runtime_config(
    language: str,
    gsv_dir: Path,
    ref_audio_dir: Path,
    gpt_weights_path: str,
    sovits_weights_path: str,
    ref_profiles: Dict[str, dict],
    api_url: str = "http://127.0.0.1:9880",
    default_profile: Optional[str] = None,
    extra_pronunciation_fixes: Optional[Dict[str, str]] = None,
) -> dict:
    """
    依語言模式（'zh' 或 'en'）載入預設模板並填入個人權重、參考音與發音修正，
    產生完全跨平台的執行期設定字典（供 Colab Notebook 與本機共用）。
    """
    lang = language.lower().strip()
    if lang not in ("zh", "en"):
        raise ValueError(f"不支援的語言模式：{language}（僅支援 'zh' 或 'en'）")

    tpl_name = "default_config_en.json" if lang == "en" else "default_config_zh.json"
    cfg = copy.deepcopy(json.loads((TEMPLATES_DIR / tpl_name).read_text(encoding="utf-8")))

    cfg["gpt_sovits_dir"] = str(Path(gsv_dir))
    cfg["api_url"] = api_url.rstrip("/")
    cfg["ref_audio_dir"] = str(Path(ref_audio_dir))

    # 全英文 B 組預設使用原生多語 s1v3.ckpt ＋ 個人 SoVITS 聲紋
    if lang == "en" and not gpt_weights_path:
        gpt_weights_path = "GPT_SoVITS/pretrained_models/s1v3.ckpt"

    cfg["weights"]["gpt_weights_path"] = gpt_weights_path
    cfg["weights"]["sovits_weights_path"] = sovits_weights_path
    cfg["ref_profiles"] = copy.deepcopy(ref_profiles)
    if default_profile:
        cfg["default_profile"] = default_profile
    elif cfg["default_profile"] not in cfg["ref_profiles"]:
        cfg["default_profile"] = next(iter(cfg["ref_profiles"].keys()))

    if extra_pronunciation_fixes:
        cfg["pronunciation_fixes"].update(extra_pronunciation_fixes)

    return cfg


def load_config_from_voice_profile(
    profile_json_path: Path,
    language: str = "zh",
    gsv_dir: Optional[Path] = None,
    api_url: str = "http://127.0.0.1:9880",
    extra_pronunciation_fixes: Optional[Dict[str, str]] = None,
) -> dict:
    """從個人 Google Drive 的 `voice_profile.json` 自動組裝中／英文配音設定。"""
    profile_json_path = Path(profile_json_path)
    model_dir = profile_json_path.parent
    vp = json.loads(profile_json_path.read_text(encoding="utf-8"))

    resolved_gsv = Path(gsv_dir) if gsv_dir else StudioPaths.detect().gsv_dir
    ref_dir = model_dir / "ref_audios"
    weights_dir = model_dir / "weights"

    sovits_name = vp["weights"]["sovits_filename"]
    sovits_abs = str((weights_dir / sovits_name).resolve())

    lang = language.lower().strip()
    if lang == "en":
        gpt_path = "GPT_SoVITS/pretrained_models/s1v3.ckpt"
        anchor_key = vp.get("en_anchor_profile") or vp.get("default_profile") or next(iter(vp["ref_profiles"].keys()))
        anchor = vp["ref_profiles"][anchor_key]
        # 英文 B 組固定鎖定最穩參考音，僅微調語速與溫度避免開頭漏字
        en_profiles = {
            "Pro": {**anchor, "speed_factor": 1.00, "temperature": 0.72},
            "Hook": {**anchor, "speed_factor": 1.03, "temperature": 0.74},
            "Warm": {**anchor, "speed_factor": 0.97, "temperature": 0.70},
            "Casual": {**anchor, "speed_factor": 0.99, "temperature": 0.72},
            "俐落專業": {**anchor, "speed_factor": 1.00, "temperature": 0.72},
            "短影音高能": {**anchor, "speed_factor": 1.03, "temperature": 0.74},
            "沉穩溫暖": {**anchor, "speed_factor": 0.97, "temperature": 0.70},
            "輕鬆聊天": {**anchor, "speed_factor": 0.99, "temperature": 0.72},
        }
        merged_fixes = dict(vp.get("pronunciation_fixes_en", {}))
        if extra_pronunciation_fixes:
            merged_fixes.update(extra_pronunciation_fixes)
        return build_runtime_config(
            language="en",
            gsv_dir=resolved_gsv,
            ref_audio_dir=ref_dir,
            gpt_weights_path=gpt_path,
            sovits_weights_path=sovits_abs,
            ref_profiles=en_profiles,
            api_url=api_url,
            default_profile="Pro",
            extra_pronunciation_fixes=merged_fixes,
        )

    gpt_name = vp["weights"]["gpt_filename"]
    gpt_abs = str((weights_dir / gpt_name).resolve())
    merged_fixes = dict(vp.get("pronunciation_fixes_zh", {}))
    if extra_pronunciation_fixes:
        merged_fixes.update(extra_pronunciation_fixes)
    return build_runtime_config(
        language="zh",
        gsv_dir=resolved_gsv,
        ref_audio_dir=ref_dir,
        gpt_weights_path=gpt_abs,
        sovits_weights_path=sovits_abs,
        ref_profiles=vp["ref_profiles"],
        api_url=api_url,
        default_profile=vp.get("default_profile"),
        extra_pronunciation_fixes=merged_fixes,
    )


# ==================== API 通訊與跨平台路徑解析 ====================


def http_get_json_or_text(url: str, timeout: int = 30) -> Tuple[int, str]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", errors="ignore")


def http_post_tts(api_url: str, payload: dict, timeout: int = 180) -> bytes:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{api_url.rstrip('/')}/tts",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"TTS API 請求失敗 (HTTP {e.code})：{err_body}") from e


def resolve_weight_path(base_dir: Path, raw_path: str) -> str:
    """支援跨平台絕對／相對路徑與萬用字元，自動取最新匹配權重檔。"""
    raw_clean = raw_path.strip()
    p = Path(raw_clean)
    if p.is_absolute():
        full_pattern = str(p)
    else:
        full_pattern = str(Path(base_dir) / normalize_rel_path(raw_clean))

    if "*" in full_pattern or "?" in full_pattern:
        matches = sorted(glob.glob(full_pattern))
        if not matches:
            raise FileNotFoundError(f"找不到符合規則的權重檔：{full_pattern}")
        return matches[-1]
    if not Path(full_pattern).exists():
        raise FileNotFoundError(f"找不到權重檔：{full_pattern}")
    return full_pattern


def ensure_api_and_weights(cfg: dict) -> None:
    api_url = cfg["api_url"].rstrip("/")
    gsv_dir = Path(cfg.get("gpt_sovits_dir") or StudioPaths.detect().gsv_dir)

    try:
        urllib.request.urlopen(f"{api_url}/docs", timeout=5).read()
    except Exception as e:
        raise RuntimeError(
            f"無法連線到配音引擎（{api_url}）！請確認已啟動 `api_v2.py` 推論服務。\n原始錯誤：{e}"
        ) from e

    wcfg = cfg.get("weights", {})
    if wcfg.get("auto_load_on_start", True):
        gpt_p = resolve_weight_path(gsv_dir, wcfg["gpt_weights_path"])
        sov_p = resolve_weight_path(gsv_dir, wcfg["sovits_weights_path"])
        print(f"載入 GPT 權重   ：{Path(gpt_p).name}", flush=True)
        http_get_json_or_text(
            f"{api_url}/set_gpt_weights?weights_path={urllib.parse.quote(gpt_p)}", timeout=60
        )
        print(f"載入 SoVITS 權重：{Path(sov_p).name}", flush=True)
        http_get_json_or_text(
            f"{api_url}/set_sovits_weights?weights_path={urllib.parse.quote(sov_p)}", timeout=60
        )


def format_srt_time(sec: float) -> str:
    ms_total = int(round(max(0.0, sec) * 1000))
    h, rem = divmod(ms_total, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


# ==================== 核心批次合成入口（供 Python API 與 CLI 共用） ====================


def synthesize_batch(
    script_text: str,
    cfg: dict,
    out_dir: Path,
    job_name: str = "voiceover",
    reroll: Optional[Set[int]] = None,
    dry_run: bool = False,
) -> BatchResult:
    """執行中／英文批次合成，回傳結構化 `BatchResult`（供 Colab 互動 UI 與 CLI 共用）。"""
    reroll_set = set(reroll or ())
    tasks = parse_script_text(script_text, cfg)
    speech_tasks = [t for t in tasks if t.kind == "speech"]

    print(f"任務名稱：{job_name}", flush=True)
    print(f"解析結果：共 {len(speech_tasks)} 句語音段落（含 {len(tasks) - len(speech_tasks)} 處手動停頓）\n", flush=True)

    for t in tasks:
        if t.kind == "pause":
            print(f"  [{t.index:03d}] (停頓 {t.pause_after:.2f}s)", flush=True)
        else:
            mark = " *重抽*" if t.index in reroll_set else ""
            print(f"  [{t.index:03d}] [{t.profile} | {t.speed:.2f}x | 停 {t.pause_after:.2f}s]{mark} {t.raw_text}", flush=True)
            if t.tts_text != t.raw_text and t.tts_text not in (t.raw_text + "。", t.raw_text + "."):
                print(f"        └─ 讀音修正送出：{t.tts_text}", flush=True)

    out_dir = Path(out_dir)
    if dry_run:
        print("\n[Dry-Run 模式] 分句、標籤與讀音替換檢查完成，未發送 API 請求。", flush=True)
        return BatchResult(
            job_name=job_name,
            output_dir=out_dir,
            master_wav_path=None,
            srt_path=None,
            sample_rate=0,
            total_duration_sec=0.0,
            output_lufs=0.0,
            elapsed_sec=0.0,
            dry_run=True,
            segments=[
                SegmentResult(
                    index=t.index,
                    kind=t.kind,
                    raw_text=t.raw_text,
                    tts_text=t.tts_text,
                    profile=t.profile,
                    speed=t.speed,
                    duration_sec=t.pause_after if t.kind == "pause" else 0.0,
                )
                for t in tasks
            ],
        )

    ensure_api_and_weights(cfg)

    seg_dir = out_dir / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)

    ref_dir = Path(cfg["ref_audio_dir"])
    api_url = cfg["api_url"].rstrip("/")
    inf = cfg["inference_params"]

    merged_chunks: List[np.ndarray] = []
    srt_entries: List[str] = []
    seg_results: List[SegmentResult] = []
    srt_idx = 0
    cursor_sec = 0.0
    target_sr: Optional[int] = None

    t_start_all = time.time()
    print(f"\n開始批次合成 -> 輸出目錄：{out_dir}\n", flush=True)

    for t in tasks:
        if t.kind == "pause":
            if target_sr is None:
                target_sr = 32000
            merged_chunks.append(np.zeros(int(round(t.pause_after * target_sr)), dtype=np.float64))
            cursor_sec += t.pause_after
            seg_results.append(
                SegmentResult(
                    index=t.index,
                    kind="pause",
                    raw_text=t.raw_text,
                    tts_text="",
                    profile=t.profile,
                    speed=1.0,
                    duration_sec=t.pause_after,
                )
            )
            continue

        seg_path = seg_dir / f"{t.index:03d}_{t.profile}.wav"
        need_gen = (not seg_path.exists()) or (t.index in reroll_set) or (not reroll_set)
        retry_note = ""
        reused = False

        if need_gen:
            prof = cfg["ref_profiles"][t.profile]
            ref_wav = ref_dir / prof["ref_audio_filename"]
            if not ref_wav.exists():
                raise FileNotFoundError(f"找不到參考音檔：{ref_wav}")

            payload = {
                "text": t.tts_text,
                "text_lang": inf.get("text_lang", "zh"),
                "ref_audio_path": str(ref_wav),
                "prompt_text": prof["prompt_text"],
                "prompt_lang": prof.get("prompt_lang", "zh"),
                "top_k": int(inf.get("top_k", 15)),
                "top_p": float(inf.get("top_p", 1.0)),
                "temperature": float(prof.get("temperature", inf.get("temperature", 0.70))),
                "text_split_method": inf.get("text_split_method", "cut0"),
                "batch_size": int(inf.get("batch_size", 1)),
                "batch_threshold": float(inf.get("batch_threshold", 0.75)),
                "split_bucket": bool(inf.get("split_bucket", False)),
                "speed_factor": float(t.speed),
                "fragment_interval": float(inf.get("fragment_interval", 0.25)),
                "repetition_penalty": float(inf.get("repetition_penalty", 1.22)),
                "seed": int(inf.get("seed", -1)),
                "media_type": "wav",
                "streaming_mode": False,
            }

            max_retries = max(0, int(inf.get("auto_retry_max", 2)))
            base_seed = int(inf.get("seed", -1))
            t0 = time.time()
            best_audio: Optional[np.ndarray] = None
            best_sr: Optional[int] = None
            best_score = float("inf")

            for attempt in range(max_retries + 1):
                req_payload = dict(payload)
                if attempt > 0 and base_seed >= 0:
                    req_payload["seed"] = base_seed + attempt
                wav_bytes = http_post_tts(api_url, req_payload)
                cand_raw, cand_sr = read_wav_bytes_to_float(wav_bytes)
                cand_audio, max_raw_gap = trim_segment_edges(
                    cand_raw, cand_sr, lead_pad_ms=60.0, tail_pad_ms=130.0
                )
                cand_dur = len(cand_audio) / float(cand_sr)
                reason, score = evaluate_segment_quality(t.tts_text, cand_dur, t.speed, max_raw_gap)

                if score < best_score:
                    best_score = score
                    best_audio = cand_audio
                    best_sr = cand_sr

                if reason is None:
                    if attempt > 0:
                        retry_note = f" [自動重抽 {attempt} 次已修正]"
                    break
                if attempt < max_retries:
                    print(f"  [品質守衛 {t.index:03d}] {reason}，自動重抽 ({attempt + 1}/{max_retries})...", flush=True)
                else:
                    retry_note = f" [提醒：{reason}，已擇優保留]"

            assert best_audio is not None and best_sr is not None
            audio, sr = best_audio, best_sr
            write_wav_24bit_mono(seg_path, audio, sr)
            print(
                f"  [完成 {t.index:03d}/{len(tasks):03d}] {len(audio)/sr:5.2f}s (耗時 {time.time()-t0:4.1f}s){retry_note} | {t.raw_text[:28]}",
                flush=True,
            )
        else:
            audio, sr = read_wav_bytes_to_float(seg_path.read_bytes())
            reused = True
            print(f"  [沿用 {t.index:03d}/{len(tasks):03d}] {len(audio)/sr:5.2f}s | {t.raw_text[:28]}", flush=True)

        if target_sr is None:
            target_sr = sr
        elif sr != target_sr:
            raise RuntimeError(f"取樣率不一致：{sr} vs {target_sr}")

        seg_dur = len(audio) / float(sr)
        srt_idx += 1
        srt_entries.append(
            f"{srt_idx}\n{format_srt_time(cursor_sec)} --> {format_srt_time(cursor_sec + seg_dur)}\n{t.raw_text}\n"
        )
        merged_chunks.append(audio)
        cursor_sec += seg_dur

        seg_results.append(
            SegmentResult(
                index=t.index,
                kind="speech",
                raw_text=t.raw_text,
                tts_text=t.tts_text,
                profile=t.profile,
                speed=t.speed,
                duration_sec=round(seg_dur, 2),
                wav_path=seg_path,
                reused=reused,
                retry_note=retry_note,
            )
        )

        if t.pause_after > 0:
            merged_chunks.append(np.zeros(int(round(t.pause_after * sr)), dtype=np.float64))
            cursor_sec += t.pause_after

    assert target_sr is not None and len(merged_chunks) > 0, "沒有任何音訊可合併！"
    full_audio = np.concatenate(merged_chunks)

    mcfg = cfg.get("mastering", {})
    if mcfg.get("enable_broadcast_mastering", True):
        full_audio, out_lufs = master_audio(
            full_audio,
            target_sr,
            hpf_hz=float(mcfg.get("highpass_hz", 80.0)),
            target_lufs=float(mcfg.get("target_lufs", -16.0)),
            peak_db=float(mcfg.get("true_peak_dbtp", -1.0)),
        )
    else:
        out_lufs = measure_lufs_generic(full_audio, target_sr)

    master_wav = out_dir / f"{job_name}_成品.wav"
    write_wav_24bit_mono(master_wav, full_audio, target_sr)

    srt_path: Optional[Path] = None
    if mcfg.get("export_srt", True):
        srt_path = out_dir / f"{job_name}_字幕草稿.srt"
        srt_path.write_text("\n".join(srt_entries), encoding="utf-8")

    elapsed = time.time() - t_start_all
    total_dur = len(full_audio) / float(target_sr)
    print("\n============================================================", flush=True)
    print(f"批次配音全部完成！總耗時：{elapsed:.1f} 秒", flush=True)
    print(f"成品音檔：{master_wav}（時長 {total_dur:.2f}s | {target_sr} Hz | {out_lufs:.2f} LUFS）", flush=True)
    if srt_path:
        print(f"字幕草稿：{srt_path}", flush=True)
    print("============================================================", flush=True)

    return BatchResult(
        job_name=job_name,
        output_dir=out_dir,
        master_wav_path=master_wav,
        srt_path=srt_path,
        sample_rate=target_sr,
        total_duration_sec=round(total_dur, 2),
        output_lufs=round(out_lufs, 2),
        elapsed_sec=round(elapsed, 2),
        dry_run=False,
        segments=seg_results,
    )


def run_batch(
    script_path: Path,
    config_path: Path,
    out_dir: Optional[Path] = None,
    reroll: Optional[Set[int]] = None,
    dry_run: bool = False,
) -> BatchResult:
    """從 `.txt` 腳本與 `.json` 設定檔執行批次合成（與舊版 CLI 介面相容）。"""
    script_path = Path(script_path)
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    target_out = Path(out_dir) if out_dir else (script_path.parent / "outputs" / script_path.stem)
    return synthesize_batch(
        script_text=script_path.read_text(encoding="utf-8"),
        cfg=cfg,
        out_dir=target_out,
        job_name=script_path.stem,
        reroll=reroll,
        dry_run=dry_run,
    )


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="VoiceStudio-Colab 跨平台中英雙語批次配音引擎")
    parser.add_argument("script", type=Path, help="配音腳本 .txt 檔案路徑")
    parser.add_argument("-c", "--config", type=Path, required=True, help="設定檔 .json 路徑")
    parser.add_argument("-o", "--output-dir", type=Path, default=None, help="指定輸出資料夾")
    parser.add_argument("--reroll", type=str, default="", help="只重抽指定編號段落（逗號分隔，例如 2,5）")
    parser.add_argument("--dry-run", action="store_true", help="只測試分句、語氣標籤與讀音替換，不呼叫 API")
    args = parser.parse_args()

    reroll_set: Set[int] = set()
    if args.reroll.strip():
        reroll_set = {int(x.strip()) for x in args.reroll.split(",") if x.strip()}

    run_batch(args.script.resolve(), args.config.resolve(), args.output_dir, reroll_set, args.dry_run)


if __name__ == "__main__":
    main()
