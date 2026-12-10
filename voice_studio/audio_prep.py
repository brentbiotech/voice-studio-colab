"""
VoiceStudio-Colab 跨平台音訊轉檔、錄音健康度體檢與廣播級溫和母帶前處理模組
===========================================================================
承襲 brent_voice_v3 實戰驗證之處理鏈，並全面抽象化以支援一般使用者上傳之任意錄音：
1. 多格式自動轉檔：支援 wav / m4a / mp3 / aac / flac / ogg / mp4 / mov / mkv（透過 ffmpeg 統一為 48 kHz Mono WAV）。
2. 錄音健康度體檢：自動偵測底噪（dB）、削波爆音率、原始響度與總有效語音時長，輸出紅／黃／綠燈中文診斷。
3. 廣播級溫和母帶處理鏈（純 NumPy 實作，零水波音、不吃顯存）：
   - Dual-Mono 無損轉 Mono ＋ 移除直流偏移（DC Offset）
   - 80 Hz 零相位 Butterworth 高通濾波（12 dB/oct）
   - 時頻雙向平滑 Wiener 穩態降噪（最大衰減鎖定 -9.5 dB）
   - 首尾自然氣口修剪（保留 0.25s 開頭 / 0.30s 結尾 ＋ 15ms 餘弦淡入淡出）
   - ITU-R BS.1770-4 積分響度正規化至 -16.0 LUFS（±0.03 LU）＋ -1.0 dBTP 前瞻真峰值限制器
"""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

SUPPORTED_MEDIA_EXTS = {
    ".wav",
    ".m4a",
    ".mp3",
    ".aac",
    ".flac",
    ".ogg",
    ".opus",
    ".wma",
    ".mp4",
    ".mov",
    ".mkv",
    ".webm",
}

TARGET_SR = 48000
TARGET_LUFS = -16.0
TRUE_PEAK_CEILING_DB = -1.0
HPF_CUTOFF_HZ = 80.0
LEAD_PAD_SEC = 0.25
TRAIL_PAD_SEC = 0.30
FADE_MS = 15.0

# 溫和穩態降噪參數（上限 -9.5 dB，保護人聲質感與氣音）
MAX_ATTEN_DB = 9.5
OVER_SUBTRACT = 1.25
N_FFT = 2048
HOP = 512


@dataclass
class FilePrepReport:
    source_name: str
    output_name: str
    raw_duration_sec: float
    out_duration_sec: float
    speech_duration_sec: float
    peak_dbfs: float
    clip_ratio_pct: float
    raw_lufs: float
    final_lufs: float
    true_peak_dbtp: float
    floor_before_db: float
    floor_after_db: float
    limiter_gr_db: float
    status: str  # "OK" | "WARN" | "FAIL"
    notes: List[str]


@dataclass
class DatasetPrepSummary:
    total_files: int
    total_raw_minutes: float
    total_out_minutes: float
    total_speech_minutes: float
    median_floor_before_db: float
    median_floor_after_db: float
    overall_status: str  # "OK" | "WARN" | "FAIL"
    recommendations: List[str]
    files: List[FilePrepReport]


# ==================== WAV 讀寫與多格式轉檔 ====================


def read_wav_float(path: Path) -> Tuple[np.ndarray, int, int, int]:
    """讀取 PCM (16/24/32-bit) 或 IEEE Float WAV，回傳 (float64 array [N, C], sr, ch, bits)。"""
    data = Path(path).read_bytes()
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError(f"非標準 WAV 檔案：{path}")

    pos = 12
    fmt_tag = channels = sr = bits = None
    pcm_bytes = None
    while pos + 8 <= len(data):
        chunk_id = data[pos : pos + 4]
        chunk_size = struct.unpack_from("<I", data, pos + 4)[0]
        chunk_data = data[pos + 8 : pos + 8 + chunk_size]
        if chunk_id == b"fmt ":
            fmt_tag, channels, sr, _, _, bits = struct.unpack_from("<HHIIHH", chunk_data, 0)
            if fmt_tag == 0xFFFE and len(chunk_data) >= 40:
                fmt_tag = struct.unpack_from("<H", chunk_data, 24)[0]
        elif chunk_id == b"data":
            pcm_bytes = chunk_data
        pos += 8 + chunk_size + (chunk_size % 2)

    if pcm_bytes is None or sr is None or channels is None or bits is None:
        raise ValueError(f"WAV 缺少 fmt 或 data 區塊：{path}")

    if fmt_tag == 1:
        if bits == 16:
            samples = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float64) / 32768.0
        elif bits == 24:
            raw = np.frombuffer(pcm_bytes, dtype=np.uint8).reshape(-1, 3)
            ints = (
                raw[:, 0].astype(np.int32)
                | (raw[:, 1].astype(np.int32) << 8)
                | (raw[:, 2].astype(np.int32) << 16)
            )
            ints = np.where(ints >= 0x800000, ints - 0x1000000, ints)
            samples = ints.astype(np.float64) / 8388608.0
        elif bits == 32:
            samples = np.frombuffer(pcm_bytes, dtype="<i4").astype(np.float64) / 2147483648.0
        else:
            raise ValueError(f"不支援的 PCM 位元深度：{bits}")
    elif fmt_tag == 3 and bits == 32:
        samples = np.frombuffer(pcm_bytes, dtype="<f4").astype(np.float64)
    else:
        raise ValueError(f"不支援的 WAV 格式：fmt={fmt_tag}, bits={bits}")

    n_frames = len(samples) // channels
    return samples[: n_frames * channels].reshape(n_frames, channels), sr, channels, bits


def write_wav_24bit_mono(path: Path, x: np.ndarray, sr: int) -> None:
    """輸出標準 24-bit PCM Mono WAV 檔案。"""
    x_clipped = np.clip(x, -1.0, 1.0 - 1.0 / 8388608.0)
    ints = np.round(x_clipped * 8388607.0).astype(np.int32)
    b0 = (ints & 0xFF).astype(np.uint8)
    b1 = ((ints >> 8) & 0xFF).astype(np.uint8)
    b2 = ((ints >> 16) & 0xFF).astype(np.uint8)
    pcm = np.stack([b0, b1, b2], axis=1).tobytes()

    num_channels = 1
    bits_per_sample = 24
    byte_rate = sr * num_channels * (bits_per_sample // 8)
    block_align = num_channels * (bits_per_sample // 8)
    data_size = len(pcm)
    riff_size = 36 + data_size

    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_size,
        b"WAVE",
        b"fmt ",
        16,
        1,
        num_channels,
        sr,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        data_size,
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + pcm)


def load_audio_as_48k_mono(src_path: Path, ffmpeg_bin: Optional[str] = None) -> Tuple[np.ndarray, int]:
    """
    載入任意音訊／影片檔並標準化為 48 kHz Mono float64 陣列。
    - 若來源已是標準 48 kHz WAV，直接免 ffmpeg 無損讀取（相容 Dual-Mono）。
    - 其餘格式或不同取樣率自動呼叫 ffmpeg 轉檔為 48 kHz / 24-bit Mono。
    """
    src_path = Path(src_path)
    if src_path.suffix.lower() == ".wav":
        try:
            samples, sr, ch, _ = read_wav_float(src_path)
            if sr == TARGET_SR:
                if ch > 1:
                    if np.max(np.abs(samples[:, 0] - samples[:, 1])) < 1e-6:
                        mono = samples[:, 0].copy()
                    else:
                        mono = np.mean(samples, axis=1)
                else:
                    mono = samples[:, 0].copy()
                return mono, TARGET_SR
        except Exception:
            pass

    ff = ffmpeg_bin or shutil.which("ffmpeg")
    if not ff:
        raise FileNotFoundError(
            f"無法直接解析 {src_path.name} 且系統找不到 ffmpeg！請安裝 ffmpeg 後重試。"
        )

    with tempfile.TemporaryDirectory(prefix="vs_conv_") as td:
        tmp_wav = Path(td) / "converted.wav"
        cmd = [
            ff,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(TARGET_SR),
            "-c:a",
            "pcm_s24le",
            str(tmp_wav),
        ]
        subprocess.run(cmd, check=True)
        samples, sr, _, _ = read_wav_float(tmp_wav)
        return samples[:, 0].copy(), sr


# ==================== DSP 濾波、響度、降噪與真峰值限制 ====================


def highpass_butterworth_zero_phase(
    x: np.ndarray,
    sr: int,
    cutoff: float = HPF_CUTOFF_HZ,
    order: int = 2,
) -> np.ndarray:
    """零相位 Butterworth 高通濾波器（order=2 對應 12 dB/oct，消除直流與低頻轟鳴）。"""
    n = len(x)
    nfft = 1 << (n - 1).bit_length()
    freqs = np.fft.rfftfreq(nfft, d=1.0 / sr)
    H = np.zeros_like(freqs)
    nz = freqs > 0
    H[nz] = 1.0 / np.sqrt(1.0 + (cutoff / freqs[nz]) ** (2 * order))
    X = np.fft.rfft(x, n=nfft)
    return np.fft.irfft(X * H, n=nfft)[:n]


def k_weight_48k(x: np.ndarray, sr: int) -> np.ndarray:
    """ITU-R BS.1770-4 規範之 48 kHz K-weighting 雙級 IIR 頻域實作。"""
    if sr != 48000:
        raise ValueError(f"k_weight_48k 專為 48000 Hz 設計，收到 {sr} Hz")

    b1 = np.array([1.53512485958697, -2.69169618940638, 1.19839281085285])
    a1 = np.array([1.0, -1.69065929318241, 0.73248077421585])
    b2 = np.array([1.0, -2.0, 1.0])
    a2 = np.array([1.0, -1.99004745483398, 0.99007225036621])

    n = len(x)
    nfft = 1 << (n + sr - 1).bit_length()
    w = 2.0 * np.pi * np.fft.rfftfreq(nfft, d=1.0)
    z1 = np.exp(-1j * w)
    z2 = z1 * z1

    H1 = (b1[0] + b1[1] * z1 + b1[2] * z2) / (a1[0] + a1[1] * z1 + a1[2] * z2)
    H2 = (b2[0] + b2[1] * z1 + b2[2] * z2) / (a2[0] + a2[1] * z1 + a2[2] * z2)
    X = np.fft.rfft(x, n=nfft)
    return np.fft.irfft(X * (H1 * H2), n=nfft)[:n]


def measure_integrated_lufs(x: np.ndarray, sr: int) -> float:
    """依 ITU-R BS.1770-4 計算積分響度（Integrated Loudness, LUFS）。"""
    y = k_weight_48k(x, sr)
    block_len = int(round(0.400 * sr))
    hop_len = int(round(0.100 * sr))
    if len(y) < block_len:
        z = float(np.mean(y**2))
        return -0.691 + 10.0 * np.log10(max(z, 1e-18))

    n_blocks = (len(y) - block_len) // hop_len + 1
    sq = y * y
    cs = np.concatenate([[0.0], np.cumsum(sq)])
    starts = np.arange(n_blocks) * hop_len
    z_blocks = (cs[starts + block_len] - cs[starts]) / block_len
    l_blocks = -0.691 + 10.0 * np.log10(np.maximum(z_blocks, 1e-18))

    abs_mask = l_blocks > -70.0
    if not np.any(abs_mask):
        return -70.0
    z_abs_mean = float(np.mean(z_blocks[abs_mask]))
    gamma_r = -0.691 + 10.0 * np.log10(max(z_abs_mean, 1e-18)) - 10.0

    rel_mask = abs_mask & (l_blocks > gamma_r)
    if not np.any(rel_mask):
        return -0.691 + 10.0 * np.log10(max(z_abs_mean, 1e-18))
    z_rel_mean = float(np.mean(z_blocks[rel_mask]))
    return -0.691 + 10.0 * np.log10(max(z_rel_mean, 1e-18))


def measure_true_peak_db(x: np.ndarray) -> float:
    """以 4 倍頻域超取樣估算真峰值（True Peak, dBTP）。"""
    seg_len = 65536
    max_tp = 0.0
    for start in range(0, len(x), seg_len):
        seg = x[start : start + seg_len]
        n = len(seg)
        if n < 16:
            max_tp = max(max_tp, float(np.max(np.abs(seg))))
            continue
        X = np.fft.rfft(seg)
        X_up = np.zeros(n * 2 + 1, dtype=np.complex128)
        X_up[: len(X)] = X * 4.0
        x_up = np.fft.irfft(X_up, n=n * 4)
        max_tp = max(max_tp, float(np.max(np.abs(x_up))))
    return 20.0 * np.log10(max(max_tp, 1e-18))


def lookahead_true_peak_limiter(
    x: np.ndarray,
    sr: int,
    ceiling_db: float = TRUE_PEAK_CEILING_DB,
) -> Tuple[np.ndarray, float]:
    """透明前瞻真峰值限制器（保證 True Peak <= ceiling_db）。"""
    ceiling = 10.0 ** (ceiling_db / 20.0)
    internal_ceiling = 10.0 ** ((ceiling_db - 0.35) / 20.0)

    abs_x = np.abs(x)
    if float(np.max(abs_x)) <= internal_ceiling:
        tp = measure_true_peak_db(x)
        if tp <= ceiling_db:
            return x, 0.0

    win = max(1, int(round(0.00025 * sr)))
    n = len(x)
    n_win = (n + win - 1) // win
    padded = np.pad(abs_x, (0, n_win * win - n))
    win_peaks = np.max(padded.reshape(n_win, win), axis=1)
    req_gain = np.minimum(1.0, internal_ceiling / np.maximum(win_peaks, 1e-18))

    look_ahead = int(round(0.005 / 0.00025))
    look_back = 4
    min_gain = req_gain.copy()
    for shift in range(1, look_ahead + 1):
        min_gain[:-shift] = np.minimum(min_gain[:-shift], req_gain[shift:])
    for shift in range(1, look_back + 1):
        min_gain[shift:] = np.minimum(min_gain[shift:], req_gain[:-shift])

    env = np.ones_like(min_gain)
    att_coeff = np.exp(-0.25 / 1.5)
    rel_coeff = np.exp(-0.25 / 70.0)
    cur = 1.0
    for i in range(n_win):
        g = min_gain[i]
        if g < cur:
            cur = min(g, g + (cur - g) * att_coeff)
        else:
            cur = g + (cur - g) * rel_coeff
        env[i] = cur

    centers = (np.arange(n_win) + 0.5) * win
    sample_gain = np.interp(np.arange(n), centers, env)
    y = np.clip(x * sample_gain, -ceiling, ceiling)

    tp_db = measure_true_peak_db(y)
    extra_db = 0.0
    if tp_db > ceiling_db:
        extra_db = ceiling_db - tp_db - 0.05
        y = y * (10.0 ** (extra_db / 20.0))

    max_gr_db = 20.0 * np.log10(max(float(np.min(sample_gain)), 1e-18)) + extra_db
    return y, max_gr_db


def measure_floor_db(x: np.ndarray, sr: int) -> float:
    """量測音檔穩態底噪電平（20ms 幀能量第 5 百分位）。"""
    fl = max(1, int(0.02 * sr))
    nf = len(x) // fl
    if nf < 5:
        return -60.0
    rms = np.sqrt(np.mean(x[: nf * fl].reshape(nf, fl) ** 2, axis=1) + 1e-18)
    db = 20.0 * np.log10(rms)
    nz = db[db > -80.0]
    return float(np.percentile(nz, 5)) if len(nz) > 10 else -60.0


def estimate_active_speech_sec(x: np.ndarray, sr: int) -> float:
    """估算音檔中實際發聲（非靜默）的總秒數。"""
    fl = max(1, int(0.02 * sr))
    nf = len(x) // fl
    if nf < 5:
        return len(x) / float(sr)
    rms = np.sqrt(np.mean(x[: nf * fl].reshape(nf, fl) ** 2, axis=1) + 1e-18)
    db = 20.0 * np.log10(rms)
    floor = measure_floor_db(x, sr)
    p90 = float(np.percentile(db, 90))
    thresh = min(max(floor + 6.0, -48.0), p90 - 15.0)
    return float(np.sum(db > thresh)) * 0.02


def gentle_stationary_denoise(
    x: np.ndarray,
    sr: int,
    max_atten_db: float = MAX_ATTEN_DB,
) -> np.ndarray:
    """純 NumPy 實作時頻雙向平滑 Wiener 穩態降噪（預設最大衰減 -9.5 dB，零水波音）。"""
    n = len(x)
    if n < N_FFT:
        return x.copy()
    pad = N_FFT
    xp = np.pad(x, (pad, pad), mode="reflect")
    win = np.hanning(N_FFT)

    n_frames = 1 + (len(xp) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + (np.arange(n_frames) * HOP)[:, None]
    frames = xp[idx] * win[None, :]
    spec = np.fft.rfft(frames, axis=1)
    mag = np.abs(spec)
    power = mag * mag

    frame_energy = np.mean(power, axis=1)
    q10 = np.percentile(frame_energy, 10)
    quiet_mask = frame_energy <= q10
    if np.sum(quiet_mask) < 5:
        quiet_mask = np.argsort(frame_energy)[: max(5, n_frames // 20)]
    noise_pow = np.median(power[quiet_mask], axis=0)

    p_smooth = power.copy()
    if n_frames >= 3:
        p_smooth[1:-1] = 0.25 * power[:-2] + 0.50 * power[1:-1] + 0.25 * power[2:]
    p_sf = p_smooth.copy()
    p_sf[:, 1:-1] = 0.20 * p_smooth[:, :-2] + 0.60 * p_smooth[:, 1:-1] + 0.20 * p_smooth[:, 2:]

    g_floor = 10.0 ** (-max_atten_db / 20.0)
    snr_post = p_sf / (noise_pow[None, :] + 1e-18)
    gain = np.maximum(g_floor, (snr_post - OVER_SUBTRACT) / (snr_post + 1e-18))
    if n_frames >= 3:
        gain[1:-1] = 0.25 * gain[:-2] + 0.50 * gain[1:-1] + 0.25 * gain[2:]

    spec_clean = spec * gain
    rec_frames = np.fft.irfft(spec_clean, n=N_FFT, axis=1) * win[None, :]

    out_len = (n_frames - 1) * HOP + N_FFT
    out = np.zeros(out_len, dtype=np.float64)
    norm = np.zeros(out_len, dtype=np.float64)
    w2 = win * win
    for i in range(n_frames):
        st = i * HOP
        out[st : st + N_FFT] += rec_frames[i]
        norm[st : st + N_FFT] += w2

    out = out / np.maximum(norm, 1e-12)
    return out[pad : pad + n]


def trim_lead_trail(x: np.ndarray, sr: int) -> Tuple[np.ndarray, float, float]:
    """修剪首尾多餘靜音，保留自然氣口並加 15ms 餘弦淡入淡出。"""
    fl = max(1, int(round(0.020 * sr)))
    nf = len(x) // fl
    if nf < 5:
        return x, 0.0, 0.0
    frames = x[: nf * fl].reshape(nf, fl)
    rms_db = 20.0 * np.log10(np.sqrt(np.mean(frames**2, axis=1)) + 1e-18)
    noise_p05 = float(np.percentile(rms_db, 5))
    thresh = noise_p05 + 6.0

    active = np.where(rms_db > thresh)[0]
    if len(active) == 0:
        return x, 0.0, 0.0

    first_speech = active[0] * 0.020
    last_speech = (active[-1] + 1) * 0.020
    dur = len(x) / float(sr)

    start_sec = max(0.0, first_speech - LEAD_PAD_SEC)
    end_sec = min(dur, last_speech + TRAIL_PAD_SEC)

    s0 = int(round(start_sec * sr))
    s1 = int(round(end_sec * sr))
    y = x[s0:s1].copy()

    fade_n = min(int(round((FADE_MS / 1000.0) * sr)), len(y) // 4)
    if fade_n > 0:
        t = np.linspace(0.0, np.pi, fade_n)
        win = 0.5 * (1.0 - np.cos(t))
        y[:fade_n] *= win
        y[-fade_n:] *= win[::-1]

    return y, start_sec, dur - end_sec


# ==================== 單檔與資料夾批次處理＋健康度診斷 ====================


def process_single_file(
    src_path: Path,
    dst_wav: Path,
    enable_denoise: bool = True,
    target_lufs: float = TARGET_LUFS,
    true_peak_db: float = TRUE_PEAK_CEILING_DB,
    ffmpeg_bin: Optional[str] = None,
) -> FilePrepReport:
    """對單一原始錄音檔執行轉檔、健檢、80Hz HPF、溫和穩態降噪與 -16 LUFS 母帶化。"""
    src_path = Path(src_path)
    dst_wav = Path(dst_wav)

    mono, sr = load_audio_as_48k_mono(src_path, ffmpeg_bin=ffmpeg_bin)
    raw_dur = len(mono) / float(sr)
    peak_amp = float(np.max(np.abs(mono))) if len(mono) > 0 else 0.0
    peak_dbfs = 20.0 * np.log10(max(peak_amp, 1e-18))
    clip_ratio_pct = float(np.mean(np.abs(mono) >= 0.999) * 100.0) if len(mono) > 0 else 0.0

    # 1. 去直流偏移 ＋ 80 Hz 高通
    mono = mono - float(np.mean(mono))
    hp = highpass_butterworth_zero_phase(mono, sr, cutoff=HPF_CUTOFF_HZ, order=2)

    # 2. 在統一 -16 LUFS 基準下量測降噪前底噪
    raw_lufs = measure_integrated_lufs(hp, sr)
    pre_norm = hp * (10.0 ** ((target_lufs - raw_lufs) / 20.0))
    floor_before = measure_floor_db(pre_norm, sr)

    # 3. 溫和穩態降噪（最大 -9.5 dB）
    work = gentle_stationary_denoise(pre_norm, sr) if enable_denoise else pre_norm

    # 4. 修剪首尾空白
    trimmed, _, _ = trim_lead_trail(work, sr)

    # 5. 精準正規化至 target_lufs (±0.03 LU) ＋ 前瞻真峰值限制器
    cur_lufs = measure_integrated_lufs(trimmed, sr)
    gain_db = target_lufs - cur_lufs
    norm = trimmed * (10.0 ** (gain_db / 20.0))
    limited, gr_db = lookahead_true_peak_limiter(norm, sr, ceiling_db=true_peak_db)
    final_lufs = measure_integrated_lufs(limited, sr)

    for _ in range(3):
        if abs(final_lufs - target_lufs) <= 0.03:
            break
        gain_db += target_lufs - final_lufs
        norm = trimmed * (10.0 ** (gain_db / 20.0))
        limited, gr_db = lookahead_true_peak_limiter(norm, sr, ceiling_db=true_peak_db)
        final_lufs = measure_integrated_lufs(limited, sr)

    tp_db = measure_true_peak_db(limited)
    floor_after = measure_floor_db(limited, sr)
    out_dur = len(limited) / float(sr)
    speech_dur = estimate_active_speech_sec(limited, sr)

    write_wav_24bit_mono(dst_wav, limited, sr)

    # 6. 單檔聲學健康度判定
    notes: List[str] = []
    status = "OK"
    if clip_ratio_pct > 0.1:
        status = "FAIL"
        notes.append(f"削波爆音過高（{clip_ratio_pct:.2f}%），建議拉遠麥克風重錄")
    elif clip_ratio_pct > 0.01:
        status = "WARN"
        notes.append(f"輕微削波（{clip_ratio_pct:.3f}%）")

    if floor_before > -35.0:
        status = "FAIL"
        notes.append(f"原始底噪偏高（{floor_before:.1f} dB），疑有冷氣／風扇聲，可能影響擬真度")
    elif floor_before > -42.0:
        if status == "OK":
            status = "WARN"
        notes.append(f"輕微環境底噪（{floor_before:.1f} → {floor_after:.1f} dB），已溫和壓抑")

    if speech_dur < 5.0:
        status = "FAIL"
        notes.append(f"有效語音過短（僅 {speech_dur:.1f}s）")

    if not notes:
        notes.append("聲學品質優良")

    return FilePrepReport(
        source_name=src_path.name,
        output_name=dst_wav.name,
        raw_duration_sec=round(raw_dur, 2),
        out_duration_sec=round(out_dur, 2),
        speech_duration_sec=round(speech_dur, 2),
        peak_dbfs=round(peak_dbfs, 2),
        clip_ratio_pct=round(clip_ratio_pct, 4),
        raw_lufs=round(raw_lufs, 2),
        final_lufs=round(final_lufs, 2),
        true_peak_dbtp=round(tp_db, 2),
        floor_before_db=round(floor_before, 1),
        floor_after_db=round(floor_after, 1),
        limiter_gr_db=round(gr_db, 2),
        status=status,
        notes=notes,
    )


def discover_media_files(raw_dir: Path) -> List[Path]:
    """掃描資料夾內全部支援之音訊／影片檔，按檔名穩定排序。"""
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        return []
    return sorted(
        p
        for p in raw_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_MEDIA_EXTS
    )


def process_audio_folder(
    raw_dir: Path,
    out_dir: Path,
    enable_denoise: bool = True,
    ffmpeg_bin: Optional[str] = None,
    save_report_json: bool = True,
) -> DatasetPrepSummary:
    """批次處理使用者上傳資料夾內全部錄音檔，輸出清理後 WAV 與完整紅黃綠燈健檢摘要。"""
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    media_files = discover_media_files(raw_dir)
    if not media_files:
        raise FileNotFoundError(
            f"在 {raw_dir} 找不到任何支援的音訊或影片檔（支援格式：{sorted(SUPPORTED_MEDIA_EXTS)}）"
        )

    reports: List[FilePrepReport] = []
    used_stems: Dict[str, int] = {}

    for src in media_files:
        stem = src.stem
        cnt = used_stems.get(stem, 0)
        used_stems[stem] = cnt + 1
        out_name = f"{stem}.wav" if cnt == 0 else f"{stem}_{cnt}.wav"
        rep = process_single_file(
            src,
            out_dir / out_name,
            enable_denoise=enable_denoise,
            ffmpeg_bin=ffmpeg_bin,
        )
        reports.append(rep)
        badge = {"OK": "[綠燈]", "WARN": "[黃燈]", "FAIL": "[紅燈]"}[rep.status]
        print(
            f"{badge} {rep.source_name:22s} | {rep.raw_duration_sec:6.1f}s -> {rep.out_duration_sec:6.1f}s "
            f"(有效 {rep.speech_duration_sec:5.1f}s) | 底噪 {rep.floor_before_db:5.1f}->{rep.floor_after_db:5.1f} dB "
            f"| {rep.final_lufs:6.2f} LUFS | {'；'.join(rep.notes)}",
            flush=True,
        )

    total_raw_min = sum(r.raw_duration_sec for r in reports) / 60.0
    total_out_min = sum(r.out_duration_sec for r in reports) / 60.0
    total_speech_min = sum(r.speech_duration_sec for r in reports) / 60.0
    med_before = float(np.median([r.floor_before_db for r in reports]))
    med_after = float(np.median([r.floor_after_db for r in reports]))

    recs: List[str] = []
    overall = "OK"
    if total_speech_min < 5.0:
        overall = "FAIL"
        recs.append(f"總有效發聲時長僅 {total_speech_min:.1f} 分鐘（建議至少 8～15 分鐘，太短易音色不穩）")
    elif total_speech_min < 10.0:
        overall = "WARN"
        recs.append(f"總有效發聲時長 {total_speech_min:.1f} 分鐘（已可訓練，若補滿 12～15 分鐘表現更佳）")

    fail_cnt = sum(1 for r in reports if r.status == "FAIL")
    warn_cnt = sum(1 for r in reports if r.status == "WARN")
    if fail_cnt > 0:
        overall = "FAIL"
        recs.append(f"有 {fail_cnt} 支音檔亮紅燈（高底噪或爆音），建議先替換或於更安靜環境補錄")
    elif warn_cnt > 0 and overall == "OK":
        overall = "WARN"
        recs.append(f"有 {warn_cnt} 支音檔亮黃燈，系統已套用溫和降噪壓低底噪至中位數 {med_after:.1f} dB")

    if not recs:
        recs.append(
            f"母帶聲學狀態極佳！總有效語音 {total_speech_min:.1f} 分鐘、底噪中位數 {med_after:.1f} dB，可直接進入切片與訓練。"
        )

    summary = DatasetPrepSummary(
        total_files=len(reports),
        total_raw_minutes=round(total_raw_min, 2),
        total_out_minutes=round(total_out_min, 2),
        total_speech_minutes=round(total_speech_min, 2),
        median_floor_before_db=round(med_before, 1),
        median_floor_after_db=round(med_after, 1),
        overall_status=overall,
        recommendations=recs,
        files=reports,
    )

    if save_report_json:
        (out_dir / "prep_report.json").write_text(
            json.dumps(asdict(summary), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    return summary
