"""
VoiceStudio-Colab 黃金參考音聲學評分與 4 風格自動挑選引擎
============================================================
徹底取代原本人工寫死 `unit01_06.wav` 的挑選方式，針對任意使用者的切片語料：
1. 依時長（黃金區間 5.0~8.5s）、底噪 dB、句內停頓與語速計算客觀聲學品質分數（0~100）。
2. 同時相容「提詞腳本帶 `ref_tag` 標記」與「完全自由錄音（依語速、能量與標點自動分群）」，
   自動選出 4 支不重複的黃金參考音：`俐落專業`（萬用主力）、`輕鬆聊天`、`沉穩溫暖`、`短影音高能`。
3. 統一套用 15ms 餘弦淡入淡出 ＋ -16.0 LUFS ＋ -1.0 dBTP 精修輸出，並寫出 `ref_texts.txt`
   供 `model_registry.create_voice_profile_from_folder()` 無縫封裝成 `voice_profile.json`！
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from voice_studio.audio_prep import (
    lookahead_true_peak_limiter,
    measure_floor_db,
    measure_integrated_lufs,
    measure_true_peak_db,
    read_wav_float,
    write_wav_24bit_mono,
)

TARGET_TONES = ["俐落專業", "輕鬆聊天", "沉穩溫暖", "短影音高能"]


def score_slice_as_reference(rec: Dict[str, Any]) -> float:
    """為單條切片計算黃金參考音聲學品質分數（滿分 100，越高越適合當參考音）。"""
    dur = float(rec.get("duration_sec", 0.0))
    fl = float(rec.get("floor_db", -40.0))
    cps = float(rec.get("chars_per_sec", 4.0))
    gap = float(rec.get("max_internal_silence_sec", 0.0))
    txt = str(rec.get("text", "")).strip()

    score = 100.0

    # 1. 時長（GPT-SoVITS 最佳參考音為 5.0 ~ 8.5 秒；嚴禁 < 3.0s 或 > 9.8s）
    if 5.0 <= dur <= 8.5:
        pass
    elif 4.0 <= dur < 5.0:
        score -= (5.0 - dur) * 12.0
    elif 8.5 < dur <= 9.6:
        score -= (dur - 8.5) * 10.0
    else:
        score -= 40.0

    # 2. 底噪（越安靜越好，<= -50 dB 滿分）
    if fl > -50.0:
        score -= min(30.0, (fl - (-50.0)) * 1.4)

    # 3. 句內停頓（<= 0.40s 滿分，越長越容易造成推論拖拍）
    if gap > 0.40:
        score -= min(25.0, (gap - 0.40) * 35.0)

    # 4. 語速（3.4 ~ 5.4 字/秒最自然穩定）
    if cps < 3.4:
        score -= min(18.0, (3.4 - cps) * 10.0)
    elif cps > 5.4:
        score -= min(18.0, (cps - 5.4) * 8.0)

    # 5. 文字完整性獎勵
    if not txt or len(txt) < 10:
        score -= 20.0
    elif txt[-1] in "。！？":
        score += 2.0

    return round(max(0.0, score), 2)


def _pick_best_for_tone(
    tone: str,
    scored: List[Tuple[float, Dict[str, Any]]],
    used_ids: Set[str],
    median_cps: float,
    median_rms: float,
) -> Dict[str, Any]:
    """依指定語氣從候選池挑出最適合且未重複的切片。"""
    avail = [(sc, r) for (sc, r) in scored if r["slice_id"] not in used_ids]
    if not avail:
        # 極端情況（切片數 < 4）：安全複用全域最高分王牌句
        return scored[0][1]

    # 1. 若有提詞腳本標註同語氣的 ref_tag，優先從中挑最高分
    tagged = [(sc, r) for (sc, r) in avail if r.get("ref_tag") == tone and sc >= 55.0]
    if tagged:
        return max(tagged, key=lambda x: x[0])[1]

    # 2. 通用自動分群（只在前 50% 高分池內挑選，確保音質底線）
    top_k = max(4, len(avail) // 2)
    pool = avail[:top_k]

    def _tone_bonus(sc: float, r: Dict[str, Any]) -> float:
        cps = float(r.get("chars_per_sec", median_cps))
        rms = float(r.get("rms_db", median_rms))
        dur = float(r.get("duration_sec", 6.0))
        txt = str(r.get("text", ""))

        if tone == "俐落專業":
            # 最重視聲學底線穩定與中性清晰語速
            return sc - abs(cps - 4.4) * 2.5
        if tone == "短影音高能":
            # 偏好帶驚嘆號／問號、能量與語速相對較高且俐落
            exclam = 8.0 if ("！" in txt or "!" in txt) else (4.0 if ("？" in txt or "?" in txt) else 0.0)
            return sc + exclam + (rms - median_rms) * 2.5 + max(0.0, cps - median_cps) * 4.0
        if tone == "沉穩溫暖":
            # 偏好語速較沉穩、不帶驚嘆號、句長飽滿（6~8.5s）
            calm_pen = -6.0 if ("！" in txt or "!" in txt) else 2.0
            dur_bonus = 4.0 if 6.0 <= dur <= 8.5 else 0.0
            return sc + calm_pen + dur_bonus + max(0.0, median_cps - cps) * 4.0
        # 輕鬆聊天：貼近中位數自然語速與能量
        return sc - abs(cps - median_cps) * 3.0 - abs(rms - median_rms) * 1.5

    return max(pool, key=lambda item: _tone_bonus(item[0], item[1]))[1]


def master_single_ref_wav(src_wav: Path, dst_wav: Path) -> Tuple[float, float, float, float]:
    """對單支參考音套用 15ms 淡入淡出 ＋ -16.0 LUFS ＋ -1.0 dBTP 精修輸出。"""
    samples, sr, _, _ = read_wav_float(src_wav)
    x = samples[:, 0].copy()
    fn = min(int(round(0.015 * sr)), len(x) // 4)
    if fn > 0:
        w = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fn)))
        x[:fn] *= w
        x[-fn:] *= w[::-1]

    lufs = measure_integrated_lufs(x, sr)
    x = x * (10.0 ** ((-16.0 - lufs) / 20.0))
    x, _ = lookahead_true_peak_limiter(x, sr, ceiling_db=-1.0)
    final_lufs = measure_integrated_lufs(x, sr)
    tp = measure_true_peak_db(x)
    fl = measure_floor_db(x, sr)
    dur = len(x) / float(sr)
    write_wav_24bit_mono(dst_wav, x, sr)
    return dur, fl, final_lufs, tp


def select_and_export_ref_audios(
    slices_meta_path: Path,
    ref_out_dir: Path,
    manual_overrides: Optional[Dict[str, str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    從 `slices_meta.json` 自動評分並產出 4 組黃金參考音（支援使用者指定 `manual_overrides`，
    格式：`{"短影音高能": "unit01_012"}` 依 slice_id 覆寫特定語氣）。
    同步輸出：
      - `ref_out_dir/ref_<語氣>.wav`
      - `ref_out_dir/ref_texts.txt`
      - `ref_out_dir/ref_selection_report.json`（含前 12 名高分候選，供 Notebook 試聽替換）
    """
    metas: List[Dict[str, Any]] = json.loads(Path(slices_meta_path).read_text(encoding="utf-8"))
    if not metas:
        raise ValueError(f"切片清單為空，無法挑選參考音：{slices_meta_path}")

    ref_out_dir = Path(ref_out_dir)
    ref_out_dir.mkdir(parents=True, exist_ok=True)

    scored = sorted(
        [(score_slice_as_reference(m), m) for m in metas],
        key=lambda x: x[0],
        reverse=True,
    )
    by_id = {m["slice_id"]: (sc, m) for sc, m in scored}
    median_cps = float(np.median([float(m.get("chars_per_sec", 4.2)) for m in metas]))
    median_rms = float(np.median([float(m.get("rms_db", -18.0)) for m in metas]))

    overrides = manual_overrides or {}
    used_ids: Set[str] = set()
    selected: Dict[str, Dict[str, Any]] = {}
    ref_lines = [
        "# VoiceStudio-Colab 自動推薦之黃金參考音對照表",
        "# 格式：語氣 | 檔名 | 來源切片 | 時長 | 對應繁體中文參考文本",
        "",
    ]

    for tone in TARGET_TONES:
        if tone in overrides and overrides[tone] in by_id:
            sc, chosen = by_id[overrides[tone]]
        else:
            chosen = _pick_best_for_tone(tone, scored, used_ids, median_cps, median_rms)
            sc = score_slice_as_reference(chosen)

        used_ids.add(chosen["slice_id"])
        out_fname = f"ref_{tone}.wav"
        dst_wav = ref_out_dir / out_fname
        dur, fl, lufs, tp = master_single_ref_wav(Path(chosen["wav_path"]), dst_wav)

        selected[tone] = {
            "tone": tone,
            "ref_audio_filename": out_fname,
            "ref_audio_path": str(dst_wav.resolve()),
            "source_slice_id": chosen["slice_id"],
            "source_wav": chosen["wav_filename"],
            "score": sc,
            "duration_sec": round(dur, 2),
            "floor_db": round(fl, 1),
            "lufs": round(lufs, 2),
            "true_peak_dbtp": round(tp, 2),
            "prompt_text": chosen["text"],
        }
        ref_lines.append(
            f"{tone} | {out_fname} | {chosen['wav_filename']} | {dur:.2f}s | {chosen['text']}"
        )
        print(
            f"  [推薦參考音] {tone:5s} -> {chosen['slice_id']:16s} (分數 {sc:5.1f} | {dur:4.2f}s | 底噪 {fl:5.1f} dB) | {chosen['text'][:24]}",
            flush=True,
        )

    (ref_out_dir / "ref_texts.txt").write_text("\n".join(ref_lines) + "\n", encoding="utf-8")

    top_candidates = [
        {
            "slice_id": m["slice_id"],
            "wav_path": m["wav_path"],
            "score": sc,
            "duration_sec": m["duration_sec"],
            "floor_db": m["floor_db"],
            "chars_per_sec": m["chars_per_sec"],
            "text": m["text"],
        }
        for sc, m in scored[:12]
    ]
    report = {
        "selected": selected,
        "top_candidates": top_candidates,
    }
    (ref_out_dir / "ref_selection_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return selected
