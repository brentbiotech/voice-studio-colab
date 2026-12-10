"""
VoiceStudio-Colab 個人聲音模型註冊、自動掃描與設定檔建置模組
================================================================
功能：
1. 掃描 Google Drive `02_models/` 下全部已就緒（含 voice_profile.json）與待初始化之聲音模型。
2. 支援已擁有本機 GPT-SoVITS v2Pro+ 權重的使用者，將 `.ckpt`、`.pth` 與 `ref_*.wav` 上傳至
   Drive 後一鍵自動掃描並產生標準 `voice_profile.json`（並相容自動解析 `ref_texts.txt`）。
3. 提供表單自訂破音字字串解析器（`原詞=讀音, 原詞2=讀音2`）。
"""

from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from voice_studio.paths import StudioPaths

# 預設 4 段式語氣的語速與溫度建議
DEFAULT_TONE_PRESETS: Dict[str, Tuple[float, float]] = {
    "輕鬆聊天": (1.00, 0.72),
    "俐落專業": (1.02, 0.68),
    "沉穩溫暖": (0.98, 0.68),
    "短影音高能": (1.04, 0.72),
}


def list_available_voices(paths: StudioPaths) -> Tuple[List[str], List[str]]:
    """
    掃描 `02_models/` 目錄，回傳：
      (ready_voices, pending_voices)
      - ready_voices: 已含 `voice_profile.json` 可直接配音的聲音名稱清單
      - pending_voices: 已有資料夾與權重，但尚未產生 `voice_profile.json` 的聲音名稱清單
    """
    ready: List[str] = []
    pending: List[str] = []
    if not paths.models_root.exists():
        return ready, pending

    for d in sorted(paths.models_root.iterdir()):
        if not d.is_dir() or d.name.startswith("."):
            continue
        if (d / "voice_profile.json").exists():
            ready.append(d.name)
        else:
            has_w = bool(_glob_ci_recursive(d, ".ckpt") or _glob_ci_recursive(d, ".pth"))
            if has_w:
                pending.append(d.name)
    return ready, pending


def parse_ref_texts_file(ref_texts_path: Path) -> Dict[str, Tuple[str, str]]:
    """
    解析 `ref_texts.txt`（支援本機 v2 / v3 兩種常見格式）：
      格式 A（5 欄）：語氣 | 檔名 | 來源切片 | 時長 | 對應繁體中文參考文本
      格式 B（3 欄）：檔名 | 時長 | 對應繁體中文參考文本
      格式 C（2 欄）：檔名 | 對應繁體中文參考文本
    回傳：{ref_audio_filename: (profile_name, prompt_text)}
    """
    mapping: Dict[str, Tuple[str, str]] = {}
    if not ref_texts_path.exists():
        return mapping

    for raw in ref_texts_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "|" not in line:
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 5 and parts[1].lower().endswith(".wav"):
            prof_name, fname, prompt_txt = parts[0], parts[1], parts[-1]
            mapping[fname] = (prof_name, prompt_txt)
        elif len(parts) >= 2 and parts[0].lower().endswith(".wav"):
            fname = parts[0]
            prompt_txt = parts[-1]
            prof_name = Path(fname).stem
            if prof_name.startswith("ref_"):
                prof_name = prof_name[4:]
            mapping[fname] = (prof_name, prompt_txt)
    return mapping


def parse_custom_fixes(raw_str: str) -> Dict[str, str]:
    """
    將 Colab 表單輸入的自訂破音字字串轉為 dict。
    範例：`"重複=重覆, 給付=幾付, ETF=E T F"` 或以換行分隔。
    """
    fixes: Dict[str, str] = {}
    if not raw_str or not raw_str.strip():
        return fixes
    tokens = re.split(r"[,，\n;；]+", raw_str.strip())
    for tok in tokens:
        tok = tok.strip()
        if not tok:
            continue
        m = re.match(r"^(.+?)\s*(?:=|->|→|[:：])\s*(.+)$", tok)
        if m:
            src, dst = m.group(1).strip(), m.group(2).strip()
            if src and dst:
                fixes[src] = dst
    return fixes


def _glob_ci_recursive(root: Path, suffix: str) -> List[Path]:
    """大小寫不敏感遞迴掃描特定副檔名（排除隱藏檔與 checkpoints）。"""
    suf = suffix.lower()
    found: List[Path] = []
    if not root.exists():
        return found
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name.startswith("."):
            continue
        if "checkpoints" in p.parts:
            continue
        if p.suffix.lower() == suf:
            found.append(p)
    return found


def _format_dir_tree_hint(paths: StudioPaths, voice_name: str) -> str:
    """產出友善診斷文字，列出目前 Drive 實際看得到的資料夾與檔案。"""
    lines = [f"[目錄診斷] 檢查位置：{paths.models_root}"]
    if paths.models_root.exists():
        siblings = sorted(p.name for p in paths.models_root.iterdir() if p.is_dir())
        lines.append(f"  - 02_models/ 下目前看得到的資料夾：{siblings if siblings else '（空）'}")
    vdir = paths.model_dir(voice_name)
    if vdir.exists():
        all_files = sorted(str(p.relative_to(vdir)) for p in vdir.rglob("*") if p.is_file())
        lines.append(f"  - {voice_name}/ 底下目前看得到的檔案：{all_files[:20] if all_files else '（空，若剛上傳請稍等 15 秒待 Google Drive 同步完成）'}")
    return "\n".join(lines)


def create_voice_profile_from_folder(
    paths: StudioPaths,
    voice_name: str,
    ref_text_overrides: Optional[Dict[str, str]] = None,
    default_profile: Optional[str] = None,
    en_anchor_profile: Optional[str] = None,
    gpt_filename: Optional[str] = None,
    sovits_filename: Optional[str] = None,
) -> Path:
    """
    自動掃描 `02_models/<voice_name>/weights/` 與 `ref_audios/` 並產生標準 `voice_profile.json`。
    具備防呆容錯：若使用者不小心把 `.ckpt`/`.pth` 或 `ref_*.wav` 直接放在 `<voice_name>/` 根目錄
    （或大小寫不同的子資料夾），會自動歸位到標準 `weights/` 與 `ref_audios/` 目錄。
    """
    paths.ensure_drive_layout(voice_name=voice_name)
    vdir = paths.model_dir(voice_name)
    weights_dir = paths.model_weights_dir(voice_name)
    ref_dir = paths.model_ref_audios_dir(voice_name)

    # 防呆自動歸位：若 weights/ 內沒有，就往整個 <voice_name>/ 遞迴找並移至 weights/
    ckpts = sorted(weights_dir.glob("*.ckpt"))
    if not ckpts:
        for cand in _glob_ci_recursive(vdir, ".ckpt"):
            dst = weights_dir / cand.name
            if cand.resolve() != dst.resolve():
                cand.replace(dst)
                print(f"[自動歸位] 已移動 GPT 權重至 weights/：{cand.name}", flush=True)
        ckpts = sorted(weights_dir.glob("*.ckpt"))

    pths = sorted(weights_dir.glob("*.pth"))
    if not pths:
        for cand in _glob_ci_recursive(vdir, ".pth"):
            dst = weights_dir / cand.name
            if cand.resolve() != dst.resolve():
                cand.replace(dst)
                print(f"[自動歸位] 已移動 SoVITS 權重至 weights/：{cand.name}", flush=True)
        pths = sorted(weights_dir.glob("*.pth"))

    if gpt_filename is None:
        if not ckpts:
            hint = _format_dir_tree_hint(paths, voice_name)
            raise FileNotFoundError(
                f"在 {weights_dir}（及整個 {vdir}）找不到任何 GPT 權重檔（*.ckpt）！\n{hint}"
            )
        # 優先挑 e8（實測最穩），其次取最後一顆
        e8 = [p for p in ckpts if "-e8." in p.name or "_e8." in p.name]
        gpt_filename = (e8[-1] if e8 else ckpts[-1]).name
    if sovits_filename is None:
        if not pths:
            hint = _format_dir_tree_hint(paths, voice_name)
            raise FileNotFoundError(
                f"在 {weights_dir}（及整個 {vdir}）找不到任何 SoVITS 權重檔（*.pth）！\n{hint}"
            )
        e10 = [p for p in pths if "_e10_" in p.name or "-e10" in p.name]
        sovits_filename = (e10[-1] if e10 else pths[-1]).name

    wavs = sorted(ref_dir.glob("*.wav"))
    if not wavs:
        for cand in _glob_ci_recursive(vdir, ".wav"):
            if "candidates" in cand.parts:
                continue
            dst = ref_dir / cand.name
            if cand.resolve() != dst.resolve():
                cand.replace(dst)
                print(f"[自動歸位] 已移動參考音至 ref_audios/：{cand.name}", flush=True)
        wavs = sorted(ref_dir.glob("*.wav"))
    if not wavs:
        hint = _format_dir_tree_hint(paths, voice_name)
        raise FileNotFoundError(
            f"在 {ref_dir}（及整個 {vdir}）找不到任何參考音檔（*.wav）！\n{hint}"
        )

    # 若 ref_texts.txt 放在根目錄也自動歸位
    if not (ref_dir / "ref_texts.txt").exists() and (vdir / "ref_texts.txt").exists():
        (vdir / "ref_texts.txt").replace(ref_dir / "ref_texts.txt")
        print("[自動歸位] 已移動 ref_texts.txt 至 ref_audios/", flush=True)

    txt_map = parse_ref_texts_file(ref_dir / "ref_texts.txt")
    overrides = ref_text_overrides or {}

    ref_profiles: Dict[str, dict] = {}
    for w in wavs:
        fname = w.name
        stem = w.stem[4:] if w.stem.startswith("ref_") else w.stem
        if fname in txt_map:
            prof_name, prompt_txt = txt_map[fname]
        else:
            prof_name = stem
            prompt_txt = ""

        if fname in overrides:
            prompt_txt = overrides[fname]
        elif prof_name in overrides:
            prompt_txt = overrides[prof_name]

        speed, temp = DEFAULT_TONE_PRESETS.get(prof_name, (1.00, 0.70))
        ref_profiles[prof_name] = {
            "ref_audio_filename": fname,
            "prompt_text": prompt_txt,
            "prompt_lang": "zh",
            "speed_factor": speed,
            "temperature": temp,
        }

    if default_profile is None or default_profile not in ref_profiles:
        default_profile = "俐落專業" if "俐落專業" in ref_profiles else next(iter(ref_profiles.keys()))
    if en_anchor_profile is None or en_anchor_profile not in ref_profiles:
        en_anchor_profile = default_profile

    profile_data = {
        "voice_name": voice_name,
        "schema_version": "1.0",
        "default_profile": default_profile,
        "en_anchor_profile": en_anchor_profile,
        "weights": {
            "gpt_filename": gpt_filename,
            "sovits_filename": sovits_filename,
        },
        "ref_profiles": ref_profiles,
        "pronunciation_fixes_zh": {
            "重複": "重覆",
            "垃圾": "樂色",
            "給付": "幾付",
        },
        "pronunciation_fixes_en": {},
    }

    out_path = paths.model_profile_path(voice_name)
    out_path.write_text(json.dumps(profile_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[OK] 已建立標準聲音設定檔：{out_path}", flush=True)
    print(f"     GPT：{gpt_filename} | SoVITS：{sovits_filename} | 語氣數：{len(ref_profiles)} ({list(ref_profiles.keys())})", flush=True)
    missing_txt = [k for k, v in ref_profiles.items() if not v["prompt_text"].strip()]
    if missing_txt:
        print(f"     [提醒] 以下語氣尚未填寫 prompt_text，請補齊以確保最佳發音：{missing_txt}", flush=True)
    return out_path


def _copy_if_changed(src: Path, dst: Path) -> bool:
    """檔案不存在或大小不同時才複製，避免同執行階段重複搬運大檔。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return False
    shutil.copy2(src, dst)
    return True


def stage_voice_model_to_local(paths: StudioPaths, voice_name: str) -> Path:
    """
    將個人 Google Drive 中的聲音模型（僅複製現役 GPT/SoVITS 權重 ＋ 參考音 ＋ voice_profile.json）
    暫存至 Colab 本地高速 SSD（`/content/voice_studio_runtime/work/active_models/<voice_name>/`），
    徹底消除推論載入與切換四段語氣時的 Google Drive FUSE I/O 延遲。
    回傳本地 SSD 上之 `voice_profile.json` 路徑。
    """
    src_profile = paths.model_profile_path(voice_name)
    if not src_profile.exists():
        raise FileNotFoundError(f"找不到聲音設定檔：{src_profile}")

    vp = json.loads(src_profile.read_text(encoding="utf-8"))
    src_model_dir = src_profile.parent
    local_model_dir = paths.local_work_dir / "active_models" / voice_name

    # 若來源與本地目錄相同（例如本機測試），直接回傳免複製
    if src_model_dir.resolve() == local_model_dir.resolve():
        return src_profile

    t0 = time.time()
    copied = 0
    local_profile = local_model_dir / "voice_profile.json"
    if _copy_if_changed(src_profile, local_profile):
        copied += 1

    # 僅複製設定檔指定的現役 GPT / SoVITS 權重（約 ~260 MB），不搬運 checkpoints
    src_w_dir = src_model_dir / "weights"
    dst_w_dir = local_model_dir / "weights"
    for key in ("gpt_filename", "sovits_filename"):
        fname = vp.get("weights", {}).get(key, "")
        if fname:
            src_w = src_w_dir / fname
            if src_w.exists() and _copy_if_changed(src_w, dst_w_dir / fname):
                copied += 1

    # 複製所有參考音檔（約 ~5 MB），讓語氣切換 100% 零 Drive FUSE 延遲
    src_ref_dir = src_model_dir / "ref_audios"
    dst_ref_dir = local_model_dir / "ref_audios"
    if src_ref_dir.exists():
        for wav in sorted(src_ref_dir.glob("*.wav")):
            if _copy_if_changed(wav, dst_ref_dir / wav.name):
                copied += 1

    if copied > 0:
        print(
            f"[本地 SSD 加速] 已將「{voice_name}」同步至高速 SSD（搬運 {copied} 檔，耗時 {time.time() - t0:.1f}s）",
            flush=True,
        )
    else:
        print(f"[本地 SSD 加速] 「{voice_name}」已在本地 SSD 就緒，免重複複製。", flush=True)
    return local_profile
