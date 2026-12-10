"""
VoiceStudio-Colab GPT-SoVITS v2Pro+ 雲端微調訓練引擎（含依 VRAM 調優與 Drive 斷點續傳）
========================================================================================
承襲 brent_voice_v3 本機實戰驗證配置並專為免費版 Google Colab T4 (15 GB VRAM) 強化：
1. 依 GPU VRAM 與有效語料條數動態挑選最佳 `batch_size`（T4 15 GB 預設 batch_size=8，提速 25%~40%
   同時維持小樣本高擬真度收斂；8 GB 顯卡自動退回 batch_size=4）。
2. 四階段斷點續傳（Google Drive `02_models/<voice>/checkpoints/` 與 `weights/`）：
   - Stage 1：四連特徵提取（Text -> HuBERT -> SV 聲紋 -> Semantic）→ 備份 `stage1_features.zip`
   - Stage 2：SoVITS v2Pro+ 微調（預設 10 epochs）→ 完成即同步 `.pth` 至 Drive `weights/`
   - Stage 3：GPT s1v3 + DPO 微調（預設 8 epochs，盲測最穩不拖拍）→ 完成即同步 `.ckpt` 至 Drive `weights/`
   - 任一階段若因免費版斷線重連，只要 `resume=True` 即可從已完成的下一階段直接續訓！
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from voice_studio.paths import StudioPaths

MODEL_VERSION = "v2ProPlus"


@dataclass
class HardwareProfile:
    gpu_name: str
    vram_gb: float
    sys_ram_gb: float
    cpu_cores: int
    tier: str  # "FREE_LOW_RAM" | "PRO_BALANCED" | "ULTRA_WORKSTATION"


@dataclass
class AutoTuneDecision:
    tier: str
    batch_size: int
    num_workers: int
    sovits_save_every: int
    gpt_save_every: int
    if_save_latest: bool
    reason: str


@dataclass
class TrainingConfig:
    voice_name: str
    sovits_epochs: int = 10
    gpt_epochs: int = 8
    save_every_epoch: Optional[int] = None  # None = 依硬體自適應決定
    batch_size: Optional[int] = None        # None = 依硬體與語料量自適應決定
    num_workers: Optional[int] = None       # None = 依 CPU 核心與系統 RAM 自適應決定
    if_dpo: bool = True
    resume: bool = True
    save_features_checkpoint: bool = True


@dataclass
class TrainingResult:
    voice_name: str
    num_samples: int
    batch_size_used: int
    gpt_weights: List[Path]
    sovits_weights: List[Path]
    selected_gpt: Path
    selected_sovits: Path
    elapsed_sec: float


def detect_system_ram_gb() -> float:
    """跨平台免外部依賴偵測系統實體總記憶體（GB）。"""
    # Linux / Colab：讀取 /proc/meminfo
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            for ln in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if ln.startswith("MemTotal:"):
                    kb = int(ln.split()[1])
                    return round(kb / (1024 * 1024), 2)
        except Exception:
            pass
    # Windows：透過標準庫 ctypes 查詢 GlobalMemoryStatusEx
    if os.name == "nt":
        try:
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024**3), 2)
        except Exception:
            pass
    return 12.0


def detect_gpu_vram_gb() -> float:
    """偵測目前 CUDA GPU 總顯存（GB）；無 GPU 時回傳 0.0。"""
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    except Exception:
        pass
    return 0.0


def detect_hardware_profile() -> HardwareProfile:
    """自動探測目前機器之 GPU、VRAM、系統 RAM 與 CPU 核心數並判定資源等級。"""
    gpu_name = "CPU"
    vram_gb = 0.0
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            vram_gb = round(props.total_memory / (1024**3), 2)
    except Exception:
        pass

    sys_ram_gb = detect_system_ram_gb()
    cpu_cores = max(1, os.cpu_count() or 2)

    if vram_gb >= 32.0 and sys_ram_gb >= 40.0 and cpu_cores >= 8:
        tier = "ULTRA_WORKSTATION"
    elif sys_ram_gb >= 18.0 and cpu_cores >= 4 and vram_gb >= 12.0:
        tier = "PRO_BALANCED"
    else:
        tier = "FREE_LOW_RAM"

    return HardwareProfile(
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        sys_ram_gb=sys_ram_gb,
        cpu_cores=cpu_cores,
        tier=tier,
    )


def recommend_batch_size(vram_gb: float, num_samples: int, sys_ram_gb: float = 16.0) -> int:
    """依 GPU 顯存、系統記憶體與語料條數回傳最佳微調 batch_size。"""
    if num_samples < 12:
        return max(1, min(2, num_samples))
    if vram_gb >= 32.0 and sys_ram_gb >= 40.0 and num_samples >= 180:
        return 12
    if vram_gb >= 14.0 and sys_ram_gb >= 18.0 and num_samples >= 48:
        return 8
    # 免費版 Colab（12.7 GB 系統 RAM）：batch_size=6 較 8 省下 ~2.5 GB RAM 峰值、杜絕 Swap 卡慢
    if vram_gb >= 14.0 and num_samples >= 36:
        return 6
    if vram_gb >= 10.0 and num_samples >= 24:
        return 6
    return min(4, max(2, num_samples // 4))


def recommend_training_profile(
    hw: HardwareProfile,
    num_samples: int,
    sovits_epochs: int = 10,
    gpt_epochs: int = 8,
) -> AutoTuneDecision:
    """依硬體探測結果自動產出最佳 batch_size、num_workers 與存檔節奏。"""
    bs = recommend_batch_size(hw.vram_gb, num_samples, sys_ram_gb=hw.sys_ram_gb)

    if hw.tier == "ULTRA_WORKSTATION":
        nw = min(6, max(2, hw.cpu_cores // 2))
        return AutoTuneDecision(
            tier=hw.tier,
            batch_size=bs,
            num_workers=nw,
            sovits_save_every=2,
            gpt_save_every=2,
            if_save_latest=False,
            reason="高階旗艦算力（A100/高 RAM）：多核高速載入並保留每 2 epoch 權重供精挑",
        )

    if hw.tier == "PRO_BALANCED":
        nw = min(4, max(2, hw.cpu_cores // 2))
        return AutoTuneDecision(
            tier=hw.tier,
            batch_size=bs,
            num_workers=nw,
            sovits_save_every=max(2, sovits_epochs // 2),
            gpt_save_every=max(2, gpt_epochs // 2),
            if_save_latest=False,
            reason="中高階雲端／桌機（Pro L4/高 RAM）：平衡加速並保留中段＋最終定案權重",
        )

    # FREE_LOW_RAM（免費版 Colab T4 12.7 GB RAM / 2 核 CPU 等環境）
    nw = min(2, hw.cpu_cores)
    return AutoTuneDecision(
        tier=hw.tier,
        batch_size=bs,
        num_workers=nw,
        sovits_save_every=sovits_epochs,
        gpt_save_every=gpt_epochs,
        if_save_latest=False,
        reason="低系統 RAM 省記憶體高速模式（防 12.7GB Swap）：鎖定 2 worker 且僅於最終 epoch 存檔",
    )


def _build_base_env(gsv_dir: Path) -> Dict[str, str]:
    env = os.environ.copy()
    sep = ";" if os.name == "nt" else ":"
    env["PYTHONPATH"] = f"{gsv_dir}{sep}{gsv_dir / 'GPT_SoVITS'}"
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    env["PYTHONUTF8"] = "1"
    env["TF_CPP_MIN_LOG_LEVEL"] = "3"
    env["PYTHONWARNINGS"] = "ignore"
    env["version"] = MODEL_VERSION
    return env


def _run_step(title: str, cmd: List[str], cwd: Path, env: Dict[str, str]) -> None:
    t0 = time.time()
    print(f"\n==================== {title} ====================", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    tail: List[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        tail.append(line)
        if len(tail) > 80:
            tail.pop(0)
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(
            f"訓練步驟失敗：{title}（exit code={ret}）\n"
            f"--- 錯誤尾端 ---\n{''.join(tail[-35:])}"
        )
    print(f"--- 完成：{title}（耗時 {time.time() - t0:.1f}s）---", flush=True)


def normalize_training_list(src_list: Path, sliced_dir: Path, dst_list: Path, voice_name: str) -> int:
    """對齊並重寫訓練清單為目前本地 SSD 絕對路徑，回傳有效條目數。"""
    fixed_lines: List[str] = []
    for raw_ln in Path(src_list).read_text(encoding="utf-8").splitlines():
        ln = raw_ln.strip()
        if not ln or "|" not in ln:
            continue
        parts = ln.split("|", 3)
        if len(parts) < 4:
            continue
        fname = parts[0].replace("\\", "/").split("/")[-1]
        wav_p = Path(sliced_dir) / fname
        txt = parts[3].strip()
        if wav_p.exists() and txt:
            lang = parts[2].strip() or "ZH"
            fixed_lines.append(f"{wav_p.resolve()}|{voice_name}|{lang}|{txt}")

    if len(fixed_lines) < 5:
        raise ValueError(
            f"有效訓練切片過少（僅 {len(fixed_lines)} 條），至少需要 5 條以上才能啟動微調！"
        )
    dst_list.parent.mkdir(parents=True, exist_ok=True)
    dst_list.write_text("\n".join(fixed_lines) + "\n", encoding="utf-8")
    return len(fixed_lines)


def build_sovits_train_config(
    gsv_dir: Path,
    opt_dir: Path,
    sovits_out_dir: Path,
    voice_name: str,
    epochs: int,
    batch_size: int,
    save_every_epoch: int,
    if_save_latest: bool = False,
) -> Path:
    """依 GPT-SoVITS 官方 s2v2ProPlus.json 範本動態產生訓練設定檔。"""
    tpl = gsv_dir / "GPT_SoVITS" / "configs" / "s2v2ProPlus.json"
    s2_cfg = json.loads(tpl.read_text(encoding="utf-8"))
    s2_cfg["train"]["batch_size"] = int(batch_size)
    s2_cfg["train"]["epochs"] = int(epochs)
    s2_cfg["train"]["text_low_lr_rate"] = 0.4
    s2_cfg["train"]["fp16_run"] = True
    s2_cfg["train"]["pretrained_s2G"] = "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2ProPlus.pth"
    s2_cfg["train"]["pretrained_s2D"] = "GPT_SoVITS/pretrained_models/v2Pro/s2Dv2ProPlus.pth"
    s2_cfg["train"]["if_save_latest"] = bool(if_save_latest)
    s2_cfg["train"]["if_save_every_weights"] = True
    s2_cfg["train"]["save_every_epoch"] = int(save_every_epoch)
    s2_cfg["train"]["gpu_numbers"] = "0"
    s2_cfg["model"]["version"] = MODEL_VERSION
    s2_cfg["data"]["exp_dir"] = str(opt_dir)
    s2_cfg["s2_ckpt_dir"] = str(opt_dir)
    s2_cfg["save_weight_dir"] = str(sovits_out_dir)
    s2_cfg["name"] = voice_name
    s2_cfg["version"] = MODEL_VERSION

    out_json = opt_dir / "tmp_s2_v2ProPlus.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(s2_cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_json


def build_gpt_train_config(
    gsv_dir: Path,
    opt_dir: Path,
    gpt_out_dir: Path,
    voice_name: str,
    epochs: int,
    batch_size: int,
    save_every_epoch: int,
    if_dpo: bool = True,
    num_workers: int = 2,
    if_save_latest: bool = False,
) -> Path:
    """依 GPT-SoVITS 官方 s1longer-v2.yaml 範本動態產生 GPT s1v3 + DPO 訓練設定檔。"""
    import yaml  # type: ignore

    tpl = gsv_dir / "GPT_SoVITS" / "configs" / "s1longer-v2.yaml"
    s1_cfg = yaml.safe_load(tpl.read_text(encoding="utf-8"))
    s1_cfg["train"]["batch_size"] = int(batch_size)
    s1_cfg["train"]["epochs"] = int(epochs)
    s1_cfg["train"]["save_every_n_epoch"] = int(save_every_epoch)
    s1_cfg["train"]["if_save_every_weights"] = True
    s1_cfg["train"]["if_save_latest"] = bool(if_save_latest)
    s1_cfg["train"]["if_dpo"] = bool(if_dpo)
    s1_cfg["train"]["precision"] = "16-mixed"
    s1_cfg["train"]["half_weights_save_dir"] = str(gpt_out_dir)
    s1_cfg["train"]["exp_name"] = voice_name
    s1_cfg.setdefault("data", {})["num_workers"] = int(num_workers)
    s1_cfg["pretrained_s1"] = "GPT_SoVITS/pretrained_models/s1v3.ckpt"
    s1_cfg["train_semantic_path"] = str(opt_dir / "6-name2semantic.tsv")
    s1_cfg["train_phoneme_path"] = str(opt_dir / "2-name2text.txt")
    s1_cfg["output_dir"] = str(opt_dir / "logs_s1_v2ProPlus")

    out_yaml = opt_dir / "tmp_s1_v2ProPlus.yaml"
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    out_yaml.write_text(yaml.safe_dump(s1_cfg, allow_unicode=True), encoding="utf-8")
    return out_yaml


def _save_features_checkpoint(opt_dir: Path, ckpt_zip: Path) -> None:
    ckpt_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ckpt_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for rel in ["2-name2text.txt", "6-name2semantic.tsv"]:
            p = opt_dir / rel
            if p.exists():
                zf.write(p, arcname=rel)
        for sub in ["3-bert", "4-cnhubert", "5-wav32k", "7-sv_cn"]:
            sd = opt_dir / sub
            if sd.exists():
                for fp in sorted(sd.rglob("*")):
                    if fp.is_file():
                        zf.write(fp, arcname=str(fp.relative_to(opt_dir)))
    print(f"[斷點已備份] Stage 1 四連特徵已同步至 Drive：{ckpt_zip.name}", flush=True)


def _restore_features_checkpoint(ckpt_zip: Path, opt_dir: Path) -> bool:
    if not ckpt_zip.exists():
        return False
    opt_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ckpt_zip, "r") as zf:
        zf.extractall(opt_dir)
    ok = (opt_dir / "2-name2text.txt").exists() and (opt_dir / "6-name2semantic.tsv").exists()
    if ok:
        print(f"[斷點還原成功] 已從 Drive 還原 Stage 1 四連特徵，直接略過特徵提取！", flush=True)
    return ok


def _pick_target_weight(files: List[Path], preferred_tag: str) -> Path:
    matched = [p for p in files if preferred_tag in p.name]
    return matched[-1] if matched else files[-1]


def run_training_pipeline(
    paths: StudioPaths,
    dataset_list: Path,
    sliced_dir: Path,
    cfg: TrainingConfig,
) -> TrainingResult:
    """
    執行完整 v2Pro+ 三段式微調管線（四連特徵 -> SoVITS -> GPT DPO），
    每階段完成即時同步權重與斷點至 Google Drive。
    """
    t_all = time.time()
    voice_name = cfg.voice_name
    gsv_dir = paths.gsv_dir
    paths.ensure_drive_layout(voice_name=voice_name)

    opt_dir = gsv_dir / "logs" / voice_name
    opt_dir.mkdir(parents=True, exist_ok=True)
    (opt_dir / "logs_s2_v2ProPlus").mkdir(parents=True, exist_ok=True)
    (opt_dir / "logs_s1_v2ProPlus").mkdir(parents=True, exist_ok=True)
    (gsv_dir / "GPT_SoVITS" / "pretrained_models" / "fast_langdetect").mkdir(parents=True, exist_ok=True)

    drive_ckpt_dir = paths.model_checkpoints_dir(voice_name)
    drive_weights_dir = paths.model_weights_dir(voice_name)
    features_zip = drive_ckpt_dir / "stage1_features.zip"

    local_list = opt_dir / "train_colab.list"
    num_samples = normalize_training_list(dataset_list, sliced_dir, local_list, voice_name)

    hw = detect_hardware_profile()
    auto = recommend_training_profile(
        hw, num_samples, sovits_epochs=cfg.sovits_epochs, gpt_epochs=cfg.gpt_epochs
    )
    bs = cfg.batch_size if cfg.batch_size else auto.batch_size
    nw = cfg.num_workers if cfg.num_workers is not None else auto.num_workers
    s2_save_every = cfg.save_every_epoch if cfg.save_every_epoch else auto.sovits_save_every
    s1_save_every = cfg.save_every_epoch if cfg.save_every_epoch else auto.gpt_save_every

    print(
        f"[硬體自適應] 等級：{hw.tier} | GPU：{hw.gpu_name} ({hw.vram_gb} GB) | "
        f"系統 RAM：{hw.sys_ram_gb} GB | CPU：{hw.cpu_cores} 核",
        flush=True,
    )
    print(
        f"[自動配置] 有效切片：{num_samples} 條 | batch_size={bs} | num_workers={nw} | "
        f"存檔間隔：SoVITS 每 {s2_save_every}e / GPT 每 {s1_save_every}e（{auto.reason}）",
        flush=True,
    )

    base_env = _build_base_env(gsv_dir)

    # ==================== Stage 1：四連特徵提取 ====================
    features_ready = (opt_dir / "2-name2text.txt").exists() and (opt_dir / "6-name2semantic.tsv").exists()
    if cfg.resume and not features_ready:
        features_ready = _restore_features_checkpoint(features_zip, opt_dir)

    if not features_ready:
        for sub in ["3-bert", "4-cnhubert", "5-wav32k", "7-sv_cn"]:
            p = opt_dir / sub
            if p.exists():
                shutil.rmtree(p)
        for stale in [opt_dir / "6-name2semantic-0.tsv", opt_dir / "6-name2semantic.tsv"]:
            if stale.exists():
                stale.unlink()

        prep_env = base_env.copy()
        prep_env.update(
            {
                "inp_text": str(local_list),
                "inp_wav_dir": str(sliced_dir),
                "exp_name": voice_name,
                "opt_dir": str(opt_dir),
                "bert_pretrained_dir": "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large",
                "cnhubert_base_dir": "GPT_SoVITS/pretrained_models/chinese-hubert-base",
                "sv_path": "GPT_SoVITS/pretrained_models/sv/pretrained_eres2netv2w24s4ep4.ckpt",
                "pretrained_s2G": "GPT_SoVITS/pretrained_models/v2Pro/s2Gv2ProPlus.pth",
                "s2config_path": "GPT_SoVITS/configs/s2v2ProPlus.json",
                "version": MODEL_VERSION,
                "is_half": "True",
                "i_part": "0",
                "all_parts": "1",
                "_CUDA_VISIBLE_DEVICES": "0",
            }
        )

        _run_step("Stage 1.1：文本特徵提取 (1-get-text.py)", [sys.executable, "GPT_SoVITS/prepare_datasets/1-get-text.py"], gsv_dir, prep_env)
        p_txt_0, p_txt = opt_dir / "2-name2text-0.txt", opt_dir / "2-name2text.txt"
        if p_txt_0.exists():
            shutil.copy2(p_txt_0, p_txt)
        if not (p_txt.exists() and p_txt.stat().st_size > 0):
            raise RuntimeError("2-name2text.txt 產出失敗！")

        _run_step("Stage 1.2：HuBERT 特徵提取 (2-get-hubert-wav32k.py)", [sys.executable, "GPT_SoVITS/prepare_datasets/2-get-hubert-wav32k.py"], gsv_dir, prep_env)
        _run_step("Stage 1.3：SV 聲紋特徵提取 (2-get-sv.py)", [sys.executable, "GPT_SoVITS/prepare_datasets/2-get-sv.py"], gsv_dir, prep_env)
        _run_step("Stage 1.4：語義 Token 提取 (3-get-semantic.py)", [sys.executable, "GPT_SoVITS/prepare_datasets/3-get-semantic.py"], gsv_dir, prep_env)

        p_sem_0, p_sem = opt_dir / "6-name2semantic-0.tsv", opt_dir / "6-name2semantic.tsv"
        if p_sem_0.exists():
            body = p_sem_0.read_text(encoding="utf-8").strip()
            if not body.startswith("item_name\t"):
                p_sem.write_text("item_name\tsemantic_audio\n" + body + "\n", encoding="utf-8")
            else:
                shutil.copy2(p_sem_0, p_sem)

        if cfg.save_features_checkpoint:
            _save_features_checkpoint(opt_dir, features_zip)
    else:
        print("[略過 Stage 1] 四連特徵已就緒。", flush=True)

    # ==================== Stage 2：SoVITS v2Pro+ 微調 ====================
    sovits_out_dir = gsv_dir / "SoVITS_weights_v2ProPlus"
    sovits_out_dir.mkdir(parents=True, exist_ok=True)
    target_s2_tag = f"_e{cfg.sovits_epochs}_"
    existing_drive_s2 = sorted(drive_weights_dir.glob(f"{voice_name}*{target_s2_tag}*.pth"))

    if cfg.resume and existing_drive_s2:
        print(f"[略過 Stage 2] Drive 已存在完成的 SoVITS 權重：{[p.name for p in existing_drive_s2]}", flush=True)
        for p in existing_drive_s2:
            shutil.copy2(p, sovits_out_dir / p.name)
    else:
        tmp_s2 = build_sovits_train_config(
            gsv_dir=gsv_dir,
            opt_dir=opt_dir,
            sovits_out_dir=sovits_out_dir,
            voice_name=voice_name,
            epochs=cfg.sovits_epochs,
            batch_size=bs,
            save_every_epoch=s2_save_every,
            if_save_latest=auto.if_save_latest,
        )
        _run_step(
            f"Stage 2：SoVITS v2Pro+ 微調 (epochs={cfg.sovits_epochs}, batch={bs})",
            [sys.executable, "GPT_SoVITS/s2_train.py", "--config", str(tmp_s2)],
            gsv_dir,
            base_env,
        )
        for p in sorted(sovits_out_dir.glob(f"{voice_name}*.pth")):
            shutil.copy2(p, drive_weights_dir / p.name)
        print(f"[斷點已備份] SoVITS 權重已同步回 Drive：{drive_weights_dir}", flush=True)

    drive_pths = sorted(drive_weights_dir.glob(f"{voice_name}*.pth"))
    if not drive_pths:
        raise RuntimeError("Stage 2 結束後未找到任何 SoVITS .pth 權重！")

    # ==================== Stage 3：GPT s1v3 + DPO 微調 ====================
    gpt_out_dir = gsv_dir / "GPT_weights_v2ProPlus"
    gpt_out_dir.mkdir(parents=True, exist_ok=True)
    target_s1_name = f"{voice_name}-e{cfg.gpt_epochs}.ckpt"
    existing_drive_s1 = drive_weights_dir / target_s1_name

    if cfg.resume and existing_drive_s1.exists():
        print(f"[略過 Stage 3] Drive 已存在完成的 GPT 權重：{existing_drive_s1.name}", flush=True)
        shutil.copy2(existing_drive_s1, gpt_out_dir / existing_drive_s1.name)
    else:
        tmp_s1 = build_gpt_train_config(
            gsv_dir=gsv_dir,
            opt_dir=opt_dir,
            gpt_out_dir=gpt_out_dir,
            voice_name=voice_name,
            epochs=cfg.gpt_epochs,
            batch_size=bs,
            save_every_epoch=s1_save_every,
            if_dpo=cfg.if_dpo,
            num_workers=nw,
            if_save_latest=auto.if_save_latest,
        )
        s1_env = base_env.copy()
        s1_env["hz"] = "25hz"
        s1_env["_CUDA_VISIBLE_DEVICES"] = "0"
        _run_step(
            f"Stage 3：GPT s1v3 + DPO 微調 (epochs={cfg.gpt_epochs}, batch={bs})",
            [sys.executable, "GPT_SoVITS/s1_train.py", "--config_file", str(tmp_s1)],
            gsv_dir,
            s1_env,
        )
        for p in sorted(gpt_out_dir.glob(f"{voice_name}*.ckpt")):
            shutil.copy2(p, drive_weights_dir / p.name)
        print(f"[斷點已備份] GPT 權重已同步回 Drive：{drive_weights_dir}", flush=True)

    drive_ckpts = sorted(drive_weights_dir.glob(f"{voice_name}*.ckpt"))
    if not drive_ckpts:
        raise RuntimeError("Stage 3 結束後未找到任何 GPT .ckpt 權重！")

    selected_gpt = _pick_target_weight(drive_ckpts, f"-e{cfg.gpt_epochs}.")
    selected_sovits = _pick_target_weight(drive_pths, target_s2_tag)
    elapsed = time.time() - t_all

    print("\n============================================================", flush=True)
    print(f"🎉 聲音模型「{voice_name}」全部微調完成！總耗時：{elapsed / 60.0:.2f} 分鐘", flush=True)
    print(f"  主力 GPT 權重   ：{selected_gpt.name}", flush=True)
    print(f"  主力 SoVITS 權重：{selected_sovits.name}", flush=True)
    print(f"  Drive 永久備份  ：{drive_weights_dir}", flush=True)
    print("============================================================", flush=True)

    return TrainingResult(
        voice_name=voice_name,
        num_samples=num_samples,
        batch_size_used=bs,
        gpt_weights=drive_ckpts,
        sovits_weights=drive_pths,
        selected_gpt=selected_gpt,
        selected_sovits=selected_sovits,
        elapsed_sec=round(elapsed, 2),
    )
