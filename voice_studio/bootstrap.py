"""
VoiceStudio-Colab 環境鎖版安裝器、Google Drive 底模快取與推論引擎啟動器
=========================================================================
整合所有已實測之 GPT-SoVITS v2Pro+ 相容防呆經驗：
1. 動態鎖定 Colab 原生 CUDA PyTorch，避免 requirements.txt 或 x-transformers 偷換純 CPU 版。
2. 鎖定 huggingface-hub<1.0、x-transformers==2.31.20、setuptools<81、websockets<13.0、gradio==4.44.1。
3. 排除 C++ 易編譯失敗套件，改裝 pyopenjtalk-prebuilt、opencc-python-reimplemented、resampy，
   並寫入純 Python `jieba_fast/` package 墊片（完整支援 `import jieba_fast.posseg`）。
4. 實作 Google Drive 底模快取（`pretrained_cache/`）：首次下載自動存回 Drive，二次開啟 15~30 秒還原。
5. 支援 `mode="infer"`（精簡配音依賴，略過 Whisper 與 s2D）與 `mode="train"`（完整建模依賴）。
6. 內建 `start_api_server()` / `stop_api_server()` 背景啟動並監控 `api_v2.py`。
"""

from __future__ import annotations

import importlib
import os
import re
import shutil
import site
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from voice_studio.paths import StudioPaths, is_colab_env

GSV_REPO_URL = "https://github.com/RVC-Boss/GPT-SoVITS.git"
# 可於實測穩定後填入 40 碼 commit hash 徹底鎖死上游版本（None 表示使用淺層 clone 預設分支）
GSV_PINNED_COMMIT: Optional[str] = None
HF_PRETRAINED_REPO = "lj1995/GPT-SoVITS"

# 推論必備單檔底模（中文＋全英文 B 組共用）
INFER_PRETRAINED_FILES = [
    "s1v3.ckpt",
    "v2Pro/s2Gv2ProPlus.pth",
    "sv/pretrained_eres2netv2w24s4ep4.ckpt",
]
# 訓練額外需要之判別器權重
TRAIN_EXTRA_FILES = [
    "v2Pro/s2Dv2ProPlus.pth",
]
# 必備預訓練模型資料夾（HuBERT + RoBERTa）
PRETRAINED_DIRS = [
    "chinese-roberta-wwm-ext-large",
    "chinese-hubert-base",
]

# 過濾 GPT-SoVITS 原版 requirements.txt 內衝突或易編譯失敗項目
REQ_EXCLUDE_RE = re.compile(
    r"^\s*(--|#|torch\b|torchaudio\b|torchvision\b|pyopenjtalk|huggingface[-_]hub|"
    r"opencc|python[-_]mecab[-_]ko|jieba_fast|gradio|gradio[-_]client|x[-_]transformers|"
    r"setuptools|websockets|numpy)([=<>!~;\s\[]|$)",
    re.IGNORECASE,
)


def _run_cmd(
    cmd: List[str],
    cwd: Optional[Path] = None,
    env: Optional[dict] = None,
    quiet_on_success: bool = False,
    label: Optional[str] = None,
) -> None:
    """執行外部指令；quiet_on_success=True 時成功不刷屏，失敗則一律印出完整尾端錯誤。"""
    t0 = time.time()
    if quiet_on_success and label:
        print(f"\n>>> {label} ...", flush=True)
    else:
        print(f"\n>>> {' '.join(map(str, cmd))}", flush=True)

    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    tail_lines: List[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        if not quiet_on_success:
            print(line, end="", flush=True)
        tail_lines.append(line)
        if len(tail_lines) > 120:
            tail_lines.pop(0)
    ret = proc.wait()
    if ret != 0:
        err_tail = "".join(tail_lines[-40:])
        raise RuntimeError(
            f"指令執行失敗（exit code={ret}）：{' '.join(map(str, cmd))}\n"
            f"--- 錯誤輸出尾端 ---\n{err_tail}"
        )
    if quiet_on_success and label:
        print(f"    [OK] {label} 完成（{time.time() - t0:.1f}s）", flush=True)


def mount_google_drive(mount_point: str = "/content/drive") -> Path:
    """於 Colab 環境掛載 Google Drive（非 Colab 環境自動略過）。"""
    if not is_colab_env():
        print("[本機模式] 非 Google Colab 環境，略過掛載 Google Drive。", flush=True)
        return Path(mount_point)
    mp = Path(mount_point)
    if (mp / "MyDrive").exists():
        print(f"[已掛載] Google Drive 已存在：{mp / 'MyDrive'}", flush=True)
        return mp
    from google.colab import drive  # type: ignore

    drive.mount(str(mp))
    return mp


def check_gpu_ready(require_cuda: bool = True) -> Dict[str, object]:
    """檢查 GPU 與 PyTorch CUDA 狀態，免費版額度耗盡降級 CPU 時即時中文警告。"""
    import torch

    info: Dict[str, object] = {
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": getattr(torch.version, "cuda", None),
        "gpu_name": None,
        "vram_gb": 0.0,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["vram_gb"] = round(props.total_memory / (1024**3), 2)
        print(
            f"[GPU 就緒] {info['gpu_name']} ({info['vram_gb']} GB VRAM) | "
            f"PyTorch {info['torch_version']} | CUDA {info['cuda_version']}",
            flush=True,
        )
    else:
        msg = (
            "偵測不到可用的 NVIDIA CUDA GPU！\n"
            "請在 Google Colab 上方選單點選：\n"
            "  「執行階段」→「變更執行階段類型」→ 選擇「T4 GPU」→ 儲存後重新執行。\n"
            "（若無法切換 T4 GPU，表示此 Google 帳號今日免費 GPU 額度已達上限，請稍候或更換帳號。）"
        )
        if require_cuda:
            raise RuntimeError(msg)
        print(f"[警告] {msg}", flush=True)
    return info


def build_runtime_constraints(dest_path: Path) -> Tuple[Path, List[str]]:
    """
    結合靜態鎖版清單與目前環境既有的 torch / numpy 版本，
    回傳 (constraints 檔路徑, 需附加的 pip --extra-index-url 清單)。
    """
    base_file = Path(__file__).resolve().parent / "constraints_colab.txt"
    lines = [
        ln.strip()
        for ln in base_file.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    extra_indexes: List[str] = []

    # Python < 3.12 鎖 numpy<2.0；Python 3.12/3.13+ 保留預裝 numpy 版本避免無 wheel 編譯失敗
    if sys.version_info < (3, 12):
        lines.append("numpy<2.0")
    else:
        try:
            import numpy as _np

            lines.append(f"numpy=={_np.__version__}")
        except ImportError:
            pass

    for pkg_name in ["torch", "torchvision", "torchaudio"]:
        try:
            mod = importlib.import_module(pkg_name)
            ver = getattr(mod, "__version__", "")
            if ver:
                lines.append(f"{pkg_name}=={ver}")
                m = re.search(r"\+(cu\d+)", ver)
                if m:
                    idx_url = f"https://download.pytorch.org/whl/{m.group(1)}"
                    if idx_url not in extra_indexes:
                        extra_indexes.append(idx_url)
        except ImportError:
            pass

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest_path, extra_indexes


def filter_gsv_requirements(src_req: Path, dst_req: Path) -> Tuple[List[str], List[str]]:
    """過濾 GPT-SoVITS 原版 requirements.txt，移除衝突與 C++ 編譯地雷套件。"""
    kept: List[str] = []
    skipped: List[str] = []
    for raw in src_req.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("--") or REQ_EXCLUDE_RE.match(s):
            skipped.append(s)
        else:
            kept.append(s)
    dst_req.parent.mkdir(parents=True, exist_ok=True)
    dst_req.write_text("\n".join(kept) + "\n", encoding="utf-8")
    return kept, skipped


def install_jieba_fast_shim(site_packages: Optional[Path] = None) -> Path:
    """寫入純 Python `jieba_fast/` package 墊片，免編譯 C 擴充且完整支援 `jieba_fast.posseg`。"""
    if site_packages is None:
        candidates = [Path(p) for p in site.getsitepackages() if Path(p).exists()]
        site_packages = candidates[0] if candidates else Path(site.getusersitepackages())

    old_file = site_packages / "jieba_fast.py"
    if old_file.exists():
        old_file.unlink()

    shim_dir = site_packages / "jieba_fast"
    shim_dir.mkdir(parents=True, exist_ok=True)
    (shim_dir / "__init__.py").write_text(
        "from jieba import *\nimport jieba as _j\nfrom jieba import posseg\n",
        encoding="utf-8",
    )
    (shim_dir / "posseg.py").write_text(
        "from jieba.posseg import *\n",
        encoding="utf-8",
    )
    print(f"[OK] 已建立純 Python jieba_fast package 墊片：{shim_dir}", flush=True)
    return shim_dir


def install_pyopenjtalk_or_stub(
    constraints_path: Path,
    extra_index_args: List[str],
    site_packages: Optional[Path] = None,
) -> None:
    """優先安裝 pyopenjtalk-prebuilt；若新版本 Python（如 3.13）尚無 wheel 則寫入安全 stub（不影響中英文）。"""
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-c",
            str(constraints_path),
            *extra_index_args,
            "pyopenjtalk-prebuilt",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if res.returncode == 0:
        print("[OK] 已安裝 pyopenjtalk-prebuilt", flush=True)
        return

    print(
        f"[提示] 目前 Python {sys.version_info.major}.{sys.version_info.minor} 無 pyopenjtalk-prebuilt wheel，"
        "自動寫入輕量相容 stub（中／英文建模與配音完全不受影響）。",
        flush=True,
    )
    if site_packages is None:
        candidates = [Path(p) for p in site.getsitepackages() if Path(p).exists()]
        site_packages = candidates[0] if candidates else Path(site.getusersitepackages())
    stub_dir = site_packages / "pyopenjtalk"
    stub_dir.mkdir(parents=True, exist_ok=True)
    (stub_dir / "__init__.py").write_text(
        'def g2p(text, kana=False, join=True):\n'
        '    return "" if join else []\n'
        'def extract_fullcontext(text):\n'
        '    return []\n',
        encoding="utf-8",
    )


def clone_or_update_gsv(gsv_dir: Path, pinned_commit: Optional[str] = GSV_PINNED_COMMIT) -> str:
    """複製 GPT-SoVITS 並可選擇性鎖定至已驗證之 commit hash，回傳當前 commit 短碼。"""
    if not gsv_dir.exists() or not (gsv_dir / "api_v2.py").exists():
        if pinned_commit:
            _run_cmd(["git", "clone", GSV_REPO_URL, str(gsv_dir)])
            _run_cmd(["git", "checkout", pinned_commit], cwd=gsv_dir)
        else:
            _run_cmd(["git", "clone", "--depth", "1", GSV_REPO_URL, str(gsv_dir)])
    elif pinned_commit:
        _run_cmd(["git", "checkout", pinned_commit], cwd=gsv_dir)

    res = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=str(gsv_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    commit_short = res.stdout.strip() or "unknown"
    print(f"[GPT-SoVITS] 目錄就緒：{gsv_dir} (commit: {commit_short})", flush=True)
    return commit_short


def sync_pretrained_models(
    paths: StudioPaths,
    mode: str = "infer",
    use_drive_cache: bool = True,
) -> Dict[str, str]:
    """
    同步 v2Pro+ 預訓練底模至 Colab 本地高速 SSD，並自動透過 Google Drive 快取加速二次啟動。
    回傳各項目之來源狀態（local / cache / download）。
    """
    from huggingface_hub import hf_hub_download, snapshot_download

    local_pretrain = paths.gsv_dir / "GPT_SoVITS" / "pretrained_models"
    local_pretrain.mkdir(parents=True, exist_ok=True)
    (local_pretrain / "fast_langdetect").mkdir(parents=True, exist_ok=True)

    cache_root = paths.pretrained_cache_dir
    if use_drive_cache:
        cache_root.mkdir(parents=True, exist_ok=True)

    req_files = list(INFER_PRETRAINED_FILES)
    if mode == "train":
        req_files.extend(TRAIN_EXTRA_FILES)

    status: Dict[str, str] = {}

    for rel in req_files:
        dst = local_pretrain / rel
        cached = cache_root / rel
        if dst.exists() and dst.stat().st_size > 1_000_000:
            print(f"  [本地已有] {rel}", flush=True)
            status[rel] = "local"
            continue

        dst.parent.mkdir(parents=True, exist_ok=True)
        if use_drive_cache and cached.exists() and cached.stat().st_size > 1_000_000:
            t0 = time.time()
            shutil.copy2(cached, dst)
            print(f"  [Drive 快取還原] {rel} ({time.time() - t0:.1f}s)", flush=True)
            status[rel] = "cache"
            continue

        print(f"  [HF 下載] {rel} ...", flush=True)
        hf_hub_download(
            repo_id=HF_PRETRAINED_REPO,
            filename=rel,
            local_dir=str(local_pretrain),
        )
        status[rel] = "download"
        if use_drive_cache:
            cached.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dst, cached)
            print(f"    └─ 已寫入 Drive 快取：{cached}", flush=True)

    for rel_dir in PRETRAINED_DIRS:
        dst_dir = local_pretrain / rel_dir
        cached_dir = cache_root / rel_dir
        if dst_dir.exists() and any(dst_dir.glob("*.bin")):
            print(f"  [本地已有] {rel_dir}/", flush=True)
            status[rel_dir] = "local"
            continue

        if use_drive_cache and cached_dir.exists() and any(cached_dir.glob("*.bin")):
            t0 = time.time()
            shutil.copytree(cached_dir, dst_dir, dirs_exist_ok=True)
            print(f"  [Drive 快取還原] {rel_dir}/ ({time.time() - t0:.1f}s)", flush=True)
            status[rel_dir] = "cache"
            continue

        print(f"  [HF 下載] {rel_dir}/ ...", flush=True)
        snapshot_download(
            repo_id=HF_PRETRAINED_REPO,
            allow_patterns=[f"{rel_dir}/*"],
            local_dir=str(local_pretrain),
        )
        status[rel_dir] = "download"
        if use_drive_cache:
            shutil.copytree(dst_dir, cached_dir, dirs_exist_ok=True)
            print(f"    └─ 已寫入 Drive 快取：{cached_dir}/", flush=True)

    return status


G2PW_ZIP_URL = "https://www.modelscope.cn/models/kamiorinn/g2pw/resolve/master/G2PWModel_1.1.zip"


def sync_aux_runtime_caches(
    paths: StudioPaths,
    use_drive_cache: bool = True,
) -> Dict[str, str]:
    """
    預先同步並快取推論首句才會 Lazy Download 的大型輔助模型，徹底消除第 1 句 30+ 秒卡頓：
      1. `GPT_SoVITS/text/G2PWModel` (~600 MB，原本首句才跨國從 ModelScope 下載解壓)
      2. `GPT_SoVITS/pretrained_models/fast_langdetect` (fasttext 語種辨識模型)
    """
    import zipfile

    status: Dict[str, str] = {}
    cache_root = paths.pretrained_cache_dir
    if use_drive_cache:
        cache_root.mkdir(parents=True, exist_ok=True)

    # 1. G2PWModel（中文破音字預測 ONNX 模型）
    g2pw_local = paths.gsv_dir / "GPT_SoVITS" / "text" / "G2PWModel"
    g2pw_cache = cache_root / "G2PWModel"
    if (g2pw_local / "g2pW.onnx").exists():
        print("  [本地已有] G2PWModel/", flush=True)
        status["G2PWModel"] = "local"
    elif use_drive_cache and (g2pw_cache / "g2pW.onnx").exists():
        t0 = time.time()
        shutil.copytree(g2pw_cache, g2pw_local, dirs_exist_ok=True)
        print(f"  [Drive 快取還原] G2PWModel/ ({time.time() - t0:.1f}s)", flush=True)
        status["G2PWModel"] = "cache"
    else:
        print("  [首次下載] G2PWModel（僅需一次，後續將直接走 Google Drive 快取）...", flush=True)
        t0 = time.time()
        zip_tmp = paths.local_root / "G2PWModel_1.1.zip"
        zip_tmp.parent.mkdir(parents=True, exist_ok=True)
        try:
            with urllib.request.urlopen(G2PW_ZIP_URL, timeout=180) as resp, open(zip_tmp, "wb") as fp:
                shutil.copyfileobj(resp, fp, length=1024 * 1024)
            extract_tmp = paths.local_root / "_g2pw_extract"
            if extract_tmp.exists():
                shutil.rmtree(extract_tmp)
            with zipfile.ZipFile(zip_tmp, "r") as zf:
                zf.extractall(extract_tmp)
            src_inner = extract_tmp / "G2PWModel_1.1"
            if not (src_inner / "g2pW.onnx").exists():
                # 容錯尋找含 g2pW.onnx 的實際資料夾
                found_onnx = list(extract_tmp.rglob("g2pW.onnx"))
                if not found_onnx:
                    raise FileNotFoundError("解壓 G2PWModel 後找不到 g2pW.onnx")
                src_inner = found_onnx[0].parent
            shutil.copytree(src_inner, g2pw_local, dirs_exist_ok=True)
            shutil.rmtree(extract_tmp, ignore_errors=True)
            zip_tmp.unlink(missing_ok=True)
            print(f"  [下載完成] G2PWModel/ ({time.time() - t0:.1f}s)", flush=True)
            status["G2PWModel"] = "download"
            if use_drive_cache:
                shutil.copytree(g2pw_local, g2pw_cache, dirs_exist_ok=True)
                print(f"    └─ 已寫入 Drive 快取：{g2pw_cache}/", flush=True)
        except Exception as e:
            print(f"  [提示] G2PWModel 預載略過（將於首句自動重試）：{e}", flush=True)
            status["G2PWModel"] = "skipped"

    # 2. fast_langdetect 模型快取
    fld_local = paths.gsv_dir / "GPT_SoVITS" / "pretrained_models" / "fast_langdetect"
    fld_cache = cache_root / "fast_langdetect"
    fld_local.mkdir(parents=True, exist_ok=True)
    if any(fld_local.glob("*.bin")):
        print("  [本地已有] fast_langdetect/", flush=True)
        status["fast_langdetect"] = "local"
    elif use_drive_cache and fld_cache.exists() and any(fld_cache.glob("*.bin")):
        t0 = time.time()
        shutil.copytree(fld_cache, fld_local, dirs_exist_ok=True)
        print(f"  [Drive 快取還原] fast_langdetect/ ({time.time() - t0:.1f}s)", flush=True)
        status["fast_langdetect"] = "cache"
    else:
        try:
            # 觸發 fast_langdetect 下載至指定快取目錄
            os.environ["FTLANG_CACHE"] = str(fld_local)
            import fast_langdetect  # type: ignore

            if hasattr(fast_langdetect, "ft_detect") and hasattr(fast_langdetect.ft_detect, "infer"):
                fast_langdetect.ft_detect.infer.CACHE_DIRECTORY = str(fld_local)
            fast_langdetect.detect("測試語種模型預載入")
            status["fast_langdetect"] = "download"
            if use_drive_cache and any(fld_local.glob("*.bin")):
                shutil.copytree(fld_local, fld_cache, dirs_exist_ok=True)
                print(f"  [已寫入 Drive 快取] fast_langdetect/", flush=True)
        except Exception as e:
            print(f"  [提示] fast_langdetect 預載略過：{e}", flush=True)
            status["fast_langdetect"] = "skipped"

    return status


def setup_colab_environment(
    paths: Optional[StudioPaths] = None,
    mode: str = "infer",
    use_drive_cache: bool = True,
    pinned_commit: Optional[str] = GSV_PINNED_COMMIT,
) -> StudioPaths:
    """
    一鍵建置 Google Colab 執行環境（支援 mode='infer' 精簡推論 或 mode='train' 完整建模）。
    """
    t_all = time.time()
    if mode not in ("infer", "train"):
        raise ValueError(f"不支援的 mode：{mode}，請指定 'infer' 或 'train'")

    print(f"========== VoiceStudio-Colab 環境初始化（模式：{mode}）==========", flush=True)
    if is_colab_env():
        mount_google_drive()

    paths = paths or StudioPaths.detect()
    paths.ensure_drive_layout()

    check_gpu_ready(require_cuda=True)

    # 1. 系統音訊工具（Linux / Colab）
    if os.name != "nt" and shutil.which("ffmpeg") is None:
        _run_cmd(["apt-get", "update", "-y"])
        _run_cmd(["apt-get", "install", "-y", "ffmpeg", "libsox-dev"])

    # 2. 複製 GPT-SoVITS
    clone_or_update_gsv(paths.gsv_dir, pinned_commit=pinned_commit)

    # 3. 產生動態約束檔並安裝鎖版套件
    constraints_path, extra_indexes = build_runtime_constraints(paths.local_root / "constraints_runtime.txt")
    extra_idx_args: List[str] = []
    for url in extra_indexes:
        extra_idx_args.extend(["--extra-index-url", url])

    print(
        f"[環境資訊] Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro} | "
        f"約束檔：{constraints_path}",
        flush=True,
    )
    core_pkgs = [
        "setuptools<81",
        "huggingface-hub>=0.25.0,<1.0",
        "x-transformers==2.31.20",
        "opencc-python-reimplemented",
        "resampy",
        "jieba",
        "fastapi",
        "uvicorn",
        "pyyaml",
    ]
    if mode == "train":
        core_pkgs.append("faster-whisper")

    filtered_req = paths.local_root / "requirements_colab_filtered.txt"
    kept, skipped = filter_gsv_requirements(paths.gsv_dir / "requirements.txt", filtered_req)
    print(f"[依賴過濾] 保留 {len(kept)} 項，排除 {len(skipped)} 項衝突/編譯套件。", flush=True)

    # 合併為單次 pip install（同步對齊 huggingface-hub<1.0 與 transformers 4.x，加速並消除多餘紅字警告）
    _run_cmd(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "-c",
            str(constraints_path),
            *extra_idx_args,
            *core_pkgs,
            "-r",
            str(filtered_req),
        ],
        quiet_on_success=True,
        label=f"單次安裝相容相依套件（模式：{mode}）",
    )
    install_pyopenjtalk_or_stub(constraints_path, extra_idx_args)

    install_jieba_fast_shim()

    # 4. 預載英文詞性 NLTK 資源（確保全英文 B 組與中英混讀零報錯）
    try:
        import nltk

        for pkg in ["averaged_perceptron_tagger_eng", "averaged_perceptron_tagger", "cmudict"]:
            nltk.download(pkg, quiet=True)
    except Exception as e:
        print(f"[提示] NLTK 預載略過：{e}", flush=True)

    # 5. 同步底模與輔助推論模型（優先走 Google Drive 快取，消除首句冷啟動下載）
    print("\n---------- 同步 v2Pro+ 預訓練底模與輔助模型 ----------", flush=True)
    sync_pretrained_models(paths, mode=mode, use_drive_cache=use_drive_cache)
    sync_aux_runtime_caches(paths, use_drive_cache=use_drive_cache)

    # 6. 最終核心模組匯入驗證
    check_mods = [
        "torch",
        "huggingface_hub",
        "opencc",
        "librosa",
        "soundfile",
        "transformers",
        "pytorch_lightning",
        "resampy",
        "jieba_fast.posseg",
    ]
    if mode == "train":
        check_mods.append("faster_whisper")
    for mod_name in check_mods:
        importlib.import_module(mod_name)

    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    print(
        f"\n[完成] 環境初始化與底模就緒！總耗時：{time.time() - t_all:.1f} 秒\n"
        f"  - GPT-SoVITS：{paths.gsv_dir}\n"
        f"  - Google Drive 工作區：{paths.drive_root}",
        flush=True,
    )
    return paths


def render_infer_yaml(gsv_dir: Path, template_path: Optional[Path] = None) -> Path:
    """將通用推論 YAML 同步至 GPT-SoVITS/GPT_SoVITS/configs/tts_infer_v2ProPlus_colab.yaml。"""
    if template_path is None:
        template_path = Path(__file__).resolve().parent.parent / "templates" / "tts_infer_v2ProPlus.yaml"
    dst = gsv_dir / "GPT_SoVITS" / "configs" / "tts_infer_v2ProPlus_colab.yaml"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(template_path, dst)
    return dst


class ApiServerManager:
    """管理 Colab / 本機背景 `api_v2.py` 推論服務的生命週期與健康檢查。"""

    def __init__(self, gsv_dir: Path, host: str = "127.0.0.1", port: int = 9880):
        self.gsv_dir = Path(gsv_dir)
        self.host = host
        self.port = port
        self.api_url = f"http://{host}:{port}"
        self.proc: Optional[subprocess.Popen] = None
        self.log_path: Optional[Path] = None

    def is_running(self, timeout: float = 2.0) -> bool:
        try:
            with urllib.request.urlopen(f"{self.api_url}/docs", timeout=timeout) as resp:
                return resp.status == 200
        except Exception:
            return False

    def start(self, wait_timeout_sec: int = 120, log_dir: Optional[Path] = None) -> str:
        """背景啟動 api_v2.py 並等待就緒；若已在執行則直接複用。"""
        if self.is_running():
            print(f"[沿用] 配音引擎已在背景執行：{self.api_url}", flush=True)
            return self.api_url

        yaml_path = render_infer_yaml(self.gsv_dir)
        log_base = Path(log_dir) if log_dir else (self.gsv_dir / "logs")
        log_base.mkdir(parents=True, exist_ok=True)
        self.log_path = log_base / "api_v2_runtime.log"

        env = os.environ.copy()
        sep = ";" if os.name == "nt" else ":"
        env["PYTHONPATH"] = f"{self.gsv_dir}{sep}{self.gsv_dir / 'GPT_SoVITS'}"
        env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
        env["PYTHONUTF8"] = "1"

        cmd = [
            sys.executable,
            "api_v2.py",
            "-a",
            self.host,
            "-p",
            str(self.port),
            "-c",
            str(yaml_path),
        ]
        print(f"[啟動] 背景啟動配音引擎：{self.api_url} (日誌：{self.log_path})", flush=True)
        log_fp = open(self.log_path, "w", encoding="utf-8", errors="replace")
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(self.gsv_dir),
            env=env,
            stdout=log_fp,
            stderr=subprocess.STDOUT,
        )

        t0 = time.time()
        while time.time() - t0 < wait_timeout_sec:
            if self.is_running(timeout=2.0):
                print(f"[就緒] 配音引擎已成功啟動！（耗時 {time.time() - t0:.1f}s）", flush=True)
                return self.api_url
            if self.proc.poll() is not None:
                log_fp.flush()
                log_fp.close()
                tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-2500:]
                raise RuntimeError(
                    f"api_v2.py 提前結束（exit code={self.proc.returncode}）！\n"
                    f"--- 日誌尾端 ---\n{tail}"
                )
            time.sleep(2.0)

        raise TimeoutError(f"等待配音引擎啟動逾時（>{wait_timeout_sec}s），請檢查日誌：{self.log_path}")

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            print("[已關閉] 背景配音引擎已停止。", flush=True)
        self.proc = None
