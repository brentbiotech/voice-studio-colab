"""
跨平台工作路徑與 Google Drive 標準化目錄管理（Windows 本機 / Linux Google Colab 共用）
========================================================================================
設計鐵律：
1. 所有高速運算與大量碎檔讀寫一律在本地 SSD（Colab: `/content/work`）進行，絕不直接在 Google Drive FUSE 上訓練。
2. 僅在階段起訖與 Google Drive 的 `MyDrive/VoiceStudio_Colab/` 同步，確保速度與免費版斷線續傳安全。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


DEFAULT_DRIVE_ROOT_NAME = "VoiceStudio_Colab"


def is_colab_env() -> bool:
    """偵測目前是否執行於 Google Colab 環境。"""
    if "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ:
        return True
    try:
        import google.colab  # type: ignore  # noqa: F401
        return True
    except ImportError:
        return False


def normalize_rel_path(raw: str) -> Path:
    """將可能含有 Windows 反斜線的設定路徑標準化為目前作業系統可用的 Path。"""
    return Path(*[part for part in raw.replace("\\", "/").split("/") if part])


@dataclass
class StudioPaths:
    """統一管理本地高速運算區與持久化儲存區（Google Drive 或本機目錄）之所有路徑。"""

    drive_root: Path
    local_root: Path
    gsv_dir: Path

    @property
    def pretrained_cache_dir(self) -> Path:
        return self.drive_root / "pretrained_cache"

    @property
    def raw_audio_root(self) -> Path:
        return self.drive_root / "01_raw_audio"

    @property
    def models_root(self) -> Path:
        return self.drive_root / "02_models"

    @property
    def scripts_dir(self) -> Path:
        return self.drive_root / "03_scripts"

    @property
    def outputs_root(self) -> Path:
        return self.drive_root / "04_outputs"

    @property
    def local_work_dir(self) -> Path:
        return self.local_root / "work"

    def raw_audio_dir(self, voice_name: str) -> Path:
        return self.raw_audio_root / voice_name

    def model_dir(self, voice_name: str) -> Path:
        return self.models_root / voice_name

    def model_checkpoints_dir(self, voice_name: str) -> Path:
        return self.model_dir(voice_name) / "checkpoints"

    def model_ref_audios_dir(self, voice_name: str) -> Path:
        return self.model_dir(voice_name) / "ref_audios"

    def model_weights_dir(self, voice_name: str) -> Path:
        return self.model_dir(voice_name) / "weights"

    def model_profile_path(self, voice_name: str) -> Path:
        return self.model_dir(voice_name) / "voice_profile.json"

    def ensure_drive_layout(self, voice_name: Optional[str] = None) -> None:
        """自動建立標準化 Google Drive（或持久化區）目錄樹。"""
        for d in [
            self.drive_root,
            self.pretrained_cache_dir,
            self.raw_audio_root,
            self.models_root,
            self.scripts_dir,
            self.outputs_root,
            self.local_work_dir,
        ]:
            d.mkdir(parents=True, exist_ok=True)

        if voice_name:
            for d in [
                self.raw_audio_dir(voice_name),
                self.model_dir(voice_name),
                self.model_checkpoints_dir(voice_name),
                self.model_ref_audios_dir(voice_name),
                self.model_weights_dir(voice_name),
            ]:
                d.mkdir(parents=True, exist_ok=True)

    @classmethod
    def detect(
        cls,
        drive_root: Optional[Path | str] = None,
        local_root: Optional[Path | str] = None,
        gsv_dir: Optional[Path | str] = None,
    ) -> "StudioPaths":
        """自動依執行環境（Colab 或本機）解析最佳預設路徑。"""
        in_colab = is_colab_env()

        if drive_root is not None:
            d_root = Path(drive_root)
        elif in_colab:
            d_root = Path("/content/drive/MyDrive") / DEFAULT_DRIVE_ROOT_NAME
        else:
            env_drive = os.environ.get("VOICESTUDIO_DRIVE_ROOT")
            d_root = Path(env_drive) if env_drive else (Path.cwd() / "drive_sim" / DEFAULT_DRIVE_ROOT_NAME)

        if local_root is not None:
            l_root = Path(local_root)
        elif in_colab:
            l_root = Path("/content/voice_studio_runtime")
        else:
            env_local = os.environ.get("VOICESTUDIO_LOCAL_ROOT")
            l_root = Path(env_local) if env_local else (Path.cwd() / "tmp")

        if gsv_dir is not None:
            g_dir = Path(gsv_dir)
        elif in_colab:
            g_dir = Path("/content/GPT-SoVITS")
        else:
            env_gsv = os.environ.get("GPT_SOVITS_DIR")
            if env_gsv:
                g_dir = Path(env_gsv)
            elif os.name == "nt":
                g_dir = Path(r"C:\AI\GPT-SoVITS")
            else:
                g_dir = Path.home() / "GPT-SoVITS"

        return cls(drive_root=d_root, local_root=l_root, gsv_dir=g_dir)
