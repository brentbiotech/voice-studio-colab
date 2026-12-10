"""
Phase 2 雙模式切片、參考音自動挑選與訓練配置引擎自動化單元與整合測試
執行方式：
  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from voice_studio import audio_prep, dataset_builder, model_registry, ref_selector, trainer
from voice_studio.paths import StudioPaths


def _make_multi_island_wav(path: Path, spans: List[Tuple[float, float, float]], total_dur: float, sr: int = 48000) -> None:
    """在指定時間區間 (start, end, amp) 合成乾淨發聲島，其餘區間為低底噪靜默。"""
    rng = np.random.default_rng(7)
    n = int(total_dur * sr)
    t = np.arange(n) / float(sr)
    sig = rng.normal(0.0, 0.001, size=n)
    for s0, s1, amp in spans:
        i0, i1 = int(s0 * sr), int(s1 * sr)
        tt = t[i0:i1]
        env = np.sin(np.pi * np.linspace(0, 1, len(tt))) ** 0.35
        sig[i0:i1] += (amp * np.sin(2.0 * np.pi * 240.0 * tt) + 0.4 * amp * np.sin(2.0 * np.pi * 480.0 * tt)) * env
    audio_prep.write_wav_24bit_mono(path, np.clip(sig, -0.95, 0.95), sr)


class TestDatasetBuilderDualMode(unittest.TestCase):
    def test_script_mode_dedup_retake_and_checkpoint_restore(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            clean_dir = root / "clean"
            work_dir = root / "work1"
            clean_dir.mkdir(parents=True, exist_ok=True)

            # 合成 3 個發聲島：島 1 吃螺絲重錄前段，島 2 同句完整重錄，島 3 第二句（帶高能參考音標籤）
            wav_p = clean_dir / "unit01.wav"
            _make_multi_island_wav(
                wav_p,
                spans=[(0.6, 3.0, 0.20), (4.2, 10.0, 0.22), (11.2, 17.0, 0.30)],
                total_dur=18.2,
            )

            script_md = root / "script.md"
            script_md.write_text(
                "## Unit 01｜測試單元\n"
                "01. 其實只要掌握三個核心重點，就能輕鬆學會雲端自動配音。 `★ 參考音：俐落專業`\n"
                "02. 這件事真的超級重要，只要少做這一步，錄音品質就可能直接大打折扣！ `★ 參考音：短影音高能`\n",
                encoding="utf-8",
            )

            # 模擬 Faster-Whisper 詞級輸出（島 1 只唸了半句吃螺絲，島 2 完整流暢重唸，島 3 完整第二句）
            pre_words = {
                "unit01.wav": [
                    {"start": 0.7, "end": 1.8, "word": "其實只要掌握"},
                    {"start": 1.9, "end": 2.9, "word": "三個核心重點"},
                    {"start": 4.3, "end": 6.8, "word": "其實只要掌握三個核心重點，"},
                    {"start": 6.9, "end": 9.8, "word": "就能輕鬆學會雲端自動配音。"},
                    {"start": 11.3, "end": 13.8, "word": "這件事真的超級重要，只要少做這一步，"},
                    {"start": 13.9, "end": 16.8, "word": "錄音品質就可能直接大打折扣！"},
                ]
            }

            list_p, meta_p, recs = dataset_builder.build_dataset_from_clean_dir(
                clean_dir=clean_dir,
                work_dir=work_dir,
                voice_name="alice_v1",
                mode="script",
                script_path=script_md,
                precomputed_words=pre_words,
            )
            # 驗證重錄前段（島 1）已被自動剔除，僅保留 2 條流暢完整句
            self.assertEqual(len(recs), 2)
            self.assertGreater(recs[0].start_sec, 3.5)
            self.assertEqual(recs[0].ref_tag, "俐落專業")
            self.assertEqual(recs[1].ref_tag, "短影音高能")
            self.assertTrue(list_p.exists() and meta_p.exists())

            # 驗證 Google Drive 斷點打包與跨目錄還原（自動重寫路徑）
            ckpt_zip = root / "drive_ckpt" / "phase_slices_checkpoint.zip"
            dataset_builder.save_slices_checkpoint(work_dir, ckpt_zip)
            self.assertTrue(ckpt_zip.exists())

            work_dir_2 = root / "work2_restored"
            restored_list, restored_meta = dataset_builder.restore_slices_checkpoint(
                ckpt_zip, work_dir_2, "alice_v1"
            )
            lines = [ln for ln in restored_list.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(lines), 2)
            for ln in lines:
                wav_str = ln.split("|")[0]
                self.assertTrue(Path(wav_str).exists())
                self.assertIn("work2_restored", wav_str)
            self.assertTrue(restored_meta.exists())

    def test_free_mode_slicing_and_tw_fixes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            clean_dir = root / "clean"
            work_dir = root / "work_free"
            clean_dir.mkdir(parents=True, exist_ok=True)

            wav_p = clean_dir / "podcast.wav"
            _make_multi_island_wav(
                wav_p,
                spans=[(0.5, 6.0, 0.22), (7.0, 12.8, 0.25)],
                total_dur=14.0,
            )
            pre_words = {
                "podcast.wav": [
                    {"start": 0.6, "end": 3.0, "word": "我們把這個指令碼放上GoogleColab跑了四公裡，"},
                    {"start": 3.1, "end": 5.8, "word": "結果發現視訊記憶體完全沒有問題。"},
                    {"start": 7.1, "end": 9.8, "word": "這套流程真的太好用了，"},
                    {"start": 9.9, "end": 12.6, "word": "只要打開瀏覽器就能直接完成配音！"},
                ]
            }
            _, _, recs = dataset_builder.build_dataset_from_clean_dir(
                clean_dir=clean_dir,
                work_dir=work_dir,
                voice_name="bob_free",
                mode="free",
                precomputed_words=pre_words,
            )
            self.assertEqual(len(recs), 2)
            self.assertIn("腳本", recs[0].text)
            self.assertIn("公里", recs[0].text)
            self.assertIn("顯存", recs[0].text)
            self.assertIn("Google Colab", recs[0].text)

            # 驗證 48kHz -> 16kHz float32 抗混疊降採樣（徹底繞過 PyAV）
            sig48 = np.zeros(48000 * 3, dtype=np.float64)
            sig16 = dataset_builder.resample_to_16k_float32(sig48, 48000)
            self.assertEqual(sig16.dtype, np.float32)
            self.assertEqual(len(sig16), 16000 * 3)


class TestRefSelectorAndTrainerConfig(unittest.TestCase):
    def test_auto_select_four_refs_and_profile_export(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = StudioPaths.detect(
                drive_root=root / "MyDrive" / "VoiceStudio_Colab",
                local_root=root / "local",
                gsv_dir=root / "GPT-SoVITS",
            )
            paths.ensure_drive_layout(voice_name="auto_v1")
            sliced_dir = root / "sliced"
            sliced_dir.mkdir(parents=True, exist_ok=True)

            # 建立 5 條具不同語氣與聲學特徵的切片
            samples_spec = [
                ("s01", 6.2, 0.20, "其實只要抓住三個關鍵原則，就能輕鬆完成雲端聲音模型建立。", 4.5, None),
                ("s02", 5.8, 0.34, "這件事真的太重要了，只要漏掉這一步，效果就會差非常多！", 5.1, None),
                ("s03", 7.4, 0.18, "把繁瑣重複的工作交給自動化工具，讓我們能專心陪伴家人與生活。", 3.8, None),
                ("s04", 6.5, 0.22, "今天想輕鬆一點，跟大家分享我平常怎麼安排每天的創作節奏。", 4.3, None),
                ("s05", 2.0, 0.15, "這句太短不適合當參考音。", 4.5, None),
            ]
            metas = []
            for sid, dur, amp, txt, cps, tag in samples_spec:
                wp = sliced_dir / f"{sid}.wav"
                _make_multi_island_wav(wp, spans=[(0.2, dur - 0.2, amp)], total_dur=dur)
                metas.append(
                    {
                        "slice_id": sid,
                        "wav_filename": wp.name,
                        "wav_path": str(wp.resolve()),
                        "duration_sec": dur,
                        "text": txt,
                        "floor_db": -56.0,
                        "rms_db": -16.0 if amp < 0.25 else -12.0,
                        "chars_per_sec": cps,
                        "max_internal_silence_sec": 0.2,
                        "ref_tag": tag,
                    }
                )
            meta_p = root / "slices_meta.json"
            meta_p.write_text(json.dumps(metas, ensure_ascii=False), encoding="utf-8")

            ref_dir = paths.model_ref_audios_dir("auto_v1")
            selected = ref_selector.select_and_export_ref_audios(meta_p, ref_dir)
            self.assertEqual(set(selected.keys()), {"俐落專業", "輕鬆聊天", "沉穩溫暖", "短影音高能"})
            # 高能語氣應命中帶驚嘆號與高能量的 s02；太短的 s05 不應被選中
            self.assertEqual(selected["短影音高能"]["source_slice_id"], "s02")
            for info in selected.values():
                self.assertNotEqual(info["source_slice_id"], "s05")
                self.assertTrue(Path(info["ref_audio_path"]).exists())
                self.assertAlmostEqual(info["lufs"], -16.0, delta=0.15)
                self.assertLessEqual(info["true_peak_dbtp"], -0.95)

            # 驗證產出的 ref_texts.txt 與假權重可直接封裝成 voice_profile.json
            w_dir = paths.model_weights_dir("auto_v1")
            (w_dir / "auto_v1-e8.ckpt").write_bytes(b"ckpt")
            (w_dir / "auto_v1_e10_s300.pth").write_bytes(b"pth")
            prof_p = model_registry.create_voice_profile_from_folder(paths, "auto_v1")
            prof_data = json.loads(prof_p.read_text(encoding="utf-8"))
            self.assertEqual(len(prof_data["ref_profiles"]), 4)
            self.assertEqual(prof_data["ref_profiles"]["短影音高能"]["prompt_text"], samples_spec[1][3])

    def test_trainer_batch_size_and_config_generation(self):
        # 驗證三級硬體自適應配置（免費 T4 / Pro L4 / 旗艦 A100）
        hw_free = trainer.HardwareProfile("Tesla T4", vram_gb=14.56, sys_ram_gb=12.7, cpu_cores=2, tier="FREE_LOW_RAM")
        auto_free = trainer.recommend_training_profile(hw_free, num_samples=120, sovits_epochs=10, gpt_epochs=8)
        self.assertEqual(auto_free.batch_size, 6)
        self.assertEqual(auto_free.num_workers, 2)
        self.assertEqual(auto_free.sovits_save_every, 10)
        self.assertFalse(auto_free.if_save_latest)

        hw_pro = trainer.HardwareProfile("NVIDIA L4", vram_gb=22.5, sys_ram_gb=53.0, cpu_cores=8, tier="PRO_BALANCED")
        auto_pro = trainer.recommend_training_profile(hw_pro, num_samples=120, sovits_epochs=10, gpt_epochs=8)
        self.assertEqual(auto_pro.batch_size, 8)
        self.assertEqual(auto_pro.num_workers, 4)
        self.assertEqual(auto_pro.sovits_save_every, 5)

        hw_ultra = trainer.HardwareProfile("NVIDIA A100", vram_gb=40.0, sys_ram_gb=83.5, cpu_cores=12, tier="ULTRA_WORKSTATION")
        auto_ultra = trainer.recommend_training_profile(hw_ultra, num_samples=200, sovits_epochs=10, gpt_epochs=8)
        self.assertEqual(auto_ultra.batch_size, 12)
        self.assertEqual(auto_ultra.num_workers, 6)
        self.assertEqual(auto_ultra.sovits_save_every, 2)

        self.assertEqual(trainer.recommend_batch_size(8.0, 120, sys_ram_gb=32.0), 4)
        self.assertEqual(trainer.recommend_batch_size(14.56, 8, sys_ram_gb=12.7), 2)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gsv_dir = root / "GPT-SoVITS"
            cfg_dir = gsv_dir / "GPT_SoVITS" / "configs"
            cfg_dir.mkdir(parents=True, exist_ok=True)
            (cfg_dir / "s2v2ProPlus.json").write_text(
                json.dumps({"train": {}, "model": {}, "data": {}}),
                encoding="utf-8",
            )
            (cfg_dir / "s1longer-v2.yaml").write_text(
                "train:\n  batch_size: 4\n  epochs: 15\ndata:\n  num_workers: 6\n",
                encoding="utf-8",
            )

            opt_dir = gsv_dir / "logs" / "my_v1"
            s2_json = trainer.build_sovits_train_config(
                gsv_dir, opt_dir, gsv_dir / "SoVITS_weights_v2ProPlus", "my_v1",
                epochs=10, batch_size=6, save_every_epoch=10, if_save_latest=False,
            )
            s2 = json.loads(s2_json.read_text(encoding="utf-8"))
            self.assertEqual(s2["train"]["batch_size"], 6)
            self.assertEqual(s2["train"]["epochs"], 10)
            self.assertFalse(s2["train"]["if_save_latest"])
            self.assertEqual(s2["version"], "v2ProPlus")

            s1_yaml = trainer.build_gpt_train_config(
                gsv_dir, opt_dir, gsv_dir / "GPT_weights_v2ProPlus", "my_v1",
                epochs=8, batch_size=6, save_every_epoch=8, if_dpo=True, num_workers=2, if_save_latest=False,
            )
            s1_txt = s1_yaml.read_text(encoding="utf-8")
            self.assertIn("batch_size: 6", s1_txt)
            self.assertIn("num_workers: 2", s1_txt)
            self.assertIn("if_dpo: true", s1_txt)
            self.assertIn("if_save_latest: false", s1_txt)


if __name__ == "__main__":
    unittest.main()
