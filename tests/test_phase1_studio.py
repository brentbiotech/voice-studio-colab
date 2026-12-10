"""
Phase 1 模型註冊、Colab 互動 UI 打包與 Notebook 靜態語法自動化測試
執行方式：
  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from voice_studio import batch_tts, bootstrap, colab_ui, model_registry
from voice_studio.paths import StudioPaths


class TestModelRegistry(unittest.TestCase):
    def test_auto_import_weights_and_ref_texts(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = StudioPaths.detect(
                drive_root=root / "MyDrive" / "VoiceStudio_Colab",
                local_root=root / "local",
                gsv_dir=root / "GPT-SoVITS",
            )
            paths.ensure_drive_layout(voice_name="creator_v3")

            # 放入多顆 epoch 權重，驗證會優先挑選 e8.ckpt 與 e10.pth
            w_dir = paths.model_weights_dir("creator_v3")
            (w_dir / "creator_v3-e4.ckpt").write_bytes(b"e4")
            (w_dir / "creator_v3-e8.ckpt").write_bytes(b"e8")
            (w_dir / "creator_v3-e10.ckpt").write_bytes(b"e10")
            (w_dir / "creator_v3_e6_s200.pth").write_bytes(b"s200")
            (w_dir / "creator_v3_e10_s420.pth").write_bytes(b"s420")

            ref_dir = paths.model_ref_audios_dir("creator_v3")
            for fn in ["ref_輕鬆聊天.wav", "ref_俐落專業.wav", "ref_沉穩溫暖.wav", "ref_短影音高能.wav"]:
                (ref_dir / fn).write_bytes(b"RIFFmock")

            (ref_dir / "ref_texts.txt").write_text(
                "# v3 格式測試\n"
                "輕鬆聊天 | ref_輕鬆聊天.wav | unit01_06.wav | 7.47s | 這是輕鬆聊天的參考句子。\n"
                "俐落專業 | ref_俐落專業.wav | unit02_02.wav | 7.58s | 這是俐落專業的參考句子。\n"
                "沉穩溫暖 | ref_沉穩溫暖.wav | unit03_12.wav | 8.34s | 這是沉穩溫暖的參考句子。\n"
                "短影音高能 | ref_短影音高能.wav | unit06_06.wav | 5.67s | 這是短影音高能的參考句子！\n",
                encoding="utf-8",
            )

            ready_before, pending_before = model_registry.list_available_voices(paths)
            self.assertEqual(ready_before, [])
            self.assertEqual(pending_before, ["creator_v3"])

            prof_path = model_registry.create_voice_profile_from_folder(paths, "creator_v3")
            self.assertTrue(prof_path.exists())

            ready_after, pending_after = model_registry.list_available_voices(paths)
            self.assertEqual(ready_after, ["creator_v3"])
            self.assertEqual(pending_after, [])

            # 驗證產出的 profile 可直接載入中文與英文 B 組設定
            cfg_zh = batch_tts.load_config_from_voice_profile(prof_path, language="zh", gsv_dir=paths.gsv_dir)
            self.assertTrue(cfg_zh["weights"]["gpt_weights_path"].endswith("creator_v3-e8.ckpt"))
            self.assertTrue(cfg_zh["weights"]["sovits_weights_path"].endswith("creator_v3_e10_s420.pth"))
            self.assertEqual(cfg_zh["ref_profiles"]["俐落專業"]["prompt_text"], "這是俐落專業的參考句子。")

            cfg_en = batch_tts.load_config_from_voice_profile(prof_path, language="en", gsv_dir=paths.gsv_dir)
            self.assertTrue(cfg_en["weights"]["gpt_weights_path"].endswith("s1v3.ckpt"))
            self.assertEqual(cfg_en["ref_profiles"]["Hook"]["ref_audio_filename"], "ref_俐落專業.wav")

    def test_parse_custom_fixes(self):
        parsed = model_registry.parse_custom_fixes("重複=重覆, 給付：幾付\nETF -> E T F；AI→人工智慧")
        self.assertEqual(
            parsed,
            {"重複": "重覆", "給付": "幾付", "ETF": "E T F", "AI": "人工智慧"},
        )

    def test_stage_voice_model_to_local_and_aux_cache_hit(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = StudioPaths.detect(
                drive_root=root / "MyDrive" / "VoiceStudio_Colab",
                local_root=root / "local",
                gsv_dir=root / "GPT-SoVITS",
            )
            paths.ensure_drive_layout(voice_name="demo_stage")

            w_dir = paths.model_weights_dir("demo_stage")
            (w_dir / "demo_stage-e4.ckpt").write_bytes(b"old-e4")
            (w_dir / "demo_stage-e8.ckpt").write_bytes(b"active-e8")
            (w_dir / "demo_stage_e10_s420.pth").write_bytes(b"active-e10")
            ref_dir = paths.model_ref_audios_dir("demo_stage")
            (ref_dir / "ref_俐落專業.wav").write_bytes(b"RIFF_REF")
            (ref_dir / "ref_texts.txt").write_text(
                "俐落專業 | ref_俐落專業.wav | u1.wav | 6.0s | 測試參考句。\n",
                encoding="utf-8",
            )
            model_registry.create_voice_profile_from_folder(paths, "demo_stage")

            staged_profile = model_registry.stage_voice_model_to_local(paths, "demo_stage")
            self.assertTrue(staged_profile.exists())
            self.assertTrue((staged_profile.parent / "weights" / "demo_stage-e8.ckpt").exists())
            self.assertTrue((staged_profile.parent / "weights" / "demo_stage_e10_s420.pth").exists())
            # 確認未使用的舊 epoch 不會浪費時間搬運
            self.assertFalse((staged_profile.parent / "weights" / "demo_stage-e4.ckpt").exists())
            self.assertTrue((staged_profile.parent / "ref_audios" / "ref_俐落專業.wav").exists())

            # 驗證 G2PWModel 與 fast_langdetect 命中 Drive 快取可還原至本地
            g2pw_cache = paths.pretrained_cache_dir / "G2PWModel"
            g2pw_cache.mkdir(parents=True, exist_ok=True)
            (g2pw_cache / "g2pW.onnx").write_bytes(b"mock-onnx")
            fld_cache = paths.pretrained_cache_dir / "fast_langdetect"
            fld_cache.mkdir(parents=True, exist_ok=True)
            (fld_cache / "lid.176.bin").write_bytes(b"mock-lid")

            st = bootstrap.sync_aux_runtime_caches(paths, use_drive_cache=True)
            self.assertEqual(st["G2PWModel"], "cache")
            self.assertEqual(st["fast_langdetect"], "cache")
            self.assertTrue((paths.gsv_dir / "GPT_SoVITS" / "text" / "G2PWModel" / "g2pW.onnx").exists())
            self.assertTrue((paths.gsv_dir / "GPT_SoVITS" / "pretrained_models" / "fast_langdetect" / "lid.176.bin").exists())


class TestColabUIHelpers(unittest.TestCase):
    def test_reroll_spec_parser(self):
        self.assertEqual(colab_ui.parse_reroll_spec("2, 5、7 9"), {2, 5, 7, 9})
        self.assertEqual(colab_ui.parse_reroll_spec(""), set())
        with self.assertRaises(ValueError):
            colab_ui.parse_reroll_spec("2,abc")

    def test_export_result_bundle_and_drive_sync(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            local_out = root / "local_out" / "ep01"
            drive_out_root = root / "drive_out"
            local_out.mkdir(parents=True, exist_ok=True)

            wav_p = local_out / "ep01_成品.wav"
            srt_p = local_out / "ep01_字幕草稿.srt"
            wav_p.write_bytes(b"RIFF_WAV_DATA")
            srt_p.write_text("1\n00:00:00,000 --> 00:00:02,000\n測試字幕\n", encoding="utf-8")

            res = batch_tts.BatchResult(
                job_name="ep01",
                output_dir=local_out,
                master_wav_path=wav_p,
                srt_path=srt_p,
                sample_rate=32000,
                total_duration_sec=2.0,
                output_lufs=-16.0,
                elapsed_sec=1.2,
                dry_run=False,
            )

            zip_path, drive_dest = colab_ui.export_result_bundle(res, drive_outputs_root=drive_out_root)
            self.assertTrue(zip_path.exists())
            self.assertIsNotNone(drive_dest)
            self.assertTrue((drive_dest / "ep01_成品.wav").exists())
            self.assertTrue((drive_dest / "ep01_字幕草稿.srt").exists())
            self.assertTrue((drive_dest / zip_path.name).exists())

            with zipfile.ZipFile(zip_path, "r") as zf:
                names = set(zf.namelist())
                self.assertEqual(names, {"ep01_成品.wav", "ep01_字幕草稿.srt"})


class TestNotebooksSyntax(unittest.TestCase):
    def test_all_notebooks_valid_json_and_python_syntax(self):
        nb_dir = REPO_ROOT / "notebooks"
        nbs = sorted(nb_dir.glob("*.ipynb"))
        self.assertGreaterEqual(len(nbs), 2)
        for nb_path in nbs:
            data = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertIn("cells", data)
            for idx, cell in enumerate(data["cells"]):
                if cell.get("cell_type") == "code":
                    src = "".join(cell.get("source", []))
                    compile(src, f"{nb_path.name}#cell_{idx}", "exec")


if __name__ == "__main__":
    unittest.main()
