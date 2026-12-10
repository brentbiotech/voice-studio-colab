"""
Phase 0 跨平台核心底座自動化單元與整合測試（零外部套件依賴，僅需 numpy）
執行方式：
  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import http.server
import json
import socketserver
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from voice_studio import audio_prep, batch_tts, bootstrap
from voice_studio.paths import StudioPaths, normalize_rel_path


def _make_synthetic_speech_wav(
    path: Path,
    sr: int = 48000,
    dur_sec: float = 6.0,
    noise_amp: float = 0.004,
    speech_amp: float = 0.25,
    dual_mono: bool = True,
    clip_burst: bool = False,
) -> None:
    """合成帶前後靜默、穩態室噪、40Hz 嗡聲與 220Hz/440Hz 模擬語音脈衝之測試 WAV。"""
    rng = np.random.default_rng(42)
    n = int(sr * dur_sec)
    t = np.arange(n) / float(sr)
    sig = rng.normal(0.0, noise_amp, size=n) + 0.015 * np.sin(2.0 * np.pi * 40.0 * t)

    # 依總時長按比例加入 2 段模擬語音脈衝，避免短測檔超出陣列範圍
    spans = [(0.12 * dur_sec, 0.45 * dur_sec), (0.52 * dur_sec, 0.90 * dur_sec)]
    for s0, s1 in spans:
        i0 = max(0, int(s0 * sr))
        i1 = min(n, int(s1 * sr))
        if i1 <= i0 + 16:
            continue
        tt = t[i0:i1]
        env = np.sin(np.pi * np.linspace(0, 1, len(tt))) ** 0.4
        voice = (
            speech_amp * np.sin(2.0 * np.pi * 220.0 * tt)
            + 0.5 * speech_amp * np.sin(2.0 * np.pi * 440.0 * tt)
        ) * env
        sig[i0:i1] += voice

    if clip_burst:
        c0, c1 = int(0.20 * n), int(0.28 * n)
        sig[c0:c1] = 1.0

    sig = np.clip(sig, -1.0, 1.0)
    if dual_mono:
        # 寫 16-bit 立體聲 Dual-Mono WAV 測轉單聲道與讀取相容性
        pcm_i16 = np.round(sig * 32767.0).astype("<i2")
        stereo = np.stack([pcm_i16, pcm_i16], axis=1).tobytes()
        import struct

        header = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            36 + len(stereo),
            b"WAVE",
            b"fmt ",
            16,
            1,
            2,
            sr,
            sr * 4,
            4,
            16,
            b"data",
            len(stereo),
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(header + stereo)
    else:
        audio_prep.write_wav_24bit_mono(path, sig, sr)


class TestStudioPaths(unittest.TestCase):
    def test_drive_layout_and_rel_path_normalization(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = StudioPaths.detect(
                drive_root=root / "MyDrive" / "VoiceStudio_Colab",
                local_root=root / "local_rt",
                gsv_dir=root / "GPT-SoVITS",
            )
            paths.ensure_drive_layout(voice_name="alice_v1")

            self.assertTrue(paths.pretrained_cache_dir.is_dir())
            self.assertTrue(paths.raw_audio_dir("alice_v1").is_dir())
            self.assertTrue(paths.model_checkpoints_dir("alice_v1").is_dir())
            self.assertTrue(paths.model_ref_audios_dir("alice_v1").is_dir())
            self.assertTrue(paths.model_weights_dir("alice_v1").is_dir())
            self.assertTrue(paths.scripts_dir.is_dir())
            self.assertTrue(paths.outputs_root.is_dir())

            norm = normalize_rel_path(r"GPT_SoVITS\pretrained_models\s1v3.ckpt")
            self.assertEqual(norm.parts, ("GPT_SoVITS", "pretrained_models", "s1v3.ckpt"))


class TestBootstrapHelpers(unittest.TestCase):
    def test_constraints_and_req_filter_and_shim(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfile = bootstrap.build_runtime_constraints(root / "constraints_rt.txt")
            content = cfile.read_text(encoding="utf-8")
            for must_have in [
                "numpy<2.0",
                "setuptools<81",
                "websockets>=10.0,<13.0",
                "huggingface-hub>=0.25.0,<1.0",
                "gradio==4.44.1",
                "gradio-client==1.3.0",
                "x-transformers==2.31.20",
            ]:
                self.assertIn(must_have, content)

            mock_req = root / "requirements.txt"
            mock_req.write_text(
                "\n".join(
                    [
                        "--extra-index-url https://download.pytorch.org/whl/cu124",
                        "# comment",
                        "torch==2.5.0",
                        "pyopenjtalk>=0.3.0",
                        "huggingface-hub",
                        "opencc",
                        "python-mecab-ko",
                        "jieba_fast",
                        "gradio>=5.0",
                        "x-transformers",
                        "librosa==0.10.2",
                        "soundfile",
                        "transformers>=4.43",
                    ]
                ),
                encoding="utf-8",
            )
            kept, skipped = bootstrap.filter_gsv_requirements(mock_req, root / "filtered.txt")
            self.assertEqual(kept, ["librosa==0.10.2", "soundfile", "transformers>=4.43"])
            self.assertGreaterEqual(len(skipped), 8)

            shim_dir = bootstrap.install_jieba_fast_shim(site_packages=root / "site")
            self.assertTrue((shim_dir / "__init__.py").exists())
            self.assertTrue((shim_dir / "posseg.py").exists())

            yaml_out = bootstrap.render_infer_yaml(root / "gsv")
            yaml_txt = yaml_out.read_text(encoding="utf-8")
            self.assertIn("s2Gv2ProPlus.pth", yaml_txt)
            self.assertNotIn("brent_voice", yaml_txt)
            self.assertNotIn("C:\\", yaml_txt)


class TestAudioPrepPipeline(unittest.TestCase):
    def test_clean_audio_and_clipping_detection(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_dir = root / "raw"
            out_dir = root / "clean"
            _make_synthetic_speech_wav(raw_dir / "take01.wav", dur_sec=9.0, noise_amp=0.005, dual_mono=True)
            _make_synthetic_speech_wav(raw_dir / "take02_clip.wav", dur_sec=5.0, clip_burst=True, dual_mono=False)

            summary = audio_prep.process_audio_folder(raw_dir, out_dir, enable_denoise=True)
            self.assertEqual(summary.total_files, 2)
            self.assertTrue((out_dir / "prep_report.json").exists())

            rep_clean = next(r for r in summary.files if r.source_name == "take01.wav")
            rep_clip = next(r for r in summary.files if r.source_name == "take02_clip.wav")

            self.assertEqual(rep_clean.status, "OK")
            self.assertAlmostEqual(rep_clean.final_lufs, -16.0, delta=0.15)
            self.assertLessEqual(rep_clean.true_peak_dbtp, -0.95)
            self.assertLess(rep_clean.floor_after_db, rep_clean.floor_before_db)

            self.assertEqual(rep_clip.status, "FAIL")
            self.assertGreater(rep_clip.clip_ratio_pct, 0.1)


class TestBatchTTSCrossPlatform(unittest.TestCase):
    def _create_mock_voice_dir(self, root: Path) -> tuple[Path, Path]:
        gsv_dir = root / "GPT-SoVITS"
        s1_pretrain = gsv_dir / "GPT_SoVITS" / "pretrained_models" / "s1v3.ckpt"
        s1_pretrain.parent.mkdir(parents=True, exist_ok=True)
        s1_pretrain.write_bytes(b"mock-s1v3")

        model_dir = root / "models" / "demo_voice"
        weights_dir = model_dir / "weights"
        ref_dir = model_dir / "ref_audios"
        weights_dir.mkdir(parents=True, exist_ok=True)
        ref_dir.mkdir(parents=True, exist_ok=True)

        (weights_dir / "demo_voice-e8.ckpt").write_bytes(b"mock-gpt")
        (weights_dir / "demo_voice_e10_s400.pth").write_bytes(b"mock-sovits")

        for fname in ["ref_輕鬆聊天.wav", "ref_俐落專業.wav", "ref_沉穩溫暖.wav", "ref_短影音高能.wav"]:
            _make_synthetic_speech_wav(ref_dir / fname, sr=32000, dur_sec=2.0, dual_mono=False)

        profile = {
            "voice_name": "demo_voice",
            "default_profile": "俐落專業",
            "en_anchor_profile": "俐落專業",
            "weights": {
                "gpt_filename": "demo_voice-e8.ckpt",
                "sovits_filename": "demo_voice_e10_s400.pth",
            },
            "ref_profiles": {
                "輕鬆聊天": {
                    "ref_audio_filename": "ref_輕鬆聊天.wav",
                    "prompt_text": "這是一段輕鬆聊天的測試參考文字。",
                    "prompt_lang": "zh",
                    "speed_factor": 1.00,
                    "temperature": 0.72,
                },
                "俐落專業": {
                    "ref_audio_filename": "ref_俐落專業.wav",
                    "prompt_text": "這是一段俐落專業的測試參考文字。",
                    "prompt_lang": "zh",
                    "speed_factor": 1.02,
                    "temperature": 0.68,
                },
                "沉穩溫暖": {
                    "ref_audio_filename": "ref_沉穩溫暖.wav",
                    "prompt_text": "這是一段沉穩溫暖的測試參考文字。",
                    "prompt_lang": "zh",
                    "speed_factor": 0.98,
                    "temperature": 0.68,
                },
                "短影音高能": {
                    "ref_audio_filename": "ref_短影音高能.wav",
                    "prompt_text": "這是一段短影音高能的測試參考文字！",
                    "prompt_lang": "zh",
                    "speed_factor": 1.04,
                    "temperature": 0.72,
                },
            },
        }
        profile_path = model_dir / "voice_profile.json"
        profile_path.write_text(json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8")
        return gsv_dir, profile_path

    def test_zh_and_en_parsing_and_pronunciation_fixes(self):
        with tempfile.TemporaryDirectory() as td:
            gsv_dir, profile_path = self._create_mock_voice_dir(Path(td))

            cfg_zh = batch_tts.load_config_from_voice_profile(profile_path, language="zh", gsv_dir=gsv_dir)
            zh_script = (
                "# 分鏡註解應被忽略\n"
                "[語氣:短影音高能]\n"
                "不要再重複犯一樣的錯，這筆給付其實完全不用擔心！\n"
                "[停頓:0.25]\n"
                "[語氣:沉穩溫暖]\n"
                "[語速:0.96]\n"
                "把風險規劃做好，家人才能更安心。\n"
            )
            res_zh = batch_tts.synthesize_batch(zh_script, cfg_zh, Path(td) / "out_zh", job_name="zh_dry", dry_run=True)
            self.assertTrue(res_zh.dry_run)
            self.assertEqual(len(res_zh.segments), 3)
            self.assertIn("重複", res_zh.segments[0].raw_text)
            self.assertIn("重覆", res_zh.segments[0].tts_text)
            self.assertIn("幾付", res_zh.segments[0].tts_text)
            self.assertEqual(res_zh.segments[1].kind, "pause")
            self.assertAlmostEqual(res_zh.segments[2].speed, 0.96)

            cfg_en = batch_tts.load_config_from_voice_profile(profile_path, language="en", gsv_dir=gsv_dir)
            self.assertTrue(cfg_en["weights"]["gpt_weights_path"].endswith("s1v3.ckpt"))
            en_script = (
                "[Tone:Hook]\n"
                "Modern A.I. tools and AI workflows save hours of re-recording so your team can stay synced.\n"
            )
            res_en = batch_tts.synthesize_batch(en_script, cfg_en, Path(td) / "out_en", job_name="en_dry", dry_run=True)
            self.assertEqual(len(res_en.segments), 1)
            self.assertIn("artificial intelligence workflows", res_en.segments[0].tts_text)
            self.assertIn("recording again", res_en.segments[0].tts_text)
            self.assertIn("stay in sync", res_en.segments[0].tts_text)

    def test_end_to_end_mock_api_and_reroll(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gsv_dir, profile_path = self._create_mock_voice_dir(root)

            # 準備模擬 TTS API 回傳之 32kHz 合法 WAV 位元組（長度約 2.2s 以通過品質守衛）
            mock_wav_path = root / "_api_reply.wav"
            _make_synthetic_speech_wav(mock_wav_path, sr=32000, dur_sec=2.6, noise_amp=0.001, dual_mono=False)
            mock_wav_bytes = mock_wav_path.read_bytes()

            recorded_calls: List[str] = []

            class MockTTSHandler(http.server.BaseHTTPRequestHandler):
                def log_message(self, format, *args):
                    return

                def do_GET(self):
                    recorded_calls.append(f"GET {self.path.split('?')[0]}")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.end_headers()
                    self.wfile.write(b"OK")

                def do_POST(self):
                    length = int(self.headers.get("Content-Length", "0"))
                    _ = self.rfile.read(length)
                    recorded_calls.append(f"POST {self.path}")
                    self.send_response(200)
                    self.send_header("Content-Type", "audio/wav")
                    self.end_headers()
                    self.wfile.write(mock_wav_bytes)

            with socketserver.TCPServer(("127.0.0.1", 0), MockTTSHandler) as httpd:
                port = httpd.server_address[1]
                th = threading.Thread(target=httpd.serve_forever, daemon=True)
                th.start()
                try:
                    api_url = f"http://127.0.0.1:{port}"
                    cfg = batch_tts.load_config_from_voice_profile(
                        profile_path, language="zh", gsv_dir=gsv_dir, api_url=api_url
                    )
                    script_txt = (
                        "[語氣:俐落專業]\n"
                        "第一句用來測試自動化批次配音流程。\n"
                        "第二句用來測試單句重抽與字幕重組。\n"
                    )
                    out_dir = root / "batch_out"
                    res1 = batch_tts.synthesize_batch(script_txt, cfg, out_dir, job_name="demo_ep01")
                    self.assertIsNotNone(res1.master_wav_path)
                    self.assertTrue(res1.master_wav_path.exists())
                    self.assertTrue(res1.srt_path.exists())
                    self.assertEqual(len(res1.segments), 2)
                    self.assertAlmostEqual(res1.output_lufs, -16.0, delta=0.5)
                    self.assertIn("GET /set_gpt_weights", recorded_calls)
                    self.assertIn("GET /set_sovits_weights", recorded_calls)

                    post_count_before = recorded_calls.count("POST /tts")
                    res2 = batch_tts.synthesize_batch(
                        script_txt, cfg, out_dir, job_name="demo_ep01", reroll={2}
                    )
                    post_count_after = recorded_calls.count("POST /tts")
                    self.assertTrue(res2.segments[0].reused)
                    self.assertFalse(res2.segments[1].reused)
                    self.assertEqual(post_count_after - post_count_before, 1)
                finally:
                    httpd.shutdown()


if __name__ == "__main__":
    unittest.main()
