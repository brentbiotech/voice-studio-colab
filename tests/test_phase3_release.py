"""
Phase 3 公開發布驗收測試：
1. 驗證通用黃金錄音腳本（90 句 ＋ 4 語氣參考音標記）可被 dataset_builder 正確解析。
2. 驗證 GitHub Pages 線上提詞機 docs/index.html 完整產出且內嵌全部單元。
3. 隱私與公開 Repo 安全隔離掃描：確保全專案公開檔案零殘留個人聲紋名或私密保險題材。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import build_teleprompter
from voice_studio import dataset_builder


class TestPhase3ReleaseQuality(unittest.TestCase):
    def test_universal_script_and_teleprompter_integrity(self):
        script_md = REPO_ROOT / "docs" / "universal_script_zh_tw.md"
        html_out = REPO_ROOT / "docs" / "index.html"
        self.assertTrue(script_md.exists())
        self.assertTrue(html_out.exists())

        # 1. 驗證 build_teleprompter 解析結構：6 正式單元 (90 句) + 1 自由口說單元 (3 題)
        units = build_teleprompter.parse_universal_md(script_md)
        self.assertEqual(len(units), 7)
        std_lines = [ln for u in units if not u["isFreeTalk"] for ln in u["lines"]]
        self.assertEqual(len(std_lines), 90)

        # 確認 4 種黃金參考音每組皆有 2 句候選
        ref_counts = {}
        for ln in std_lines:
            if ln["refType"]:
                ref_counts[ln["refType"]] = ref_counts.get(ln["refType"], 0) + 1
        self.assertEqual(
            ref_counts,
            {"輕鬆聊天": 2, "俐落專業": 2, "沉穩溫暖": 2, "短影音高能": 2},
        )

        # 2. 驗證 dataset_builder.parse_reference_script 可完整解析通用腳本
        parsed_for_asr = dataset_builder.parse_reference_script(script_md)
        self.assertGreaterEqual(len(parsed_for_asr), 90)
        tagged = [s for s in parsed_for_asr if s.get("ref_tag")]
        self.assertEqual(len(tagged), 8)

        # 3. 驗證線上提詞機 HTML 完整性
        html_txt = html_out.read_text(encoding="utf-8")
        self.assertIn("VoiceStudio-Colab", html_txt)
        self.assertIn("Unit 01", html_txt)
        self.assertIn("Unit 07", html_txt)
        self.assertIn("01_%E8%81%B2%E9%9F%B3%E5%BB%BA%E6%A8%A1", html_txt)
        self.assertIn("02_%E4%B8%AD%E8%8B%B1%E6%89%B9%E6%AC%A1", html_txt)

    def test_public_repo_privacy_and_isolation_audit(self):
        """確認公開 Repo 內無任何個人專屬聲紋權重檔名或私人保險業務腳本殘留。"""
        forbidden_tokens = [
            "brent_voice",
            "實支實付",
            "門診手術",
            "理賠金",
            "語音資料_重製版",
        ]
        scan_dirs = [
            REPO_ROOT / "docs",
            REPO_ROOT / "notebooks",
            REPO_ROOT / "templates",
            REPO_ROOT / "voice_studio",
            REPO_ROOT / "scripts",
            REPO_ROOT / "README.md",
        ]
        files_to_scan = []
        for target in scan_dirs:
            if target.is_file():
                files_to_scan.append(target)
            elif target.is_dir():
                for fp in target.rglob("*"):
                    if fp.is_file() and fp.suffix.lower() in {".py", ".md", ".html", ".json", ".yaml", ".ipynb", ".txt"}:
                        files_to_scan.append(fp)

        for fp in files_to_scan:
            text = fp.read_text(encoding="utf-8", errors="ignore")
            for tok in forbidden_tokens:
                self.assertNotIn(tok, text, msg=f"公開檔案 {fp.relative_to(REPO_ROOT)} 誤含私密字詞：{tok}")


if __name__ == "__main__":
    unittest.main()
