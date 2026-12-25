"""Check evidence selection, inactive drafts, prefill, and parity between forms."""

import re
import unittest

import prepare_form
import terminal_form as form


class EvidenceSourceTest(unittest.TestCase):
    def test_default_and_client_options(self):
        html = prepare_form.TEMPLATE.read_text(encoding="utf-8")
        fields = {"kind": "问题类型", "caseMode": "JIT 用例", "logMode": "报错信息",
                  "kernelMode": "kernel.cpp", "docMode": "文档", "evidenceMode": "材料来源",
                  "proMode": "Pro 源码", "isaMode": "pto-isa 源码", "scope": "处理范围"}
        for key, label in fields.items():
            with self.subTest(field=label):
                default, body = re.search(
                    rf'data-choice="{key}" data-default="([^"]+)">(.*?)</div>', html, re.S).groups()
                values = re.findall(r'data-v="([^"]+)">([^<]+)</button>', body)
                self.assertEqual(tuple(text for _, text in values), form.OPTIONS[label])
                self.assertEqual(default, values[0][0])
        for key, text in (("env", form.ENVIRONMENT_TIP), ("cann", form.CANN_TIP), ("source", form.SOURCE_TIP)):
            self.assertIn(f'id="pd-{key}-tip">{text}</div>', html)
        defaults = {key: values[0] for key, values in form.OPTIONS.items()}
        self.assertEqual(defaults["材料来源"], "环境与版本及源码")
        self.assertNotIn("取证限制", defaults)

    def test_switch_preserves_only_active_materials_in_request(self):
        for entry, kind in ((form.FULL, "报错诊断"), (form.FULL, "文档核对"), (form.DEV, "报错诊断")):
            with self.subTest(entry=entry, kind=kind):
                choices = {key: values[0] for key, values in form.OPTIONS.items()}
                choices.update({"诊断入口": entry, "问题类型": kind})
                drafts = {("CANN 包", "本地目录"): "/test/cann",
                          ("环境与版本", "粘贴文本"): "Pro R5, CANN R5",
                          ("Pro 源码", "本地目录"): "/test/pro"}
                source_request = form.request(choices, drafts)
                self.assertIn("Pro R5, CANN R5", source_request)
                self.assertIn("Pro 源码：远程", source_request)
                self.assertNotIn("/test/cann", source_request)
                choices["材料来源"] = "本地 CANN 包"
                package_request = form.request(choices, drafts)
                self.assertIn("/test/cann", package_request)
                for inactive in ("环境与版本", "Pro 源码", "pto-isa 源码", "远程"):
                    self.assertNotIn(inactive, package_request)
                self.assertNotIn("取证限制", package_request)
                choices["材料来源"] = "环境与版本及源码"
                self.assertEqual(form.request(choices, drafts), source_request)
                choices["Pro 源码"] = "本地目录"
                self.assertIn("/test/pro", form.request(choices, drafts))
                choices["Pro 源码"] = "无"
                self.assertNotIn("/test/pro", form.request(choices, drafts))

    def test_prefill_selects_source_and_preserves_local_directories(self):
        self.assertEqual(prepare_form.form_values({})["evidenceMode"], "source")
        self.assertEqual(prepare_form.form_values({"cann_root": "/test/cann"})["evidenceMode"], "cann")
        self.assertEqual(prepare_form.form_values({"cann_root": "无"})["evidenceMode"], "source")
        values = prepare_form.form_values({"pro_source": "/test/pro", "isa_source": "远程"})
        self.assertEqual(values["proMode"], "path")
        self.assertEqual(values["isaMode"], "remote")
        values = prepare_form.form_values({"evidence_source": "环境与版本及源码", "cann_root": "/old/cann"})
        self.assertEqual(values["evidenceMode"], "source")
        self.assertEqual(values["cann"], "/old/cann")

    def test_legacy_restrictions_survive_prefill(self):
        values = prepare_form.form_values({"limit": "仅本地", "version": "R5", "pro_source": "/test/pro"})
        self.assertEqual(values["legacyLimit"], "仅本地")
        self.assertEqual(values["legacyVersion"], "R5")
        self.assertEqual(values["proMode"], "path")
        self.assertEqual(values["isaMode"], "none")

    def test_invalid_source(self):
        with self.assertRaises(ValueError):
            prepare_form.form_values({"cann_root": 123})


if __name__ == "__main__":
    unittest.main()
