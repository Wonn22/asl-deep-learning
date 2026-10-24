import csv
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

from PIL import Image


SCRIPT = Path(__file__).resolve().parents[1] / "src" / "data" / "inspect_dataset.py"
SPEC = importlib.util.spec_from_file_location("inspect_dataset", SCRIPT)
inspector = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = inspector
SPEC.loader.exec_module(inspector)


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.raw = self.base / "archive"
        self.raw.mkdir()
        self.out = self.base / "inspection"

    def train(self, label, name):
        path = self.raw / "asl_alphabet_train" / "asl_alphabet_train" / label / name
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def supplied_path(self, label):
        path = self.raw / "asl_alphabet_test" / "asl_alphabet_test" / f"{label}_test.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def image(self, path, color=(70, 100, 130), mode="RGB", size=(32, 32), format=None):
        Image.new(mode, size, color).save(path, format=format)
        return path

    def run_audit(self, **options):
        with redirect_stderr(io.StringIO()):
            return inspector.audit(self.raw, self.out, **options)

    def rows(self, name="manifest.csv"):
        with (self.out / name).open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    def snapshot(self):
        return {path.relative_to(self.raw).as_posix(): (path.stat().st_size, path.stat().st_mtime_ns,
                                                      hashlib.sha256(path.read_bytes()).hexdigest())
                for path in self.raw.rglob("*") if path.is_file()}

    def baseline(self):
        path = self.base / "baseline.csv"
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["relative_path", "size_bytes", "mtime_ns", "sha256"])
            for relative, values in sorted(self.snapshot().items()):
                writer.writerow([relative, *values])
        return path

    def test_all_outputs_exact_groups_label_provenance_and_raw_preservation(self):
        first = self.image(self.train("J", "one.png"))
        shutil.copyfile(first, self.train("J", "two.png"))
        shutil.copyfile(first, self.train("Z", "three.png"))
        shutil.copyfile(first, self.supplied_path("J"))
        shutil.copyfile(first, self.raw / "unknown.png")
        self.train("Empty", "unused").parent.mkdir(exist_ok=True)
        before = self.snapshot()
        baseline = self.baseline()
        baseline_bytes = baseline.read_bytes()
        result = self.run_audit(baseline=baseline)
        self.assertEqual(result["status"], "complete")
        self.assertTrue(result["raw_preservation"]["passed"])
        self.assertTrue(result["baseline_reconciliation"]["passed"])
        self.assertEqual(before, self.snapshot())
        self.assertEqual(baseline.read_bytes(), baseline_bytes)
        self.assertEqual(result["file_count"], 5)
        manifest = self.rows()
        self.assertEqual({row["label"] for row in manifest}, {"J", "Z", ""})
        supplied = next(row for row in manifest if row["source_set"] == "supplied_test")
        self.assertEqual(supplied["label_origin"], "inferred_filename")
        self.assertEqual(supplied["folder_label"], "")
        self.assertTrue(next(row for row in manifest if row["source_set"] == "unknown")["layout_warning"])
        for kind in ("exact", "pixel"):
            group = next(group for group in result["duplicate_groups"] if group["kind"] == kind)
            self.assertEqual(len(group["member_indices"]), 5)
            self.assertTrue(group["crosslabel"])
            self.assertTrue(group["crosssource"])
            self.assertTrue(group["unknownlabel"])
        self.assertEqual(len(self.rows("duplicate_members.csv")), 10)
        self.assertTrue(any(row["label"] == "Empty" and row["files"] == 0 for row in result["counts_by_source_label"]))
        gallery = self.rows("gallery_samples.csv")
        self.assertEqual({(row["source_set"], row["label"]) for row in gallery},
                         {("train", "J"), ("train", "Z"), ("supplied_test", "J")})
        for sample in gallery:
            self.assertEqual(manifest[int(sample["manifest_id"])]["relative_path"], sample["relative_path"])
        for name in ("manifest.csv", "duplicate_members.csv", "invalid_files.csv", "near_duplicates.csv",
                     "summary.json", "report.html", "gallery.jpg", "gallery_samples.csv"):
            self.assertTrue((self.out / name).is_file(), name)
        with Image.open(self.out / "gallery.jpg") as image:
            image.load()
        report = (self.out / "report.html").read_text(encoding="utf-8")
        self.assertIn("data:image/jpeg;base64,", report)
        self.assertIn("no recall guarantee", report)
        self.assertIn("unknown.png", report)
        self.assertNotIn("__PRESERVATION__", report)
        self.assertEqual(json.loads((self.out / "summary.json").read_text())["exit_code"], 0)

    def test_report_exposes_same_label_train_test_overlap(self):
        original = self.image(self.train("A", "original.png"))
        supplied = self.supplied_path("A")
        shutil.copyfile(original, supplied)
        self.run_audit()
        report = (self.out / "report.html").read_text(encoding="utf-8")
        self.assertIn("Byte duplicate groups: 1", report)
        self.assertIn("Decoded pixel duplicate groups: 1", report)
        self.assertIn(original.relative_to(self.raw).as_posix(), report)
        self.assertIn(supplied.relative_to(self.raw).as_posix(), report)
        self.assertIn("crosssource", report)

    def test_lossless_formats_and_opaque_rgba_share_pixels_but_alpha_and_dimensions_do_not(self):
        self.image(self.train("A", "rgb.png"))
        self.image(self.train("A", "rgb.bmp"))
        self.image(self.train("B", "opaque.png"), color=(70, 100, 130, 255), mode="RGBA")
        self.image(self.train("B", "alpha.png"), color=(70, 100, 130, 200), mode="RGBA")
        self.image(self.train("B", "dimensions.png"), size=(16, 64))
        self.run_audit()
        rows = {Path(row["relative_path"]).name: row for row in self.rows()}
        equivalent = [rows[name] for name in ("rgb.png", "rgb.bmp", "opaque.png")]
        self.assertEqual(len({row["pixel_sha256"] for row in equivalent}), 1)
        self.assertEqual(len({row["byte_sha256"] for row in equivalent}), 3)
        self.assertNotEqual(rows["alpha.png"]["pixel_sha256"], rows["opaque.png"]["pixel_sha256"])
        self.assertNotEqual(rows["dimensions.png"]["pixel_sha256"], rows["rgb.png"]["pixel_sha256"])

    def test_native_16_bit_values_remain_distinct_and_skip_near(self):
        for number, value in enumerate((256, 257)):
            self.image(self.train("A", f"native{number}.tiff"), mode="I;16", color=value)
        result = self.run_audit()
        rows = self.rows()
        self.assertEqual({row["decode_status"] for row in rows}, {"valid"})
        self.assertEqual(len({row["pixel_sha256"] for row in rows}), 2)
        self.assertTrue(all("native:" in row["frames"] for row in rows))
        self.assertTrue(all(not row["dhash64"] for row in rows))
        self.assertEqual(result["near_coverage"]["skipped"], 2)

    def test_corrupt_nonimage_and_strict_truncated_jpeg_keep_byte_hashes(self):
        broken = self.train("A", "broken.jpg")
        broken.write_bytes(b"not an image")
        shutil.copyfile(broken, self.train("B", "copy.jpg"))
        (self.raw / "notes.txt").write_text("unrelated artifact", encoding="utf-8")
        jpeg = self.image(self.train("Z", "truncated.jpg"), format="JPEG")
        jpeg.write_bytes(jpeg.read_bytes()[:-2])
        result = self.run_audit()
        rows = self.rows()
        self.assertEqual(result["file_count"], 4)
        self.assertEqual(result["valid_files"], 0)
        self.assertTrue(all(row["byte_sha256"] and not row["pixel_sha256"] for row in rows))
        self.assertEqual(len(self.rows("invalid_files.csv")), 4)
        self.assertTrue(any(group["kind"] == "exact" and len(group["member_indices"]) == 2
                            for group in result["duplicate_groups"]))
        self.assertEqual(self.rows("gallery_samples.csv"), [])
        self.assertTrue(result["raw_preservation"]["passed"])

    def test_multiframe_fully_loaded_and_later_frame_failure_has_no_pixel_hash(self):
        frames = [Image.new("RGB", (32, 32), color) for color in ("red", "green", "blue")]
        good = self.train("A", "frames.tiff")
        frames[0].save(good, save_all=True, append_images=frames[1:], compression="raw")
        bad = self.train("B", "later_failure.tiff")
        bad.write_bytes(good.read_bytes()[:-100])
        result = self.run_audit()
        rows = {Path(row["relative_path"]).name: row for row in self.rows()}
        self.assertEqual(rows["frames.tiff"]["frame_count"], "3")
        self.assertEqual(rows["frames.tiff"]["decoded_frame_count"], "3")
        self.assertEqual(rows["frames.tiff"]["decode_status"], "valid")
        bad_row = rows["later_failure.tiff"]
        self.assertEqual(bad_row["decode_status"], "invalid")
        self.assertGreater(int(bad_row["decoded_frame_count"]), 0)
        self.assertLess(int(bad_row["decoded_frame_count"]), 3)
        self.assertEqual(bad_row["pixel_sha256"], "")
        self.assertEqual(bad_row["dhash64"], "")
        self.assertEqual(result["near_coverage"]["eligible"], 0)

    def test_animation_timing_is_excluded_from_canonical_pixels(self):
        first, second = Image.new("RGB", (12, 12), "red"), Image.new("RGB", (12, 12), "blue")
        for duration, name in ((50, "fast.gif"), (200, "slow.gif")):
            first.save(self.train("A", name), save_all=True, append_images=[second], duration=duration, loop=0)
        self.run_audit()
        rows = self.rows()
        self.assertEqual({row["decode_status"] for row in rows}, {"valid"})
        self.assertEqual({row["decoded_frame_count"] for row in rows}, {"2"})
        self.assertEqual(len({row["byte_sha256"] for row in rows}), 2)
        self.assertEqual(len({row["pixel_sha256"] for row in rows}), 1)

    def test_resource_error_is_a_finding_with_original_byte_hash(self):
        path = self.image(self.train("A", "oversized.png"), size=(512, 512))
        original_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        with mock.patch.object(Image, "MAX_IMAGE_PIXELS", 100_000):
            result = self.run_audit()
        row = self.rows()[0]
        self.assertEqual(row["decode_status"], "resource_error")
        self.assertEqual(row["error_stage"], "verify")
        self.assertEqual(row["byte_sha256"], original_sha)
        self.assertEqual(row["pixel_sha256"], "")
        self.assertTrue(result["raw_preservation"]["passed"])

    def test_final_rehash_detects_during_audit_changes_without_baseline(self):
        path = self.image(self.train("A", "one.png"))
        before = path.stat()
        initial_bytes = path.read_bytes()
        save = Image.Image.save
        changed = False

        def save_and_change(image, target, *args, **kwargs):
            nonlocal changed
            answer = save(image, target, *args, **kwargs)
            if not changed:
                changed = True
                path.write_bytes(initial_bytes[:-1] + bytes([initial_bytes[-1] ^ 1]))
                os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
            return answer

        with mock.patch.object(Image.Image, "save", save_and_change):
            result = self.run_audit()
        self.assertTrue(changed)
        self.assertEqual(result["exit_code"], 1)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["raw_preservation"]["modifications"], [path.relative_to(self.raw).as_posix()])
        self.assertFalse(result["raw_preservation"]["passed"])

    def test_exact_group_members_remain_uncapped_when_near_search_exhausts(self):
        first = self.image(self.train("A", "copy00.png"))
        for number in range(1, 20):
            shutil.copyfile(first, self.train("B", f"copy{number:02}.png"))
        result = self.run_audit(near_candidate_cap=1)
        self.assertTrue(result["near_coverage"]["cap_exhausted"])
        self.assertEqual(len(result["duplicate_groups"]), 2)
        self.assertTrue(all(len(group["member_indices"]) == 20 for group in result["duplicate_groups"]))
        self.assertEqual(len(self.rows("duplicate_members.csv")), 40)
        self.assertEqual(self.rows("near_duplicates.csv"), [])

    def test_near_candidate_bounded_search_and_alpha_scoring(self):
        for name, difference in (("base.png", 0), ("perturbed.png", 2)):
            image = Image.new("RGB", (32, 32))
            image.putdata([(20 + x * 5 + difference, 30 + y * 3, 70) for y in range(32) for x in range(32)])
            image.save(self.train("A" if not difference else "B", name))
        self.image(self.train("C", "opaque.png"), color=(50, 50, 50, 255), mode="RGBA")
        self.image(self.train("D", "transparent.png"), color=(50, 50, 50, 0), mode="RGBA")
        result = self.run_audit()
        pairs = self.rows("near_duplicates.csv")
        expected = next(row for row in pairs if {Path(row["path_a"]).name, Path(row["path_b"]).name} == {"base.png", "perturbed.png"})
        self.assertLessEqual(float(expected["thumbnail_mae"]), 8)
        self.assertLessEqual(int(expected["distance"]), 4)
        self.assertEqual(expected["review_status"], "unresolved_candidate")
        self.assertFalse(any({Path(row["path_a"]).name, Path(row["path_b"]).name} == {"opaque.png", "transparent.png"} for row in pairs))
        self.assertFalse(result["near_coverage"]["cap_exhausted"])

    def test_meaningful_candidate_cap_and_output_cap(self):
        for number in range(16):
            self.image(self.train("A", f"image{number:02}.png"), color=(60 + number, 60, 60))
        result = self.run_audit(near_candidate_cap=3, near_output_cap=1)
        coverage = result["near_coverage"]
        self.assertTrue(coverage["cap_exhausted"])
        self.assertEqual(coverage["comparisons_evaluated"], 3)
        self.assertEqual(coverage["unique_pairs_tracked"], 3)
        self.assertEqual(len(self.rows("near_duplicates.csv")), 1)
        self.assertTrue(coverage["output_truncated"])
        self.assertGreater(coverage["matching_candidates"], 1)
        self.assertGreater(coverage["crowded_buckets"], 0)
        self.assertGreater(coverage["possible_omitted_bucket_comparisons"], 0)

    def test_unknown_layout_and_labels_empty_directories_and_nested_files_retained(self):
        self.image(self.train("Surprise", "odd.png"))
        nested = self.train("J", "nested/inside.png")
        self.image(nested)
        self.image(self.supplied_path("Z"), format="PNG")
        self.image(self.raw / "loose.png")
        empty = self.raw / "unrelated" / "empty"
        empty.mkdir(parents=True)
        result = self.run_audit()
        self.assertEqual(result["file_count"], 4)
        rows = self.rows()
        self.assertTrue(next(row for row in rows if row["label"] == "Surprise")["layout_warning"])
        self.assertIn("unexpected_nested_train_path", next(row for row in rows if row["label"] == "J")["layout_warning"])
        self.assertTrue(any(row["relative_path"] == "unrelated/empty" and row["empty"] for row in result["directories"]))
        self.assertTrue(any(row["relative_path"] == "unrelated/empty" and row["stage"] == "directory_layout"
                            for row in result["source_anomalies"]))
        self.assertEqual({row["label"] for row in rows}, {"Surprise", "J", "Z", ""})

    def test_deterministic_spaced_gallery_samples(self):
        for number in range(7):
            self.image(self.train("J", f"image{number}.png"), color=(number, 0, 0))
        self.run_audit()
        samples = self.rows("gallery_samples.csv")
        self.assertEqual([Path(row["relative_path"]).name for row in samples], ["image0.png", "image3.png", "image6.png"])

    def test_output_under_raw_raw_itself_ancestor_and_existing_refused(self):
        self.image(self.train("A", "one.png"))
        before = self.snapshot()
        for output in (self.raw / "new", self.raw, self.base):
            with self.subTest(output=output), self.assertRaises((ValueError, FileExistsError)):
                inspector.audit(self.raw, output)
        self.out.mkdir()
        marker = self.out / "keep.txt"
        marker.write_bytes(b"preserve")
        with self.assertRaises(FileExistsError):
            inspector.audit(self.raw, self.out)
        self.assertEqual(marker.read_bytes(), b"preserve")
        self.assertFalse((self.raw / "new").exists())
        self.assertEqual(before, self.snapshot())

    def test_baseline_addition_removal_and_content_mismatch_fail_closed(self):
        for change in ("addition", "removal", "content"):
            with self.subTest(change=change), tempfile.TemporaryDirectory(dir=self.base) as directory:
                root = Path(directory) / "raw"
                root.mkdir()
                (root / "one.txt").write_bytes(b"initial")
                (root / "two.txt").write_bytes(b"second")
                baseline = Path(directory) / "baseline.csv"
                with baseline.open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["relative_path", "size_bytes", "mtime_ns", "sha256"])
                    for path in sorted(root.iterdir()):
                        writer.writerow([path.name, path.stat().st_size, path.stat().st_mtime_ns,
                                         hashlib.sha256(path.read_bytes()).hexdigest()])
                if change == "addition":
                    (root / "three.txt").write_bytes(b"new")
                elif change == "removal":
                    (root / "two.txt").unlink()
                else:
                    old = (root / "one.txt").stat()
                    (root / "one.txt").write_bytes(b"changed")
                    os.utime(root / "one.txt", ns=(old.st_atime_ns, old.st_mtime_ns))
                with redirect_stderr(io.StringIO()):
                    result = inspector.audit(root, Path(directory) / "out", baseline)
                self.assertEqual(result["exit_code"], 1)
                self.assertEqual(result["status"], "incomplete")
                self.assertFalse(result["baseline_reconciliation"]["passed"])
                self.assertFalse(result["raw_preservation"]["passed"])
                key = {"addition": "additions", "removal": "removals", "content": "modifications"}[change]
                self.assertTrue(result["baseline_reconciliation"][key])

    def test_symlink_entries_not_followed_and_output_symlink_rejected(self):
        external = self.base / "external"
        external.mkdir()
        (external / "secret.txt").write_bytes(b"outside")
        link = self.raw / "linked"
        try:
            link.symlink_to(external, target_is_directory=True)
        except OSError as exc:
            self.skipTest(f"Symlink unavailable: {exc}")
        result = self.run_audit()
        self.assertEqual(result["file_count"], 0)
        self.assertEqual(result["status"], "incomplete")
        self.assertTrue(any(row["relative_path"] == "linked" for row in result["traversal_issues"]))
        with self.assertRaises(ValueError):
            inspector.audit(self.raw, link / "out")
        self.assertFalse((external / "out").exists())

    @unittest.skipUnless(os.name == "nt", "Windows junction test")
    def test_junction_source_and_output_ancestry_refused(self):
        external = self.base / "outside"
        external.mkdir()
        (external / "hidden.txt").write_bytes(b"outside raw")
        link = self.raw / "junction"
        command = f'cmd /d /c mklink /J "{link}" "{external}"'
        completed = subprocess.run(command, capture_output=True, text=True)
        if completed.returncode:
            self.skipTest(f"Junction unavailable: {completed.stderr}")
        self.addCleanup(lambda: os.rmdir(link) if link.exists() else None)
        result = self.run_audit()
        self.assertEqual(result["file_count"], 0)
        self.assertEqual(result["exit_code"], 1)
        self.assertTrue(result["traversal_issues"])
        with self.assertRaises(ValueError):
            inspector.audit(self.raw, link / "out")
        self.assertFalse((external / "out").exists())
        with self.assertRaises(ValueError):
            inspector.audit(link, self.base / "new")
        alias = self.base / "output_alias"
        completed = subprocess.run(f'cmd /d /c mklink /J "{alias}" "{external}"', capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.addCleanup(lambda: os.rmdir(alias) if alias.exists() else None)
        with self.assertRaises(ValueError):
            inspector.audit(self.raw, alias / "safe_looking_output")
        self.assertFalse((external / "safe_looking_output").exists())

    def test_cli_success_refusal_and_baseline_failure_exit_codes(self):
        first = self.image(self.train("A", "one.png"))
        baseline = self.baseline()
        command = [sys.executable, "-B", str(SCRIPT), "--dataset-root", str(self.raw), "--output", str(self.out),
                   "--baseline", str(baseline), "--workers", "2", "--near-candidate-cap", "10", "--near-output-cap", "2"]
        completed = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("Bounded near search", completed.stderr)
        self.assertIn("Re-enumerating", completed.stderr)
        refused = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(refused.returncode, 2)
        self.assertIn("refusing overwrite", refused.stderr)
        first.write_bytes(b"corrupt now")
        command[command.index(str(self.out))] = str(self.base / "mismatch")
        failed = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(failed.returncode, 1, failed.stderr)
        self.assertEqual(json.loads((self.base / "mismatch" / "summary.json").read_text())["status"], "incomplete")


if __name__ == "__main__":
    unittest.main()
