"""Чистый ONNX-инференс PaddleOCR v5 (PP-OCRv5_mobile_det + eslav_PP-OCRv5_mobile_rec) без OpenCV."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request
from typing import Any

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = 16_000_000
MAX_MODEL_DOWNLOAD_BYTES = 64 * 1024 * 1024

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover - допускается мок-инференс в тестах
    ort = None  # type: ignore[assignment]


DEFAULT_MODEL_DIR = Path(
    os.environ.get("TTS_OCR_MODEL_DIR", str(Path.home() / ".local" / "share" / "tts-ocr" / "ppocrv5"))
)

PPOCR_MODEL_FILES: dict[str, tuple[str, int, str]] = {
    "det.onnx": (
        "https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det_onnx/resolve/main/inference.onnx",
        100_000,
        "a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d",
    ),
    "rec.onnx": (
        "https://huggingface.co/PaddlePaddle/eslav_PP-OCRv5_mobile_rec_onnx/resolve/main/inference.onnx",
        100_000,
        "b3018ef2b09a0250b6e0c8e871c927098363e5fd4df890cc68e8358eb0aaf1bd",
    ),
    "rec.yml": (
        "https://huggingface.co/PaddlePaddle/eslav_PP-OCRv5_mobile_rec_onnx/resolve/main/inference.yml",
        500,
        "025039bac23eb4a308efcefa4d58eab3af440767815c6ba6938468bf6353ee5a",
    ),
}

_DET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_DET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class OCRLine:
    """Распознанная строка с координатами на кадре и оценкой уверенности."""

    text: str
    confidence: float
    box: tuple[int, int, int, int]  # (x1, y1, x2, y2)


def verify_file_sha256(path: Path, expected_sha256: str) -> bool:
    """Проверяет целостность файла по SHA-256."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest().lower() == expected_sha256.lower()


def _download_file(url: str, dest: Path, min_bytes: int, expected_sha256: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    curl_bin = shutil.which("curl")
    if curl_bin:
        proc = subprocess.run(
            [
                curl_bin,
                "-4",
                "-fsSL",
                "--proto",
                "=https",
                "--tlsv1.2",
                "--retry",
                "3",
                "--connect-timeout",
                "10",
                url,
                "-o",
                str(tmp_path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if proc.returncode != 0:
            tmp_path.unlink(missing_ok=True)
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Ошибка загрузки {url} через curl: {err}")
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "TTS_OCR/1.0"})
        total = 0
        try:
            with urllib.request.urlopen(req, timeout=60) as resp, tmp_path.open("wb") as out:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_MODEL_DOWNLOAD_BYTES:
                        raise RuntimeError(f"Файл превышает допустимый размер ({MAX_MODEL_DOWNLOAD_BYTES} байт): {url}")
                    out.write(chunk)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    if not tmp_path.is_file() or tmp_path.stat().st_size < min_bytes:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Скачанный файл слишком мал или повреждён: {url}")
    if expected_sha256 and not verify_file_sha256(tmp_path, expected_sha256):
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Несовпадение контрольной суммы SHA-256 для {url}")
    tmp_path.replace(dest)


def download_ppocr_models(model_dir: str | Path | None = None, force: bool = False) -> Path:
    """Скачивает PP-OCRv5_mobile_det и eslav_PP-OCRv5_mobile_rec в model_dir с проверкой SHA-256."""
    target_dir = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    for filename, (url, min_bytes, expected_sha256) in PPOCR_MODEL_FILES.items():
        dest = target_dir / filename
        if (
            not force
            and dest.is_file()
            and dest.stat().st_size >= min_bytes
            and verify_file_sha256(dest, expected_sha256)
        ):
            continue
        print(f"Скачивание {filename} -> {dest} ...")
        _download_file(url, dest, min_bytes=min_bytes, expected_sha256=expected_sha256)
    return target_dir


def _unquote_yaml_scalar(raw: str) -> str:
    val = raw.strip()
    if len(val) >= 2 and val[0] == "'" and val[-1] == "'":
        return val[1:-1].replace("''", "'")
    if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
        try:
            parsed = json.loads(val)
            if isinstance(parsed, str):
                return parsed
        except json.JSONDecodeError:
            return (
                val[1:-1]
                .replace('\\"', '"')
                .replace("\\\\", "\\")
                .replace("\\n", "\n")
                .replace("\\t", "\t")
                .replace("\\r", "\r")
            )
    return val


def load_character_dict(yml_path: Path, num_classes: int | None = None) -> list[str]:
    """Читает PostProcess.character_dict из PaddleX inference.yml без зависимости от PyYAML."""
    chars: list[str] = [""]  # Индекс 0 зарезервирован под CTC blank.
    in_dict = False
    base_indent: int | None = None

    for raw_line in yml_path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        if not in_dict:
            if stripped == "character_dict:":
                in_dict = True
                base_indent = indent
            continue

        if base_indent is not None and indent <= base_indent and not stripped.startswith("- "):
            break

        if stripped.startswith("- "):
            chars.append(_unquote_yaml_scalar(stripped[2:]))

    if len(chars) <= 1:
        raise ValueError(f"Не удалось прочитать character_dict из {yml_path}")

    if num_classes is not None:
        if len(chars) + 1 == num_classes:
            chars.append(" ")
        elif len(chars) < num_classes:
            while len(chars) < num_classes:
                chars.append(" ")
    else:
        if chars[-1] != " ":
            chars.append(" ")
    return chars


def _sort_boxes_reading_order(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """Сортирует прямоугольники текста сверху вниз и слева направо по строкам."""
    if len(boxes) <= 1:
        return boxes
    ordered = sorted(boxes, key=lambda b: (b[1], b[0]))
    lines: list[list[tuple[int, int, int, int]]] = []
    for box in ordered:
        x1, y1, x2, y2 = box
        cy = 0.5 * (y1 + y2)
        h = max(1, y2 - y1)
        placed = False
        for line in lines:
            lx1, ly1, lx2, ly2 = line[0]
            l_cy = 0.5 * (ly1 + ly2)
            l_h = max(1, ly2 - ly1)
            if abs(cy - l_cy) <= 0.55 * min(h, l_h):
                line.append(box)
                placed = True
                break
        if not placed:
            lines.append([box])

    lines.sort(key=lambda grp: min(b[1] for b in grp))
    result: list[tuple[int, int, int, int]] = []
    for grp in lines:
        grp.sort(key=lambda b: b[0])
        result.extend(grp)
    return result


def extract_boxes_from_prob_map(
    prob_map: np.ndarray,
    orig_size: tuple[int, int],
    resized_size: tuple[int, int],
    *,
    det_thresh: float = 0.30,
    box_thresh: float = 0.55,
    min_side: int = 5,
) -> list[tuple[int, int, int, int]]:
    """Извлекает текстовые боксы из карты вероятностей DBNet (scanline RLE + Union-Find, без OpenCV)."""
    if prob_map.ndim != 2:
        prob_map = np.squeeze(prob_map)
    map_h, map_w = prob_map.shape
    mask = prob_map >= det_thresh
    active_rows = np.flatnonzero(mask.any(axis=1))
    if len(active_rows) == 0:
        return []

    parent: list[int] = []
    # [min_x, min_y, max_x_excl, max_y_excl, sum_score, count]
    stats: list[list[float]] = []

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(a: int, b: int) -> int:
        ra, rb = find(a), find(b)
        if ra == rb:
            return ra
        if ra > rb:
            ra, rb = rb, ra
        parent[rb] = ra
        sa, sb = stats[ra], stats[rb]
        sa[0] = min(sa[0], sb[0])
        sa[1] = min(sa[1], sb[1])
        sa[2] = max(sa[2], sb[2])
        sa[3] = max(sa[3], sb[3])
        sa[4] += sb[4]
        sa[5] += sb[5]
        return ra

    prev_y = -2
    prev_runs: list[tuple[int, int, int]] = []

    for y_raw in active_rows:
        y = int(y_raw)
        row = mask[y]
        padded = np.empty(map_w + 2, dtype=np.uint8)
        padded[0] = 0
        padded[1:-1] = row.view(np.uint8)
        padded[-1] = 0
        changes = np.flatnonzero(padded[1:] != padded[:-1])
        curr_runs: list[tuple[int, int, int]] = []

        overlap_idx = 0
        has_prev = prev_y == y - 1
        n_prev = len(prev_runs)

        for i in range(0, len(changes), 2):
            x_start = int(changes[i])
            x_end = int(changes[i + 1])
            seg_sum = float(prob_map[y, x_start:x_end].sum())
            seg_cnt = float(x_end - x_start)

            cid: int | None = None
            if has_prev:
                # 8-связность по горизонтали: [x_start - 1, x_end + 1)
                while overlap_idx < n_prev and prev_runs[overlap_idx][1] < x_start:
                    overlap_idx += 1
                scan = overlap_idx
                while scan < n_prev and prev_runs[scan][0] <= x_end:
                    prev_cid = prev_runs[scan][2]
                    if cid is None:
                        cid = find(prev_cid)
                        st = stats[cid]
                        st[0] = min(st[0], float(x_start))
                        st[1] = min(st[1], float(y))
                        st[2] = max(st[2], float(x_end))
                        st[3] = max(st[3], float(y + 1))
                        st[4] += seg_sum
                        st[5] += seg_cnt
                    else:
                        cid = union(cid, prev_cid)
                    scan += 1

            if cid is None:
                cid = len(parent)
                parent.append(cid)
                stats.append([float(x_start), float(y), float(x_end), float(y + 1), seg_sum, seg_cnt])

            curr_runs.append((x_start, x_end, cid))

        prev_y = y
        prev_runs = curr_runs

    orig_w, orig_h = orig_size
    res_w, res_h = resized_size
    scale_x = orig_w / float(max(1, res_w))
    scale_y = orig_h / float(max(1, res_h))

    boxes: list[tuple[int, int, int, int]] = []
    for node_id in range(len(parent)):
        if parent[node_id] != node_id:
            continue
        min_x, min_y, max_x, max_y, sum_score, count = stats[node_id]
        if count <= 0:
            continue
        mean_score = sum_score / count
        if mean_score < box_thresh:
            continue

        bw = max_x - min_x
        bh = max_y - min_y
        if bw < min_side or bh < min_side:
            continue

        # Небольшое расширение вокруг ядра DBNet, чтобы не подрезать края букв.
        pad_y = max(2.0, bh * 0.38)
        pad_x = max(3.0, bh * 0.45)
        ox1 = max(0, min(orig_w - 1, int(round((min_x - pad_x) * scale_x))))
        oy1 = max(0, min(orig_h - 1, int(round((min_y - pad_y) * scale_y))))
        ox2 = max(ox1 + 1, min(orig_w, int(round((max_x + pad_x) * scale_x))))
        oy2 = max(oy1 + 1, min(orig_h, int(round((max_y + pad_y) * scale_y))))
        if (ox2 - ox1) < 6 or (oy2 - oy1) < 6:
            continue
        boxes.append((ox1, oy1, ox2, oy2))

    return _sort_boxes_reading_order(boxes)


def ctc_greedy_decode(logits: np.ndarray, chars: list[str]) -> tuple[str, float]:
    """Жадное CTC-декодирование логитов/вероятностей (B, T, C) или (T, C) -> (text, mean_conf)."""
    arr = np.asarray(logits, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[0] == 0:
        return "", 0.0

    # Если выход выглядит как сырые логиты, приводим к вероятностям через softmax.
    row_sums = arr.sum(axis=-1)
    if np.min(arr) < -1e-4 or np.max(np.abs(row_sums - 1.0)) > 0.05:
        shifted = arr - np.max(arr, axis=-1, keepdims=True)
        exp_arr = np.exp(shifted)
        probs = exp_arr / np.sum(exp_arr, axis=-1, keepdims=True)
    else:
        probs = arr

    indices = np.argmax(probs, axis=-1)
    confs = np.max(probs, axis=-1)

    decoded: list[str] = []
    kept_confs: list[float] = []
    prev_idx = -1
    dict_len = len(chars)
    for idx_raw, conf_raw in zip(indices.tolist(), confs.tolist()):
        idx = int(idx_raw)
        if idx != 0 and idx != prev_idx and 0 <= idx < dict_len:
            ch = chars[idx]
            if ch:
                decoded.append(ch)
                kept_confs.append(float(conf_raw))
        prev_idx = idx

    text = "".join(decoded).strip()
    if not text or not kept_confs:
        return "", 0.0
    return text, float(sum(kept_confs) / len(kept_confs))


def is_top_right_hud_box(box: tuple[int, int, int, int], image_size: tuple[int, int]) -> bool:
    """Возвращает True для элементов интерфейса в правом верхнем углу (1 X, AUTO, SKIP)."""
    w, h = image_size
    if w <= 0 or h <= 0:
        return False
    bx1, _by1, _bx2, by2 = box
    return bx1 >= w * 0.55 and by2 <= h * 0.18


class PPOCRv5Onnx:
    """Лёгкий полноэкранный OCR-пайплайн на ONNX Runtime (PP-OCRv5 det + eslav_PP-OCRv5 rec)."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        auto_download: bool = True,
        max_side: int = 512,
        det_thresh: float = 0.30,
        box_thresh: float = 0.55,
        rec_height: int = 48,
        max_rec_width: int = 1920,
        det_session: Any | None = None,
        rec_session: Any | None = None,
        chars: list[str] | None = None,
    ) -> None:
        self.model_dir = Path(model_dir) if model_dir else DEFAULT_MODEL_DIR
        self.max_side = max(128, int(max_side))
        self.det_thresh = float(det_thresh)
        self.box_thresh = float(box_thresh)
        self.rec_height = int(rec_height)
        self.max_rec_width = max(160, int(max_rec_width))

        if det_session is not None and rec_session is not None:
            self.det_session = det_session
            self.rec_session = rec_session
        else:
            if ort is None:
                raise ImportError("onnxruntime не установлен.")
            if auto_download:
                download_ppocr_models(self.model_dir)
            det_path = self.model_dir / "det.onnx"
            rec_path = self.model_dir / "rec.onnx"
            if not det_path.is_file() or not rec_path.is_file():
                raise FileNotFoundError(
                    f"Не найдены модели PP-OCRv5 в {self.model_dir}. Запустите: python3 tablet/ppocr_onnx.py --download"
                )
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = 2
            sess_opts.log_severity_level = 3
            self.det_session = ort.InferenceSession(str(det_path), sess_opts, providers=["CPUExecutionProvider"])
            self.rec_session = ort.InferenceSession(str(rec_path), sess_opts, providers=["CPUExecutionProvider"])

        self.det_input_name = self.det_session.get_inputs()[0].name
        self.rec_input_name = self.rec_session.get_inputs()[0].name

        if chars is not None:
            self.chars = chars
        else:
            rec_out_shape = self.rec_session.get_outputs()[0].shape
            num_classes = int(rec_out_shape[-1]) if rec_out_shape and isinstance(rec_out_shape[-1], int) else None
            yml_path = self.model_dir / "rec.yml"
            self.chars = load_character_dict(yml_path, num_classes=num_classes)

    def _prepare_det_tensor(self, rgb_image: Image.Image) -> tuple[np.ndarray, tuple[int, int]]:
        orig_w, orig_h = rgb_image.size
        ratio = 1.0
        if max(orig_w, orig_h) > self.max_side:
            ratio = self.max_side / float(max(orig_w, orig_h))

        res_w = max(32, int(round(orig_w * ratio / 32.0)) * 32)
        res_h = max(32, int(round(orig_h * ratio / 32.0)) * 32)
        resized = rgb_image.resize((res_w, res_h), Image.Resampling.BILINEAR)

        arr = np.asarray(resized, dtype=np.float32)
        # RGB -> BGR и нормализация ImageNet, как в PP-OCRv5 DetResizeForTest/NormalizeImage.
        bgr = arr[:, :, ::-1] / 255.0
        norm = (bgr - _DET_MEAN) / _DET_STD
        tensor = np.transpose(norm, (2, 0, 1))[None, ...].astype(np.float32)
        return tensor, (res_w, res_h)

    def detect_boxes(self, image: Image.Image) -> list[tuple[int, int, int, int]]:
        """Находит координаты всех текстовых строк на изображении."""
        rgb = image.convert("RGB")
        tensor, resized_size = self._prepare_det_tensor(rgb)
        outputs = self.det_session.run(None, {self.det_input_name: tensor})
        prob_map = np.squeeze(outputs[0])
        return extract_boxes_from_prob_map(
            prob_map,
            orig_size=rgb.size,
            resized_size=resized_size,
            det_thresh=self.det_thresh,
            box_thresh=self.box_thresh,
        )

    def _prepare_rec_tensor(self, rgb_crop: Image.Image) -> np.ndarray:
        crop_w, crop_h = rgb_crop.size
        target_h = self.rec_height
        target_w = max(16, min(self.max_rec_width, int(round(crop_w * (target_h / float(max(1, crop_h)))))))
        resized = rgb_crop.resize((target_w, target_h), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32)
        bgr = arr[:, :, ::-1]
        norm = (bgr / 255.0 - 0.5) / 0.5
        return np.transpose(norm, (2, 0, 1))[None, ...].astype(np.float32)

    def recognize_crop(self, rgb_crop: Image.Image) -> tuple[str, float]:
        """Распознаёт текст внутри одного вырезанного прямоугольника."""
        tensor = self._prepare_rec_tensor(rgb_crop)
        outputs = self.rec_session.run(None, {self.rec_input_name: tensor})
        return ctc_greedy_decode(outputs[0], self.chars)

    def recognize_image(
        self,
        image: Image.Image,
        *,
        ignore_top_right_hud: bool = True,
    ) -> list[OCRLine]:
        """Детектирует и распознаёт текстовые строки, пропуская правый верхний угол HUD."""
        rgb = image.convert("RGB")
        boxes = self.detect_boxes(rgb)
        lines: list[OCRLine] = []
        for box in boxes:
            if ignore_top_right_hud and is_top_right_hud_box(box, rgb.size):
                continue
            crop = rgb.crop(box)
            text, conf = self.recognize_crop(crop)
            if text:
                lines.append(OCRLine(text=text, confidence=conf, box=box))
        return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Проверка и загрузка ONNX-моделей PP-OCRv5 (eslav)")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--download", action="store_true", help="Скачать det.onnx, rec.onnx и rec.yml")
    parser.add_argument("--image", type=Path, default=None, help="Необязательное изображение для тестового OCR")
    args = parser.parse_args(argv)

    if args.download:
        out_dir = download_ppocr_models(args.model_dir)
        print(f"Модели PP-OCRv5 готовы: {out_dir}")

    if args.image:
        ocr = PPOCRv5Onnx(model_dir=args.model_dir, auto_download=True)
        for line in ocr.recognize_image(Image.open(args.image)):
            print(f"[{line.confidence:.2f}] {line.box}: {line.text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
