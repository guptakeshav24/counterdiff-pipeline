"""Find objects with OWL-ViT and turn their boxes into masks with SAM.
Checkers and mask-building tools share these helpers.
Load each model once and reuse it.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from pathlib import Path

_MODEL_NAME = "google/owlvit-base-patch32"
_model = None
_processor = None

_SAM_MODEL_NAME = "facebook/sam-vit-base"
_sam_model = None
_sam_processor = None

_device = None

Box = tuple[float, float, float, float]  # x_min, y_min, x_max, y_max in pixels


@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    box: Box


def _pick_device() -> str:
    # Prefer CUDA, then Apple Silicon, then CPU.
    # Models and their inputs must use the chosen device.
    global _device
    if _device is None:
        import torch

        if torch.cuda.is_available():
            _device = "cuda"
        elif torch.backends.mps.is_available():
            _device = "mps"
        else:
            _device = "cpu"
    return _device


def _get_model():
    global _model, _processor
    if _model is None:
        from transformers import OwlViTForObjectDetection, OwlViTProcessor

        _processor = OwlViTProcessor.from_pretrained(_MODEL_NAME)
        _model = OwlViTForObjectDetection.from_pretrained(_MODEL_NAME).to(_pick_device())
        _model.eval()
    return _model, _processor


def detect_best(image_path: Path, text_query: str, score_threshold: float = 0.05) -> Detection | None:
    """Look for the given label in the photo.
    Return the best match above the score threshold, or None if none is found.
    """
    import torch
    from PIL import Image

    model, processor = _get_model()
    image = Image.open(image_path).convert("RGB")
    inputs = processor(text=[[text_query]], images=image, return_tensors="pt").to(_pick_device())
    with torch.no_grad():
        outputs = model(**inputs)

    target_sizes = torch.tensor([image.size[::-1]]).to(_pick_device())
    results = processor.post_process_grounded_object_detection(
        outputs=outputs, threshold=score_threshold, target_sizes=target_sizes
    )[0]

    if len(results["scores"]) == 0:
        return None

    best_index = int(results["scores"].argmax())
    box = tuple(float(v) for v in results["boxes"][best_index].tolist())
    score = float(results["scores"][best_index])
    return Detection(label=text_query, score=score, box=box)


@functools.lru_cache(maxsize=None)
def _detect_all_cached(image_path: Path, text_queries: tuple[str, ...], score_threshold: float) -> tuple[Detection, ...]:
    import torch
    from PIL import Image

    model, processor = _get_model()
    image = Image.open(image_path).convert("RGB")
    # Object labels can have different lengths.
    # Pad them so the processor can put them in the same batch.
    inputs = processor(
        text=[list(text_queries)], images=image, return_tensors="pt", padding=True, truncation=True
    ).to(_pick_device())
    with torch.no_grad():
        outputs = model(**inputs)

    target_sizes = torch.tensor([image.size[::-1]]).to(_pick_device())
    results = processor.post_process_grounded_object_detection(
        outputs=outputs, threshold=score_threshold, target_sizes=target_sizes
    )[0]

    detections = []
    for score, label_index, box in zip(results["scores"], results["labels"], results["boxes"]):
        detections.append(
            Detection(
                label=text_queries[int(label_index)],
                score=float(score),
                box=tuple(float(v) for v in box.tolist()),
            )
        )
    return tuple(detections)


def detect_all(image_path: Path, text_queries: list[str], score_threshold: float = 0.013) -> list[Detection]:
    """Find all matches above the score threshold and reuse saved results.
    Detector metrics skip empty before results, but score empty after results as zero.
    After label generation changes, run calibration again using 1,000 rows.
    """
    return list(_detect_all_cached(image_path, tuple(text_queries), score_threshold))


def _get_sam_model():
    global _sam_model, _sam_processor
    if _sam_model is None:
        from transformers import SamModel, SamProcessor

        _sam_processor = SamProcessor.from_pretrained(_SAM_MODEL_NAME)
        _sam_model = SamModel.from_pretrained(_SAM_MODEL_NAME).to(_pick_device())
        _sam_model.eval()
    return _sam_model, _sam_processor


def segment_with_box(image_path: Path, box: Box):
    """Use SAM to turn an object's box into a mask of its shape.
    Return a true/false grid with the same height and width as the photo.
    """
    import torch
    from PIL import Image

    model, processor = _get_sam_model()
    image = Image.open(image_path).convert("RGB")
    inputs = processor(image, input_boxes=[[list(box)]], return_tensors="pt")
    inputs["input_boxes"] = inputs["input_boxes"].float()
    inputs = inputs.to(_pick_device())
    with torch.no_grad():
        outputs = model(**inputs)

    masks = processor.image_processor.post_process_masks(
        outputs.pred_masks.cpu(), inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu()
    )
    scores = outputs.iou_scores[0, 0]
    best_index = int(scores.argmax())
    return masks[0][0, best_index].numpy()


_nlp = None


def _get_nlp():
    global _nlp
    if _nlp is None:
        import spacy

        _nlp = spacy.load("en_core_web_sm")
    return _nlp


def extract_subject(instruction: str) -> str:
    """Find a likely subject in the instruction when no caption is available.
    Use the first noun phrase starting with "a", "an" or "the", then remove that word.
    "Shift the position of the man" still returns "position", not "man".
    """
    doc = _get_nlp()(instruction.lower())
    for chunk in doc.noun_chunks:
        if chunk[0].text in ("the", "a", "an") and len(chunk) > 1:
            return chunk[1:].text
    return instruction


_caption_model = None
_caption_processor = None
# Keep the "large" model: the "base" model repeatedly misspelled "giraffe".
# Check difficult object names before switching to a smaller model.
_CAPTION_MODEL_NAME = "Salesforce/blip-image-captioning-large"


def _get_caption_model():
    global _caption_model, _caption_processor
    if _caption_model is None:
        from transformers import BlipForConditionalGeneration, BlipProcessor

        _caption_processor = BlipProcessor.from_pretrained(_CAPTION_MODEL_NAME)
        _caption_model = BlipForConditionalGeneration.from_pretrained(_CAPTION_MODEL_NAME).to(_pick_device())
        _caption_model.eval()
    return _caption_model, _caption_processor


def _noun_phrases(text: str) -> list[str]:
    """Find all noun phrases and remove words like "a", "the", "two" and "our".
    "Two dogs playing near a chair" returns both "dogs" and "chair".
    Skip pronouns like "they" so the detector does not search for them as objects.
    """
    doc = _get_nlp()(text.lower())
    phrases = []
    for chunk in doc.noun_chunks:
        tokens = [token for token in chunk if token.pos_ not in ("DET", "NUM", "PRON")]
        if any(token.pos_ in ("NOUN", "PROPN") for token in tokens):
            phrases.append("".join(token.text_with_ws for token in tokens).strip())
    return phrases


@functools.lru_cache(maxsize=None)
def _generate_vocabulary_cached(image_path: Path, num_captions: int) -> tuple[str, ...]:
    import torch
    from PIL import Image

    model, processor = _get_caption_model()
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt").to(_pick_device())
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=30, do_sample=True, num_return_sequences=num_captions)
    captions = processor.batch_decode(output_ids, skip_special_tokens=True)

    vocabulary: list[str] = []
    for caption in captions:
        for phrase in _noun_phrases(caption):
            if phrase not in vocabulary:
                vocabulary.append(phrase)
    return tuple(vocabulary)


def generate_vocabulary(image_path: Path, num_captions: int = 3) -> list[str]:
    """Create a few captions and collect their noun phrases to name what is in the photo.
    Save the results so both metrics use the same labels without repeating the work.
    Return a separate list so callers can add labels without changing the saved results.
    """
    return list(_generate_vocabulary_cached(image_path, num_captions))


def detect_subject(image_path: Path, instruction: str, score_threshold: float = 0.03) -> Detection | None:
    """Find the subject chosen by extract_subject in the photo.
    If the full phrase has no match, try just its first word.
    """
    subject = extract_subject(instruction)
    detection = detect_best(image_path, subject, score_threshold=score_threshold)
    if detection is None and " " in subject:
        detection = detect_best(image_path, subject.split()[0], score_threshold=score_threshold)
    return detection


def estimate_mask_for_instruction(image_path: Path, instruction: str, score_threshold: float = 0.03):
    """Find the subject named in the instruction, then use SAM to make its mask.
    Return None if the subject cannot be found in the photo.
    """
    detection = detect_subject(image_path, instruction, score_threshold=score_threshold)
    if detection is None:
        return None
    return segment_with_box(image_path, detection.box)


def iou(box_a: Box, box_b: Box) -> float:
    """Measure how much two boxes overlap.
    Return 0 for no overlap and 1 for a perfect match.
    """
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    overlap_x1, overlap_y1 = max(ax1, bx1), max(ay1, by1)
    overlap_x2, overlap_y2 = min(ax2, bx2), min(ay2, by2)
    overlap_area = max(0.0, overlap_x2 - overlap_x1) * max(0.0, overlap_y2 - overlap_y1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union_area = area_a + area_b - overlap_area
    return overlap_area / union_area if union_area > 0 else 0.0
