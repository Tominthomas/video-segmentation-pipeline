"""Load SAM 2.1 for track.py and detail.py. Importing this needs no torch, so CI can test it."""

from huggingface_hub import hf_hub_download

# Large over small: docs/SPEC.md#tracking-model.
MODEL = "facebook/sam2.1-hiera-large"
# The Hugging Face commit the weights come from. Masks are cached by TRACK_VERSION in clips.py, so bump that when a
# change here changes the weights.
MODEL_COMMIT = "665f8e2ad61cf5f53d65644ff27c8ee525124610"


def load_predictor(device: str):
    """SAM's video predictor on the device, downloading its weights only when this machine doesn't have them.

    SAM2VideoPredictor.from_pretrained asks Hugging Face for the newest commit on every load. Given a commit, the hub
    library returns a file it has already finished downloading without sending a request.
    """
    from sam2.build_sam import HF_MODEL_ID_TO_FILENAMES, build_sam2_video_predictor  # noqa: PLC0415 loads torch

    config, weights = HF_MODEL_ID_TO_FILENAMES[MODEL]
    return build_sam2_video_predictor(config, hf_hub_download(MODEL, weights, revision=MODEL_COMMIT), device=device)
