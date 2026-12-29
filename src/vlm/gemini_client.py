"""Gemini client for the VLM annotation prompts."""

import json
import os
import re
import time
from pathlib import Path

import google.generativeai as genai
from google.generativeai.types import GenerationConfig

PROMPT_DIR = Path(__file__).resolve().parent / "prompts"

VIDEO_KEYS = ("ORIGINAL_VIDEO", "MODIFIED_VIDEO")
VIDEO_MIME_TYPE = "video/mp4"
UPLOAD_POLL_SECONDS = 5
UPLOAD_TIMEOUT_SECONDS = 600


class GeminiClient:
    """Sends a stage prompt to Gemini and returns the parsed JSON answer.

    Modes 1 and 2 read the BEV prompt, mode 3 reads the perspective-view prompt
    and substitutes ``[KEY]`` placeholders with the values in ``inputs``. The
    videos found in ``inputs`` are attached to the request after the prompt text.
    """

    def __init__(self, api_key=None, model_name="gemini-2.5-pro"):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "API key is not available. Please provide it or set the "
                "'GEMINI_API_KEY' environment variable."
            )

        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel(model_name)

        self.prompt_files = {
            1: PROMPT_DIR / "bev_prompt.txt",
            2: PROMPT_DIR / "bev_prompt.txt",
            3: PROMPT_DIR / "pv_prompt.txt",
        }

        self.generation_config = GenerationConfig(temperature=0)

    def _media_part(self, media):
        """Return the request part for one video, given its bytes or its path."""
        if isinstance(media, (bytes, bytearray, memoryview)):
            return {"inline_data": {"mime_type": VIDEO_MIME_TYPE, "data": bytes(media)}}

        if isinstance(media, (str, os.PathLike)):
            return self._upload_video(media)

        raise TypeError(
            "A video input must be raw bytes or a path to a video file, "
            f"got {type(media).__name__}."
        )

    def _upload_video(self, path):
        """Upload a video and wait until the service has finished processing it."""
        handle = genai.upload_file(path=os.fspath(path), mime_type=VIDEO_MIME_TYPE)
        deadline = time.time() + UPLOAD_TIMEOUT_SECONDS
        while getattr(handle.state, "name", handle.state) == "PROCESSING":
            if time.time() > deadline:
                raise TimeoutError(f"Upload of {path} was still processing after "
                                   f"{UPLOAD_TIMEOUT_SECONDS} seconds.")
            time.sleep(UPLOAD_POLL_SECONDS)
            handle = genai.get_file(handle.name)
        return handle

    def _context_part(self, inputs):
        """The JSON object the prompts expect, with the videos named by position."""
        payload = {}
        for key, value in inputs.items():
            if key in VIDEO_KEYS:
                payload[key] = f"the attached video {VIDEO_KEYS.index(key) + 1}"
            else:
                payload[key] = value
        return json.dumps(payload, ensure_ascii=False, default=str)

    def _clean_json_string(self, text):
        match = re.search(r"```json\n(.*?)\n```", text, re.DOTALL)
        if match:
            return match.group(1).strip()

        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return match.group(0).strip()

        return text

    def get_response(self, mode, inputs):
        """Query the model for ``mode`` and return ``(parsed_json, token_info)``."""
        if mode == 1:
            required_keys = {'ORIGINAL_VIDEO', 'MODIFIED_VIDEO', 'LOCATION'}
        elif mode == 2:
            required_keys = {'DESCRIPTION EXAMPLES'}
        elif mode == 3:
            required_keys = {'HUMAN INSTRUCTION'}
        else:
            available = list(self.prompt_files.keys())
            raise ValueError(f"Mode '{mode}' is unavailable. Please choose from {available}.")

        if not required_keys.issubset(inputs.keys()):
            missing_keys = required_keys - set(inputs.keys())
            raise ValueError(
                f"Mode {mode} is missing required keys in the input dictionary: {missing_keys}"
            )

        with open(self.prompt_files[mode], "r") as handle:
            prompt_template = handle.read()

        final_prompt = prompt_template

        if mode == 3:
            for key, value in inputs.items():
                placeholder_pattern = re.compile(f"\\[{re.escape(key)}\\]", re.IGNORECASE)
                final_prompt = placeholder_pattern.sub(str(value), final_prompt)

        request_parts = [final_prompt]
        for key in VIDEO_KEYS:
            if key in inputs:
                request_parts.append(self._media_part(inputs[key]))
        # The prompts ask for a JSON object with the video keys and the context
        # fields, so the non-media inputs are sent as that object.
        request_parts.append(self._context_part(inputs))

        try:
            response = self.model.generate_content(
                request_parts, generation_config=self.generation_config
            )
            raw_text = response.text

            usage_metadata = response.usage_metadata
            token_info = {
                "prompt_tokens": usage_metadata.prompt_token_count,
                "completion_tokens": usage_metadata.candidates_token_count,
                "total_tokens": usage_metadata.total_token_count,
            }
        except Exception as e:
            raise RuntimeError(f"An error occurred while calling the Gemini API: {e}")

        cleaned_text = self._clean_json_string(raw_text)

        try:
            data_dict = json.loads(cleaned_text)
        except json.JSONDecodeError:
            raise ValueError(
                f"Failed to decode JSON from the model's response. Cleaned text: '{cleaned_text}'"
            )

        return data_dict, token_info
