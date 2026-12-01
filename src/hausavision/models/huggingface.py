"""Native Transformers adapters for Qwen3.5 and Gemma 4."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import groupby
from typing import Any

from .base import InferenceInput, InferenceOutput, ModelAdapter, completion_span, generation_settings


class NativeMultimodalAdapter(ModelAdapter):
    def _load_checkpoint(self, transformers: Any, quantization_args: dict[str, Any]) -> tuple[Any, Any]:
        processor = transformers.AutoProcessor.from_pretrained(self.spec.checkpoint, **self._checkpoint_args())
        processor.tokenizer.padding_side = "left"
        model = transformers.AutoModelForMultimodalLM.from_pretrained(
            self.spec.checkpoint,
            **self._checkpoint_args(),
            dtype=self.dtype,
            device_map=self._device_map(),
            **quantization_args,
        ).eval()
        return model, processor

    def _generate(self, items: Sequence[InferenceInput], options: dict[str, Any]) -> list[InferenceOutput]:
        image_settings = self._image_settings(options)
        settings, thinking = generation_settings(options)
        if not settings["do_sample"]:
            settings.update(temperature=None, top_p=None, top_k=None)

        outputs: list[InferenceOutput] = []
        # Route image and text-only requests separately to preserve true text-only processing.
        for has_image, group in groupby(items, key=lambda item: item.image is not None):
            conversations = []
            for item in group:
                content: list[dict[str, Any]] = []
                if item.image is not None:
                    content.append({"type": "image", "image": item.image})
                content.append({"type": "text", "text": item.prompt})
                conversations.append([{"role": "user", "content": content}])
            processor_settings: dict[str, Any] = {"padding": True}
            if has_image and image_settings:
                processor_settings["images_kwargs"] = image_settings
            inputs = self._processor.apply_chat_template(
                conversations,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                add_generation_prompt=True,
                enable_thinking=thinking,
                processor_kwargs=processor_settings,
            ).to(device=self.device, dtype=self.dtype)
            prompt_tensor = inputs["input_ids"]
            generated = self._model.generate(**inputs, **settings)
            end_tokens = self._model.generation_config.eos_token_id
            for index, row in enumerate(generated[:, prompt_tensor.shape[-1]:].tolist()):
                count, finish = completion_span(row, end_tokens, settings["max_new_tokens"])
                ids = row[:count]
                raw = self._processor.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                answer = self._get_answer(ids, raw, prompt_tensor[index], thinking) if ids else ""
                outputs.append(InferenceOutput(raw, answer, count, finish))
        return outputs

    def _image_settings(self, options: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def _get_answer(self, token_ids: list[int], raw: str, prefix: Any, thinking: bool) -> str:
        raise NotImplementedError


class QwenAdapter(NativeMultimodalAdapter):
    def _image_settings(self, options: dict[str, Any]) -> dict[str, Any]:
        max_pixels = options.pop("max_pixels", None)
        if max_pixels is None:
            return {}
        if isinstance(max_pixels, bool) or not isinstance(max_pixels, int) or max_pixels < 65_536:
            raise ValueError("Qwen max_pixels must be an integer of at least the pinned processor minimum 65536")
        return {"size": {"shortest_edge": 65_536, "longest_edge": max_pixels}}

    def _get_answer(self, token_ids: list[int], raw: str, prefix: Any, thinking: bool) -> str:
        # The reasoning-enabled template supplies the opening token before generation.
        text = self._processor.decode(token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if thinking or raw.lstrip().startswith("<think>") or "</think>" in raw:
            if "</think>" in text:
                return text.split("</think>", 1)[1].strip()
            if "</think>" in raw:
                end = raw.split("</think>", 1)[1]
                return end.removesuffix("<|im_end|>").removesuffix("<|endoftext|>").strip()
            return ""
        return text.strip()


class GemmaAdapter(NativeMultimodalAdapter):
    def _image_settings(self, options: dict[str, Any]) -> dict[str, Any]:
        budget = options.pop("max_soft_tokens", None)
        if budget is None:
            return {}
        if isinstance(budget, bool) or not isinstance(budget, int) or budget not in {70, 140, 280, 560, 1120}:
            raise ValueError("Gemma max_soft_tokens must be one of 70, 140, 280, 560 or 1120")
        return {"max_soft_tokens": budget}

    def _get_answer(self, token_ids: list[int], raw: str, prefix: Any, thinking: bool) -> str:
        if raw.lstrip().startswith("<|channel>thought") and "<channel|>" not in raw:
            return ""
        parsed = self._processor.parse_response(raw, prefix=prefix)
        if not isinstance(parsed, dict):
            raise RuntimeError("Gemma response parser did not return one assistant message")
        answer = parsed.get("content")
        if answer is None:
            return ""
        if not isinstance(answer, str):
            raise RuntimeError("Gemma assistant content is not text")
        return answer.strip()
