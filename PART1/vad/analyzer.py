"""The live scene analyzer: LLaVA-Next captioning + YOLO object detection + optical flow
motion + Ollama reasoning, fused into a per-frame anomaly score (see `vad/fusion.py`),
plus the multi-pass Ollama-based final report summarizer.

Moved here from the `VAD_setup_workbook.ipynb` notebook (where these two classes used to
be defined inline) so the logic is diffable/importable like the rest of `vad/`, and so
the Colab bootstrap notebook can `from vad.analyzer import GeneralSceneAnalyzer` without
re-running the whole dev notebook.

Model loading goes through `vad.hardware` so the LLaVA-Next-7B weights are quantized /
partially offloaded to fit whatever VRAM is actually available (see that module's
docstring) instead of unconditionally loading fp16 and OOMing on anything under ~24GB.
"""

from __future__ import annotations

import os
import re
import sys
import queue
import time
from collections import Counter
from datetime import datetime
from threading import Thread

import cv2
import numpy as np
import ollama
import torch
import torchvision.transforms as transforms
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.stats import entropy
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from torchvision.models import resnet50
from transformers import LlavaNextForConditionalGeneration, LlavaNextProcessor
from ultralytics import YOLO

from vad import fusion as vad_fusion
from vad.context_validation import DEFAULT_REASONING_MODEL, ContextValidator
from vad.hardware import print_hardware_report, select_llava_kwargs, select_yolo_weights
from vad.ollama_utils import unload_all as unload_all_ollama_models
from vad.optical_flow import MotionAnalyzer
from vad.profiles import get_profile


def _gui_available() -> bool:
    """cv2.imshow/namedWindow need a real display; Colab, Kaggle, and any other
    headless runner don't have one and will crash on those calls. Detect that up
    front so `analyze_video` can skip the GUI entirely instead of raising."""
    if os.environ.get("VAD_FORCE_HEADLESS") == "1":
        return False
    if "COLAB_RELEASE_TAG" in os.environ or "KAGGLE_KERNEL_RUN_TYPE" in os.environ:
        return False
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        return False
    return True


class EnhancedSceneSummarizer:
    def __init__(self, max_tokens_per_chunk=2000, model: str | None = None):
        self.max_tokens_per_chunk = max_tokens_per_chunk
        self.model = model or DEFAULT_REASONING_MODEL

    def estimate_token_count(self, text):
        """Rough token estimation (1 token ≈ 4 characters)"""
        return len(text) // 4

    def chunk_scene_updates(self, scene_updates, max_tokens=2000):
        """Split scene updates into chunks that fit within token limits"""
        chunks = []
        current_chunk = []
        current_tokens = 0

        for update in scene_updates:
            update_text = update.get('description', '') if isinstance(update, dict) else str(update)
            update_tokens = self.estimate_token_count(update_text)

            if current_tokens + update_tokens > max_tokens and current_chunk:
                chunks.append(current_chunk)
                current_chunk = [update]
                current_tokens = update_tokens
            else:
                current_chunk.append(update)
                current_tokens += update_tokens

        if current_chunk:
            chunks.append(current_chunk)

        return chunks

    def summarize_chunk(self, chunk, chunk_index, total_chunks):
        """Summarize a single chunk of scene updates"""
        try:
            combined_updates = []
            for update in chunk:
                if isinstance(update, dict):
                    timestamp_str = update.get('timestamp', 'Unknown')
                    description = update.get('description', '')
                    score = update.get('final_anomaly_score', update.get('anomaly_score_raw_composite', 0.0))
                    combined_updates.append(f"[{timestamp_str}] Score: {score:.3f} - {description}")
                else:
                    combined_updates.append(str(update))

            combined_text = " ".join(combined_updates)
            prompt = (
                f"Scene updates from surveillance footage (Part {chunk_index + 1}/{total_chunks}): {combined_text}\n"
                "As a law enforcement officer, analyze these timestamped scene updates with anomaly scores. "
                "Focus on key events, objects, and any abnormal activities. Higher scores indicate more unusual activity. "
                "Include relevant timestamps in your summary. Keep the summary concise but comprehensive."
            )

            response = ollama.chat(
                model=self.model,
                messages=[{"role": "user", "content": prompt}]
            )
            return response["message"]["content"].strip()
        except Exception as e:
            return f"Error summarizing chunk {chunk_index + 1}: {str(e)}"

    def hierarchical_summarize(self, scene_updates):
        """Hierarchical summarization: chunk -> intermediate summaries -> final summary"""
        if not scene_updates:
            return "No scene updates to summarize."

        print(f"Starting hierarchical summarization of {len(scene_updates)} scene updates...")

        chunks = self.chunk_scene_updates(scene_updates, self.max_tokens_per_chunk)
        print(f"Split into {len(chunks)} chunks")

        intermediate_summaries = []
        for i, chunk in enumerate(chunks):
            print(f"Summarizing chunk {i + 1}/{len(chunks)} ({len(chunk)} updates)")
            summary = self.summarize_chunk(chunk, i, len(chunks))
            intermediate_summaries.append(summary)

        if len(intermediate_summaries) == 1:
            final_summary = intermediate_summaries[0]
        else:
            combined_summaries = "\n\n".join([
                f"Summary {i+1}: {summary}"
                for i, summary in enumerate(intermediate_summaries)
            ])

            final_prompt = (
                f"Multiple scene analysis summaries from surveillance footage:\n{combined_summaries}\n\n"
                "As a law enforcement officer, provide a comprehensive final report that synthesizes all these summaries. "
                "Create a chronological timeline of events and highlight any abnormal or suspicious activities. "
                "Focus on how the scene evolved over time and identify key incidents with their timestamps."
            )

            try:
                response = ollama.chat(
                    model=self.model,
                    messages=[{"role": "user", "content": final_prompt}]
                )
                final_summary = response["message"]["content"].strip()
            except Exception as e:
                final_summary = f"Error in final summarization: {str(e)}\n\nIntermediate summaries:\n{combined_summaries}"

        return final_summary

    def extract_key_events(self, scene_updates, threshold=0.5):
        if not scene_updates:
            return []

        key_events = []
        for update in scene_updates:
            if not isinstance(update, dict):
                continue

            score = update.get('final_anomaly_score', 0.0)
            classification = update.get('llm_classification', '')

            if score > threshold or classification == 'Abnormal Activity':
                key_events.append(update)

        if not key_events and scene_updates:
            valid_updates = [u for u in scene_updates if isinstance(u, dict)]
            if valid_updates:
                sorted_updates = sorted(
                    valid_updates,
                    key=lambda x: x.get('final_anomaly_score', 0.0),
                    reverse=True
                )
                top_n = max(1, len(sorted_updates) // 10)
                key_events = sorted_updates[:top_n]

        return key_events

    def create_final_contextual_summary(self, scene_updates, scene_overview):
        if not scene_updates:
            return "No scene updates to summarize."

        print(f"Starting Final Contextual Synthesis for {len(scene_updates)} updates...")

        key_events = self.extract_key_events(scene_updates)
        if not key_events:
            return "Analysis complete. No significant abnormal events were detected in the footage."
        print(f"Extracted {len(key_events)} critical incidents for final review.")

        general_updates = [u for u in scene_updates if isinstance(u, dict) and u.get('llm_classification') == 'General Activity']
        max_milestones = 10
        step = max(1, len(general_updates) // max_milestones) if general_updates else 1
        contextual_milestones = general_updates[::step][:max_milestones]
        print(f"Selected {len(contextual_milestones)} milestones for timeline context.")

        milestones_text = "\n".join([f"[{e.get('timestamp', 'Unknown')}] {next((line for line in e.get('description', '').splitlines() if 'Scene:' in line or 'Description:' in line), '')}" for e in contextual_milestones])

        highlights_text = ""
        for event in key_events:
            highlights_text += f"Timestamp: {event.get('timestamp', 'Unknown')}\n"
            highlights_text += f"Initial Score: {event.get('final_anomaly_score', 0.0):.3f}\n"
            highlights_text += f"Initial Assessment:\n{event.get('description', '')}\n---\n"

        final_prompt = (
            "You are a senior intelligence analyst producing a final, definitive report on a surveillance video. Synthesize the following three information sources:\n\n"
            f"1. **OVERALL SCENE CONTEXT:**\n---\n{scene_overview}\n---\n\n"
            f"2. **GENERAL ACTIVITY TIMELINE (for flow):**\n---\n{milestones_text}\n---\n\n"
            f"3. **CRITICAL INCIDENT LOG (flagged by a real-time AI):**\n---\n{highlights_text}\n---\n\n"
            "**YOUR TASK:**\n"
            "Write a comprehensive final report. Your primary goal is to **re-evaluate** the **CRITICAL INCIDENTS** using the **OVERALL SCENE CONTEXT** as ground truth.\n"
            "1. Start with a brief summary of the environment based on the Scene Context.\n"
            "2. Create a chronological narrative of the events.\n"
            "3. For each critical incident, provide a **Validated Assessment**. State if you agree with the real-time AI's assessment or if the context changes its interpretation (e.g., 'The real-time system flagged a motorcycle, but given the context of a vehicle depot, this is a low-priority event.').\n"
            "4. Conclude with a definitive summary of what actually happened and recommend actions."
        )

        if self.estimate_token_count(final_prompt) > 3500:
            print("Warning: Full context is too large. Falling back to summarizing critical incidents only.")
            return self.hierarchical_summarize(key_events)

        try:
            print("Generating final contextual summary...")
            response = ollama.chat(
                model=self.model,
                messages=[{"role": "user", "content": final_prompt}]
            )
            return response["message"]["content"].strip()
        except Exception as e:
            return f"Error in final contextual summarization: {str(e)}"

    def smart_summarize(self, scene_updates):
        if not scene_updates:
            return "No scene updates to summarize."

        print(f"Starting smart summarization of {len(scene_updates)} scene updates...")

        key_events = self.extract_key_events(scene_updates)
        print(f"Extracted {len(key_events)} key events")

        if len(key_events) >= 30:
            return self.hierarchical_summarize(key_events)

        combined_events = []
        for event in key_events:
            if isinstance(event, dict):
                timestamp_str = event.get('timestamp', 'Unknown')
                description = event.get('description', '')
                score = event.get('final_anomaly_score', event.get('anomaly_score_raw_composite', 0.0))
                combined_events.append(f"[{timestamp_str}] Score: {score:.3f} - {description}")
            else:
                combined_events.append(str(event))

        combined_text = " ".join(combined_events)
        prompt = (
            f"Key timestamped scene updates from surveillance footage: {combined_text}\n"
            "As a law enforcement officer, analyze these key events with their anomaly scores. "
            "Higher scores indicate more unusual activity. Focus on abnormal activities, threats, and significant incidents with their timestamps. "
            "Provide a chronological understanding of what happened."
        )

        try:
            response = ollama.chat(
                model=self.model,
                messages=[{"role": "user", "content": prompt}]
            )
            return response["message"]["content"].strip()
        except Exception as e:
            return f"Error in smart summarization: {str(e)}"

    def summarize_critical_chunk(self, chunk, chunk_index, total_chunks):
        try:
            combined_events = []
            for event in chunk:
                if isinstance(event, dict):
                    timestamp_str = event.get('timestamp', 'Unknown')
                    description = event.get('description', '')
                    score = event.get('final_anomaly_score', 0.0)
                    combined_events.append(f"[{timestamp_str}] Score: {score:.3f}\n{description}\n---")

            combined_text = "\n".join(combined_events)
            prompt = (
                f"You are summarizing a long sequence of critical surveillance events. This is Part {chunk_index + 1} of {total_chunks}.\n"
                f"--- START OF EVENTS CHUNK ---\n{combined_text}\n--- END OF EVENTS CHUNK ---\n\n"
                "As a law enforcement analyst, provide a concise summary of THIS CHUNK of events. Focus on the sequence of actions and any escalating threats. Do not add introductions or conclusions; just summarize the events provided."
            )

            response = ollama.chat(
                model=self.model,
                messages=[{"role": "user", "content": prompt}]
            )
            return response["message"]["content"].strip()
        except Exception as e:
            return f"Error summarizing critical chunk {chunk_index + 1}: {str(e)}"


class GeneralSceneAnalyzer:
    def __init__(self, caption_interval=1.0, fusion_mode="static", use_context_validation=False,
                 reasoning_model: str | None = None, profile: str | None = None):
        self.caption_interval = caption_interval
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print("Device in use:", self.device)

        # Named profile (configs/profiles.yaml, e.g. "local_12gb"/"colab_a100_40gb") --
        # picks VAD_PROFILE (env var/.env/Colab secret) or "local_12gb" if unset. Only
        # sets defaults; explicit args below (reasoning_model, etc.) still win.
        prof = get_profile(profile)
        print(f"Using profile: {prof.name} -- {prof.description}")

        # Overridable via VAD_REASONING_MODEL (env var / .env), this constructor arg, or
        # the profile above (in that precedence) -- "llama3:8b" is the ultimate default,
        # but it has to actually be pulled on whichever Ollama server OLLAMA_HOST points
        # at (`ollama pull llama3:8b`).
        self.reasoning_model = reasoning_model or os.environ.get("VAD_REASONING_MODEL") or prof.reasoning_model or DEFAULT_REASONING_MODEL

        # The three scoring hyperparameters HPO tunes (vad/hpo.py) -- see
        # results/hpo_best_params_novelty.json for how the profile defaults were chosen.
        self.window_size = prof.window_size
        self.temporal_window = prof.temporal_window
        self.temperature = prof.temperature

        # OLLAMA_HOST in this repo's notebooks often points at the same machine's own
        # LAN IP, not a genuinely separate box -- so a model left resident from an
        # earlier `ollama.chat()` call (e.g. the notebook's connection-test cell) can
        # be squatting on several GB of the same GPU LLaVA-Next/YOLO are about to load
        # onto. Reclaim that before measuring free VRAM, not after.
        unload_all_ollama_models()

        # Hardware-aware loading: picks quantization (4-bit/8-bit/none) and, on very
        # constrained GPUs, a max_memory split that offloads part of the model onto
        # system RAM -- see vad/hardware.py. This is what avoids OOMing on a 12GB card.
        # The profile's llava_quantization/yolo_checkpoint ("auto" by default) can force
        # a specific tier instead of picking one from detected VRAM.
        hw = print_hardware_report(quantization=prof.llava_quantization, yolo_checkpoint=prof.yolo_checkpoint)

        model_id = "llava-hf/llava-v1.6-mistral-7b-hf"
        llava_kwargs = select_llava_kwargs(hw, quantization=prof.llava_quantization)
        self.model = LlavaNextForConditionalGeneration.from_pretrained(model_id, **llava_kwargs)

        self.processor = LlavaNextProcessor.from_pretrained(
            model_id,
            trust_remote_code=True,
        )

        yolo_model_path = select_yolo_weights(hw, checkpoint=prof.yolo_checkpoint)
        if not os.path.exists(yolo_model_path):
            print(f"YOLO model not found at {yolo_model_path}; downloading...")
        self.yolo_model = YOLO(yolo_model_path)

        print("Loading sentence embedding model...")
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

        print("Loading visual feature extractor...")
        self.feature_extractor = resnet50(pretrained=True)
        self.feature_extractor.eval()
        self.feature_extractor = torch.nn.Sequential(*list(self.feature_extractor.children())[:-1])
        if self.device == "cuda":
            self.feature_extractor = self.feature_extractor.cuda()

        self.scene_updates = []
        self.anomaly_timestamps = []
        self.generated_captions = []
        self.video_name = None
        self.final_summary = None

        self.video_fps = None
        self.frame_count = 0

        self.llm_queue = queue.Queue()
        self.latest_caption = None
        self.llm_thread = None

        self.summarizer = EnhancedSceneSummarizer(model=self.reasoning_model)
        self.scene_overview = None

        self.frame_history = []
        self.description_history = []
        self.object_history = []
        self.score_history = []

        # --- Novelty additions ------------------------------------------------
        # fusion_mode: "static" = original fixed-weight fusion (kept as the baseline for
        # ablation). "adaptive" = softmax-over-per-modality-z-score dynamic fusion, see
        # vad/fusion.py and METHODOLOGY.md.
        self.fusion_mode = fusion_mode
        self.modality_histories = {"semantic": [], "visual": [], "object": [], "temporal": []}

        # use_context_validation: ablatable per-incident LLM re-check of a flagged
        # incident against the video's static scene overview (see vad/context_validation.py).
        # Adds one extra Ollama call per flagged incident; each scene_update gets a
        # `context_adjusted_score` field when this is on.
        self.use_context_validation = use_context_validation
        self.context_validator = ContextValidator(model=self.reasoning_model) if use_context_validation else None

        # Motion analysis (Farneback optical flow, proposal Section 3.1 / Eq. 1): a third
        # parallel perception module feeding the LLM prompt's "Motion status" field,
        # alongside YOLO objects and the LLaVA caption (Fig. 1 of the proposal). This was
        # previously missing from this implementation entirely.
        self.motion_analyzer = MotionAnalyzer()

        # cv2.imshow/waitKey need a real display; Colab/Kaggle/headless servers don't
        # have one, so the live preview window is skipped there (analysis + report
        # generation still run normally).
        self.gui_available = _gui_available()
        if not self.gui_available:
            print("No display detected (headless/Colab environment) -- running without the live preview window.")

    def get_video_timestamp(self, frame_number, fps):
        if fps <= 0:
            return "00:00:00.000"

        total_seconds = frame_number / fps
        hours = int(total_seconds // 3600)
        minutes = int((total_seconds % 3600) // 60)
        seconds = int(total_seconds % 60)
        milliseconds = int((total_seconds % 1) * 1000)

        return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}"

    def detect_objects(self, frame):
        try:
            results = self.yolo_model(frame)
            labels = []
            if results and results[0].boxes is not None:
                results = results[0]
                for box in results.boxes:
                    label = results.names[int(box.cls.item())]
                    labels.append(label)
            return labels
        except Exception as e:
            print(f"Object detection error: {e}")
            return []

    def generate_llava_caption(self, image, task_prompt=None, max_tokens=80):
        try:
            if task_prompt is None:
                task_prompt = "Describe the scene in detail from the image. Describe the action the objects in the image are doing. Do not assume anything. State the facts only which are certain."

            prompt = f"[INST] <image>\n{task_prompt} [/INST]"
            # Keyword args, not positional: the installed transformers version's
            # LlavaNextProcessor.__call__ signature is (images, text, ...) -- passing
            # (prompt, image) positionally silently swapped them, so the prompt string
            # was fed through image loading (and the image through tokenization),
            # surfacing as a torchvision decode_image "unsupported image file" error.
            inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(self.device)

            generation_args = {
                "max_new_tokens": max_tokens,
                "temperature": 0.0,
                "do_sample": False,
                "pad_token_id": self.processor.tokenizer.eos_token_id,
            }

            with torch.no_grad():
                generated_ids = self.model.generate(**inputs, **generation_args)

            output_text = self.processor.batch_decode(
                generated_ids, skip_special_tokens=True
            )[0]

            if "[/INST]" in output_text:
                output_text = output_text.split("[/INST]")[-1].strip()

            return output_text
        except Exception as e:
            print(f"Caption generation error: {e}")
            import traceback
            traceback.print_exc()
            return "Unable to generate caption"

    def compute_semantic_anomaly_score(self, current_description, description_history, window_size=30):
        # Novelty #3 (cold-start mitigation, see METHODOLOGY.md section 12): cosine
        # similarity against a single prior caption is well-defined, so this no longer
        # waits for 3 frames of history -- the previous hard 0.0 during warm-up is the
        # likely cause of suppressed scoring on short clips (section 6).
        if len(description_history) < 1:
            return 0.0

        current_emb = self.embedding_model.encode(current_description)

        recent_history = description_history[-min(window_size, len(description_history)):]
        historical_embs = self.embedding_model.encode(recent_history)

        similarities = cosine_similarity([current_emb], historical_embs)[0]
        mean_similarity = np.mean(similarities)

        semantic_score = 1.0 - mean_similarity

        return max(0.0, min(1.0, float(semantic_score)))

    def compute_visual_anomaly_score(self, current_frame, frame_history, window_size=30):
        # Novelty #3: only the z-score below genuinely needs >=2 historical points for
        # a non-degenerate variance estimate; a single anchor frame is handled via a
        # bounded distance fallback further down instead of returning a hard 0.0.
        if len(frame_history) < 1:
            return 0.0

        preprocess = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        with torch.no_grad():
            current_tensor = preprocess(current_frame).unsqueeze(0).to(self.device)
            current_features = self.feature_extractor(current_tensor).squeeze().cpu().numpy()

        recent_frames = frame_history[-min(window_size, len(frame_history)):]

        historical_features = []
        for hist_frame in recent_frames:
            hist_tensor = preprocess(hist_frame).unsqueeze(0).to(self.device)
            with torch.no_grad():
                hist_feat = self.feature_extractor(hist_tensor).squeeze().cpu().numpy()
            historical_features.append(hist_feat)

        historical_features = np.array(historical_features)
        mean_features = np.mean(historical_features, axis=0)

        distance = np.linalg.norm(current_features - mean_features)

        if len(historical_features) < 2:
            # Bounded anchor-distance fallback instead of an unstable divide-by-~0
            # z-score (see the matching comment in vad/evaluate.py's visual_score).
            anchor_scale = np.linalg.norm(mean_features) + 1e-6
            normalized_distance = distance / anchor_scale
            return float(np.clip(1 / (1 + np.exp(-3.0 * (normalized_distance - 0.3))), 0.0, 1.0))

        recent_distances = [np.linalg.norm(hf - mean_features) for hf in historical_features]
        std_distance = np.std(recent_distances) + 1e-6

        z_score = distance / std_distance

        visual_score = 1 / (1 + np.exp(-0.8 * (z_score - 1.5)))

        return float(np.clip(visual_score, 0.0, 1.0))

    def compute_object_anomaly_score(self, current_objects, object_history, window_size=30):
        # Novelty #3: JS divergence is well-defined with a single historical frame.
        if len(object_history) < 1:
            return 0.0

        current_dist = Counter(current_objects)

        recent_history = object_history[-min(window_size, len(object_history)):]
        historical_flat = [obj for frame_objs in recent_history for obj in frame_objs]
        historical_dist = Counter(historical_flat)

        all_objects = set(current_dist.keys()) | set(historical_dist.keys())

        if len(all_objects) == 0:
            return 0.0

        epsilon = 1e-10
        P = np.array([current_dist.get(obj, 0) + epsilon for obj in all_objects])
        Q = np.array([historical_dist.get(obj, 0) + epsilon for obj in all_objects])

        P = P / P.sum()
        Q = Q / Q.sum()

        M = 0.5 * (P + Q)
        js_div = 0.5 * entropy(P, M) + 0.5 * entropy(Q, M)

        object_score = min(js_div / 0.693, 1.0)

        return float(object_score)

    def compute_temporal_dynamics_score(self, recent_scores, window_size=15):
        # Novelty #3: np.diff needs >=2 points to produce a derivative at all.
        if len(recent_scores) < 2:
            return 0.0

        recent = np.array(recent_scores[-min(window_size, len(recent_scores)):])

        if len(recent) >= 2:
            derivatives = np.diff(recent)
            volatility = np.std(derivatives)
            max_change = np.max(np.abs(derivatives))

            combined = 0.6 * max_change + 0.4 * volatility

            temporal_score = 1 / (1 + np.exp(-15 * (combined - 0.1)))
        else:
            temporal_score = 0.0

        return float(np.clip(temporal_score, 0.0, 1.0))

    def compute_generalized_anomaly_score(self, frame, llava_description, objects, frame_history, description_history, object_history, score_history):
        # window_size/temporal_window come from the active profile (HPO-tuned defaults
        # -- see results/hpo_best_params_novelty.json); previously hardcoded to
        # 30/30/30/20 regardless of what HPO found.
        semantic_score = self.compute_semantic_anomaly_score(llava_description, description_history, window_size=self.window_size)
        visual_score = self.compute_visual_anomaly_score(frame, frame_history, window_size=self.window_size)
        object_score = self.compute_object_anomaly_score(objects, object_history, window_size=self.window_size)
        temporal_score = self.compute_temporal_dynamics_score(score_history, window_size=self.temporal_window)

        raw_scores = {'semantic': semantic_score, 'visual': visual_score, 'object': object_score, 'temporal': temporal_score}

        # Novelty #1: fusion_mode="adaptive" replaces the fixed weights below with a
        # per-frame softmax-over-z-score dynamic weighting (see vad/fusion.py). Both
        # modes are kept importable/runnable so they can be A/B compared (see Results).
        composite_score, weights_used = vad_fusion.fuse(raw_scores, mode=self.fusion_mode, modality_histories=self.modality_histories, temperature=self.temperature)

        for modality, value in raw_scores.items():
            self.modality_histories[modality].append(value)

        return {'composite': float(np.clip(composite_score, 0.0, 1.0)), 'semantic': float(semantic_score), 'visual': float(visual_score), 'object': float(object_score), 'temporal': float(temporal_score), 'fusion_weights_used': weights_used}

    def normalize_scores(self, scores):
        scores = np.array(scores)
        min_score = scores.min()
        max_score = scores.max()

        if max_score - min_score < 1e-10:
            return np.zeros_like(scores)

        normalized = (scores - min_score) / (max_score - min_score)
        return normalized

    def is_anomaly_detected(self, analysis_text):
        anomaly_indicators = ['abnormal activity: yes', 'accident', 'threat', 'suspicious', 'danger', 'emergency', 'unusual', 'collision', 'fight', 'weapon', 'fire', 'explosion']
        analysis_lower = analysis_text.lower()
        return any(indicator in analysis_lower for indicator in anomaly_indicators)

    def refine_with_llm_synchronous(self, objects, llava_caption, ocr_text, motion_status=None):
        try:
            object_list = ", ".join(objects) if objects else "no specific objects detected"
            motion_line = f"- Motion: {motion_status}\n" if motion_status else ""

            prompt = (
                f"CURRENT EVENT:\n- Description: {llava_caption}\n"
                f"- Objects: {object_list}\n"
                f"{motion_line}\n"
                "TASK: You are an AI security analyst. Evaluate the CURRENT EVENT objectively. Is it a normal, everyday occurrence or is it potentially suspicious?\n"
                "Format your response concisely:\n\n"
                "Activity Classification: [General Activity or Abnormal Activity]\n"
                "Severity: [N/A for General, or Low/Medium/High for Abnormal]\n"
                "Reason: [Your brief analysis.]"
            )

            print("Waiting for LLM analysis...")
            response = ollama.chat(model=self.reasoning_model, messages=[{"role": "user", "content": prompt}])

            llm_output = response["message"]["content"].strip()

            classification = "Unknown"
            confidence_severity = "N/A"
            reason = ""

            for line in llm_output.split('\n'):
                line_lower = line.lower()
                if "activity classification:" in line_lower:
                    classification = line.split(":")[-1].strip()
                elif "severity:" in line_lower:
                    confidence_severity = line.split(":")[-1].strip()
                elif "reason:" in line_lower:
                    reason = line.split(":")[-1].strip()

            return {"raw_output": llm_output, "classification": classification, "confidence_severity": confidence_severity, "reason": reason}
        except Exception as e:
            print(f"LLM refinement error: {e}")
            return {"raw_output": f"Error in analysis: {str(e)}", "classification": "Error", "confidence_severity": "N/A", "reason": str(e)}

    def parse_llm_raw_output(self, raw_output):
        classification = "Unknown"
        confidence_severity = "N/A"
        reason = ""

        if "Activity Classification:" in raw_output:
            classification_line = raw_output.split("Activity Classification:")[-1].split("\n")[0].strip()
            classification = classification_line.split("/")[0].strip()

        if "Confidence/Severity:" in raw_output:
            conf_sev_line = raw_output.split("Confidence/Severity:")[-1].split("\n")[0].strip()
            confidence_severity = conf_sev_line

        if "Reason:" in raw_output:
            reason = raw_output.split("Reason:")[-1].strip()

        return {"raw_output": raw_output, "classification": classification, "confidence_severity": confidence_severity, "reason": reason}

    def refine_with_llm_threaded(self, objects, llava_caption, ocr_text, motion_status=None):
        def llm_task():
            try:
                object_list = ", ".join(objects) if objects else "no specific objects detected"
                motion_line = f"Motion status: {motion_status}\n" if motion_status else ""
                prompt = (
                    f"Scene description: {llava_caption}\n"
                    f"Detected objects: {object_list}\n"
                    f"{motion_line}"
                    "You are a law enforcement officer analyzing surveillance footage. Your task is to classify the scene's activity and assess its potential threat or unusualness.\n"
                    "Based on the provided information, is this scene indicative of 'General Activity' or 'Abnormal Activity'?\n"
                    "If 'General Activity', how confident are you (0-100%)? If 'Abnormal Activity', describe why and its severity (low, medium, high).\n"
                    "Format:\nObjects: [list objects]\nScene: [brief description]\nActivity Classification: General Activity / Abnormal Activity\nConfidence/Severity: [e.g., 95% confident (General Activity) OR High severity (Abnormal Activity)]\nReason: [brief explanation if Abnormal Activity]"
                )
                response = ollama.chat(model=self.reasoning_model, messages=[{"role": "user", "content": prompt}])
                self.llm_queue.put(response["message"]["content"].strip())
            except Exception as e:
                print(f"LLM refinement error: {e}")
                self.llm_queue.put(f"Error in analysis: {str(e)}")

        if self.llm_thread and self.llm_thread.is_alive():
            self.llm_thread.join(timeout=10)

        self.llm_thread = Thread(target=llm_task, daemon=True)
        self.llm_thread.start()
        return self.llm_thread

    def wait_for_llm_completion(self, timeout=30):
        if self.llm_thread:
            self.llm_thread.join(timeout=timeout)
            if self.llm_thread.is_alive():
                print("Warning: LLM analysis timed out")
                return None

        while not self.llm_queue.empty():
            self.latest_caption = self.llm_queue.get()

        return self.latest_caption

    def get_latest_llm_output(self):
        while not self.llm_queue.empty():
            self.latest_caption = self.llm_queue.get()
        return self.latest_caption

    def summarize_entire_scene(self):
        if not self.scene_updates:
            print("\nNo scene updates collected.")
            return

        try:
            final_summary = self.summarizer.create_final_contextual_summary(self.scene_updates, self.scene_overview)
            self.final_summary = final_summary
            print(f"\nFINAL VIDEO REPORT ({len(self.scene_updates)} updates processed):")
            print("=" * 50)
            print(final_summary)
            print("=" * 50)

        except Exception as e:
            print(f"Summary generation error: {e}")
            self.final_summary = f"Error generating summary: {str(e)}"

    def save_report(self):
        try:
            def convert_to_serializable(obj):
                if isinstance(obj, dict):
                    return {key: convert_to_serializable(value) for key, value in obj.items()}
                elif isinstance(obj, list):
                    return [convert_to_serializable(item) for item in obj]
                elif isinstance(obj, (np.float32, np.float64)):
                    return float(obj)
                elif isinstance(obj, (np.int32, np.int64)):
                    return int(obj)
                elif isinstance(obj, np.bool_):
                    return bool(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                else:
                    return obj

            report = {
                "timestamp": datetime.now().isoformat(),
                "video_name": self.video_name,
                "video_fps": float(self.video_fps) if self.video_fps else None,
                "total_frames_processed": int(self.frame_count),
                "total_scene_updates": len(self.scene_updates),
                "anomaly_timestamps": self.anomaly_timestamps,
                "scene_updates": convert_to_serializable(self.scene_updates),
                "final_summary": self.final_summary,
                "device_used": self.device,
            }

            os.makedirs("reports", exist_ok=True)

            filename = f"reports/{self.video_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(filename, "w", encoding="utf-8") as f:
                import json
                json.dump(report, f, indent=2, ensure_ascii=False)
            print(f"\nReport saved to {filename}")
        except Exception as e:
            print(f"Error saving report: {e}")
            import traceback
            traceback.print_exc()

    def generate_scene_overview(self, initial_image):
        try:
            overview_prompt = (
                'You are an AI scene analyst. Based ONLY on this single image, provide a concise "Scene Overview." Your overview must be a single paragraph and describe the key static elements that define the environment.\n\n'
                '- **Location Type:** What kind of place is this (e.g., bus depot, street-side parking, industrial yard)? Be specific.\n'
                '- **Key Features:** What are the most dominant static objects (e.g., multiple buses, security gate, pedestrian turnstiles)?\n'
                '- **Layout:** Briefly describe the layout (e.g., "A vehicle yard in the background behind a gate, with a road and sidewalk in the foreground.").\n\n'
                'Focus ONLY on what is clearly visible. Do not invent or assume rules about expected behavior.'
            )
            overview = self.generate_llava_caption(initial_image, task_prompt=overview_prompt, max_tokens=250)
            return overview
        except Exception as e:
            print(f"Error generating scene overview: {e}")
            return "A general outdoor area with vehicles and structures."

    def analyze_video(self, video_source=0, use_synchronous_llm=True):
        self.video_name = os.path.basename(video_source) if isinstance(video_source, str) else "webcam"

        cap = cv2.VideoCapture(video_source)
        if not cap.isOpened():
            print(f"Error: Could not open video source: {video_source}")
            return

        self.video_fps = cap.get(cv2.CAP_PROP_FPS)
        if self.video_fps <= 0:
            self.video_fps = 30.0

        frame_interval = max(int(self.video_fps) if self.video_fps else 1, 1)
        self.frame_count = 0
        analysis_count = 0

        print(f"Real-Time Scene Analysis with Generalized Anomaly Scoring started for: {self.video_name}")
        print(f"FPS: {self.video_fps}, Frame interval: {frame_interval}")
        print(f"LLM Mode: {'Synchronous' if use_synchronous_llm else 'Asynchronous'}")

        if self.gui_available:
            print("Press 'q' to quit.")
            cv2.namedWindow("Live Scene Analysis", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Live Scene Analysis", 800, 600)

        global start
        start = time.time()

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("End of video or capture error")
                    break

                if self.scene_overview is None:
                    print("Generating Scene Overview from the first frame for final summary...")
                    initial_pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    self.scene_overview = self.generate_scene_overview(initial_pil_image)
                    print("-" * 50)
                    print(f"SCENE OVERVIEW ESTABLISHED:\n{self.scene_overview}")
                    print("-" * 50)

                self.frame_count += 1

                if self.frame_count % frame_interval != 0:
                    if self.gui_available and frame is not None:
                        cv2.imshow("Live Scene Analysis", frame)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                    continue

                analysis_count += 1
                current_timestamp = self.get_video_timestamp(self.frame_count, self.video_fps)
                print(f"\nAnalyzing frame {self.frame_count} at {current_timestamp} (Analysis #{analysis_count})")

                objects = self.detect_objects(frame)

                motion_magnitude, motion_significant = self.motion_analyzer.step(frame)
                motion_status = self.motion_analyzer.status_text(motion_magnitude, motion_significant)

                pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                task_prompt = (
                    "Describe the scene from the image in one or two short sentences. "
                    "Focus on people, vehicles, and activities."
                )
                llava_caption = self.generate_llava_caption(pil_image, task_prompt)

                llm_analysis_result = None
                if use_synchronous_llm:
                    llm_analysis_result = self.refine_with_llm_synchronous(objects, llava_caption, "Not used", motion_status=motion_status)
                else:
                    self.refine_with_llm_threaded(objects, llava_caption, "Not used", motion_status=motion_status)
                    llm_analysis_result_raw = self.wait_for_llm_completion(timeout=30)
                    if llm_analysis_result_raw is None:
                        print("Skipping frame due to LLM timeout")
                        continue
                    llm_analysis_result = self.parse_llm_raw_output(llm_analysis_result_raw)

                llm_classification = llm_analysis_result["classification"]
                llm_conf_sev = llm_analysis_result["confidence_severity"]
                llm_reason = llm_analysis_result["reason"]

                scores = self.compute_generalized_anomaly_score(
                    frame=frame,
                    llava_description=llava_caption,
                    objects=objects,
                    frame_history=self.frame_history,
                    description_history=self.description_history,
                    object_history=self.object_history,
                    score_history=self.score_history
                )

                final_anomaly_score = scores["composite"]

                if llm_classification == "General Activity":
                    confidence_match = re.search(r"(\d+)%", llm_conf_sev)
                    llm_confidence = float(confidence_match.group(1)) / 100 if confidence_match else 0.5
                    final_anomaly_score = final_anomaly_score * (1 - llm_confidence * 0.8)
                    final_anomaly_score = min(final_anomaly_score, 0.2)
                    print(f"LLM classified as General Activity (Conf: {llm_confidence*100:.0f}%). Adjusted score to {final_anomaly_score:.3f}")

                elif llm_classification == "Abnormal Activity":
                    severity_lower = llm_conf_sev.lower()
                    if "high" in severity_lower:
                        final_anomaly_score = max(final_anomaly_score, 0.85)
                    elif "medium" in severity_lower:
                        final_anomaly_score = max(final_anomaly_score, 0.65)
                    elif "low" in severity_lower:
                        final_anomaly_score = max(final_anomaly_score, 0.45)
                    print(f"LLM classified as Abnormal Activity ({llm_conf_sev}). Adjusted score to {final_anomaly_score:.3f}")

                final_anomaly_score = np.clip(final_anomaly_score, 0.0, 1.0)

                self.frame_history.append(frame.copy())
                self.description_history.append(llava_caption)
                self.object_history.append(objects)
                self.score_history.append(final_anomaly_score)

                if len(self.frame_history) > 100:
                    self.frame_history.pop(0)
                    self.description_history.pop(0)
                    self.object_history.pop(0)
                    self.score_history.pop(0)

                anomaly_threshold = 0.6  # matches proposal's tau=0.6 (was 0.5)
                is_anomaly = final_anomaly_score > anomaly_threshold
                if is_anomaly:
                    self.anomaly_timestamps.append(current_timestamp)
                    print(f"*** ANOMALY DETECTED AT {current_timestamp} (Final Score: {final_anomaly_score:.3f}) ***")
                    print(f"LLM Analysis: {llm_analysis_result['raw_output']}")
                else:
                    print(f"Scene Update: {llm_analysis_result['raw_output']}")

                print(f"Scores - Final: {final_anomaly_score:.3f}, Composite (raw): {scores['composite']:.3f}, Semantic: {scores['semantic']:.3f}, Visual: {scores['visual']:.3f}, Object: {scores['object']:.3f}, Temporal: {scores['temporal']:.3f}")

                # Novelty #2: ablatable per-incident context re-validation. Only triggered
                # on flagged incidents to avoid one extra Ollama round-trip every frame.
                context_result = None
                if self.use_context_validation and is_anomaly and self.scene_overview:
                    context_result = self.context_validator.revalidate(
                        self.scene_overview, llm_analysis_result['raw_output'], final_anomaly_score
                    )
                    print(f"Context Re-Validation: {context_result.verdict.upper()} -> "
                          f"{context_result.context_adjusted_score:.3f} ({context_result.rationale})")

                scene_update = {
                    "timestamp": current_timestamp,
                    "frame_number": self.frame_count,
                    "description": llm_analysis_result['raw_output'],
                    "llm_classification": llm_classification,
                    "llm_confidence_severity": llm_conf_sev,
                    "llm_reason": llm_reason,
                    "is_anomaly": is_anomaly,
                    "anomaly_score_raw_composite": scores['composite'],
                    "final_anomaly_score": final_anomaly_score,
                    "semantic_score": scores['semantic'],
                    "visual_score": scores['visual'],
                    "object_score": scores['object'],
                    "temporal_score": scores['temporal'],
                    "fusion_mode": self.fusion_mode,
                    "fusion_weights_used": scores['fusion_weights_used'],
                    "objects": objects,
                    "motion_magnitude": motion_magnitude,
                    "motion_significant": motion_significant,
                    "context_verdict": context_result.verdict if context_result else None,
                    "context_adjusted_score": context_result.context_adjusted_score if context_result else None,
                    "context_rationale": context_result.rationale if context_result else None,
                }
                self.scene_updates.append(scene_update)

                if self.gui_available:
                    cv2.putText(frame, f"Time: {current_timestamp}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    cv2.putText(frame, f"Final Anomaly: {final_anomaly_score:.3f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255) if final_anomaly_score > anomaly_threshold else (0, 255, 0), 2)
                    cv2.putText(frame, f"LLM: {llm_classification} ({llm_conf_sev.split('(')[0].strip()})", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                    cv2.putText(frame, f"Objects: {len(objects)}", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    cv2.putText(frame, f"Frame: {self.frame_count}", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    cv2.putText(frame, f"Updates: {len(self.scene_updates)}", (10, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    cv2.putText(frame, f"Anomalies: {len(self.anomaly_timestamps)}", (10, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255) if self.anomaly_timestamps else (0, 255, 0), 2)

                    cv2.imshow("Live Scene Analysis", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

        except KeyboardInterrupt:
            print("\nAnalysis interrupted by user")
        except Exception as e:
            print(f"Analysis error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            cap.release()
            if self.gui_available:
                cv2.destroyAllWindows()

        print(f"\nAnalysis complete. Processed {analysis_count} frames out of {self.frame_count} total frames.")

        if len(self.scene_updates) > 0:
            print("Post-processing scores for final report...")
            original_scores = [u['final_anomaly_score'] for u in self.scene_updates]
            smoothed_scores = gaussian_filter1d(original_scores, sigma=5)  # matches proposal's sigma=5 (was 2)
            normalized_scores = self.normalize_scores(smoothed_scores)
            for i, update in enumerate(self.scene_updates):
                update['post_processed_score'] = float(normalized_scores[i])

        self.summarize_entire_scene()
        self.save_report()
