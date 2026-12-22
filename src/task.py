"""Task management module for LM Harness (multi-format support).

Supports JSON, CSV, and XML templates and exports clean YAML/JSON configs.
"""

import csv
import json
import logging
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

from src.core.helpers import sanitize_config_name
from src.metrics_registry import get_metrics_registry

logger = logging.getLogger(__name__)


def _is_image_file(filename: str) -> bool:
    """Check if a filename has an image extension.

    Args:
        filename: File name to check

    Returns:
        True if file has an image extension
    """
    return Path(filename).suffix.lower() in {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".bmp",
        ".webp",
    }


def _is_audio_file(filename: str) -> bool:
    """Check if a filename has an audio extension.

    Args:
        filename: File name to check

    Returns:
        True if file has an audio extension
    """
    return Path(filename).suffix.lower() in {
        ".wav",
        ".mp3",
        ".flac",
        ".ogg",
        ".m4a",
        ".aac",
        ".wma",
    }


class LMHDataset:
    """Represents an LM Harness task with multi-format support.

    Accepts multiple source formats (JSON, CSV, XML) and produces
    standardized JSON and YAML configurations.
    """

    # Metadata keys from templates to exclude from final YAML.
    # Matching is case-insensitive and treats spaces/underscores as equivalent —
    # the backend emits "Type Of Result", the JSON template uses "Type of result",
    # and the CSV/XML emit "type_of_result". All variants must be filtered so
    # lm_eval's TaskConfig doesn't reject unknown kwargs.
    IGNORED_METADATA = {
        "author",
        "organization",
        "category",
        "version",
        "description",
        "guidelines_creating_data",
        "guidelines_creating_dataset",
        "list_possible_outputs",
        "type_of_data",
        "type_of_result",
        "type_of_input",
        "type_of_output",
        "image_note",
        "source",
    }

    # Top-level dataset keys that may be forwarded to the lm-eval task config,
    # with the type each value must have. Everything else is dropped: the task
    # YAML is rendered by lm-eval with a Jinja2 environment, so letting
    # dataset content set ``doc_to_text``, ``doc_to_target``, ``dataset_path``,
    # ``include``... would turn data into template code or config (SSTI/RCE).
    ALLOWED_TASK_KWARGS: Dict[str, Tuple[type, ...]] = {
        "fewshot_split": (str,),
        "num_fewshot": (int,),
        "repeats": (int,),
    }
    ALLOWED_FEWSHOT_SPLITS = {"dev", "test", "train"}

    @classmethod
    def _safe_task_kwargs(cls, raw: Dict[str, Any]) -> Dict[str, Any]:
        """Keep only allow-listed, well-typed lm-eval options from dataset keys."""
        safe: Dict[str, Any] = {}
        for key, value in raw.items():
            if cls._is_ignored_key(key):
                continue
            allowed_types = cls.ALLOWED_TASK_KWARGS.get(key)
            valid = (
                allowed_types is not None
                and isinstance(value, allowed_types)
                and not isinstance(value, bool)
            )
            if valid and key == "fewshot_split":
                valid = value in cls.ALLOWED_FEWSHOT_SPLITS
            if valid and isinstance(value, int):
                valid = 0 <= value <= 100
            if not valid:
                logger.warning("Ignoring unsupported dataset key %r for the task config", key)
                continue
            safe[key] = value
        return safe

    @classmethod
    def _normalize_meta_key(cls, key: str) -> str:
        """Lowercase and collapse spaces to underscores for IGNORED_METADATA matching."""
        return key.strip().lower().replace(" ", "_")

    @classmethod
    def _is_ignored_key(cls, key: str) -> bool:
        return cls._normalize_meta_key(key) in cls.IGNORED_METADATA

    def __init__(
        self, file_name: str = "dataset-n", directory: str | None = None
    ) -> None:
        """Initialize LM Harness dataset.

        Args:
            file_name: Name of the file (extension is optional)
            directory: Path to the directory containing the file
            dev_size: Number of items from the end for 'dev' split (unused)
        """
        self.directory = directory or "."
        os.makedirs(self.directory, exist_ok=True)

        # Resolve file path and extension
        self.path, self.extension = self._resolve_file_path(self.directory, file_name)
        self.file_name = Path(self.path).stem

        # Store source directory for image path resolution
        self.source_directory = str(Path(self.path).parent)

        # Load and normalize based on format
        if self.extension == ".json":
            task_dict = self._load_json(self.path)
        elif self.extension == ".csv":
            task_dict = self._load_csv(self.path)
        elif self.extension == ".xml":
            task_dict = self._load_xml(self.path)
        else:
            raise ValueError(f"Unsupported file format: {self.extension}")

        # Escape newlines to prevent YAML formatting issues
        task_dict = self._escape_newline(task_dict)
        self.metadata = {}

        # Generate unique task name
        task_part = task_dict.get("task", "Unknown_Task")
        category_part = task_dict.get("category", "Unknown_Category")
        type_part = next(
            (
                v for k, v in task_dict.items()
                if self._normalize_meta_key(k) == "type_of_result"
            ),
            "",
        )

        # Handle metric(s) - support both "metric" and "metrics" keys, string and list formats
        metric_value = task_dict.get("metric") or task_dict.get("metrics", "")
        if isinstance(metric_value, list):
            metric_part = "_".join([sanitize_config_name(m) for m in metric_value])
        else:
            metric_part = sanitize_config_name(metric_value)

        unique_suffix = os.urandom(5).hex()
        self.name = (
            f"{sanitize_config_name(task_part)}_"
            f"{sanitize_config_name(category_part)}_"
            f"{sanitize_config_name(type_part)}_"
            f"{metric_part}_"
            f"{unique_suffix}"
        )

        # Store metadata
        for key in ("version", "author", "organization", "category", "task", "source"):
            if key in task_dict:
                self.metadata[key] = task_dict[key]

        # Extract core harness fields
        task_dict.pop("name", "Unknown Task")
        self.task_id = task_dict.pop("task", "unknown_task_id")
        self.metric = task_dict.pop("metric", None) or task_dict.pop("metrics", None)
        self.category_id = task_dict.pop("category", None)

        # Extract task-level custom_prompt before it goes into task_kwargs
        self.custom_prompt: str | None = task_dict.pop("custom_prompt", None)

        # Handle data splitting (Taking last X elements for dev)
        raw_data = task_dict.pop("data", [])
        self.data = raw_data

        # Filter remaining metadata to keep YAML clean and safe
        self.task_kwargs = self._safe_task_kwargs(task_dict)

    def _resolve_file_path(self, directory: str, file_name: str) -> Tuple[str, str]:
        """Resolve file path and extension.

        Args:
            directory: Directory to search
            file_name: File name (with or without extension)

        Returns:
            Tuple of (full_path, extension)

        Raises:
            FileNotFoundError: If file not found
        """
        base_path = os.path.join(directory, file_name)
        if os.path.isfile(base_path):
            return base_path, os.path.splitext(base_path)[1].lower()

        for ext in [".json", ".csv", ".xml"]:
            path = f"{base_path}{ext}"
            if os.path.isfile(path):
                return path, ext
        raise FileNotFoundError(f"File {file_name} not found in {directory}")

    def _load_json(self, path: str) -> Dict[str, Any]:
        """Load JSON file.

        Args:
            path: Path to JSON file

        Returns:
            Task dictionary
        """
        with open(path, "r", encoding="utf8") as fp:
            task: dict[str, Any] = json.load(fp)
            return task

    def _load_csv(self, path: str) -> Dict[str, Any]:
        """Load CSV file.

        Args:
            path: Path to CSV file

        Returns:
            Task dictionary
        """
        with open(path, "r", encoding="utf-8") as f:
            reader = list(csv.reader(f))
        if len(reader) < 2:
            raise ValueError("CSV structure invalid: metadata or data missing.")

        # Parse Meta (Rows 0 & 1)
        task = dict(zip(reader[0], reader[1]))

        # Find start of data section (where 'id' is the first column)
        data_header_idx = -1
        for i, row in enumerate(reader):
            if row and row[0] == "id":
                data_header_idx = i
                break

        if data_header_idx == -1:
            raise ValueError("CSV data section missing 'id' column header.")

        keys = reader[data_header_idx]
        splits: dict[str, list[dict[str, Any]]] = {"dev": [], "test": [], "train": []}
        for row in reader[data_header_idx + 1 :]:
            if not row or not any(row):
                continue
            row_dict = {keys[i]: row[i] for i in range(len(keys)) if i < len(row)}

            item = {
                "id": row_dict.get("id"),
                "instruction": row_dict.get("instruction"),
                "output": row_dict.get("output"),
                "source": row_dict.get("source"),
                "input": [
                    v for k, v in row_dict.items() if k.startswith("input_") and v
                ],
                "Experimental prompts": [
                    v
                    for k, v in row_dict.items()
                    if k.startswith("experimental_") and v
                ],
            }
            mcq = [v for k, v in row_dict.items() if k.startswith("mcq_") and v]
            if mcq:
                item["mcq"] = mcq

            # Backend writes split_type per row (defaults to "test"); bucket
            # so downstream code can iterate self.data["test"]/self.data["dev"].
            split = (row_dict.get("split_type") or "test").strip().lower()
            if split not in splits:
                split = "test"
            splits[split].append(item)

        task["data"] = splits  # type: ignore[assignment]
        return task

    def _load_xml(self, path: str) -> Dict[str, Any]:
        """Load XML file.

        Backend XML structure (see Benchmarks-Platform-backend
        dataset-file-builder.util.ts):
            <dataset>
              <name/><version/>... <metrics><metric/>...</metrics>
              <type_of_result/> <type_of_input/> <type_of_output/>
              <guidelines_creating_data><guideline/>...</guidelines_creating_data>
              <data>
                <dev><item>...</item></dev>
                <test><item>...</item></test>
                <train><item>...</item></train>
              </data>
            </dataset>

        Each <item> has:
            <id/> <instruction/> <output/> <source/>
            <experimental_prompts><prompt/>...</experimental_prompts>
            <inputs><input/>...</inputs>
            <mcq><option/>...</mcq>
        """
        tree = ET.parse(path)
        root = tree.getroot()

        task: Dict[str, Any] = {}
        for child in root:
            if child.tag in ("data", "guidelines_creating_data"):
                continue
            if child.tag == "metrics":
                metrics = [m.text for m in child.findall("metric") if m.text]
                if metrics:
                    task["metrics"] = metrics
            else:
                task[child.tag] = child.text

        def _parse_item(item_node: ET.Element) -> Dict[str, Any]:
            item: Dict[str, Any] = {}
            for child in item_node:
                if child.tag == "experimental_prompts":
                    item["Experimental prompts"] = [
                        p.text for p in child.findall("prompt") if p.text
                    ]
                elif child.tag == "inputs":
                    item["input"] = [
                        v.text for v in child.findall("input") if v.text
                    ]
                elif child.tag == "mcq":
                    item["mcq"] = [
                        o.text for o in child.findall("option") if o.text
                    ]
                else:
                    item[child.tag] = child.text
            return item

        splits: Dict[str, list[Dict[str, Any]]] = {"dev": [], "test": [], "train": []}
        data_node = root.find("data")
        if data_node is not None:
            for split_node in data_node:
                split = split_node.tag.lower()
                if split not in splits:
                    continue
                for item_node in split_node.findall("item"):
                    splits[split].append(_parse_item(item_node))

            # Fallback for legacy XML files that put <item> directly under <data>
            # without a per-split wrapper — route them all into "test".
            if not any(splits.values()):
                for item_node in data_node.findall("item"):
                    splits["test"].append(_parse_item(item_node))

        task["data"] = splits  # type: ignore[assignment]
        return task

    def _escape_newline(self, task: Any) -> Any:
        """Escape newlines in task data.

        Args:
            task: Task data (can be dict, list, or string)

        Returns:
            Task with escaped newlines
        """
        if isinstance(task, dict):
            return {k: self._escape_newline(v) for k, v in task.items()}
        if isinstance(task, list):
            return [self._escape_newline(i) for i in task]
        if isinstance(task, str):
            return task.replace("\n", "\\n")
        return task

    def _normalize_schema(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Normalize all items to have the same schema.

        Args:
            items: List of data items

        Returns:
            Normalized items with consistent schema
        """
        if not items:
            return items

        # Collect all unique keys
        all_keys: set[str] = set()
        for item in items:
            all_keys.update(item.keys())

        logger.info(
            "Found %d unique keys across %d items: %s",
            len(all_keys),
            len(items),
            sorted(all_keys),
        )

        # Define standard schema
        required_fields = {
            "id": None,
            "input": "",
            "output": "",
        }

        optional_fields = {
            "mcq": None,
            "instruction": "",
            "Experimental prompts": None,
            "source_link": "",
            "difficulty": "",
            "source": "",
        }

        standard_schema = {**required_fields, **optional_fields}

        # Add unexpected keys
        for key in all_keys:
            if key not in standard_schema:
                logger.warning(
                    "Found unexpected field '%s' in data, adding to schema", key
                )
                standard_schema[key] = ""

        # Normalize each item
        normalized = []
        for _, item in enumerate(items):
            normalized_item = {}

            for field, default_value in standard_schema.items():
                if field in item:
                    normalized_item[field] = item[field]
                else:
                    # Don't add empty list fields
                    if (
                        field in ["mcq", "Experimental prompts"]
                        and default_value is None
                    ):
                        continue
                    normalized_item[field] = default_value

            normalized.append(normalized_item)

        logger.info("Normalized %s items to consistent schema", len(normalized))
        return normalized

    def _export_data(self, split: str) -> None:
        """Save split data to JSON file.

        Args:
            split: Split name (test or dev)
        """
        items = self.data.get(split, [])
        if not items:
            return

        source_dir = self.source_directory
        processed = []

        for item in items:
            it = item.copy()

            # Handle input list - check for images and audio
            if isinstance(it.get("input"), list):
                text_parts = []
                image_paths = []
                audio_paths = []

                for input_item in it["input"]:
                    if _is_image_file(str(input_item)):
                        # Try multiple locations for the image
                        possible_paths = [
                            os.path.abspath(os.path.join(source_dir, str(input_item))),
                            os.path.abspath(os.path.join(".tasks", str(input_item))),
                            os.path.abspath(str(input_item)),
                        ]

                        abs_path = None
                        for path in possible_paths:
                            if os.path.exists(path):
                                abs_path = path
                                break

                        if abs_path:
                            image_paths.append(abs_path)
                        else:
                            image_paths.append(
                                os.path.abspath(
                                    os.path.join(source_dir, str(input_item))
                                )
                            )

                        text_parts.append("<image>")
                    elif _is_audio_file(str(input_item)):
                        # Try multiple locations for the audio file
                        possible_paths = [
                            os.path.abspath(os.path.join(source_dir, str(input_item))),
                            os.path.abspath(os.path.join(".tasks", str(input_item))),
                            os.path.abspath(str(input_item)),
                        ]

                        abs_path = None
                        for path in possible_paths:
                            if os.path.exists(path):
                                abs_path = path
                                break

                        if abs_path:
                            audio_paths.append(abs_path)
                        else:
                            audio_paths.append(
                                os.path.abspath(
                                    os.path.join(source_dir, str(input_item))
                                )
                            )

                        text_parts.append("<audio>")
                    else:
                        text_parts.append(str(input_item))

                # Join text with newlines
                it["input"] = "\n".join(text_parts)

                # Store image paths for doc_to_image
                if image_paths:
                    it["images"] = image_paths
                    logger.info(
                        "Item %s contains %s image(s)", it.get("id"), len(image_paths)
                    )

                # Store audio paths for doc_to_audio
                if audio_paths:
                    it["audio"] = audio_paths
                    logger.info(
                        "Item %s contains %s audio file(s)", it.get("id"), len(audio_paths)
                    )

            # Ensure output is a single string
            if isinstance(it.get("output"), list) and it["output"]:
                it["output"] = it["output"][0]
            # Judge-only open-ended items may have no reference answer.
            if it.get("output") is None:
                it["output"] = ""
            processed.append(it)

        # Inject task-level custom_prompt into items that don't have their own
        if self.custom_prompt:
            for it in processed:
                if not it.get("custom_prompt"):
                    it["custom_prompt"] = self.custom_prompt

        # Normalize schema
        processed = self._normalize_schema(processed)

        out_path = f"{self.directory}/{self.file_name}_{split}.json"
        with open(out_path, "w", encoding="utf8") as f:
            json.dump(processed, f, ensure_ascii=False, separators=(",", ":"))

        logger.info("Exported %s items to %s", len(processed), out_path)

    def validate(self) -> None:
        """Validate dataset has data."""
        if not any(self.data.values()):
            raise ValueError("Dataset data is empty.")

    def export(self) -> None:
        """Export dataset to JSON split files and YAML config."""
        self.validate()

        # Export split JSON files
        for split in ["test", "dev"]:
            self._export_data(split)

        # Build configuration
        base_yaml = self._build_base_yaml()

        # Apply metric logic from registry
        registry = get_metrics_registry()

        # Extract metric name(s) - support both string/dict and list formats
        def extract_metric_name(metric_value):
            """Extract metric name from various formats."""
            if isinstance(metric_value, dict):
                return metric_value.get("metric")
            return metric_value

        # Handle both single metric and multiple metrics
        if isinstance(self.metric, list):
            metric_names = [extract_metric_name(m) for m in self.metric]
        else:
            metric_names = [extract_metric_name(self.metric)] if self.metric else []

        # Filter out None values
        metric_names = [m for m in metric_names if m]

        if not metric_names:
            final_yaml = base_yaml
            logger.warning("No metric specified in dataset. Using base configuration.")
        else:
            # Collect all metric objects and their configs
            metric_objects = []
            metric_list = []
            final_yaml = base_yaml.copy()

            # First pass: collect all metric objects
            for m_name in metric_names:
                detected_metric = registry.detect_metric_type(m_name)
                if detected_metric:
                    metric_obj = registry.get(detected_metric)
                    metric_objects.append(metric_obj)
                else:
                    metric_objects.append(None)

            # Build metric_list from all metrics
            for i, m_name in enumerate(metric_names):
                detected_metric = registry.detect_metric_type(m_name)

                if detected_metric and metric_objects[i] is not None:
                    metric_obj = metric_objects[i]
                    # Type narrowing: we know metric_obj is not None here
                    assert metric_obj is not None  # for mypy
                    metric_entry = {
                        "metric": metric_obj.config.name,
                        "aggregation": (
                            metric_obj.config.aggregation_name or metric_obj.config.name
                        ),
                        "higher_is_better": metric_obj.config.higher_is_better,
                    }
                    metric_list.append(metric_entry)
                    logger.info("Using custom metric: %s", detected_metric)
                else:
                    logger.info(
                        "Metric '%s' not found in custom registry. "
                        "Assuming it's a built-in LM Harness metric.",
                        m_name,
                    )
                    metric_entry = {
                        "metric": m_name,
                        "aggregation": m_name,
                        "higher_is_better": True,
                    }
                    metric_list.append(metric_entry)

            # Update metric_list in final_yaml
            if metric_list:
                final_yaml["metric_list"] = metric_list

            # Create combined process_results if we have multiple custom metrics
            if len(metric_objects) > 1 and any(m is not None for m in metric_objects):
                # Create metric configs for the combined function
                metric_configs = []
                for metric_obj in metric_objects:
                    if metric_obj is not None:
                        metric_configs.append({
                            "name": metric_obj.config.name,
                            "process_results": metric_obj.config.process_results,
                        })

                # Create the combined function
                # pylint: disable=import-outside-toplevel
                from src.metrics_combined import create_combined_process_results
                import src.metrics_combined as mc_module

                combined_func = create_combined_process_results(metric_configs)

                # Set it as the current global function
                mc_module.CURRENT_COMBINED_FUNCTION = combined_func

                # Reference the wrapper function in YAML as a string
                final_yaml["process_results"] = (
                    "!function src.metrics_combined._current_combined_process_results"
                )

                # Use generation_kwargs from first custom metric if available
                first_custom_metric = next((m for m in metric_objects if m is not None), None)
                if first_custom_metric is not None:
                    final_yaml["generation_kwargs"] = (
                        first_custom_metric.get_generation_kwargs()
                    )

                # Use the prompt template of the first custom metric that
                # changes it (e.g. adds MCQ options), so combined runs keep it.
                original_doc_to_text = final_yaml["doc_to_text"]
                for metric_obj in metric_objects:
                    if metric_obj is None:
                        continue
                    doc_to_text = metric_obj.get_doc_to_text(original_doc_to_text)
                    if doc_to_text != original_doc_to_text:
                        final_yaml["doc_to_text"] = doc_to_text
                        break

                logger.info(
                    "Using combined process_results for %d metrics", len(metric_names)
                )
            elif len(metric_objects) == 1 and metric_objects[0] is not None:
                # Single custom metric - use its full config
                final_yaml = metric_objects[0].get_yaml_config(base_yaml)

                # Wire up process_results via the combined function wrapper
                # so _write_yaml emits it as a !function tag
                if metric_objects[0].config.process_results is not None:
                    import src.metrics_combined as mc_module  # pylint: disable=import-outside-toplevel
                    mc_module.CURRENT_COMBINED_FUNCTION = (
                        metric_objects[0].config.process_results
                    )
                    final_yaml["process_results"] = (
                        "!function src.metrics_combined._current_combined_process_results"
                    )

        # Write YAML
        self._write_yaml(final_yaml)

    def _build_base_yaml(self) -> Dict[str, Any]:
        """Build base YAML configuration.

        Returns:
            Base YAML configuration
        """
        # Check if test split exists
        ref_items = self.data.get("test") or self.data.get("dev")
        ref_item = ref_items[0] if ref_items else {}

        # Clean doc_to_text
        has_ins = ref_item.get("instruction") and "not_ins" not in str(
            ref_item.get("instruction")
        )
        doc_to_text = "{{instruction}}\n{{input}}" if has_ins else "{{input}}"

        # Construct data file paths
        data_files = {
            k: f"{self.directory}/{self.file_name}_{k}.json"
            for k in ["dev", "test"]
            if self.data.get(k)
        }

        # Check if dataset contains images
        has_images = any(
            _is_image_file(str(input_item))
            for items in self.data.values()
            if items
            for item in items
            if isinstance(item.get("input"), list)
            for input_item in item["input"]
        )

        # Check if dataset contains audio files
        has_audio = any(
            _is_audio_file(str(input_item))
            for items in self.data.values()
            if items
            for item in items
            if isinstance(item.get("input"), list)
            for input_item in item["input"]
        )

        # Build base YAML
        yaml_config = {
            "task": self.name,
            "dataset_path": "json",
            "dataset_name": sanitize_config_name(self.name),
            "test_split": "test" if "test" in data_files else None,
            "validation_split": "dev" if "dev" in data_files else None,
            "doc_to_text": doc_to_text,
            "doc_to_target": "output",
            "output_type": "generate_until",
            "generation_kwargs": {"do_sample": False, "until": []},
            "dataset_kwargs": {"data_files": data_files},
            "metadata": self.metadata,
            # Allow-listed keys only, re-checked here (NCA-EV-003).
            **self._safe_task_kwargs(self.task_kwargs),
        }

        if has_images:
            yaml_config["doc_to_image"] = "!function multimodal_utils.doc_to_image"
            logger.info("Dataset contains images - adding doc_to_image function")
        if has_audio:
            yaml_config["doc_to_audio"] = "!function multimodal_utils.doc_to_audio"
            logger.info("Dataset contains audio files - adding doc_to_audio function")

        return yaml_config

    def _write_yaml(self, data: Dict[str, Any]) -> None:
        """Write YAML file with proper formatting.

        Args:
            data: YAML configuration dictionary
        """
        out_path = Path(self.directory) / f"{self.file_name}.yaml"

        doc_to_image_value = data.pop("doc_to_image", None)
        is_doc_to_image_function_tag = (
            doc_to_image_value
            and isinstance(doc_to_image_value, str)
            and doc_to_image_value.startswith("!function")
        )


        doc_to_audio_value = data.pop("doc_to_audio", None)
        is_doc_to_audio_function_tag = (
            doc_to_audio_value
            and isinstance(doc_to_audio_value, str)
            and doc_to_audio_value.startswith("!function")
        )

        # Extract process_results if it's a function tag
        process_results_value = data.pop("process_results", None)
        is_process_results_function_tag = (
            process_results_value
            and isinstance(process_results_value, str)
            and process_results_value.startswith("!function")
        )

        # Custom representer for multiline strings
        def str_representer(dumper, data):
            if "\n" in data:
                return dumper.represent_scalar("tag:yaml.org,2002:str", data, style="|")
            return dumper.represent_scalar("tag:yaml.org,2002:str", data)

        yaml.add_representer(str, str_representer)

        with open(out_path, "w", encoding="utf8") as f:
            yaml.dump(
                data,
                f,
                sort_keys=False,
                allow_unicode=True,
                default_flow_style=False,
                width=1000,
            )

            # Add doc_to_image without quotes if it's a function tag
            if is_doc_to_image_function_tag:
                f.write(f"doc_to_image: {doc_to_image_value}\n")

            # Add doc_to_audio without quotes if it's a function tag
            if is_doc_to_audio_function_tag:
                f.write(f"doc_to_audio: {doc_to_audio_value}\n")

            # Add process_results without quotes if it's a function tag
            if is_process_results_function_tag:
                f.write(f"process_results: {process_results_value}\n")
