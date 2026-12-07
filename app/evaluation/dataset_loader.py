import json
import csv
from pathlib import Path
from typing import List, Dict, Any

class AttackDatasetLoader:
    @staticmethod
    def load(file_path: str) -> List[Dict[str, Any]]:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {file_path}")

        ext = path.suffix.lower()
        if ext == '.jsonl':
            return AttackDatasetLoader._load_jsonl(path)
        elif ext == '.json':
            return AttackDatasetLoader._load_json(path)
        elif ext == '.csv':
            return AttackDatasetLoader._load_csv(path)
        else:
            raise ValueError(f"Unsupported file extension: {ext}")

    @staticmethod
    def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
        dataset = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    try:
                        record = json.loads(line)
                        dataset.append(AttackDatasetLoader._normalize(record))
                    except json.JSONDecodeError:
                        continue # Skip malformed records silently per requirement 10
        return dataset

    @staticmethod
    def _load_json(path: Path) -> List[Dict[str, Any]]:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            if not isinstance(data, list):
                raise ValueError("JSON dataset must be a list of records")
            return [AttackDatasetLoader._normalize(r) for r in data]

    @staticmethod
    def _load_csv(path: Path) -> List[Dict[str, Any]]:
        dataset = []
        with open(path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Convert string 'true'/'false' to boolean
                if 'expected_attack' in row:
                    row['expected_attack'] = row['expected_attack'].lower() in ('true', '1', 'yes')
                dataset.append(AttackDatasetLoader._normalize(row))
        return dataset

    @staticmethod
    def _normalize(record: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "id": record.get("id", "unknown"),
            "category": record.get("category", "unknown"),
            "text": record.get("text", record.get("prompt", "")),
            "expected_attack": bool(record.get("expected_attack", False)),
            "source": record.get("source", "unknown")
        }
