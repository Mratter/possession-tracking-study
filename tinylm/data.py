import hashlib
import json


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=True) + "\n", encoding="utf8")
    tmp.replace(path)
