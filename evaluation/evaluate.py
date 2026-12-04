import argparse
import csv
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

import requests


def call(method, url, **kwargs):
    try:
        response = requests.request(method, url, timeout=120, **kwargs)
    except requests.RequestException as exc:
        return {"status": 0, "body": str(exc)}
    try:
        body = response.json()
    except ValueError:
        body = response.text
    return {"status": response.status_code, "body": body}


def dump(value):
    return json.dumps(value, ensure_ascii=False)


parser = argparse.ArgumentParser()
parser.add_argument("baseline", type=Path)
parser.add_argument("url", nargs="?", default="http://127.0.0.1:8000/notes")
parser.add_argument("--model")
parser.add_argument("--label", default="baseline")
args = parser.parse_args()
url = args.url.rstrip("/")
data = Path(__file__).with_name("cases.json").read_bytes()
cases = json.loads(data)
provider = call("POST", url.rsplit("/", 1)[0] + "/llm/local",
                params={"model": args.model} if args.model else {})
if provider["status"] != 200:
    parser.exit(1, f"Локальная модель недоступна или не выбрана: {provider}. При нескольких моделях укажите --model ID.\n")

started = datetime.now().astimezone()
label = re.sub(r'[^\w-]+', '-', args.label)[:48]
out = args.baseline / f"{started:%Y-%m-%d_%H-%M-%S}_{label}_{uuid4().hex[:6]}"
out.mkdir(parents=True)
meta = {"started": started.isoformat(), "label": args.label, "url": url, **provider["body"],
        "cases_sha256": hashlib.sha256(data).hexdigest(), "total": len(cases)}
(out / "run.json").write_text(dump(meta), encoding="utf-8")
counts = dict(date=0, time=0, deadline_exact=0, readback=0)
with (out / "results.csv").open("w", encoding="utf-8-sig", newline="") as table, \
     (out / "details.jsonl").open("w", encoding="utf-8") as details:
    writer = csv.writer(table)
    writer.writerow(["запрос", "результат"])
    for case in cases:
        post = call("POST", url, json=case["request"])
        writer.writerow([dump(case["request"]), dump(post)])
        body = post["body"]
        ok = 200 <= post["status"] < 300 and isinstance(body, dict)
        fields = body.get("metadata") if ok else None
        fields = fields if isinstance(fields, dict) else {}
        expected = case["expected"]
        date_ok = "deadline" in fields and fields["deadline"] == expected["deadline"]
        time_ok = "deadline_time" in fields and fields["deadline_time"] == expected["deadline_time"]
        get = None
        if ok and isinstance(body.get("id"), str) and body["id"]:
            get = call("GET", url + "/" + quote(body["id"], safe=""))
        checks = dict(date=date_ok, time=time_ok, deadline_exact=date_ok and time_ok,
                      readback=get is not None and get["status"] == 200 and get["body"] == body)
        details.write(dump({**case, "post": post, "get": get, "checks": checks}) + "\n")
        table.flush()
        details.flush()
        for k in counts:
            counts[k] += checks[k]
        print(case["id"], post["status"], checks, flush=True)

meta.update(finished=datetime.now().astimezone().isoformat(), passed=counts)
(out / "run.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
print(out)
for k, value in counts.items():
    print(f"{k}: {value}/{len(cases)}")
