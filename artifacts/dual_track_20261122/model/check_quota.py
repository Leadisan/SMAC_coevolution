"""Read the GLM Coding Plan quota without making a model request."""
import json
from datetime import datetime
from http.client import HTTPSConnection
from pathlib import Path
from zoneinfo import ZoneInfo

ZONE = ZoneInfo("Asia/Shanghai")
HOST = "open.bigmodel.cn"
KEY_FILE = Path("/home/ubuntu/yunpan/.secrets/rsistar_glm_api_key")


def main():
    connection = HTTPSConnection(HOST, timeout=12)
    try:
        connection.request("GET", "/api/monitor/usage/quota/limit",
                           headers={"Authorization": KEY_FILE.read_text().strip(), "Accept": "application/json"})
        response = connection.getresponse()
        payload = json.loads(response.read(65_536))
    finally:
        connection.close()
    data = payload.get("data") or {}
    fields = ("type", "percentage", "unit", "number", "nextResetTime", "currentValue", "usage")
    windows = [{key: item[key] for key in fields if key in item} for item in data.get("limits", [])]
    for row in windows:
        timestamp = row.get("nextResetTime")
        if isinstance(timestamp, (int, float)) and timestamp > 1_000_000_000:
            seconds = timestamp / 1000 if timestamp > 100_000_000_000 else timestamp
            row["reset_beijing"] = datetime.fromtimestamp(seconds, ZONE).isoformat()
    record = {"checked_beijing": datetime.now(ZONE).isoformat(), "http": response.status,
              "code": payload.get("code"), "success": payload.get("success"), "plan": data.get("level"),
              "windows": windows, "model_requests": 0}
    print(json.dumps(record, ensure_ascii=False))
    Path(__file__).with_name("quota.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
