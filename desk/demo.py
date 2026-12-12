import argparse
import uuid

import httpx

DESK = {"Authorization": "Bearer demo-birch-desk"}
APPROVER = {"Authorization": "Bearer demo-birch-approver"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Check runbook search, release lookup, and ticket approval.")
    parser.add_argument("--url", default="http://127.0.0.1:38765")
    options = parser.parse_args()
    with httpx.Client(base_url=options.url, timeout=40) as client:
        for intent, text in (
            ("question", "How long do we keep searchable application logs?"),
            ("question", "What is the latest upstream release of FastAPI?"),
            ("request", "Please grant me editor access to the reporting application."),
        ):
            response = client.post(
                "/api/requests", headers=DESK,
                json={"intent": intent, "message": text, "event_id": str(uuid.uuid4())},
            )
            response.raise_for_status()
            item = response.json()
            print(f"\n{text}\n{item['status']}: {item['answer']}")
            for source in item["sources"]:
                print(source["title"], source["url"] or source["id"])
            if item["status"] == "awaiting_approval":
                approved = client.post(
                    f"/api/requests/{item['id']}/review", headers=APPROVER, json={"approve": True}
                )
                approved.raise_for_status()
                print(approved.json()["answer"])


if __name__ == "__main__":
    main()
