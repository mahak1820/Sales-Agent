import shutil
import time
from pathlib import Path

import pytest

from agent.groq_client import GroqClient, Settings
from app import create_app
from tests.stub_groq import Stub

ROOT = Path(__file__).parent
SAMPLES = ROOT / "data" / "samples"


class Env:
    """App + stub Groq server + a private copy of the CRM data, with small helpers for the tests."""

    def __init__(self, tmp_path):
        self.stub = Stub().start()
        self.db = tmp_path / "crm.json"
        shutil.copy(ROOT / "data" / "crm.json", self.db)
        self.settings = Settings(api_key="gsk_TESTKEY1234567890abcdef", base_url=self.stub.url)
        self.sleeps: list[float] = []
        llm = GroqClient(self.settings, sleep=self.sleeps.append)  # no real waiting in tests
        self.events_path = tmp_path / "events.jsonl"
        self.app = create_app(crm_db=str(self.db), events_path=self.events_path, llm=llm)
        self.client = self.app.test_client()
        self.sup = self.app.supervisor

    def transcript(self, name="northwind_call.txt"):
        return (SAMPLES / name).read_text()

    def run(self, role="account_executive", account_id="ACC-1001", transcript=None, sample_files=(), wait=True, **extra):
        data = {"role": role, "account_id": account_id, "transcript": transcript or self.transcript(),
                "call_date": "2026-12-14", "sample_files": list(sample_files), **extra}
        r = self.client.post("/api/run", data=data, content_type="multipart/form-data")
        if r.status_code != 200 or not wait:
            return r
        return self.wait(r.get_json()["run_id"])

    def wait(self, run_id, timeout=30):
        end = time.time() + timeout
        while time.time() < end:
            j = self.client.get(f"/api/runs/{run_id}").get_json()
            if j["state"] != "running":
                return j | {"run_id": run_id}
            time.sleep(0.05)
        raise TimeoutError("run did not finish")

    def events(self, run_id):
        return self.client.get(f"/api/runs/{run_id}").get_json()["events"]

    def close(self):
        self.sup.crm.close()
        self.stub.stop()


@pytest.fixture
def env(tmp_path):
    e = Env(tmp_path)
    yield e
    e.close()
