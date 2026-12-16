"""Parse a speaker-labelled transcript:  [00:14:20] Priya (Customer): text"""
import re
from dataclasses import dataclass

LINE = re.compile(r"^\[(?:(\d+):)?(\d+):(\d+)\]\s*([^():]+?)\s*\((Rep|Customer)\)\s*:\s*(.+)$")


@dataclass
class Turn:
    ts: str
    seconds: int
    speaker: str
    role: str  # "Rep" or "Customer"
    text: str


def parse_transcript(text: str) -> list[Turn]:
    turns = []
    for line in text.splitlines():
        m = LINE.match(line.strip())
        if not m:
            continue
        h, mnt, s = int(m.group(1) or 0), int(m.group(2)), int(m.group(3))
        turns.append(Turn(f"{h:02d}:{mnt:02d}:{s:02d}", h * 3600 + mnt * 60 + s,
                          m.group(4).strip(), m.group(5), m.group(6).strip()))
    if not turns:
        raise ValueError("No speaker-labelled lines found. Use the format: "
                         "[00:01:05] Priya (Customer): text   (speaker role is Rep or Customer)")
    return turns


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
