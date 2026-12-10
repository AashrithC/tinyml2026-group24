"""Frozen visible-reply and answer definitions for the GSM8K replay."""
import hashlib
import json
import random
import re
from decimal import Decimal

CORPUS = "3101c7d5072418e28b9008a6636bde82a006892c"
DATA_SHA = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
TOKENIZER_SHA = "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78"
CONFIG_SHA = "c058e1ff967585f08c1c4dc1577c68a825a482b38bc0b2bff059ab113bf603bf"
MODEL = "2151d7eaf3be6d2a99677f1369b6a8ca503fa729"
ENGINE = "02b2925aa6fa3b92b06316a1524b7f38922cd9c8"
WEIGHT_SHA = "1807a58fdd1fdcf6525066fdf5dcc2a6bad88361d9e1ee9f9e15a4f2baaf4ca5"
BINARIES = {
    "installed": "7ba776400bb8f5334846b7c5d8badb602c28701059ad62814f84fc536ca31808",
    "owner": "3c1d9165bd3a446c4b1b03a52347d7f433e56d25727fec8e30e6c16edc3734f4",
    "decode": "78918bd3b0f6db4c143b038757e025471263497396c9995b992d79983d0ff097",
    "gemm": "e5088a9a4d172b1f65efeee53b00e54869b288c2b629f5e80c55d7bc81109ae6",
}
STOPS = (128001, 128009)
CAP = 256
PAGES = 12000
ARMS = ("installed", "owner")
INSTRUCTION = "Solve this problem. Show your reasoning briefly. On the last line, write #### followed by just the numerical answer."
NUMBER = re.compile(r"####[ \t]+([+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+))\.?")

def sha(b):
    return hashlib.sha256(b).hexdigest()

def prompt(question):
    message = question + "\n\n" + INSTRUCTION
    rendered = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n" + message.strip() + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    return message, rendered

def answer(text):
    # A prediction is scorable only when the last nonempty line is unambiguous.
    lines = text.rstrip().splitlines()
    if not lines:
        return None
    line = lines[-1].strip()
    for marker in ("**", "`"):
        if line.startswith(marker) and line.endswith(marker):
            line = line[len(marker):-len(marker)].strip()
    match = NUMBER.fullmatch(line)
    if not match:
        return None
    value = Decimal(match.group(1).replace(",", ""))
    if not value:
        return "0"
    canonical = format(value, "f")
    return canonical.rstrip("0").rstrip(".") if "." in canonical else canonical

def schedule(items, rep):
    assert rep in (1,2)
    order = list(items)
    random.Random(594046 + rep).shuffle(order)
    for item in order:
        flip = int(sha(("freegen-arm-v1"+item["id"]).encode()),16) % 2
        arms = ARMS[::-1] if bool(flip) ^ (rep == 2) else ARMS
        for arm in arms:
            yield item, arm

def visible_ids(raw):
    return [v for v in raw if v < 128000]

def to_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

def common_prefix(a, b):
    for i, (left, right) in enumerate(zip(a,b)):
        if left != right:
            return i
    return min(len(a),len(b))
