# Check prices in local Ministral edits

Author: Samuel Barnes ([@starrybodies](https://github.com/starrybodies)), Reword maintainer.

A rewrite can keep both prices and still charge the wrong customer. Ask [Ministral 3 3B Instruct](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512) to shorten a fictional email, then check that each price stays with its plan. Start with three fixed edits so you can test the check independently of the model.

## Before you start

Use Python 3.10 or later, Git and a shell. The model step also needs curl, `sha256sum` and [llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b13664) with `llama-server` on your path. The text weights take about 2.15 GB. Inference runs locally without an API key.

From a clean working directory, fetch the tested revision of [Reword](https://github.com/starrybodies/reword). Its Python checker uses the standard library.

```bash
git init -q reword
git -C reword fetch --depth=1 https://github.com/starrybodies/reword.git d624f24caf85e2440fcafae44567715618dce9e1
git -C reword checkout --detach FETCH_HEAD
```

## 1. Test the checker before generating an edit

Save this as `prices.py`. It writes the source and candidate to separate temporary files. A lock requires a phrase from the source to survive verbatim. Here each phrase includes both a plan and its price.

```python
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

source = (
    "We would like to let you know that the studio plan costs $49 "
    "and the team plan costs $79."
)
terms = ("studio plan costs $49", "team plan costs $79")


def check(edit, locks=()):
    with TemporaryDirectory() as folder:
        original = Path(folder) / "source.txt"
        candidate = Path(folder) / "edit.txt"
        original.write_text(source, encoding="utf-8")
        candidate.write_text(edit, encoding="utf-8")
        command = [
            sys.executable, "reword/scripts/reword.py", "check",
            str(original), str(candidate), "--destination", "email", "--no-voice",
        ]
        for phrase in locks:
            if phrase not in source:
                raise ValueError(f"Missing source phrase: {phrase}")
            command.extend(["--lock", phrase])
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        if result.returncode not in (0, 1, 3):
            result.check_returncode()
        return json.loads(result.stdout)


short = "The studio plan costs $49 and the team plan costs $79."
changed = "The studio plan costs $49 and the team plan costs $89."
swapped = "The studio plan costs $79 and the team plan costs $49."

for name, edit, expected in [
    ("short", short, ("clear", "clear")),
    ("changed", changed, ("blocked", "blocked")),
    ("swapped", swapped, ("clear", "blocked")),
]:
    actual = check(edit)["status"], check(edit, terms)["status"]
    print(name, *actual)
    assert actual == expected, (name, actual)
```

Run `python3 prices.py`. The columns show the edit, the default result and the result with phrase locks.

```text
short clear clear
changed blocked blocked
swapped clear blocked
```

The second edit introduces $89. The third keeps the same two amounts in the same sentence, so the default checks miss the swap at this revision. Locking only the two dollar amounts would have the same blind spot.

## 2. Start Ministral locally

In the same directory, download the [Unsloth Q4_K_M quantization](https://huggingface.co/unsloth/Ministral-3-3B-Instruct-2512-GGUF) and check its SHA-256 digest. Only text input is needed. Leave this terminal running.

```bash
file=Ministral-3-3B-Instruct-2512-Q4_K_M.gguf
repo=https://huggingface.co/unsloth/Ministral-3-3B-Instruct-2512-GGUF
rev=7564922f37fa5bbb62b87f09a55c12f1f91d7a6a
sha=fd46fc371ff0509bfa8657ac956b7de8534d7d9baaa4947975c0648c3aa397f4
curl -fL "$repo/resolve/$rev/$file" -o "$file" &&
  echo "$sha  $file" | sha256sum -c - &&
  llama-server --offline -m "$file" --alias ministral-3-3b-instruct-2512 \
    --host 127.0.0.1 --port 18766 --ctx-size 8192 --parallel 1 --no-ui --no-agent
```

## 3. Check the actual model response

Append this block to `prices.py`. In a second terminal, run `python3 prices.py` again from the same directory.

```python
from urllib.request import Request, urlopen

payload = {
    "model": "ministral-3-3b-instruct-2512",
    "messages": [
        {
            "role": "system",
            "content": (
                "Shorten this email to one sentence. Return only the sentence. "
                "Keep these phrases verbatim: " + " and ".join(terms)
            ),
        },
        {"role": "user", "content": source},
    ],
    "temperature": 0,
    "seed": 42,
    "max_tokens": 80,
}
request = Request(
    "http://127.0.0.1:18766/v1/chat/completions",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
with urlopen(request, timeout=120) as response:
    choice = json.load(response)["choices"][0]
if choice["finish_reason"] != "stop":
    raise RuntimeError("Incomplete edit")

edit = choice["message"]["content"].strip()
report = check(edit, terms)
print(edit)
print(report["status"], report["errors"], report["review"])
```

One run with llama.cpp b13664 produced these final two lines. Your wording and formatting may vary.

```text
The **studio plan costs $49** and the **team plan costs $79**.
clear [] []
```

The model added Markdown, but both protected phrases survived. A plain-text email would still need a formatting pass. Stop the server with Ctrl+C when finished.

## How to use the result

- If the check returns `blocked` (exit 1), keep the original and inspect `errors` for changed numbers or missing phrases.
- For `review` (exit 3), compare the claims side by side. Even a harmless sentence split can trigger a warning.
- A `clear` result (exit 0) means the configured checks found no blocking or review issues. Read the edit for new promises, omissions and changes in meaning.

Use locks when exact wording matters. They also flag valid paraphrases, and a sentence can contain both locked phrases while adding a false claim. If prices come from a catalog, prefer inserting them from that source after generation.
