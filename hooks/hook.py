"""Claude Code hooks for HypoTrek. Standard library only, and never a reason for a command to fail.

SessionStart: put this plugin's ``src`` on PYTHONPATH, so ``from hypotrek.recorder import Recorder``
works in any environment that has PyTorch, with nothing to install.

PreToolUse (Bash or PowerShell): the first time a session launches a PyTorch training script, hold the command
if nothing would explain the result: no recorder, or several runs without a plan (why.json) for what will tell
why they differ. Say what to add. The same command passes the second time. A note after the run would come
too late: by then the evidence is gone.

Set HYPOTREK_HOOK=off to switch the hold off.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import sys
import tempfile
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
MAX_FILES, MAX_BYTES = 40, 400_000
WRAPPERS = {
    "uv",
    "poetry",
    "pipenv",
    "conda",
    "nohup",
    "time",
    "env",
    "nice",
    "sudo",
    "timeout",
    "exec",
    "srun",
}
KEYWORDS = {"do", "then", "else", "{", "(", "!"}
OWN = re.compile(r"(-m|from|import)\s+hypotrek\b")  # not a folder that happens to have the name
SEVERAL = re.compile(r"\bfor\b|\bforeach\b|\bxargs\b|\bseeds?\b", re.I)
MAX_PLANS = 300
IMPORT = re.compile(r"^\s*(?:from\s+([.\w]+)\s+import\s+([\w, ]+)|import\s+([\w., ]+))", re.M)

HELD = """HypoTrek held this command once. None of it ran: if it also edited files, make those edits \
again first. {script} trains a PyTorch model, and as it stands the result could not be explained afterwards.

"""

COMPARISON = """If you are comparing versions, settings or methods: the next question will be why they differ, and \
running only the versions themselves can never answer it, however many seeds. The runs that can answer it are \
side runs, each making one of the changes alone. Planning them is part of the comparison, also when nobody asked for \
them. Divide the runs you have between the versions and the side runs, at least 3 seeds each. Write the \
plan now, as why.json in the project folder (skill hypotrek:explain-training, step 1):

    python -m hypotrek.why why.json          # checks the plan and counts the runs

If you are making one model better over many runs, no plan is needed yet. Search as you would anyway, give each change \
a setting of its own, and keep the last third of the runs to take the best version apart: "Improving a model" in the \
same skill. Then run this command again.

"""

RECORDER = """If it is a single run whose result matters, add the recorder (step 2 of the skill):

    from hypotrek.recorder import Recorder   # already importable in this session
    rec = Recorder("runs/<new-name>", goal={{"metric": "val_acc", "better": "higher", "target": 0.9, \
"baseline": 0.5}})
    rec.watch(model, optimizer)              # before the loop
    rec.log(step, train_loss=loss.item())    # in the loop; also val_loss and the goal's metric
    rec.finish()                             # prints the verdict

"""

AGAIN = """For a quick smoke test, or if the user does not want this, run the same command again and it will go \
through."""


def session_start() -> None:
    env_file = os.environ.get("CLAUDE_ENV_FILE")
    if not env_file:
        return
    paths = [str(SRC), *[p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]]
    value = os.pathsep.join(dict.fromkeys(paths))
    with open(env_file, "a", encoding="utf-8") as f:
        f.write(f"export PYTHONPATH={shlex.quote(value)}\n")


def scripts_in(command: str, cwd: Path) -> list[Path]:
    """The Python files that a shell command runs, as far as reading it can tell."""
    found = []
    for part in re.split(r"&&|\|\||[;\n|]", command):
        try:
            words = shlex.split(part, posix=os.name != "nt")
        except ValueError:
            words = part.split()
        words = [w.strip("\"'") for w in words]
        while words and words[0] in KEYWORDS:  # as in: for s in 0 1; do python train.py; done
            words = words[1:]
        if words[:1] == ["cd"] and len(words) > 1:
            cwd = cwd / Path(words[1]).expanduser()
            continue
        runner = next(
            (
                i
                for i, w in enumerate(words)
                if re.fullmatch(
                    r"(python[\d.]*|torchrun|accelerate|deepspeed)(\.exe)?", re.split(r"[/\\]", w)[-1]
                )
            ),
            None,
        )
        first = next((w for w in words if not re.match(r"\w+=", w)), "")
        if runner and words[runner] != first and first not in WRAPPERS:
            continue  # the words are an argument, as in echo "python train.py"
        if runner is None or "--help" in words or "-h" in words:
            continue
        rest = words[runner + 1 :]
        for i, w in enumerate(rest):
            if w == "-c":
                break
            if w == "-m" and i + 1 < len(rest) and not rest[i + 1].startswith("torch"):
                base = cwd / Path(*rest[i + 1].split("."))
                target = next(
                    (p for p in (base.with_suffix(".py"), base / "__main__.py") if p.is_file()), None
                )
            elif w.endswith(".py"):
                target = cwd / Path(w).expanduser()
            else:
                continue
            if target is not None and target.is_file():
                found.append(target.resolve())
            break
    return found


def source_of(script: Path, cwd: Path) -> str:
    """The script and the project files it imports: the loop often lives in another module."""
    text, queue, seen = [], [script], set()
    while queue and len(seen) < MAX_FILES:
        path = queue.pop(0)
        if path in seen:
            continue
        seen.add(path)
        try:
            if path.stat().st_size > MAX_BYTES:
                continue
            code = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        text.append(code)
        for origin, names, plain in IMPORT.findall(code):
            modules = [m.strip().split(" ")[0] for m in plain.split(",")] if plain else [origin]
            modules += [f"{origin}.{n.strip().split(' ')[0]}" for n in names.split(",")] if origin else []
            for m in modules:
                dots = len(m) - len(m.lstrip("."))
                roots = [path.parents[dots - 1]] if 0 < dots <= len(path.parents) else [script.parent, cwd]
                parts = [p for p in m.split(".") if p]
                for root in roots:
                    base = root.joinpath(*parts)
                    queue += [
                        p for p in (base.with_suffix(".py"), base / "__init__.py") if parts and p.is_file()
                    ]
    return "\n".join(text)


def trains(code: str) -> bool:
    return bool("torch" in code and re.search(r"\.backward\(", code) and re.search(r"\.step\(", code))


def has_plan(folders: set[Path]) -> bool:
    """Is there a plan for hypotrek.why beside the script or where the command runs?"""
    seen = 0
    for folder in folders:
        for path in [*folder.glob("*.json"), *folder.glob("*/*.json")]:
            seen += 1
            if seen > MAX_PLANS:
                return False
            try:
                text = path.read_text(encoding="utf-8", errors="ignore") if path.stat().st_size < 100_000 else ""
            except OSError:
                continue
            if '"reasons"' in text and '"question"' in text:
                return True
    return False


def advice(command: str, script: Path, launches: int, cwd: Path) -> str | None:
    """What this launch lacks, if anything."""
    code = source_of(script, cwd)
    if not trains(code) or has_plan({cwd, script.parent}):
        return None
    several = launches > 1 or bool(SEVERAL.search(command))
    if OWN.search(code):
        return COMPARISON if several else None
    return COMPARISON + RECORDER


def before_command(event: dict) -> dict | None:
    if os.environ.get("HYPOTREK_HOOK", "").lower() == "off":
        return None
    command = (event.get("tool_input") or {}).get("command") or ""
    if OWN.search(command):
        return None  # the command itself adds the recorder, or belongs to HypoTrek
    cwd = Path(event.get("cwd") or os.getcwd())
    scripts = scripts_in(command, cwd)
    for script in dict.fromkeys(scripts):
        missing = advice(command, script, len(scripts), cwd)
        if missing is None:
            continue
        key = hashlib.sha256(f"{event.get('session_id')}|{script}".encode()).hexdigest()[:24]
        mark = Path(tempfile.gettempdir()) / "hypotrek-hook" / key
        if mark.exists():
            continue
        mark.parent.mkdir(parents=True, exist_ok=True)
        mark.touch()
        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": (HELD + missing + AGAIN).format(script=script.name),
            }
        }
    return None


def main() -> None:
    event = json.load(sys.stdin)
    if event.get("hook_event_name") == "SessionStart":
        session_start()
    elif event.get("hook_event_name") == "PreToolUse":
        out = before_command(event)
        if out:
            print(json.dumps(out))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # a broken hook must never stand between the user and their command
        print(f"HypoTrek hook skipped: {type(e).__name__}: {e}", file=sys.stderr)
