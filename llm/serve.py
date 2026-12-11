#!/usr/bin/env python3
"""언어 모델 서버(vLLM)를 켜고 끈다. 실행은 serve.sh 가 한다 (표준 라이브러리만 쓴다).

    python3 serve.py start [모델] [--gpus 2,3] [--port 8000] [--wait 900]
    python3 serve.py status | stop | list

- 모델 목록과 실행 옵션은 models.json 에 있다. 모델을 안 주면 default 를 켠다.
- 서버는 이 컴퓨터 안(127.0.0.1)에서만 받고, 열쇠(API key)가 있어야 쓸 수 있다. 열쇠는 처음 켤 때 만들어
  ~/.config/labrunner/llm_api_key 에 둔다 (나만 읽을 수 있다. 같은 서버를 쓰는 다른 사람이 주소만 알고 쓰는 것을 막는다).
- GPU 는 비어 있는 것 가운데 번호가 큰 것부터 고른다 (다른 사람의 작업은 대개 0번부터 들어온다). --gpus 로 직접 정할 수 있다.
- 켜 둔 서버의 정보는 out/server.json, 로그는 out/serve_모델.log 에 남는다.
- 다른 서버의 GPU 로 돌리기: LABRUNNER_LLM_HOST=user@gpu-server 를 주면 그 서버에서 모델을 켜고, 이 서버의 같은 포트로
  SSH 터널을 낸다. 쓰는 쪽(planner.py)은 달라지지 않는다. 그 서버에 환경과 모델이 있어야 한다.
  그 서버에서도 127.0.0.1 로만 받으므로 바깥에는 열리지 않는다. stop 과 status 는 켤 때 적어 둔 서버를 따라간다.
"""
import argparse
import json
import os
import secrets
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
SLOT = os.environ.get("LABRUNNER_LLM_SLOT", "")            # 모델 둘을 함께 켜서 비교할 때: LABRUNNER_LLM_SLOT=b (포트 8001)
STATE = OUT / (f"server_{SLOT}.json" if SLOT else "server.json")
KEY_FILE = Path.home() / ".config" / "labrunner" / "llm_api_key"
REMOTE = os.environ.get("LABRUNNER_LLM_HOST", "")           # 다른 서버에서 돌릴 때: user@gpu-server
REMOTE_DIR = "~/axct/project/labrunner/llm"
HUB = Path.home() / ".cache" / "huggingface" / "hub"


def registry():
    """models.json 에, 실험용 설정을 따로 둔 models_*.json (예: models_r3.json)의 모델들을 더한 목록."""
    reg = json.loads((HERE / "models.json").read_text(encoding="utf-8"))
    for f in sorted(HERE.glob("models_*.json")):
        reg["models"].update(json.loads(f.read_text(encoding="utf-8")).get("models", {}))
    return reg


def api_key():
    if not KEY_FILE.exists():
        KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
        KEY_FILE.write_text("lr-" + secrets.token_urlsafe(24) + "\n")
        KEY_FILE.chmod(0o600)
    return KEY_FILE.read_text().strip()


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except (OSError, TypeError):
        return False


def read_state():
    try:
        st = json.loads(STATE.read_text())
        return st if alive(st.get("pid")) else None
    except (OSError, ValueError):
        return None


def gpus_now():
    """쓸 수 있는 GPU 의 목록: (번호, 쓰는 메모리 MiB, 전체 MiB, 고유 번호).
    오류 상태인 GPU 는 뺀다: nvidia-smi 가 온도 자리에 "[GPU requires reset]" 같은 글을 낸다."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total,uuid,temperature.gpu", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    rows = []
    for line in out.strip().splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) >= 5 and f[0].isdigit() and f[1].isdigit() and f[2].isdigit() and f[4].isdigit():
            rows.append((int(f[0]), int(f[1]), int(f[2]), f[3]))
    return rows


def http(url, key=None, timeout=3.0):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"} if key else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()


def healthy(port):
    try:
        return http(f"http://127.0.0.1:{port}/health")[0] == 200
    except (urllib.error.URLError, OSError):
        return False


def rsh(host, shared=True):
    """다른 서버로 가는 ssh 명령. 그 서버는 접속이 잦으면 끊으므로, 연결 하나를 열어 두고 같이 쓴다 (터널만 따로 연다)."""
    opts = ["-o", "ControlMaster=auto", "-o", f"ControlPath={Path.home()}/.ssh/lr-%C", "-o", "ControlPersist=600"] if shared \
        else ["-o", "ControlMaster=no", "-o", "ControlPath=none"]
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-p", os.environ.get("LABRUNNER_LLM_SSH_PORT", "22")] + opts + [host]


def remote_serve(host, words, timeout=None):
    """그 서버의 serve.py 를 부른다. 종료 코드를 준다 (출력은 그대로 보인다)."""
    env = f"LABRUNNER_LLM_SLOT={SLOT} " if SLOT else ""
    rc = 255
    for attempt in range(4):                              # 255 는 ssh 가 접속하지 못했다는 뜻이다 (그 서버가 연결을 끊음): 조금 있다가 다시 해 본다
        rc = subprocess.run(rsh(host) + [f"cd {REMOTE_DIR} && {env}python3 serve.py " + " ".join(words)], timeout=timeout).returncode
        if rc != 255:
            break
        print(f"  ..{host} 에 접속되지 않아 다시 해 봅니다 ({attempt + 1}/4)", flush=True)
        time.sleep(30)
    return rc


def remote_start(a, key, m):
    host = REMOTE
    port = a.port or registry().get("port", 8000) + (1 + "bcdefgh".index(SLOT) if SLOT in tuple("bcdefgh") else 0)
    # 이 폴더의 serve.py, models.json 과 열쇠를 그 서버에 넣는다 (양쪽이 같은 설정을 쓰게)
    files = ["serve.py"] + sorted(f.name for f in HERE.glob("models*.json"))
    tar = subprocess.Popen(["tar", "-C", str(HERE), "-cf", "-"] + files, stdout=subprocess.PIPE)
    r1 = subprocess.run(rsh(host) + [f"mkdir -p {REMOTE_DIR} && tar -xf - -C {REMOTE_DIR}"], stdin=tar.stdout)
    tar.wait()
    r2 = subprocess.run(rsh(host) + ["mkdir -p ~/.config/labrunner && umask 077 && cat > ~/.config/labrunner/llm_api_key"],
                        input=(api_key() + "\n").encode())
    if r1.returncode or r2.returncode:
        print(f"{host} 에 설정을 넣지 못했습니다.", file=sys.stderr)
        return 1
    words = ["start", key, "--port", str(port), "--wait", str(a.wait)] + (["--gpus", a.gpus] if a.gpus else [])
    if remote_serve(host, words) != 0:
        return 1
    tunnel = None
    for attempt in range(6):                              # 그 서버가 접속이 잦다고 연결을 끊을 때가 있다: 간격을 두고 다시 해 본다
        tunnel = subprocess.Popen(rsh(host, shared=False)[:-1] + ["-N", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15",
                                                                   "-L", f"127.0.0.1:{port}:127.0.0.1:{port}", host],
                                  stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        for _ in range(40):
            if healthy(port) or tunnel.poll() is not None:
                break
            time.sleep(0.5)
        if healthy(port):
            break
        tunnel.terminate()
        print(f"  ..터널이 열리지 않아 다시 해 봅니다 ({attempt + 1}/6)", flush=True)
        time.sleep(25)
    if not healthy(port):
        print(f"터널을 내지 못했습니다 (이 서버의 포트 {port}). 모델은 {host} 에서 켜져 있습니다: 다시 start 하면 터널만 냅니다.", file=sys.stderr)
        return 1
    OUT.mkdir(exist_ok=True)
    STATE.write_text(json.dumps({"pid": tunnel.pid, "model": key, "port": port, "gpus": "", "started": time.time(), "remote": host,
                                 "log": f"{host}:{REMOTE_DIR}/out/serve_{key}.log"}))
    print(f"{host} 에서 {m['title']} 가 돌고 있습니다. 이 서버의 주소는 http://127.0.0.1:{port}/v1 (SSH 터널). 끄기: bash llm/serve.sh stop")
    return 0


def cmd_list(_a):
    reg = registry()
    st = read_state()
    for k, m in reg["models"].items():
        mark = "*" if k == reg["default"] else " "
        on = "  ← 켜져 있음" if st and st["model"] == k else ""
        print(f" {mark} {k:16s} {m['title']}   (환경 {m['env']}, GPU {m['gpus']}개){on}")
    print("  * 는 기본 모델")


def cmd_status(_a):
    st = read_state()
    if not st:
        print("언어 모델 서버가 꺼져 있습니다.")
        return 1
    ok = healthy(st["port"])
    up = int(time.time() - st["started"])
    if st.get("remote"):
        print(f"모델 {st['model']}  ({st['remote']} 에서 돌고, 이 서버에는 터널 pid {st['pid']}, {up // 60}분 {up % 60}초 전에 켬)")
        print(f"이 서버의 주소 http://127.0.0.1:{st['port']}/v1   상태: " + ("준비됨" if ok else "응답 없음"))
        remote_serve(st["remote"], ["status"], timeout=60)
        return 0 if ok else 1
    print(f"모델 {st['model']}  (pid {st['pid']}, GPU {st['gpus']}, {up // 60}분 {up % 60}초 전에 켬)")
    print(f"주소 http://127.0.0.1:{st['port']}/v1   상태: " + ("준비됨" if ok else "아직 읽는 중이거나 응답 없음"))
    for i, used, total, uuid in gpus_now():
        if str(i) in st["gpus"].split(",") or uuid in st["gpus"].split(","):
            print(f"  GPU {i}: {used / 1024:.1f} / {total / 1024:.0f} GB 사용 중")
    print(f"로그 {st['log']}")
    return 0 if ok else 1


def cmd_stop(_a):
    st = read_state()
    if not st:
        print("언어 모델 서버가 꺼져 있습니다.")
        return 0
    if st.get("remote"):                                  # 그 서버의 모델을 끄고, 이 서버의 터널을 닫는다
        rc = remote_serve(st["remote"], ["stop"], timeout=120)
        try:
            os.kill(st["pid"], signal.SIGTERM)
        except OSError:
            pass
        STATE.write_text("{}")
        return rc
    for sig, wait in ((signal.SIGINT, 25), (signal.SIGTERM, 15), (signal.SIGKILL, 5)):
        try:
            os.killpg(st["pid"], sig)
        except OSError:
            break
        for _ in range(wait * 2):
            if not alive(st["pid"]):
                break
            time.sleep(0.5)
        if not alive(st["pid"]):
            break
    if alive(st["pid"]):
        print(f"끝나지 않았습니다 (pid {st['pid']}).", file=sys.stderr)
        return 1
    STATE.write_text("{}")
    print(f"껐습니다 ({st['model']}).")
    return 0


def cmd_start(a):
    reg = registry()
    key = a.model or reg["default"]
    if key not in reg["models"]:
        print(f"모르는 모델: {key}. 목록은 serve.sh list", file=sys.stderr)
        return 2
    st = read_state()
    if st:
        print(f"이미 켜져 있습니다: {st['model']} (pid {st['pid']}). 다른 모델로 바꾸려면 먼저 serve.sh stop")
        return 0 if st["model"] == key else 1
    m = reg["models"][key]
    if REMOTE:
        return remote_start(a, key, m)
    port = a.port or reg.get("port", 8000) + (1 + "bcdefgh".index(SLOT) if SLOT in tuple("bcdefgh") else 0)
    vllm = Path.home() / "miniconda3" / "envs" / m["env"] / "bin" / "vllm"
    if not vllm.exists():
        print(f"vLLM 을 찾지 못했습니다: {vllm}", file=sys.stderr)
        return 2
    repo_dir = HUB / ("models--" + m["repo"].replace("/", "--"))
    if m.get("snapshot"):
        path = str(repo_dir / "snapshots" / m["snapshot"])
        if not Path(path).is_dir():
            print(f"모델 폴더가 없습니다: {path}", file=sys.stderr)
            return 2
    else:
        path = m["repo"]
        if not repo_dir.is_dir():
            print(f"내려받은 모델이 없습니다: {repo_dir}", file=sys.stderr)
            return 2
    if a.gpus:
        pick = [g.strip() for g in a.gpus.split(",") if g.strip()]
    else:
        idle = [str(i) for i, used, _t, _u in gpus_now() if used < 1500]
        pick = sorted(idle, key=int)[-m["gpus"]:]
    if len(pick) < m["gpus"]:
        print(f"비어 있는 GPU 가 모자랍니다 (필요 {m['gpus']}개, 빈 것 {len(pick)}개). nvidia-smi 로 확인하고 --gpus 로 정하세요.", file=sys.stderr)
        return 1
    pick = pick[-m["gpus"]:] if not a.gpus else pick
    # GPU 는 번호가 아니라 고유 번호로 넘긴다: GPU 하나가 오류 상태가 되면 CUDA 가 나머지를 0번부터 다시 세어, nvidia-smi 의 번호와 어긋난다
    uuid = {str(i): u for i, _used, _t, u in gpus_now()}
    bad = [g for g in pick if not g.startswith("GPU-") and g not in uuid]
    if bad:
        print(f"GPU {','.join(bad)} 는 쓸 수 없는 상태입니다 (nvidia-smi 로 확인하세요. 쓸 수 있는 것: {', '.join(sorted(uuid)) or '없음'}).", file=sys.stderr)
        return 1
    visible = ",".join(uuid.get(g, g) for g in pick)
    OUT.mkdir(exist_ok=True)
    log = OUT / f"serve_{key}.log"
    cmd = [str(vllm), "serve", path, "--served-model-name", key, "--host", "127.0.0.1", "--port", str(port),
           "--gpu-memory-utilization", str(m.get("gpu_mem", 0.9)), "--tensor-parallel-size", str(len(pick))] + list(m.get("args", []))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=visible, VLLM_API_KEY=api_key(), HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               PATH=str(vllm.parent) + os.pathsep + os.environ.get("PATH", ""))
    for k in ("CONDA_PREFIX", "CONDA_DEFAULT_ENV", "PYTHONPATH"):
        env.pop(k, None)
    env.update({k: os.path.expandvars(str(v)) for k, v in m.get("env_vars", {}).items()})      # 모델마다 줄 환경 변수 (커널 설정 등. $HOME 같은 것은 풀어서 준다)
    with open(log, "w") as f:
        f.write("$ CUDA_VISIBLE_DEVICES=" + visible + "".join(f" {k}='{v}'" for k, v in m.get("env_vars", {}).items()) + " " + " ".join(cmd) + "\n")
        f.flush()
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, start_new_session=True, cwd=str(HERE))
    STATE.write_text(json.dumps({"pid": proc.pid, "model": key, "port": port, "gpus": ",".join(pick), "started": time.time(), "log": str(log)}))
    print(f"{m['title']} 를 켭니다 (GPU {','.join(pick)}, 주소 http://127.0.0.1:{port}/v1). 모델을 읽는 데 1~5분 걸립니다.")
    t0 = time.time()
    last = 0
    while time.time() - t0 < a.wait:
        if proc.poll() is not None:
            print(f"켜지지 않았습니다 (종료 코드 {proc.returncode}). 로그의 끝:", file=sys.stderr)
            print("".join(open(log, errors="replace").readlines()[-25:]), file=sys.stderr)
            STATE.write_text("{}")
            return 1
        if healthy(port):
            print(f"준비됐습니다 ({time.time() - t0:.0f}초). 끄기: bash llm/serve.sh stop")
            return 0
        if time.time() - last > 30:
            last = time.time()
            print(f"  ..읽는 중 ({time.time() - t0:.0f}초)", flush=True)
        time.sleep(2)
    print(f"{a.wait}초 안에 준비되지 않았습니다. 계속 읽는 중일 수 있습니다: serve.sh status, 로그 {log}", file=sys.stderr)
    return 1


def main():
    ap = argparse.ArgumentParser(description="언어 모델 서버(vLLM)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("model", nargs="?")
    s.add_argument("--gpus", default=os.environ.get("LABRUNNER_LLM_GPUS", ""))
    s.add_argument("--port", type=int, default=0)
    s.add_argument("--wait", type=int, default=900)
    for name in ("stop", "status", "list"):
        sub.add_parser(name)
    a = ap.parse_args()
    return {"start": cmd_start, "stop": cmd_stop, "status": cmd_status, "list": cmd_list}[a.cmd](a) or 0


if __name__ == "__main__":
    sys.exit(main())
