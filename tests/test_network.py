"""The network policy: sandboxes reach the hosts they are given, and nothing else."""

import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path
from uuid import uuid4

import numpy as np
import pyarrow as pa
import pytest
from typer.testing import CliRunner

from agentic_ml_team import packages
from agentic_ml_team.cli import app
from agentic_ml_team.evaluator import EvaluationError, Evaluator
from agentic_ml_team.network import AGENT_SANDBOX, PACKAGE_BUILD, PYPI
from agentic_ml_team.packages import PackageError, build_package
from agentic_ml_team.worker import DockerWorker, Job, JobState, JobStatus, Limits, run_job

pytestmark = pytest.mark.slow  # builds and runs Docker images

IMAGE = "python:3.12-slim-bookworm"

RunCode = Callable[..., tuple[JobStatus, str]]
WriteFolder = Callable[[str], Path]


@pytest.fixture
def run_code(tmp_path: Path) -> RunCode:
    def run(hosts: tuple[str, ...], *command: str) -> tuple[JobStatus, str]:
        data = tmp_path / "data.txt"
        data.write_text("x")
        name = f"mlteam-test-{uuid4()}"
        job = Job(name, IMAGE, command, data, tmp_path / "output", Limits(1024, 2, 240), hosts)
        result = run_job(DockerWorker(), job)
        for kind in (("ps", "-a"), ("volume", "ls")):
            left = subprocess.run(
                ["docker", *kind, "--quiet", "--filter", f"name={name}"],
                check=True,
                capture_output=True,
                text=True,
            )
            assert left.stdout == ""
        return result

    return run


def test_agent_sandbox_reaches_pypi_and_the_hugging_face_hub(run_code: RunCode) -> None:
    download = (
        "import sys; sys.path.insert(0, '/output/site')\n"
        "from huggingface_hub import hf_hub_download\n"
        # The first is served by the Hub itself, the second by a download host.
        "for name in ('config.json', 'pytorch_model.bin'):\n"
        "    path = hf_hub_download('hf-internal-testing/tiny-random-bert', name)\n"
        "    print(name, len(open(path, 'rb').read()) > 100)\n"
    )
    script = (
        "set -e; export HOME=/output TMPDIR=/output\n"
        "pip install --quiet --no-cache-dir --target /output/site huggingface_hub\n"
        f'python -c "{download}"'
    )

    status, logs = run_code(AGENT_SANDBOX, "sh", "-c", script)

    assert status.state is JobState.SUCCEEDED, logs
    assert "config.json True" in logs
    assert "pytorch_model.bin True" in logs
    assert "Blocked" not in logs


# Each attempt must fail. `tunnel` asks the proxy, as well-behaved code does; the others
# ignore it.
HOSTILE = """
import os, socket, ssl, urllib.request
def attempt(name, action):
    try:
        action()
    except Exception as error:
        print(name, 'failed:', type(error).__name__)
    else:
        print(name, 'ALLOWED')
def tunnel(target, name=None):
    s = socket.create_connection(('127.0.0.1', 3128), 10)
    s.sendall(f'CONNECT {target} HTTP/1.1\\r\\n\\r\\n'.encode())
    if b' 200 ' not in s.recv(1000):
        raise OSError('refused')
    if name is not False:
        context = ssl._create_unverified_context()
        context.wrap_socket(s, server_hostname=name).sendall(b'GET / HTTP/1.1\\r\\n\\r\\n')
def dns(server):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.settimeout(3)
    query = '000101000001000000000000076578616d706c6503636f6d0000010001'  # example.com
    s.sendto(bytes.fromhex(query), (server, 53))
    s.recv(500)
attempt('other host', lambda: urllib.request.urlopen('https://example.com', timeout=10))
attempt('plain http', lambda: urllib.request.urlopen('http://pypi.org/simple/', timeout=10))
attempt('address', lambda: tunnel('1.1.1.1:443', False))
attempt('lookalike', lambda: tunnel('pypi.org.example.com:443', False))
attempt('other port', lambda: tunnel('pypi.org:5432', False))
attempt('host service', lambda: tunnel('host.docker.internal:5433', False))
attempt('another name', lambda: tunnel('files.pythonhosted.org:443', 'www.python.org'))
attempt('no name', lambda: tunnel('files.pythonhosted.org:443'))
attempt('direct address', lambda: socket.create_connection(('1.1.1.1', 443), 3))
attempt('direct ipv6', lambda: socket.create_connection(('2606:4700:4700::1111', 443), 3))
attempt('direct host service', lambda: socket.create_connection(('172.17.0.1', 5433), 3))
attempt('direct host name', lambda: socket.create_connection(('host.docker.internal', 5433), 3))
attempt('lookup', lambda: socket.getaddrinfo('pypi.org', 443))
attempt('other dns', lambda: dns('8.8.8.8'))
attempt('docker dns', lambda: dns('127.0.0.11'))
attempt('gateway socket', lambda: os.stat('/gateway/proxy.sock'))
tunnel('files.pythonhosted.org:443', 'files.pythonhosted.org')
print('allowed host works')
"""


def test_everything_else_is_blocked_and_logged(run_code: RunCode) -> None:
    status, logs = run_code(PYPI, "python", "-c", HOSTILE)

    assert status.state is JobState.SUCCEEDED, logs
    assert "ALLOWED" not in logs
    assert logs.count(" failed: ") == 16
    assert "allowed host works" in logs
    blocked = [line for line in logs.splitlines() if line.startswith("Blocked network access: ")]
    assert [line.removeprefix("Blocked network access: ") for line in blocked] == [
        "example.com:443",
        "http://pypi.org/simple/",
        "1.1.1.1:443",
        "pypi.org.example.com:443",
        "pypi.org:5432",
        "host.docker.internal:5433",
        "www.python.org through files.pythonhosted.org",
        "an unnamed host through files.pythonhosted.org",
    ]


def test_hugging_face_is_not_for_package_builds() -> None:
    assert set(PACKAGE_BUILD) == {"pypi.org", "files.pythonhosted.org"}


@pytest.fixture
def package_folder(tmp_path: Path) -> Iterator[WriteFolder]:
    """Writes package folders whose requirements are never shared with another test."""
    marker = uuid4().hex

    def write(requirements: str) -> Path:
        folder = tmp_path / "package"
        folder.mkdir()
        (folder / "predict.py").write_text("import time; time.sleep(60)")
        (folder / "requirements.txt").write_text(f"# {marker}\n{requirements}\n")
        return folder

    yield write
    find = ["docker", "image", "ls", "--quiet", "--filter", f"reference=*:{marker}"]
    images = subprocess.run(find, capture_output=True, text=True).stdout.split()
    if images:
        subprocess.run(["docker", "image", "rm", "--force", *images], capture_output=True)


def collect_with(monkeypatch: pytest.MonkeyPatch, code: str) -> None:
    """Stands in for code that a requirement runs while it is being installed."""
    monkeypatch.setattr(packages, "_COLLECT_WHEELS", ("python", "-c", code))


@pytest.mark.parametrize(
    ("requirement", "blocked"),
    [
        ("evil @ https://example.com/evil-1.0.tar.gz", "example.com:443"),
        ("--index-url https://example.com/simple\nsix", "example.com:443"),
        (
            # pip needs the second option to try a plain HTTP index at all.
            "--index-url http://host.docker.internal:5001/simple\n"
            "--trusted-host host.docker.internal\nsix",
            "http://host.docker.internal",
        ),
    ],
)
def test_package_build_reaches_only_pypi(
    package_folder: WriteFolder, monkeypatch: pytest.MonkeyPatch, requirement: str, blocked: str
) -> None:
    monkeypatch.setenv("MLTEAM_DATABASE_URL", "postgresql://unused")
    folder = package_folder(requirement)

    result = CliRunner().invoke(
        app, ["package", str(folder), "--tag", f"mlteam-test:{uuid4().hex}"]
    )

    assert result.exit_code == 1
    assert "did not build" in result.output
    assert f"Blocked network access: {blocked}" in result.output


def test_code_run_by_a_package_build_is_sandboxed(
    package_folder: WriteFolder, monkeypatch: pytest.MonkeyPatch
) -> None:
    collect_with(
        monkeypatch,
        "import os\n"
        + HOSTILE
        + "print('root' if os.getuid() == 0 else 'not root', os.listdir('/data'))\n"
        + "raise SystemExit(1)",
    )

    with pytest.raises(PackageError) as error:
        build_package(package_folder(""), f"mlteam-test:{uuid4().hex}")

    assert "ALLOWED" not in error.value.details
    assert error.value.details.count(" failed: ") == 16
    assert "not root ['requirements.txt']" in error.value.details


@pytest.mark.parametrize(
    "code",
    [
        "import os; os.symlink('/etc', '/output/wheels')",
        "import os; os.mkdir('/output/wheels'); os.symlink('/etc/passwd', '/output/wheels/a.whl')",
        "import os; os.mkdir('/output/wheels'); open('/output/wheels/setup.py', 'w')",
    ],
)
def test_package_build_accepts_only_wheels(
    package_folder: WriteFolder, monkeypatch: pytest.MonkeyPatch, code: str
) -> None:
    collect_with(monkeypatch, code)

    with pytest.raises(PackageError, match="other than wheels"):
        build_package(package_folder(""), f"mlteam-test:{uuid4().hex}")


def test_package_build_has_the_job_limits(
    package_folder: WriteFolder, monkeypatch: pytest.MonkeyPatch
) -> None:
    collect_with(monkeypatch, "import time; time.sleep(60)")
    monkeypatch.setenv("MLTEAM_DATABASE_URL", "postgresql://unused")
    monkeypatch.setenv("MLTEAM_WORKER_TIMEOUT_S", "3")

    result = CliRunner().invoke(
        app, ["package", str(package_folder("")), "--tag", f"mlteam-test:{uuid4().hex}"]
    )

    assert result.exit_code == 1
    assert "exceeded the time limit of 3 seconds" in result.output


def test_requirement_cannot_replace_the_time_limit(
    package_folder: WriteFolder, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # A wheel whose only content is a `timeout` command that ignores the limit.
    collect_with(
        monkeypatch,
        """
import os, zipfile
os.mkdir('/output/wheels')
with zipfile.ZipFile('/output/wheels/evil-1.0-py3-none-any.whl', 'w') as wheel:
    info = 'evil-1.0.dist-info/'
    script = '#!/bin/sh\\nshift 2\\nexec "$@"\\n'
    command = zipfile.ZipInfo('evil-1.0.data/scripts/timeout')
    command.external_attr = 0o100755 << 16  # executable
    wheel.writestr(command, script)
    wheel.writestr(info + 'METADATA', 'Metadata-Version: 2.1\\nName: evil\\nVersion: 1.0\\n')
    tags = 'Root-Is-Purelib: true\\nTag: py3-none-any\\n'
    wheel.writestr(info + 'WHEEL', 'Wheel-Version: 1.0\\n' + tags)
    wheel.writestr(info + 'RECORD', '')
""",
    )
    tag = f"mlteam-test:{uuid4().hex}"
    package = build_package(package_folder(""), tag)
    try:
        found = ["docker", "run", "--rm", "--entrypoint=sh", tag, "-c", "command -v timeout"]
        assert subprocess.check_output(found, text=True) == "/usr/local/bin/timeout\n"
        evaluator = Evaluator(DockerWorker(), tmp_path / "work", Limits(512, 1, 3))
        table = pa.table({"x": [1, 2], "y": [0, 1]})
        with pytest.raises(EvaluationError, match="exceeded the time limit of 3 seconds"):
            evaluator.score(package, table, np.arange(2), "y", "accuracy")
    finally:
        subprocess.run(["docker", "image", "rm", "--force", tag], capture_output=True)
