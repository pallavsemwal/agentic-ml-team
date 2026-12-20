"""Network policy: every host a sandbox may ever reach (ADR 0006).

Hosts are exact names, reached over HTTPS only. Jobs have no network unless they are given one
of these lists; the evaluator never is.
"""

PYPI = ("pypi.org", "files.pythonhosted.org")

# huggingface.co serves small files itself and redirects the rest to a download host. Hugging
# Face does not publish a list; these were found by downloading, plus their other regions. If
# downloads stop working, the run's logs name the blocked host.
HUGGING_FACE_HUB = (
    "huggingface.co",
    "us.aws.cdn.hf.co",
    "us.gcp.cdn.hf.co",
    "cas-server.xethub.hf.co",
    "transfer.xethub.hf.co",
    "cas-server.xethub-eu.hf.co",
    "transfer.xethub-eu.hf.co",
)

# For building a model package: installing its requirements.
PACKAGE_BUILD = PYPI

# For agent-written code.
AGENT_SANDBOX = PYPI + HUGGING_FACE_HUB
