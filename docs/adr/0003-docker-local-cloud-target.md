# 0003 Develop on local Docker, target the cloud

Status: accepted (Dec 18, 2026)

Development runs workers in Docker on the local machine. Production runs mainly in the cloud. The worker is behind one interface so the backend can change without touching agents.

Why: fast iteration now, cloud scale later.
Trade-off: the worker interface must stay backend-neutral from day one (no local paths baked into run state).
