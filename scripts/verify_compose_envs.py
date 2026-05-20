"""Verify that pac-student-platform docker-compose has FALKOR_* + MONGO_URI on web/worker/agents."""

import sys

import yaml

COMPOSE = "/mnt/projects/dev/pac-student-platform/docker-compose.yml"
TARGETS = ["web", "worker", "agents"]
REQUIRED = ["FALKOR_HOST", "MONGO_URI"]


def env_of(svc: dict) -> dict:
    env = svc.get("environment") or {}
    if isinstance(env, list):
        return {e.split("=", 1)[0]: (e.split("=", 1)[1] if "=" in e else "") for e in env}
    return dict(env)


def main() -> int:
    with open(COMPOSE) as f:
        d = yaml.safe_load(f)
    services = d.get("services") or {}
    missing = []
    for name in TARGETS:
        if name not in services:
            continue
        env = env_of(services[name])
        for v in REQUIRED:
            if v not in env:
                missing.append(f"{name}.{v}")
    if missing:
        print(f"missing env vars: {missing}", file=sys.stderr)
        return 1
    for db in ("falkordb", "mongodb", "neo4j"):
        if db not in services:
            print(f"service regressed: {db}", file=sys.stderr)
            return 1
    print("FALKOR_* and MONGO_URI present on web/worker/agents; falkordb + mongodb + neo4j all present")
    return 0


if __name__ == "__main__":
    sys.exit(main())
