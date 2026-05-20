"""Add FALKOR_* + MONGO_* env vars to web/worker/agents in pac docker-compose.

Deterministic structured YAML mutation. Idempotent — re-runs are no-ops.
"""

import sys
from pathlib import Path

import yaml

COMPOSE = Path("/mnt/projects/dev/pac-student-platform/docker-compose.yml")
TARGETS = ["web", "worker", "agents"]
NEW_ENV = {
    "FALKOR_HOST": "falkordb",
    "FALKOR_PORT": "6379",
    "FALKOR_PASSWORD": "",
    "FALKOR_DB_PREFIX": "student_",
    "MONGO_URI": "mongodb://mongodb:27017",
    "MONGO_DB": "dio",
    "MONGO_STUDENTS_COLLECTION": "students",
}
NEW_DEPENDENCIES = {
    "falkordb": {"condition": "service_healthy"},
    "mongodb": {"condition": "service_healthy"},
}


def main() -> int:
    with COMPOSE.open() as f:
        data = yaml.safe_load(f)

    changed = False
    services = data.get("services") or {}
    for name in TARGETS:
        if name not in services:
            print(f"skip {name}: service not found", file=sys.stderr)
            continue
        svc = services[name]

        env = svc.get("environment")
        if env is None:
            svc["environment"] = {}
            env = svc["environment"]
            changed = True
        if isinstance(env, list):
            # Convert KEY=value list form into a dict.
            env_dict = {}
            for entry in env:
                if "=" in entry:
                    k, v = entry.split("=", 1)
                    env_dict[k] = v
            svc["environment"] = env_dict
            env = env_dict
            changed = True
        for k, v in NEW_ENV.items():
            if env.get(k) != v:
                env[k] = v
                changed = True

        deps = svc.get("depends_on")
        if isinstance(deps, list):
            # Promote list form to dict form so we can express condition.
            deps_dict = {dep: {"condition": "service_started"} for dep in deps}
            svc["depends_on"] = deps_dict
            deps = deps_dict
            changed = True
        if deps is None:
            svc["depends_on"] = {}
            deps = svc["depends_on"]
            changed = True
        for dep, cfg in NEW_DEPENDENCIES.items():
            if deps.get(dep) != cfg:
                deps[dep] = cfg
                changed = True

    if not changed:
        print("no changes needed (idempotent re-run)")
        return 0

    with COMPOSE.open("w") as f:
        yaml.safe_dump(data, f, sort_keys=False, default_flow_style=False)
    print(f"patched {COMPOSE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
