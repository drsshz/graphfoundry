"""Focused checks for the reproducible local observability assets."""

import json
from pathlib import Path


ROOT = Path(__file__).parents[2]


def test_grafana_dashboard_covers_phase07_signals() -> None:
    dashboard = json.loads((ROOT / "k8s" / "grafana-dashboard.json").read_text(encoding="utf-8"))
    titles = {panel["title"] for panel in dashboard["panels"]}
    assert {
        "GraphRAG /ask requests per second",
        "GraphRAG /ask p95 latency",
        "Ray node CPU utilization",
        "Ray node memory used",
        "Healthy Serve replicas",
    } <= titles
    assert all("password" not in json.dumps(panel).lower() for panel in dashboard["panels"])


def test_prometheus_discovers_ray_pods_without_fixed_cluster_name() -> None:
    config = (ROOT / "k8s" / "prometheus.yml").read_text(encoding="utf-8")
    assert "kubernetes_sd_configs:" in config
    assert "role: pod" in config
    assert "__meta_kubernetes_pod_label_ray_io_is_ray_node" in config
    assert 'replacement: "$1:8080"' in config
    assert "graphfoundry-j2gks" not in config


def test_rayservice_bounds_serve_and_worker_autoscaling() -> None:
    rayservice = (ROOT / "k8s" / "rayservice.yaml").read_text(encoding="utf-8")
    assert "num_replicas: auto" in rayservice
    assert "min_replicas: 1" in rayservice
    assert "max_replicas: 2" in rayservice
    assert "enableInTreeAutoscaling: true" in rayservice
    assert "minReplicas: 1" in rayservice
    assert "maxReplicas: 2" in rayservice
    assert "idleTimeoutSeconds: 60" in rayservice
