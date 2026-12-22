# GraphFoundry

A CPU-first, local GraphRAG platform for exploring research papers. Ray processes OpenAlex records and serves SmolLM2 answers grounded in a Neo4j citation graph.

## Architecture

GraphRAG combines graph retrieval with language generation. GraphFoundry builds the graph during indexing, then uses it to answer requests during retrieval and generation.

### Indexing phase

```mermaid
flowchart TD
    OA["OpenAlex works"] --> J["JSONL snapshots"]
    J --> S["SeaweedFS"]
    S --> R["Ray Data extraction"]
    R --> D["Partition and deduplicate"]
    D --> P["Add missing citation placeholders"]
    P --> C["Curated Parquet and manifest in SeaweedFS"]
    C --> I["Graph importer"]
    I --> N["Neo4j nodes and relationships"]
```

Ray workers transform records into nodes and edges. The importer reads the curated artifacts and writes them to Neo4j. Indexing runs ahead of requests, so the API does not rebuild the graph for each question.

### Retrieval and generation phase

```mermaid
sequenceDiagram
    participant U as Client
    participant K as Kubernetes Serve Service
    participant P as Ray Serve HTTP proxy / router
    participant A as Selected Serve actor (FastAPI)
    participant N as Neo4j Service and database
    participant M as Local SmolLM2 (same actor)
    U->>K: POST /ask (paper ID, question, token limit)
    K->>P: Forward to a healthy Serve proxy (port 8000)
    P->>A: Route to an available replica
    Note over P,A: At most one ongoing request per replica
    A->>A: Validate input and run service in a local thread
    A->>N: Check seed paper and query shared references (Bolt)
    N-->>A: Top three candidate papers and evidence
    A->>M: Build grounded prompt and generate on CPU
    M-->>A: Decode new tokens
    A-->>P: Answer, evidence, and model metadata
    P-->>K: HTTP response
    K-->>U: Return response
```

The diagram is the Kubernetes serving path; Compose instead maps a local host port to the Ray head's Serve endpoint. The router selects a healthy replica and the entire graph retrieval and generation operation executes in that actor. SmolLM2 is a Python object inside the actor, not a separate inference service. The Serve controller manages the deployment but is not on the per-request data path.

Neo4j follows citation edges from the seed paper to shared references and back to candidate papers. Ray Serve passes the top results to SmolLM2. The response includes the answer and evidence for inspection. The model does not execute Cypher itself.

| Component | Purpose |
| --- | --- |
| OpenAlex | Research works, authors, institutions and references. |
| SeaweedFS | Persistent S3-compatible JSONL, Parquet and manifests. The importer reads from it; `/ask` does not. |
| Ray Core / Data | Schedules tasks and processes dataset partitions across workers. |
| Neo4j | Stores entities and relationships. Cypher ranks papers by shared references. |
| Ray Serve | Runs the FastAPI endpoints and model replicas. |
| SmolLM2 | Generates a short answer from the question and retrieved evidence. |
| KubeRay | Manages Ray clusters and worker pods on Kubernetes. |
| Prometheus / Grafana | Collect Ray metrics and display request rate, latency, CPU, memory and replicas. |

Compose and Kubernetes are separate deployments. Their Neo4j databases do not share data automatically. The local setup assumes a trusted operator. Keep services private and do not expose them to the internet.

## Follow the data

### 1. Capture and store

[openalex.py](src/graphfoundry/datasets/openalex.py) fetches bounded OpenAlex snapshots and records their paths, counts and hashes in a manifest. A manifest is a receipt for the saved data. Replaying a snapshot lets us check the same input even if OpenAlex changes.

A Work can contain a list of referenced Work IDs. For example, a paper with ID `W123` may cite `W456` and `W789`. Those IDs become graph endpoints.

### 2. Extract and deduplicate

[preprocessing.py](src/graphfoundry/datasets/preprocessing.py) reads the saved JSONL and turns each Work into nodes and relationships. Its extraction path uses Ray Data:

```python
raw = ray.data.read_text(paths, filesystem=filesystem, include_paths=True)
records = raw.map_batches(
    extract_batches, batch_size=INPUT_BATCH_SIZE, batch_format="pyarrow"
)
records.write_parquet(staging_path, filesystem=filesystem, partition_cols=["record_type"])
```

Ray schedules the batches. PyArrow handles the columnar data and Parquet output. Polars handles the partition-level deduplication. The extractor yields records incrementally to avoid building a full list for each Work.

Each record has a stable key, such as `node:Paper:https://openalex.org/W123`. The partition is derived from that key:

```python
digest = hashlib.sha256(record_key.encode("utf-8")).digest()
return int.from_bytes(digest[:8], "big") % partition_count
```

The same key goes to the same partition. Deduplicating each partition can then remove duplicates across the dataset. Deduplicating each incoming batch alone would miss duplicates in other batches.

### 3. Preserve missing citation targets

A captured paper may cite a Work whose metadata was not captured. [citation_stubs.py](src/graphfoundry/datasets/citation_stubs.py) creates one placeholder per missing citation target, preserving the ID and provenance. A placeholder has `is_placeholder=true` and `metadata_available=false`. It has no invented title or outgoing citations.

The recorded citation-complete OpenAlex snapshot contains 10,000 captured Works (103,388 source nodes in total) and 198,219 reference-only Paper placeholders, for 301,607 total nodes and 547,319 relationships, including 356,616 citations. The expected counts and citation-endpoint checks are defined in the [graph-record analysis notebook](notebooks/02_graph_records_eda.ipynb) and [Neo4j integration test](tests/integration/test_neo4j_graph.py).

### 4. Import into Neo4j

[ingestion.py](src/graphfoundry/graph/ingestion.py) reads the manifest's `source_nodes`, `placeholder_nodes` and `relationships` paths. It loads nodes first, then relationships in bounded batches.

```cypher
CREATE CONSTRAINT graphfoundry_entity_id IF NOT EXISTS
FOR (n:Entity) REQUIRE n.id IS UNIQUE
```

The node import uses `UNWIND $rows AS row` and `MERGE (n:Entity {id: row.id})`. The constraint protects stable IDs. Repeating the import merges matching nodes and relationships rather than creating another copy.

## Follow one /ask request

### 1. Validate the request

[app.py](src/graphfoundry/serve/app.py) defines the FastAPI request and response models. A request contains a `paper_id`, a `question` and an optional `max_new_tokens`. Pydantic checks lengths and token bounds. Invalid input returns 422.

### 2. Check the paper and retrieve evidence

The request model in `app.py` bounds the question and output. For example, the token field is

```python
max_new_tokens: int = Field(default=96, ge=1, le=MAX_GENERATION_TOKENS)
```

The hard maximum is 128 new tokens. A valid example is `{"paper_id":"demo-id","question":"Which paper shares references?","max_new_tokens":16}`. The ID must exist in the graph.

The route calls the service off the async event loop:

```python
response = await asyncio.to_thread(self.service.ask, request)
```

Neo4j and PyTorch operations are synchronous. Moving them to a thread keeps the event loop responsive while they run.

`GraphRAGService.ask()` checks that the paper exists, calls `recommend_shared_reference_papers()`, builds a prompt and calls the generator. An unknown paper returns 404.

[retrieval.py](src/graphfoundry/graph/retrieval.py) runs the parameterized query defined in [ingestion.py](src/graphfoundry/graph/ingestion.py):

```cypher
MATCH (seed:Paper {id: $paper_id})-[:CITES]->(shared:Paper)<-[:CITES]-(candidate:Paper)
WHERE candidate.id <> seed.id
  AND candidate.title IS NOT NULL
  AND trim(candidate.title) <> ''
  AND coalesce(candidate.is_placeholder, false) = false
WITH candidate, collect(DISTINCT shared.id) AS shared_reference_ids
RETURN candidate.id AS paper_id, candidate.title AS title,
       size(shared_reference_ids) AS shared_references, shared_reference_ids
ORDER BY shared_references DESC, paper_id ASC
LIMIT $limit
```

If the seed cites R1 and R2, a candidate citing both scores 2. A candidate citing only R1 scores 1. The query returns up to three titled papers, excluding the seed and placeholders. The input is passed as a parameter.

### 3. Generate and return

The service's core sequence is visible in `GraphRAGService.ask()`:

```python
if not paper_exists(self.retriever, request.paper_id):
    raise KeyError(request.paper_id)

rows = recommend_shared_reference_papers(self.retriever, request.paper_id)
answer = self.generator.generate(
    build_grounded_prompt(request.question, rows),
    request.max_new_tokens,
)
```

The service puts the question and retrieved evidence into a prompt. Graph text is marked as untrusted data. SmolLM2 tokenizes the prompt, generates within the token limit and decodes the new tokens. The response includes both the generated answer and the structured evidence so they can be inspected separately.

The model is pretrained and pinned in the image. The generator tokenizes the prompt, runs `model.generate()` under `torch.inference_mode()` and decodes the new tokens. It uses `do_sample=False`. No model training happens during `/ask`. Generated answers can still be wrong.

The evidence delimiters help separate graph data from instructions. They do not guarantee protection against prompt injection. A database or inference failure returns 503.

### 4. Trace the request

[logging.py](src/graphfoundry/observability/logging.py) configures Loguru. The request event in `app.py` records the request ID, replica ID, Ray node ID, duration and success flag. It excludes prompts, answers and credentials. Use the request ID to match a client call to its log event.

```bash
docker compose logs --tail=100 ray-serve
```

## Understand the runtime

### Current compute infrastructure (local Kubernetes)

The [kind cluster configuration](k8s/kind-cluster.yaml) defines one control-plane node and one Kubernetes worker node. These are local kind nodes backed by the same Docker VM in this demo, not independent physical machines. The [RayService manifest](k8s/rayservice.yaml) defines one Ray head pod and an autoscaling group of one to two Ray worker pods. The following is the logical topology at the configured two-replica maximum, with representative placement on the Kubernetes worker node (actual placement is determined by the Kubernetes scheduler).

```mermaid
flowchart TB
    C["Client"] --> S["Kubernetes Serve Service :8000"]
    subgraph HOST["Local machine / Docker VM"]
        direction TB
        subgraph CP["kind control-plane node"]
            KAPI["Kubernetes API and scheduler"]
        end
        subgraph KN["kind worker node"]
            direction TB
            CACHE["Node-local container image layers"]
            subgraph HP["Ray head pod"]
                direction TB
                H["ray-head container: GCS, Raylet, Serve controller, HTTP proxy"]
                HS["ray-readiness sidecar"]
                AS["Ray autoscaler sidecar"]
            end
            subgraph W1["Ray worker pod 1"]
                direction TB
                subgraph WC1["ray-worker container"]
                    RL1["Raylet"]
                    A1["Serve actor process: FastAPI + GraphRAGService + SmolLM2 in RAM"]
                    RL1 -. "manages process" .-> A1
                end
                RD1["ray-readiness sidecar"]
            end
            subgraph W2["Ray worker pod 2 (created on scale-up)"]
                direction TB
                subgraph WC2["ray-worker container"]
                    RL2["Raylet"]
                    A2["Serve actor process: FastAPI + GraphRAGService + SmolLM2 in RAM"]
                    RL2 -. "manages process" .-> A2
                end
                RD2["ray-readiness sidecar"]
            end
            NS["Neo4j Service :7687"] --> DB["Neo4j pod and persistent volume"]
            OBS["Prometheus and Grafana"]
            CACHE -. "shared image layers" .-> WC1
            CACHE -. "shared image layers" .-> WC2
            H -. "cluster coordination" .-> RL1
            H -. "cluster coordination" .-> RL2
            A1 --> NS
            A2 --> NS
        end
        KAPI -. "schedules pods" .-> HP
        KAPI -. "schedules pods" .-> W1
        KAPI -. "schedules pods" .-> W2
    end
    S --> H
    H -->|"route request"| A1
    H -->|"route request"| A2
    OBS -. "scrape metrics" .-> H
```

For readability, the diagram shows the head proxy as the ingress example; Ray Serve can run proxies on eligible Ray nodes. The CPU inference actors run on Ray workers because the head advertises zero logical CPUs. The readiness sidecar probes local Raylet health and is not an inference container. KubeRay's operator manages the RayService and RayCluster custom resources; pod placement is handled by the Kubernetes scheduler.

| Compute unit | Configured role and capacity |
| --- | --- |
| kind control-plane node | Kubernetes control-plane services; not a model replica. |
| kind worker node | Hosts workload pods; its available CPU and memory bound pod placement. |
| Ray head pod | Cluster coordination and Serve control plane; head container advertises 0 logical CPUs, has a 2 GiB memory limit and a 256 MiB Ray object store. |
| Ray worker pod | One `ray-worker` container plus a `ray-readiness` sidecar; scales from 1 to 2 pods. |
| Ray worker container | Requests and limits of 2 CPU and 3.5 GiB memory; advertises 2 logical CPUs, 3 GiB Ray logical memory and a 256 MiB object store. |
| Serve replica / actor | Reserves 1 logical CPU, uses 2 configured PyTorch threads and loads one complete SmolLM2 model. Maximum one replica per Ray node (worker pod). |

A Kubernetes node is not a Ray node: in this deployment a Ray node is the Ray runtime in a head or worker pod. Similarly, a Serve replica is a Python actor process inside an existing worker container, not a separate Kubernetes pod or container. Ray logical CPU reservations are scheduling constraints, not CPU-core pinning; Kubernetes container requests and limits provide infrastructure resource accounting and enforcement.

### Model placement and lifecycle

```mermaid
flowchart TB
    HF["Hugging Face: pinned SmolLM2-360M-Instruct revision"] -->|"snapshot_download during build"| B["Docker builder stage: model files"]
    B -->|"COPY --from=builder"| I["Runtime image: /opt/models/smollm2-360m-instruct"]
    I -->|"kind load docker-image"| D["Node-local image layers on disk"]
    D -. "read-only image filesystem view" .-> C1["Worker container 1"]
    D -. "read-only image filesystem view" .-> C2["Worker container 2"]
    C1 -->|"from_pretrained at actor startup"| M1["Replica 1: complete model in RAM"]
    C2 -->|"from_pretrained at actor startup"| M2["Replica 2: complete model in RAM"]
```

The [Dockerfile](Dockerfile) packages the weights and tokenizer in the runtime image. Containers on a node can reuse its image layers; no shared model volume is mounted. Each actor independently loads model parameters into RAM. `GraphRAGDeployment.__init__()` creates the Neo4j driver and `TransformersTextGenerator` once per replica. They remain available for subsequent requests, including idle periods when the replica is warm. The current backend is CPU PyTorch/Hugging Face Transformers, not vLLM, a model sidecar, GPU inference, or tensor/model parallelism.

### Request distribution, concurrency and backpressure

```mermaid
flowchart LR
    R["Concurrent HTTP requests"] --> P["Serve proxy / request router"]
    P --> Q["Bounded caller queue: max 8 waiting"]
    Q -->|"at most 1 ongoing"| A1["Warm actor 1: retrieval + generation"]
    Q -->|"at most 1 ongoing"| A2["Warm actor 2: retrieval + generation"]
    A1 --> O["HTTP responses"]
    A2 --> O
    Q -->|"queue full"| E["Reject extra requests (HTTP 503)"]
```

This is an illustrative view of two available replicas and one caller/router queue. The request queue is bounded per caller, not one global queue across the whole cluster. Each replica handles its own complete inference request; different replicas can process different requests concurrently. This is horizontal replica-level parallelism, not batching tokens or splitting model weights across workers. The synchronous Neo4j and PyTorch operations run through `asyncio.to_thread()` inside the assigned actor; this keeps the local event loop responsive without moving work to another Ray node. The current deployment does not implement continuous batching.

### How autoscaling works

```mermaid
flowchart TD
    U["Incoming requests and queued demand"] --> SC["Ray Serve autoscaler"]
    SC --> RA["Desired Serve replicas: 1 to 2"]
    RA --> RS["Ray actor scheduler"]
    RS --> F{"Fits on an eligible Ray node?"}
    F -->|"yes"| ACT["Start Serve actor and load model"]
    F -->|"no: resources or placement constraint"| AS["Ray autoscaler"]
    AS --> RC["Update RayCluster desired workers: 1 to 2"]
    RC --> KR["KubeRay operator reconciles worker pods"]
    KR --> KS["Kubernetes scheduler"]
    KS --> CAP{"An existing Kubernetes node can fit pod?"}
    CAP -->|"yes"| W["Start Ray worker pod and join cluster"]
    W --> RS
    CAP -. "no: pod remains Pending" .-> NA["Optional infrastructure node autoscaler"]
    NA -. "not installed in local kind" .-> NN["Provision additional compatible Kubernetes node"]
    NN -. "new capacity" .-> KS
    ACT --> READY["Healthy replica routes requests"]
```

There are three separate scaling decisions:

| Layer | Trigger / controller | What changes | GraphFoundry status |
| --- | --- | --- | --- |
| Application | Request demand / Ray Serve autoscaler | Serve actor replicas, 1–2 | Implemented and observed. |
| Ray compute | Unfulfilled Ray scheduling demand / Ray autoscaler and KubeRay operator | Ray worker pods, 1–2 | Implemented and observed. |
| Infrastructure | Unschedulable Kubernetes pods / optional cluster node autoscaler | Kubernetes nodes | Not installed or verified in local kind. |

The manifest targets one ongoing request per replica, sets `max_ongoing_requests: 1`, `max_queued_requests: 8`, `upscale_delay_s: 0`, `downscale_delay_s: 60`, and `max_replicas_per_node: 1`. Once demand warrants a second actor, the one-replica-per-Ray-node placement limit requires a second Ray worker pod. The autoscaler adjusts the RayCluster's desired worker count; KubeRay reconciles it, and Kubernetes places the new pod on available capacity. Both model actors can therefore execute in two pods on the same Kubernetes worker node; this is not physical multi-node inference. The head doesn't host the actors.

Scale-up is not instantaneous: metric reporting, scheduling, image availability, Ray worker readiness and model initialization all contribute to the delay. On scale-down, sustained low request demand can remove a model actor; an idle Ray worker can then be removed after the configured 60-second idle timeout. These are separate timers, and both layers retain a minimum of one. Keep enough CPU and memory headroom for the second model instance and transient startup costs.

Inspect the actual infrastructure and placement:

```bash
kubectl get nodes
kubectl -n graphfoundry get rayservice,raycluster,pods -o wide
kubectl -n graphfoundry exec \
  "$(kubectl -n graphfoundry get pod -l app.kubernetes.io/name=graphfoundry-ray-head -o jsonpath='{.items[0].metadata.name}')" \
  -c ray-head -- ray status
```

The existing [scaling evidence](#scaling-evidence) records replica and worker scale-up/down, but does not establish balanced parallel inference: all six benchmark requests completed on the original replica before the second became ready. GPU inference, vLLM integration and Kubernetes node autoscaling are possible extensions, not capabilities verified by this demo.

[settings.py](src/graphfoundry/config/settings.py) loads typed configuration from environment variables and `.env`. For example, `GF_NEO4J__URI` maps to `settings.neo4j.uri`. Secrets are represented with `SecretStr`.

[core.py](src/graphfoundry/backends/ray/core.py) wraps Ray tasks, object references, actors and placement groups. A task returns an object reference, and `ray.get()` waits for its result. An actor can retain state between calls. The small counter and probe in this adapter demonstrate those primitives.

For example, the adapter submits work with

```python
reference = _execute_probe.options(**options).remote(request)
```

The `@ray.remote` probe runs on a scheduled worker. `RayCoreRuntime.get()` calls `ray.get()` to retrieve the result. Resource options and optional placement constraints influence where the task runs.

[compose.yaml](compose.yaml) starts a Ray head and workers in separate containers. The head advertises zero logical CPUs for tasks. Each default worker advertises two. These containers can run on one host.

[k8s/rayservice.yaml](k8s/rayservice.yaml) runs the same serving workload under KubeRay. The configuration bounds Serve replicas and Ray workers independently.

[Prometheus](k8s/prometheus.yml) scrapes Ray metrics every 15 seconds. [Grafana's dashboard](k8s/grafana-dashboard.json) displays request rate, p95 latency, CPU, memory, healthy replicas and Ray nodes. p95 is the latency at or below which roughly 95% of requests fall. A small sample is not a load benchmark.

## Requirements

Docker with Compose, a Linux container runtime and internet access for the first build. ARM64 was tested. AMD64 runtime remains unverified. No GPU is needed.

Allow at least 8 GiB for the small Compose profile. The two-worker Kubernetes experiment used a roughly 23.5 GiB Docker VM. For Kubernetes, also install `kubectl`, `kind` and Helm. Check host memory before scaling.

This setup is for a trusted local machine. Keep endpoints on loopback or private networks. Ray authentication is disabled and the local S3 endpoint allows anonymous access.

## Start with Compose

From the repository root

```bash
cp -n .env.example .env
```

Set `GF_NEO4J__PASSWORD` in `.env` to a strong local password. Keep `.env` out of Git.

```bash
export GF_RAY_SERVE_PORT=18001
docker compose up -d --build --wait
scripts/init_object_storage.sh
docker compose ps
```

The first build downloads dependencies and the pinned model. The Ray dashboard is at http://127.0.0.1:8265.

## Load the citation-complete OpenAlex snapshot into Neo4j

The citation-complete OpenAlex snapshot preserves all captured graph records and adds one reference-only Paper placeholder per missing citation target. Its Parquet files and manifest are expected in SeaweedFS; they are not bundled with the repository. The [read-only notebook export script](notebooks/export_e21.py) references the same snapshot prefix.

Start Compose first. The following URI identifies the previously recorded citation-complete snapshot. It works when that snapshot has been restored to the local SeaweedFS bucket. A fresh SeaweedFS volume is empty.

```bash
MANIFEST_URI='s3://graphfoundry-datasets/openalex/curated/step-3.3.6/3ba11f3451454577bd7755d7adb097f4/manifest.json'
docker compose exec -T ray-head python -m graphfoundry.graph.ingestion --manifest-uri "$MANIFEST_URI"
```

The importer reads the manifest's `source_nodes`, `placeholder_nodes` and `relationships` paths. It loads nodes first in bounded batches. Repeating the import merges the same records. The full graph needs more memory than the small demo. If you have another compatible manifest, replace `MANIFEST_URI` with its S3 URI.

The recorded manifest SHA-256 is `0cc72abc616bc595ca4cc82556c0194ffde6db3b2147af036232d7a2f2e92c17`. The importer reports processed counts and elapsed time. The expected full-graph totals are 301,607 nodes and 547,319 relationships.

## Retrieve a paper and ask the model

The Compose API is available on host port 18001 from the setup above. The container listens on 8000.

```bash
curl -fsS http://127.0.0.1:18001/health
```

To use port 8001 instead, set `GF_RAY_SERVE_PORT=8001` before starting Compose and use 8001 in the URLs.

After importing the citation-complete snapshot, this read-only query selects a titled paper with a shared reference. It prints an ID you can use in the next commands.

```bash
PAPER_ID="$(docker compose exec -T ray-head python - <<'PYTHON'
from graphfoundry.config import load_settings
from graphfoundry.graph.ingestion import create_driver

settings = load_settings().neo4j
driver = create_driver(settings)
try:
    records, _, _ = driver.execute_query(
        """
        MATCH (p:Paper)
        WHERE p.title IS NOT NULL AND coalesce(p.is_placeholder, false) = false
          AND EXISTS {
            MATCH (p)-[:CITES]->(:Paper)<-[:CITES]-(q:Paper)
            WHERE q.id <> p.id AND q.title IS NOT NULL
              AND coalesce(q.is_placeholder, false) = false
          }
        RETURN p.id AS id LIMIT 1
        """,
        database_=settings.database,
    )
    if records:
        print(records[0]["id"])
finally:
    driver.close()
PYTHON
)"
test -n "$PAPER_ID" && printf '%s\n' "$PAPER_ID"
```

Retrieve the top related papers without running the model

```bash
docker compose exec -T ray-head python -m graphfoundry.graph.retrieval --paper-id "$PAPER_ID" --limit 3
```

Ask SmolLM2 using the same paper

```bash
curl -fsS -X POST http://127.0.0.1:18001/ask \
  -H 'content-type: application/json' \
  --data "{\"paper_id\":\"$PAPER_ID\",\"question\":\"Which paper shares references with this one?\",\"max_new_tokens\":16}"
```

The response includes the answer, evidence and model revision. An unknown paper returns 404; invalid input returns 422. The model can make mistakes even when retrieval succeeds.

For a graph containing the small synthetic fixture, this request also works:

```bash
curl -sS -X POST http://127.0.0.1:18001/ask \
  -H 'content-type: application/json' \
  --data '{"paper_id":"https://openalex.org/WGF1","question":"Which paper shares references with this one?","max_new_tokens":16}'
```

WGF1 is a fixture ID. For the curated OpenAlex snapshot, use the ID selected from Neo4j above.

## Kubernetes and Grafana

Build and load the image into a local kind cluster. These commands create a new cluster named `graphfoundry`.

```bash
docker build --target runtime -t graphfoundry:phase-08.1 .
kind create cluster --config k8s/kind-cluster.yaml
kind load docker-image graphfoundry:phase-08.1 --name graphfoundry
helm repo add kuberay https://ray-project.github.io/kuberay-helm/
helm repo update kuberay
helm upgrade --install kuberay-operator kuberay/kuberay-operator \
  --namespace kuberay-system --create-namespace --version 1.8.0 --set webhooks.enabled=false
kubectl create namespace graphfoundry --dry-run=client -o yaml | kubectl apply -f -
```

Create local Neo4j credentials, then apply the manifests

```bash
ADMIN_PASSWORD="$(openssl rand -hex 24)"
READER_PASSWORD="$(openssl rand -hex 24)"
kubectl -n graphfoundry create secret generic graphfoundry-neo4j-admin \
  --from-literal=username=neo4j --from-literal=password="$ADMIN_PASSWORD" \
  --from-literal=auth="neo4j/$ADMIN_PASSWORD"
kubectl -n graphfoundry create secret generic graphfoundry-neo4j-reader \
  --from-literal=username=graphfoundry_reader --from-literal=password="$READER_PASSWORD"
unset ADMIN_PASSWORD READER_PASSWORD
kubectl apply -k k8s
kubectl -n graphfoundry get rayservice,pods,pvc
```

The Kubernetes graph starts empty and is configured read-only. Restore a prepared graph volume before testing `/ask` there. The Compose import does not populate the Kubernetes database.

```bash
kubectl -n graphfoundry port-forward svc/graphfoundry-grafana 3000:3000
```

Open [GraphFoundry Ray Serve](http://127.0.0.1:3000/d/graphfoundry-ray-serve) or the [Grafana home page](http://127.0.0.1:3000). The dashboard shows request rate, p95 latency, CPU, memory, healthy replicas and Ray nodes. Rate panels need multiple scrapes and requests.

![GraphFoundry Ray Serve dashboard showing request rate, latency, CPU, memory and replica counts](assets/grafana-dashboard.webp)

*Local Grafana dashboard after bounded inference traffic. The snapshot shows one healthy Serve replica and two Ray nodes.*

## Scaling evidence

A bounded real-model run completed 6 of 6 requests in 4.80–5.04 seconds. Serve scaled 1 → 2 → 1 replicas and KubeRay scaled 1 → 2 → 1 workers. Worker peaks were 3.13 and 3.02 GiB against 3.5 GiB limits. No OOMs or restarts were observed. The test temporarily raised `max_ongoing_requests` to 2, then restored it to 1.

All six requests finished on the original replica before the second was ready. Balanced inference across replicas remains unverified.

## Read the code in this order

1. [settings.py](src/graphfoundry/config/settings.py) for configuration and limits.
2. [retrieval.py](src/graphfoundry/graph/retrieval.py) and the query in [ingestion.py](src/graphfoundry/graph/ingestion.py) for graph ranking.
3. [app.py](src/graphfoundry/serve/app.py) for the request, prompt, generation and response.
4. [preprocessing.py](src/graphfoundry/datasets/preprocessing.py) and [citation_stubs.py](src/graphfoundry/datasets/citation_stubs.py) for the offline graph build.
5. [core.py](src/graphfoundry/backends/ray/core.py), [Compose](compose.yaml) and [RayService](k8s/rayservice.yaml) for scheduling and deployment.
6. [Prometheus config](k8s/prometheus.yml) and [Grafana dashboard](k8s/grafana-dashboard.json) for monitoring.

## Checks and limits

```bash
uv sync --locked
uv run pytest tests/unit -q
kubectl kustomize k8s >/tmp/graphfoundry-kustomize.yaml
```

Production authentication, TLS, tenant isolation, GPU execution and full load testing remain outside the verified scope. Prometheus storage is ephemeral. This project is independent of the upstream components.
