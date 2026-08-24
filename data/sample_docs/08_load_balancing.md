# Load Balancing

A load balancer distributes incoming requests across a pool of backend servers so
that no single server is overwhelmed, and so that the system as a whole can survive
individual server failures.

## Layer 4 vs. Layer 7

- **Layer 4 (transport)**: balances based on IP address and TCP/UDP port, without
  inspecting the request content. Fast and protocol-agnostic, but cannot make
  routing decisions based on, say, an HTTP path or header.
- **Layer 7 (application)**: understands HTTP (or gRPC, etc.) and can route based
  on URL path, headers, cookies, or request body -- enabling patterns like routing
  `/api/v2/*` to a new service version, or sticky sessions based on a cookie.
  Layer 7 balancers (NGINX, Envoy, HAProxy in HTTP mode, cloud ALBs) cost more CPU
  per request since they must parse the protocol, but are far more flexible.

## Algorithms

- **Round robin**: requests cycle through backends in order; simple, and works well
  when backends are roughly identical and requests are roughly uniform cost.
- **Least connections**: routes to the backend currently handling the fewest active
  connections, which adapts better than round robin when request costs vary widely.
- **Weighted variants**: assign each backend a capacity weight (e.g., a bigger
  instance gets weight 2), used for gradual rollouts (canary deployments) or
  heterogeneous hardware.
- **Consistent hashing**: routes requests with the same key (e.g., session ID) to
  the same backend consistently, useful for sticky sessions or maximizing cache hit
  rates on stateful backends, and, like consistent hashing for sharding, minimizes
  redistribution when backends are added or removed.

## Health checking

Load balancers continuously probe backends (via a lightweight HTTP endpoint like
`/healthz`, or passively by watching real request error rates) and remove unhealthy
backends from rotation automatically. Two common failure modes to design around:
a backend that is up but degraded (still passes liveness checks but is slow or
erroring on real traffic -- passive health checks based on error rate/latency catch
this where simple liveness probes miss it), and "gray failure," where a backend
looks healthy to the load balancer but is unhealthy for a subset of real clients
(e.g., due to a network partition between specific regions).

## Global load balancing

At a larger scale, DNS-based or Anycast load balancing routes users to the nearest
healthy datacenter/region before a single backend is ever chosen, combining
geographic routing with the same health-check and failover principles applied
within a single region.
