# Caching in Distributed Systems

Caching stores a copy of expensive-to-compute or expensive-to-fetch data closer to
where it's needed, trading staleness risk for lower latency and reduced load on the
system of record.

## Cache placement

- **Client-side caching**: data cached in the browser, mobile app, or SDK, closest
  to the consumer, eliminating a network round trip entirely for a hit.
- **CDN / edge caching**: static or semi-static content cached at points of
  presence geographically near users, primarily reducing latency for large or
  frequently requested assets (images, JS bundles, API responses with long TTLs).
- **Application-level caching**: an in-memory or dedicated cache tier (Redis,
  Memcached) sitting between the application and the database, absorbing repeated
  reads for hot keys.
- **Database-internal caching**: buffer pools/page caches inside the database
  engine itself (e.g., PostgreSQL's shared_buffers), transparent to the application.

## Caching patterns

- **Cache-aside (lazy loading)**: the application checks the cache first; on a
  miss, it reads from the database and populates the cache for next time. Simple
  and widely used, but every miss pays full read latency, and a "thundering herd"
  of simultaneous misses for the same key can overwhelm the database.
- **Write-through**: writes go to the cache and the database synchronously, keeping
  the cache always consistent with the source of truth at the cost of extra write
  latency.
- **Write-behind (write-back)**: writes go to the cache immediately and are
  flushed to the database asynchronously, improving write latency but risking data
  loss if the cache fails before flushing.

## Invalidation

Cache invalidation is famously one of the two hard problems in computer science
(along with naming things and off-by-one errors). Common strategies are TTL-based
expiry (simple, but caches serve stale data for up to the TTL window), explicit
invalidation on write (accurate but requires every writer to remember to invalidate
every affected key, which is easy to get wrong as a system grows), and
event-driven invalidation (writers publish change events; cache nodes subscribe and
evict affected keys, decoupling the invalidation logic from every write path).

Hotspot keys deserve special mention: a single extremely popular key (e.g., a
celebrity's profile, a viral post) can overwhelm a single cache shard even though
the overall system has capacity. Mitigations include local (in-process) caching of
hot keys with a short TTL layered in front of the shared cache, and randomly
jittering TTLs so cached copies of the same key don't all expire at the same
instant and stampede the database together.
