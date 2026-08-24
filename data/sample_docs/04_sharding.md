# Sharding and Data Partitioning

Sharding (also called horizontal partitioning) splits a large dataset across
multiple nodes so that no single machine has to store or serve the entire dataset.
It is the primary technique for scaling storage and write throughput beyond what a
single node can handle.

## Partitioning schemes

- **Range partitioning**: keys are split into contiguous ranges (e.g., user IDs
  0-999999 on shard A, 1000000-1999999 on shard B). This makes range queries
  efficient but risks hotspots if access is skewed toward one range (e.g., writes
  keyed by timestamp all landing on the newest shard).
- **Hash partitioning**: a hash function maps each key to a shard, spreading load
  more evenly and avoiding hotspots, but making range queries expensive since
  adjacent keys are scattered across shards.
- **Consistent hashing**: nodes and keys are placed on a virtual ring using a hash
  function; a key belongs to the first node clockwise from its hash position. When a
  node is added or removed, only the keys between it and its neighbor need to move,
  rather than reshuffling the entire keyspace. This is why consistent hashing is the
  default choice for dynamically resizable clusters (Cassandra, DynamoDB, many CDNs).

## Rebalancing

As data grows or nodes are added/removed, shards must be rebalanced. Two common
strategies are fixed-number-of-partitions (create far more logical partitions than
physical nodes up front, and move whole partitions between nodes as the cluster
grows) and dynamic partitioning (split a partition automatically once it exceeds a
size threshold, similar to B-tree page splits). Fixed-partition schemes are simpler
operationally; dynamic partitioning adapts better to unpredictable data growth.

## Routing

Clients need to know which shard owns a given key. This is typically handled by
either a routing tier / coordinator service that clients query (as in MongoDB's
mongos or Cassandra's gossip protocol propagating ring ownership) or by embedding
partitioning logic directly in a smart client library. Getting routing wrong (e.g.,
during a rebalance) causes requests to hit the wrong shard, which systems handle by
returning a redirect or a "not owner" error the client can retry against the
correct node.
