# Message Queues and Event Streaming

Message queues decouple producers and consumers of data, letting services
communicate asynchronously rather than via direct, synchronous calls. This absorbs
traffic spikes, isolates failures (a slow consumer doesn't block a producer), and
allows independent scaling of each side.

## Point-to-point queues

In a classic queue model (RabbitMQ, Amazon SQS, ActiveMQ), each message is
delivered to exactly one consumer, typically pulled from a shared queue by whichever
worker is free next. This is a natural fit for task/job distribution -- e.g., a pool
of workers processing image-resize jobs. Most queue systems support acknowledgments:
a consumer must explicitly ack a message after successful processing, and unacked
messages are redelivered after a timeout, giving at-least-once delivery semantics.

## Log-based streaming

Systems like Apache Kafka and Amazon Kinesis model messages as an append-only,
partitioned log rather than a queue that empties as messages are consumed. Multiple
independent consumer groups can each read the same log at their own pace, and
messages remain available for a configurable retention window (not deleted on
read). This makes log-based systems well suited to event sourcing, analytics
pipelines, and replaying history to rebuild derived state. Kafka partitions a topic
across brokers similarly to database sharding, and ordering is only guaranteed
within a single partition, not across an entire topic.

## Delivery guarantees

- **At-most-once**: messages may be lost but are never redelivered (fire-and-forget).
- **At-least-once**: messages are never lost but may be delivered more than once,
  so consumers must be idempotent (safe to process the same message twice).
- **Exactly-once**: the hardest guarantee to provide in a distributed setting;
  systems that claim it (e.g., Kafka's transactional producer/consumer API) actually
  implement "effectively-once" by combining idempotent writes with deduplication,
  rather than a true distributed exactly-once primitive, which is provably
  impossible in general asynchronous networks.

Backpressure is a key operational concern: if consumers fall behind producers
indefinitely, queues grow unbounded. Systems mitigate this with bounded queue sizes
that reject or block producers, autoscaling consumer pools, or (for log-based
systems) simply letting the log's retention window act as a buffer while consumers
catch up.
