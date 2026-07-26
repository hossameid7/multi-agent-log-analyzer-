# Common Fixes Knowledge Base
> Curated operational runbooks and resolution guides for common infrastructure and application incidents.

---

## PostgreSQL Connection Pool Exhaustion

### Symptoms
- `FATAL: sorry, too many clients already`
- `connection pool exhausted at N/N connections`
- `PSQLException: FATAL: too many connections`
- HTTP 503 responses from services depending on PostgreSQL
- Health check failures across downstream services

### Root Cause
PostgreSQL has reached its `max_connections` limit. All connection slots are occupied and no new connections can be established. This is typically caused by:
1. Connection pool misconfiguration (pool size too large or no pooling)
2. Connection leaks (connections not properly closed after use)
3. Sudden traffic spikes exhausting the pool faster than idle connections time out
4. Multiple application instances sharing a single PostgreSQL without a pooler

### Immediate Resolution Steps

**Step 1: Check current connections**
```bash
psql -U postgres -c "SELECT count(*), state, wait_event_type, wait_event FROM pg_stat_activity GROUP BY state, wait_event_type, wait_event ORDER BY count DESC;"
```

**Step 2: Kill idle connections older than 10 minutes**
```bash
psql -U postgres -c "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE state = 'idle' AND query_start < NOW() - INTERVAL '10 minutes' AND pid <> pg_backend_pid();"
```

**Step 3: Kill all idle-in-transaction connections**
```bash
psql -U postgres -c "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE state = 'idle in transaction' AND pid <> pg_backend_pid();"
```

**Step 4: Temporarily increase max_connections (requires restart)**
```bash
# Edit postgresql.conf
echo "max_connections = 200" >> /etc/postgresql/15/main/postgresql.conf
sudo systemctl restart postgresql
```

### Long-term Prevention
1. **Deploy PgBouncer** as a connection pooler in transaction mode
2. Set application-level connection pool max to `max_connections / num_app_instances - 5`
3. Configure `connection_timeout` and `idle_timeout` in your ORM/driver
4. Enable `pg_stat_activity` monitoring with alerting at 80% utilization
5. Use `pg_activity` or Grafana + postgres_exporter for real-time monitoring

### PgBouncer Quick Setup
```bash
sudo apt-get install pgbouncer
cat > /etc/pgbouncer/pgbouncer.ini << EOF
[databases]
ecommerce_db = host=127.0.0.1 port=5432 dbname=ecommerce_db
[pgbouncer]
listen_addr = 0.0.0.0
listen_port = 6432
pool_mode = transaction
max_client_conn = 1000
default_pool_size = 20
EOF
sudo systemctl start pgbouncer
```

---

## PostgreSQL WAL / Disk Space Exhaustion

### Symptoms
- `PANIC: could not write to file "pg_wal/...": No space left on device`
- `database system is shut down due to WAL write failure`
- Replication lag growing unbounded
- `replication slot ... is inactive and blocking WAL cleanup`

### Root Cause
PostgreSQL's Write-Ahead Log (WAL) directory has filled the disk. This is often caused by:
1. An inactive replication slot holding WAL files and preventing cleanup
2. Insufficient `max_wal_size` setting for the workload
3. Replica disconnect without dropping the replication slot
4. High write workload generating WAL faster than archiving

### Immediate Resolution

**Step 1: Check disk usage**
```bash
df -h /var/lib/postgresql/
du -sh /var/lib/postgresql/15/main/pg_wal/
```

**Step 2: Identify and drop stale replication slots**
```bash
psql -U postgres -c "SELECT slot_name, active, pg_size_pretty(pg_wal_lsn_diff(pg_current_wal_lsn(), restart_lsn)) AS retained_wal FROM pg_replication_slots;"
# Drop inactive slot
psql -U postgres -c "SELECT pg_drop_replication_slot('replica_slot_01');"
```

**Step 3: Force WAL checkpoint and cleanup**
```bash
psql -U postgres -c "CHECKPOINT;"
psql -U postgres -c "SELECT pg_switch_wal();"
```

**Step 4: Free disk space by removing old WAL files**
```bash
# Only after confirming replicas are caught up
/usr/lib/postgresql/15/bin/pg_archivecleanup /var/lib/postgresql/15/main/pg_wal/ $(psql -U postgres -t -c "SELECT pg_walfile_name(pg_current_wal_lsn());")
```

### Prevention
1. Monitor disk usage with alerting at 75% and 90% thresholds
2. Set `max_wal_size = 4GB` for high-write workloads
3. Use `wal_keep_size = 2GB` instead of replication slots where possible
4. Configure `max_slot_wal_keep_size` to limit WAL retained per slot
5. Automate slot cleanup via cron when replicas disconnect

---

## PostgreSQL Deadlock Detection

### Symptoms
- `ERROR: deadlock detected`
- `Process N waits for ShareLock on transaction; blocked by process M`
- Slow queries or transaction timeouts
- Application errors during concurrent write operations

### Root Cause
Two or more transactions are waiting for each other's locks, creating a circular dependency. PostgreSQL automatically detects and resolves deadlocks by rolling back one transaction (the "victim").

### Immediate Resolution

**Step 1: Check for current locks**
```bash
psql -U postgres -c "
SELECT pid, now() - pg_stat_activity.query_start AS duration, query, state
FROM pg_stat_activity
WHERE state != 'idle' AND query_start < now() - interval '5 minutes'
ORDER BY duration DESC;"
```

**Step 2: Kill the offending process if needed**
```bash
psql -U postgres -c "SELECT pg_cancel_backend(PID);"
# Or force kill:
psql -U postgres -c "SELECT pg_terminate_backend(PID);"
```

### Prevention
1. Access tables in a consistent alphabetical or dependency order in all transactions
2. Use `SELECT ... FOR UPDATE SKIP LOCKED` for queue-style processing
3. Set `lock_timeout = '5s'` to fail fast instead of waiting indefinitely
4. Break long transactions into smaller units
5. Add `deadlock_timeout = 1s` and monitor `pg_stat_activity`

---

## Java / JVM OutOfMemoryError

### Symptoms
- `java.lang.OutOfMemoryError: Java heap space`
- `java.lang.OutOfMemoryError: GC overhead limit exceeded`
- `java.lang.OutOfMemoryError: Metaspace`
- Process killed by Linux OOM killer (exit code 137)
- High GC pause times before crash

### Root Cause
The JVM heap has been exhausted. Common causes:
1. Memory leak (objects not garbage collected due to strong references)
2. Cache not bounded by size or time-based eviction
3. Heap size too small for the workload (`-Xmx` too low)
4. Sudden large data processing spike (e.g., loading entire dataset into memory)

### Immediate Resolution

**Step 1: Restart the application**
```bash
sudo systemctl restart app-server
# or for Docker:
docker restart app-server
```

**Step 2: Capture a heap dump before restart (if possible)**
```bash
jmap -dump:format=b,file=/tmp/heapdump.hprof $(pgrep -f "app-server")
```

**Step 3: Increase JVM heap size**
```bash
# Edit startup configuration
export JAVA_OPTS="-Xms2g -Xmx8g -XX:+UseG1GC -XX:MaxGCPauseMillis=200"
```

**Step 4: Analyze heap dump**
```bash
# Use Eclipse MAT or VisualVM to open heapdump.hprof
# Or use jhat:
jhat -port 7000 /tmp/heapdump.hprof
# Browse to http://localhost:7000
```

### Prevention
1. Set `-Xmx` to 75% of available RAM
2. Enable GC logging: `-Xlog:gc*:file=/var/log/app/gc.log:time,uptime`
3. Implement bounded caches (Caffeine with `maximumSize` + `expireAfterWrite`)
4. Add heap usage metrics to monitoring with alerts at 80%
5. Configure `-XX:+HeapDumpOnOutOfMemoryError -XX:HeapDumpPath=/tmp/`

---

## Nginx 502 Bad Gateway

### Symptoms
- `502 Bad Gateway` responses
- Nginx error log: `connect() failed (111: Connection refused) while connecting to upstream`
- `upstream timed out (110: Connection timed out) while reading response header from upstream`
- Users report intermittent or complete service unavailability

### Root Cause
Nginx cannot reach or get a response from the upstream application server. Causes include:
1. Upstream application crashed or restarted
2. Upstream listening on wrong port or not started
3. Firewall blocking connection between Nginx and upstream
4. Upstream overloaded and timing out
5. Upstream health check misconfigured

### Immediate Resolution

**Step 1: Check if upstream is running**
```bash
sudo systemctl status app-server
# or check if port is listening:
ss -tlnp | grep 8080
```

**Step 2: Restart the upstream application**
```bash
sudo systemctl restart app-server
# For Docker:
docker-compose restart app
```

**Step 3: Check Nginx error logs**
```bash
sudo tail -100 /var/log/nginx/error.log | grep -E "(upstream|502|connect)"
```

**Step 4: Test upstream directly**
```bash
curl -v http://localhost:8080/health
```

**Step 5: Reload Nginx configuration**
```bash
sudo nginx -t && sudo systemctl reload nginx
```

### Prevention
1. Configure upstream health checks in Nginx:
```nginx
upstream backend {
    server 127.0.0.1:8080 max_fails=3 fail_timeout=30s;
    keepalive 32;
}
```
2. Set appropriate timeouts:
```nginx
proxy_connect_timeout 10s;
proxy_read_timeout 60s;
proxy_send_timeout 60s;
```
3. Use multiple upstream servers for redundancy
4. Implement application-level health check endpoint (`/health`)
5. Configure systemd auto-restart: `Restart=on-failure` with `RestartSec=5`

---

## Redis Connection Refused / Unavailable

### Symptoms
- `ConnectionRefusedError: [Errno 111] Connection refused`
- `redis.exceptions.ConnectionError: Error 111 connecting to localhost:6379`
- Cache miss rate spikes to 100%
- Application latency increases significantly

### Root Cause
The Redis server is unreachable. Possible causes:
1. Redis process crashed or stopped
2. `maxmemory` reached and `maxmemory-policy` is `noeviction`
3. Redis out of memory (OOM killed)
4. Network issue or firewall change

### Immediate Resolution

**Step 1: Check Redis status**
```bash
sudo systemctl status redis-server
redis-cli ping  # Should return PONG
```

**Step 2: Restart Redis**
```bash
sudo systemctl restart redis-server
```

**Step 3: Check Redis memory usage**
```bash
redis-cli info memory | grep -E "(used_memory_human|maxmemory_human|mem_fragmentation)"
```

**Step 4: If memory is full, flush cache (destructive)**
```bash
redis-cli FLUSHDB  # Flush current database only
# OR (flush all - use with caution):
redis-cli FLUSHALL
```

### Prevention
1. Set `maxmemory 2gb` and `maxmemory-policy allkeys-lru` in redis.conf
2. Enable Redis persistence: `save 900 1` and `appendonly yes`
3. Monitor memory with `redis-cli info memory` and alert at 80%
4. Configure Redis Sentinel or Cluster for high availability
5. Implement circuit breaker pattern in application code for Redis failures

---

## Kafka Consumer Lag / Broker Unavailable

### Symptoms
- `org.apache.kafka.clients.NetworkClient: Connection to node -1 could not be established`
- Consumer lag growing unbounded
- `org.apache.kafka.common.errors.TimeoutException`
- Messages not being processed

### Root Cause
Kafka broker is unreachable or a consumer group is not keeping up with production rate.

### Immediate Resolution

**Step 1: Check Kafka broker status**
```bash
kafka-broker-api-versions.sh --bootstrap-server localhost:9092
```

**Step 2: Check consumer group lag**
```bash
kafka-consumer-groups.sh --bootstrap-server localhost:9092 --describe --group my-consumer-group
```

**Step 3: Restart consumer service**
```bash
sudo systemctl restart kafka-consumer-service
```

**Step 4: Reset consumer offset to latest (skip lagged messages)**
```bash
kafka-consumer-groups.sh --bootstrap-server localhost:9092 \
  --group my-consumer-group \
  --topic my-topic \
  --reset-offsets --to-latest --execute
```

### Prevention
1. Monitor consumer lag with Burrow or Kafka Exporter + Grafana
2. Set lag alert threshold at 10,000 messages
3. Scale consumer instances horizontally when lag grows
4. Configure Dead Letter Queue (DLQ) for poison pill messages
5. Set `auto.offset.reset=latest` for non-critical consumers
