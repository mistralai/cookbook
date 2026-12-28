# Build an AI gateway with Spring Cloud Gateway

Put a gateway in front of the Mistral API to control who calls it, with which models, how much, and at what cost. It is built with Spring Boot and Spring Cloud Gateway, on WebFlux and Netty.

*Bertrand Peyredieu, [@Bertpey](https://github.com/Bertpey), Independent*

The gateway exposes the same API as `https://api.mistral.ai`. Applications change their base URL and send a team key instead of a Mistral API key. For each request, the gateway:

- gives it an ID, authenticates the team, and checks its quotas in requests and in tokens
- masks email addresses and phone numbers in the messages, chooses the model, and checks it against an allowlist
- adds the Mistral API key, which the applications never see
- reads the token usage in the response, streamed or not, and turns it into cost metrics per team and per model

The quotas live in memory, or in Redis to share them between instances. A Grafana dashboard shows the cost, the tokens and the refusals.

It runs on Java 25, Spring Boot 4.2.1 and Spring Cloud 2026.0.1, which brings Spring Cloud Gateway 5.1.1. The versions are pinned in [`pom.xml`](gateway-app/pom.xml).

## Why an AI Gateway?

| | Direct API call | Spring Cloud Gateway (this cookbook) | Kong, LiteLLM, and similar gateways |
|---|---|---|---|
| Mistral API key | In every application | In one place | In one place |
| Quotas and cost per team | To build in every application | Here, about 1,200 lines of Java to own | Built in, depending on the product and edition |
| Custom rules | In every application | Java code, tested like the rest of your code | Configuration and plugins |
| Providers | One integration per provider | One upstream here; others need a route, and a translation if their API differs | Many, behind a common API |
| To operate | Nothing | One Spring Boot application | One more product, and often its database |
| Fits when | One application, one team | Your teams already run Java, and the rules are specific to you | You need many providers, or an administration console, right away |

For the third option, see [Use Mistral with Kong AI Gateway](../../third_party/Kong/mistral_with_kong_ai_gateway.ipynb).

## Architecture & Filter Chain

```text
  Client application
      |  POST /v1/chat/completions
      |  X-Team-Id, X-Internal-Api-Key, X-Complexity (optional)
      v
+--------------------------- AI gateway :8080 ----------------------------+
|                                                                         |
|  1. CorrelationIdFilter       X-Request-Id: read or generate            |
|  2. InternalAuthFilter        team and key                 -> 401, 403  |
|  3. RateLimitFilter           requests and tokens/minute   -> 429, 503  |
|  4. RequestGovernanceFilter   PII, model, allowlist        -> 4xx       |
|  5. MistralAuthFilter         internal headers out, Mistral key in      |
|  6. TokenUsageMetricsFilter   reads "usage" on the way back             |
|          |                                |                             |
|          v                                +--> token quota (3)          |
|     Circuit breaker, timeouts             +--> /actuator/prometheus     |
|          |            |                                                 |
|          |            +--> FallbackController      -> 502, 503, 504     |
+----------|--------------------------------------------------------------+
           |  Authorization: Bearer <Mistral API key>
           v
   https://api.mistral.ai
```

The order matters. Authentication comes before the quotas, because a quota belongs to a team. The quotas come before the body is read, so that a refused request costs almost nothing. The Mistral key comes last, once every check has passed.

| File, in [`gateway-app`](gateway-app) | Role |
|---|---|
| [`application.yml`](gateway-app/src/main/resources/application.yml) | Teams, quotas, models, prices, timeouts |
| [`GatewayProperties.java`](gateway-app/src/main/java/com/example/aigateway/config/GatewayProperties.java) | The same configuration, typed and validated at startup |
| [`RoutesConfig.java`](gateway-app/src/main/java/com/example/aigateway/config/RoutesConfig.java) | The route, its circuit breaker and its time limit |
| [`filter/`](gateway-app/src/main/java/com/example/aigateway/filter) | The six filters, and what they share: `GatewayExchange` (order and headers), `TeamQuotas` (`InMemoryTeamQuotas` or `RedisTeamQuotas`), `UsageReader`, `ErrorResponses`. `UpstreamResponseHeadersFilter` cleans the response headers |
| [`FallbackController.java`](gateway-app/src/main/java/com/example/aigateway/controller/FallbackController.java) | JSON errors when the upstream fails |
| [`AiGatewayIntegrationTests.java`](gateway-app/src/test/java/com/example/aigateway/AiGatewayIntegrationTests.java) | The whole gateway against a mock of the Mistral API. Next to it, `filter/` tests the quotas in Redis, and what happens without it |
| [`docker-compose.yml`](docker-compose.yml) | Redis, Prometheus and Grafana, with the [dashboard](grafana/dashboards/ai-gateway.json) already loaded |

## Prerequisites

- Java 25 or later, and Maven 3.9 or later
- A Mistral API key, from the [API keys section](https://console.mistral.ai/api-keys) of the console. The tests do not need it.
- `curl`
- Docker, optional, for Redis, Prometheus and Grafana

## Configuration & Design Deep-Dive

### One configuration file

The rules live under `ai-gateway` in `application.yml`:

```yaml
ai-gateway:
  teams:
    team-alpha:
      api-key: ${TEAM_ALPHA_KEY:alpha-secret-key}
      requests-per-minute: 5
      tokens-per-minute: 10000
  routing:
    complexity:
      low: mistral-small-latest
      high: mistral-large-latest
    override-explicit-model: false
  allowed-models:
    - mistral-small-latest
    - mistral-large-latest
    - mistral-5-flash
```

- **Teams.** The two keys in the file are for local use only. Set `enabled: false` on a team to suspend it: its requests get a `403`.
- **Routing.** `X-Complexity` chooses the model when the body names none, or names `auto`, for SDKs that require a model. A model named in the body wins, unless `override-explicit-model` is `true`. In both cases, the result must be in the allowlist.
- **Prices.** They are indicative list prices, read on December 28, 2026 from the [pricing page](https://docs.mistral.ai/inference/pricing). A `-latest` alias can move to another model at another price, so review them regularly. Every allowed model must have a price, or the gateway does not start.
- **Upstream.** `MISTRAL_BASE_URL` points the gateway to another server that speaks the same API, such as a mock.

### Where the filters run

The filters keep positions 1 to 6, but their `getOrder()` values are negative, from -10 to -5. Spring Cloud Gateway writes the response in `NettyWriteResponseFilter`, at order -1. A filter that wraps the response at order 6 runs after it, and never sees the body: the token metrics stay at zero, without any error.

### The Content-Length trap

Masking and routing change the size of the body. If the original `Content-Length` goes through, the upstream reads a truncated JSON document, or waits for missing bytes until it times out. The gateway leaves the rewrite to `ModifyRequestBodyGatewayFilterFactory`, which sets the right length. It runs once, for both masking and routing, so the body is parsed and written only once.

This buffers the whole request in memory. `spring.http.codecs.max-in-memory-size` sets the limit to 4 MB, instead of 256 KB by default. A larger body gets a `413`.

### Two quotas, charged at different times

A request count says little about the cost of an LLM call, so each team has two [Bucket4j](https://bucket4j.com/) buckets:

- **Requests per minute** is charged when the request arrives.
- **Tokens per minute** is charged when the response ends, since the count is unknown before. The gateway only checks that some budget is left. One large call can bring the bucket below zero, and the team waits until it refills.

The token quota is therefore a soft limit: calls sent at the same time can all pass before the first one is charged. Buckets refill continuously: with 5 requests per minute, one slot comes back every 12 seconds. `Retry-After` gives the exact wait.

### Sharing the quotas between instances

By default, each instance counts on its own: with three instances, a team gets three times its quota, and a restart resets it. With `QUOTA_STORE=redis`, the buckets live in Redis, at `REDIS_URL`. Four choices matter here:

- **No lost update.** Bucket4j writes a bucket only if it has not changed since it was read, and tries again otherwise. Two instances cannot both take the last slot.
- **No blocked thread.** The calls to Redis are asynchronous. Netty serves all the requests with a few threads, so a blocking call would delay many of them.
- **A policy when Redis is down.** The gateway answers `503`, because quotas that nobody enforces do not limit a cost. Set `allow-when-unavailable: true` to let the requests through instead. Either way, it decides within a second.
- **The limit is in the key**, as in `ai-gateway:quota:team-alpha:requests:5`. Redis stores the limit with the bucket, so a new value in `application.yml` would otherwise wait for the old bucket to expire.

Bucket4j uses the clock of each instance, so keep them synchronized with NTP.

### Streaming

With `"stream": true`, the gateway forwards each buffer as it arrives, and reads a copy. Network buffers do not follow the boundaries of events, so `UsageReader` rebuilds the lines, and looks for `usage` in each `data:` event. Mistral sends it in the last one. Other servers may need `"stream_options": {"include_usage": true}` in the request.

Two cases leave tokens uncounted. A client that disconnects never receives the last event. `ai_gateway_usage_missing_total` counts these responses, so watch it. A compressed response cannot be read: the gateway removes `Accept-Encoding` from the request to prevent it.

### Timeouts and circuit breaker

`response-timeout` is 60 seconds, until the response headers arrive. For a request that is not streamed, this covers the whole generation. A stream can last longer.

Resilience4j adds its own time limiter, with a default of one second, too short for most LLM calls. `RoutesConfig` sets it five seconds above `response-timeout`. The breaker opens when half of the last calls failed, and then answers `503` for 30 seconds without calling the upstream. A `429` from Mistral is not a failure: it goes back to the client unchanged.

### What the logs contain

The logs are JSON lines with the request ID, the team, the model, the status, the duration, the token count, and the ID given by Mistral. They never contain a prompt, a key or an `Authorization` header, and a test checks it. Three details keep it that way:

- An ID received in `X-Request-Id` is replaced if it has unusual characters, so that a client cannot forge log lines.
- The JSON parser quotes its input in its error messages, so these errors are not logged.
- The records that hold keys leave them out of `toString()`.

Keep Netty's `wiretap` off, and do not set `reactor.netty` to `DEBUG` in production: both print headers.

### Response headers

The responses of the Mistral API carry headers that describe its infrastructure: cookies of its CDN, IDs of its proxies, and the quotas of the whole account. `UpstreamResponseHeadersFilter` forwards only what a client needs to read the body or to retry, such as `Content-Type` and `Retry-After`. It is an allowlist, so a new header does not leak.

The value of `mistral-correlation-id` goes to the logs as `upstreamId`. Give it to Mistral's support when you report a problem.

### Limits of the masking

Masking uses regular expressions on `messages[*].content`: email addresses, and phone numbers in international, North American and French formats. It misses names, postal addresses, other national formats, and anything in an image or in tool call arguments. It is a safety net, not an anonymization tool.

Other endpoints under `/v1` are forwarded with the same authentication, quotas and allowlist, but their fields, such as `prompt` or `input`, are not masked. Requests with a body must be JSON and name an allowed model, so file uploads are refused with a `415`.

### Security defaults

- **Local only.** The gateway listens on `127.0.0.1`, because its demo keys are public and its Actuator has no authentication. Set `SERVER_ADDRESS=0.0.0.0` to open it. The containers are bound to `127.0.0.1` too, and have no password.
- **A shared account.** All the teams use the same Mistral account. The gateway refuses `DELETE`, so that a team cannot delete the files or the models of another. `GET` requests go through, so a team can still read the files of another. To expose chat completions only, set `ai-gateway.upstream.path` to `/v1/chat/completions`.
- **Little to read.** The Actuator exposes `health` and `prometheus` only. The metrics contain the names of the teams and their costs.
- **Errors without details.** The client gets a code and a request ID. The cause is in the logs.

## Quickstart (Local)

Clone the repository and go to the application:

```bash
git clone https://github.com/mistralai/cookbook.git
cd cookbook/mistral/spring-cloud-ai-gateway/gateway-app
```

Run the tests. They use a mock server, and need neither an API key nor access to the Mistral API:

```bash
mvn clean test
```

The build ends with `Tests run: 27, Failures: 0, Errors: 0` and `BUILD SUCCESS`. The three tests of the Redis quotas start a container, and are skipped if Docker is not running. Then start the gateway:

```bash
export MISTRAL_API_KEY=your-mistral-api-key
mvn spring-boot:run
```

In another terminal, check that it is up:

```bash
curl http://localhost:8080/actuator/health
# {"groups":["liveness","readiness"],"status":"UP"}
```

### With Redis and Grafana

From the `spring-cloud-ai-gateway` folder, start the containers:

```bash
docker compose up -d
```

Then stop the gateway, and start it again with its quotas in Redis:

```bash
QUOTA_STORE=redis mvn spring-boot:run
```

- Grafana, with the dashboard: <http://localhost:3000>
- Prometheus: <http://localhost:9090>

On Linux, the containers cannot reach a gateway that listens on `127.0.0.1`: start it with `SERVER_ADDRESS=0.0.0.0`, on a network you trust.

`docker compose down` stops the containers.

## End-to-End Verification (`curl`)

These calls use the Mistral API, and are billed to your account.

### Routing by complexity

The body names no model. The gateway chooses it, and the response shows which one:

```bash
for complexity in low high; do
  curl -s http://localhost:8080/v1/chat/completions \
    -H "X-Team-Id: team-beta" \
    -H "X-Internal-Api-Key: beta-secret-key" \
    -H "X-Complexity: $complexity" \
    -H "Content-Type: application/json" \
    -d '{"messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 20}' \
    | grep -o '"model": *"[^"]*"'
done
```

A model outside the allowlist is refused, with a `400`:

```bash
curl -i http://localhost:8080/v1/chat/completions \
  -H "X-Team-Id: team-beta" \
  -H "X-Internal-Api-Key: beta-secret-key" \
  -H "Content-Type: application/json" \
  -d '{"model": "another-model", "messages": [{"role": "user", "content": "Say hello."}]}'
```

### PII masking

Ask the model to repeat the message. It can only repeat what it received, `[EMAIL_REDACTED]` and `[PHONE_REDACTED]`:

```bash
curl -s http://localhost:8080/v1/chat/completions \
  -H "X-Team-Id: team-beta" \
  -H "X-Internal-Api-Key: beta-secret-key" \
  -H "X-Complexity: low" \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Repeat word for word: write to jane.doe@example.com or call +33 6 12 34 56 78."}]}'
```

### Streaming

The events arrive one by one. The last one before `[DONE]` carries `usage`:

```bash
curl -N http://localhost:8080/v1/chat/completions \
  -H "X-Team-Id: team-beta" \
  -H "X-Internal-Api-Key: beta-secret-key" \
  -H "X-Complexity: low" \
  -H "Content-Type: application/json" \
  -d '{"stream": true, "messages": [{"role": "user", "content": "Count from 1 to 10."}]}'
```

### Triggering an HTTP 429

`team-alpha` has 5 requests per minute, so the sixth call is refused:

```bash
for i in 1 2 3 4 5 6; do
  curl -s -o /dev/null -w "%{http_code}\n" http://localhost:8080/v1/chat/completions \
    -H "X-Team-Id: team-alpha" \
    -H "X-Internal-Api-Key: alpha-secret-key" \
    -H "X-Complexity: low" \
    -H "Content-Type: application/json" \
    -d '{"messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 5}'
done
```

If the calls take several seconds each, a slot comes back in the meantime: run the loop again. With `curl -i`, the refused call shows `Retry-After` and the reason:

```http
HTTP/1.1 429 Too Many Requests
Retry-After: 12
X-RateLimit-Remaining: 0
Content-Type: application/json

{"object":"error","type":"gateway_error","code":"requests_per_minute_exceeded","message":"The requests-per-minute quota of this team is exhausted.","param":null,"request_id":"53932f39-dc2c-42fa-a5a9-2379125b9495"}
```

### Quotas shared by two instances

With Redis started, run a second instance in another terminal, from `gateway-app`:

```bash
export MISTRAL_API_KEY=your-mistral-api-key
QUOTA_STORE=redis SERVER_PORT=8081 mvn spring-boot:run
```

Wait a minute for the quota to refill, then alternate between the two. Together, they accept 5 requests, not 10:

```bash
for port in 8080 8081 8080 8081 8080 8081 8080 8081; do
  curl -s -o /dev/null -w "$port: %{http_code}\n" http://localhost:$port/v1/chat/completions \
    -H "X-Team-Id: team-alpha" \
    -H "X-Internal-Api-Key: alpha-secret-key" \
    -H "X-Complexity: low" \
    -H "Content-Type: application/json" \
    -d '{"messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 5}'
done
```

To see the second instance in Grafana, add `host.docker.internal:8081` to the targets of `prometheus.yml`, and run `docker compose restart prometheus`.

### FinOps metrics

```bash
curl -s http://localhost:8080/actuator/prometheus | grep "^ai_gateway" | grep -v bucket
```

| Metric | Tags | Meaning |
|---|---|---|
| `ai_gateway_requests_total` | `team`, `model`, `status` | Requests, including those the gateway refused |
| `ai_gateway_request_duration_seconds` | `team`, `model` | Duration, until the end of the stream if there is one |
| `ai_gateway_tokens_prompt_total` | `team`, `model` | Tokens sent |
| `ai_gateway_tokens_completion_total` | `team`, `model` | Tokens generated |
| `ai_gateway_estimated_cost_usd_total` | `team`, `model` | Tokens multiplied by the prices of `application.yml` |
| `ai_gateway_usage_missing_total` | `team`, `model` | Successful `POST` responses without usage, whose tokens are not counted |

The `model` tag is `none` when the request was refused before its model was accepted. This keeps names invented by clients out of Prometheus. The cost ignores the discounts, such as cached input tokens. The invoice remains the reference.

The Grafana dashboard shows these metrics by team, by model and by status, over the time range you choose. A Prometheus query for the cost per team over a day:

```promql
sum by (team) (increase(ai_gateway_estimated_cost_usd_total[1d]))
```

Prometheus extrapolates `increase` from its samples, so small numbers are not exact: 3 refusals can show as 3.1. The gateway creates its main counters at zero when it starts, because Prometheus cannot see the first increase of a counter that has just appeared.

## Going to Production

- [ ] **Keep the versions up to date.** An open source line of Spring Boot is supported for about a year. Check the [support dates](https://spring.io/projects/spring-boot#support), and scan the dependencies in your CI.
- [ ] **Replace the shared keys with OAuth2.** Use `spring-boot-starter-security-oauth2-resource-server` to validate JWTs from Keycloak or Entra ID, and read the team from a claim instead of `X-Team-Id`. `InternalAuthFilter` is the only filter to change. If you keep the keys, store hashes of them rather than their values.
- [ ] **Secure Redis.** Set `QUOTA_STORE=redis` on every instance, with a password and TLS in the URL: `rediss://:password@host:6380`. Run a replica, since the gateway refuses requests without Redis.
- [ ] **Expose only the endpoints you need**, with `ai-gateway.upstream.path`.
- [ ] **Add a fallback model.** When the circuit breaker opens, `FallbackController` can call a model hosted on vLLM or Ollama, through their OpenAI-compatible API, instead of returning an error. Map the model names, and tell the client which model answered.
- [ ] **Get the secrets from a vault.** Load `MISTRAL_API_KEY` from HashiCorp Vault or AWS Secrets Manager, with Spring Cloud Vault or Spring Cloud AWS, and plan its rotation.
- [ ] **Isolate the Actuator.** It has no authentication here. Set `management.server.port` to a port that only Prometheus can reach, and give Grafana real accounts.
- [ ] **Scan the images** of `docker-compose.yml` and update them often. On December 29, 2026, Trivy still reported high-severity issues in the latest releases of all three, most of them in Grafana.
- [ ] **Terminate TLS** in front of the gateway: the team keys travel in headers.
- [ ] **Limit failed authentications** upstream of the gateway, because the quotas only start after authentication.
- [ ] **Set alerts** on the cost per team, on the rate of `429` and `5xx`, and on `ai_gateway_usage_missing_total`.

## Sources

- [Spring Cloud Gateway reference](https://docs.spring.io/spring-cloud-gateway/reference/)
- [Spring Cloud supported versions](https://github.com/spring-cloud/spring-cloud-release/wiki/Supported-Versions)
- [Bucket4j reference](https://bucket4j.com/)
- [Grafana provisioning](https://grafana.com/docs/grafana/latest/administration/provisioning/)
- [Resilience4j TimeLimiter](https://resilience4j.readme.io/docs/timeout)
- [Mistral chat completions](https://docs.mistral.ai/inference/conversations/chat-completion)
- [Mistral models and their lifecycle](https://docs.mistral.ai/models/overview)
- [Mistral pricing](https://docs.mistral.ai/inference/pricing)
