# Build an AI gateway with Spring Cloud Gateway

Put a gateway in front of the Mistral API to control who calls it, with which models, how much, and at what cost. It is built with Spring Boot and Spring Cloud Gateway, on WebFlux and Netty.

*Bertrand Peyredieu, [@Bertpey](https://github.com/Bertpey), Independent*

The gateway exposes the same API as `https://api.mistral.ai`. Applications change their base URL and send a team key instead of a Mistral API key. For each request, the gateway:

- gives it an ID, authenticates the team, and checks its quotas in requests and in tokens
- masks email addresses and phone numbers in the messages, chooses the model, and checks it against an allowlist
- adds the Mistral API key, which the applications never see
- reads the token usage in the response, streamed or not, and turns it into cost metrics per team and per model

It runs on Java 25, Spring Boot 4.2.1 and Spring Cloud 2026.0.1, which brings Spring Cloud Gateway 5.1.1. The versions are pinned in [`pom.xml`](gateway-app/pom.xml).

## Why an AI Gateway?

| | Direct API call | Spring Cloud Gateway (this cookbook) | Kong, LiteLLM, and similar gateways |
|---|---|---|---|
| Mistral API key | In every application | In one place | In one place |
| Quotas and cost per team | To build in every application | Here, about 1,000 lines of Java to own | Built in, depending on the product and edition |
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
|  3. RateLimitFilter           requests and tokens/minute   -> 429       |
|  4. RequestGovernanceFilter   PII, model, allowlist        -> 400       |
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
| [`filter/`](gateway-app/src/main/java/com/example/aigateway/filter) | The six filters, and what they share: `GatewayExchange` (order and headers), `TeamQuotas`, `UsageReader`, `ErrorResponses`. `UpstreamResponseHeadersFilter` cleans the response headers |
| [`FallbackController.java`](gateway-app/src/main/java/com/example/aigateway/controller/FallbackController.java) | JSON errors when the upstream fails |
| [`AiGatewayIntegrationTests.java`](gateway-app/src/test/java/com/example/aigateway/AiGatewayIntegrationTests.java) | The whole gateway against a mock of the Mistral API |

## Prerequisites

- Java 25 or later, and Maven 3.9 or later
- A Mistral API key, from the [API keys section](https://console.mistral.ai/api-keys) of the console. The tests do not need it.
- `curl`
- Docker, optional, for Prometheus and Redis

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

Other endpoints under `/v1` are forwarded with the same authentication, quotas and allowlist, but their fields, such as `prompt` or `input`, are not masked. Requests with a body must be JSON and name an allowed model, so file uploads are refused with a `415`. `GET` requests go through: with a shared Mistral key, a team can list the files of another one. To expose chat completions only, set `ai-gateway.upstream.path` to `/v1/chat/completions`.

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

The build ends with `Tests run: 21, Failures: 0, Errors: 0` and `BUILD SUCCESS`. Then start the gateway:

```bash
export MISTRAL_API_KEY=your-mistral-api-key
mvn spring-boot:run
```

In another terminal, check that it is up:

```bash
curl http://localhost:8080/actuator/health
# {"groups":["liveness","readiness"],"status":"UP"}
```

To graph the metrics, start Prometheus from the `spring-cloud-ai-gateway` folder, then open <http://localhost:9090>:

```bash
docker compose up -d
```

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

In Prometheus, these queries give the cost per team over a day, and the 95th percentile of the duration per model:

```promql
sum by (team) (increase(ai_gateway_estimated_cost_usd_total[1d]))

histogram_quantile(0.95, sum by (le, model) (rate(ai_gateway_request_duration_seconds_bucket[5m])))
```

## Going to Production

- [ ] **Keep the versions up to date.** An open source line of Spring Boot is supported for about a year. Check the [support dates](https://spring.io/projects/spring-boot#support), and scan the dependencies in your CI.
- [ ] **Replace the shared keys with OAuth2.** Use `spring-boot-starter-security-oauth2-resource-server` to validate JWTs from Keycloak or Entra ID, and read the team from a claim instead of `X-Team-Id`. `InternalAuthFilter` is the only filter to change.
- [ ] **Share the quotas between instances.** The buckets are in memory: with three instances, a team gets three times its quota, and a restart resets it. Bucket4j can keep them in Redis, with `bucket4j_jdk17-lettuce` and its asynchronous API, so as not to block Netty's threads. `TeamQuotas`, and the two filters that call it, are the classes to change. `docker compose --profile distributed up -d` starts a local Redis.
- [ ] **Add a fallback model.** When the circuit breaker opens, `FallbackController` can call a model hosted on vLLM or Ollama, through their OpenAI-compatible API, instead of returning an error. Map the model names, and tell the client which model answered.
- [ ] **Get the secrets from a vault.** Load `MISTRAL_API_KEY` from HashiCorp Vault or AWS Secrets Manager, with Spring Cloud Vault or Spring Cloud AWS, and plan its rotation.
- [ ] **Isolate the Actuator.** It has no authentication here. Set `management.server.port` to a port that only Prometheus can reach.
- [ ] **Terminate TLS** in front of the gateway: the team keys travel in headers.
- [ ] **Limit failed authentications** upstream of the gateway, because the quotas only start after authentication.
- [ ] **Set alerts** on the cost per team, on the rate of `429` and `5xx`, and on `ai_gateway_usage_missing_total`.

## Sources

- [Spring Cloud Gateway reference](https://docs.spring.io/spring-cloud-gateway/reference/)
- [Spring Cloud supported versions](https://github.com/spring-cloud/spring-cloud-release/wiki/Supported-Versions)
- [Bucket4j reference](https://bucket4j.com/)
- [Resilience4j TimeLimiter](https://resilience4j.readme.io/docs/timeout)
- [Mistral chat completions](https://docs.mistral.ai/inference/conversations/chat-completion)
- [Mistral models and their lifecycle](https://docs.mistral.ai/models/overview)
- [Mistral pricing](https://docs.mistral.ai/inference/pricing)
