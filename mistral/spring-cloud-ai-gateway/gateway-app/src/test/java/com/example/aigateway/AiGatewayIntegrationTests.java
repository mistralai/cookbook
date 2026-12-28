package com.example.aigateway;

import static com.github.tomakehurst.wiremock.client.WireMock.aResponse;
import static com.github.tomakehurst.wiremock.client.WireMock.anyRequestedFor;
import static com.github.tomakehurst.wiremock.client.WireMock.anyUrl;
import static com.github.tomakehurst.wiremock.client.WireMock.equalTo;
import static com.github.tomakehurst.wiremock.client.WireMock.matchingJsonPath;
import static com.github.tomakehurst.wiremock.client.WireMock.okJson;
import static com.github.tomakehurst.wiremock.client.WireMock.post;
import static com.github.tomakehurst.wiremock.client.WireMock.postRequestedFor;
import static com.github.tomakehurst.wiremock.client.WireMock.urlEqualTo;
import static com.github.tomakehurst.wiremock.core.WireMockConfiguration.wireMockConfig;
import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.within;
import static org.awaitility.Awaitility.await;

import com.example.aigateway.config.RoutesConfig;
import com.github.tomakehurst.wiremock.junit5.WireMockExtension;
import io.github.resilience4j.circuitbreaker.CircuitBreaker;
import io.github.resilience4j.circuitbreaker.CircuitBreakerRegistry;
import io.micrometer.core.instrument.Counter;
import io.micrometer.core.instrument.MeterRegistry;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.junit.jupiter.api.extension.RegisterExtension;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.micrometer.metrics.test.autoconfigure.AutoConfigureMetrics;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.context.SpringBootTest.WebEnvironment;
import org.springframework.boot.test.system.CapturedOutput;
import org.springframework.boot.test.system.OutputCaptureExtension;
import org.springframework.boot.webtestclient.autoconfigure.AutoConfigureWebTestClient;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpMethod;
import org.springframework.http.MediaType;
import org.springframework.test.context.DynamicPropertyRegistry;
import org.springframework.test.context.DynamicPropertySource;
import org.springframework.test.web.reactive.server.WebTestClient;

/** Runs the whole gateway against a mock of the Mistral API. Needs neither an API key nor network access. */
@SpringBootTest(webEnvironment = WebEnvironment.RANDOM_PORT, properties = {
        "MISTRAL_API_KEY=test-mistral-key",
        "spring.cloud.gateway.server.webflux.httpclient.response-timeout=2s",
        "spring.http.codecs.max-in-memory-size=64KB",
        // A quota lives as long as the application, so tests that exhaust one use a team of their own.
        "ai-gateway.teams.team-test.api-key=test-key",
        "ai-gateway.teams.team-test.requests-per-minute=1000",
        "ai-gateway.teams.team-test.tokens-per-minute=1000000",
        "ai-gateway.teams.team-tokens.api-key=tokens-key",
        "ai-gateway.teams.team-tokens.requests-per-minute=1000",
        "ai-gateway.teams.team-tokens.tokens-per-minute=100",
        "ai-gateway.teams.team-suspended.api-key=suspended-key",
        "ai-gateway.teams.team-suspended.requests-per-minute=1000",
        "ai-gateway.teams.team-suspended.tokens-per-minute=1000",
        "ai-gateway.teams.team-suspended.enabled=false"
})
@AutoConfigureMetrics
@AutoConfigureWebTestClient
@ExtendWith(OutputCaptureExtension.class)
class AiGatewayIntegrationTests {

    private static final String CHAT = "/v1/chat/completions";
    private static final String SMALL = "mistral-small-latest";
    private static final String LARGE = "mistral-large-latest";

    @RegisterExtension
    static final WireMockExtension mistral = WireMockExtension.newInstance()
            .options(wireMockConfig().dynamicPort())
            .build();

    @DynamicPropertySource
    static void upstream(DynamicPropertyRegistry registry) {
        registry.add("MISTRAL_BASE_URL", mistral::baseUrl);
    }

    @Autowired
    WebTestClient client;
    @Autowired
    MeterRegistry meters;
    @Autowired
    CircuitBreakerRegistry circuitBreakers;

    @BeforeEach
    void mockCompletion() {
        circuitBreakers.getAllCircuitBreakers().forEach(CircuitBreaker::reset);
        mistral.stubFor(post(CHAT).willReturn(okJson(completion(12, 34))));
    }

    // Authentication

    @Test
    void rejectsRequestWithoutInternalKey() {
        client.post().uri(CHAT)
                .header("X-Team-Id", "team-test")
                .contentType(MediaType.APPLICATION_JSON)
                .bodyValue(chat(SMALL, "Hello"))
                .exchange()
                .expectStatus().isUnauthorized()
                .expectHeader().exists("X-Request-Id")
                .expectBody()
                .jsonPath("$.object").isEqualTo("error")
                .jsonPath("$.code").isEqualTo("invalid_credentials");
        assertNothingReachedMistral();
    }

    @Test
    void rejectsKeyOfAnotherTeamAndSuspendedTeam() {
        send("team-test", "tokens-key", null, chat(SMALL, "Hello")).expectStatus().isUnauthorized();
        send("team-suspended", "suspended-key", null, chat(SMALL, "Hello")).expectStatus().isForbidden();
        assertNothingReachedMistral();
    }

    // Routing and credentials

    @ParameterizedTest
    @CsvSource({"low," + SMALL, "high," + LARGE})
    void routesByComplexityAndSwapsCredentials(String complexity, String model) {
        send(complexity, chat(null, "Hello")).expectStatus().isOk();

        mistral.verify(1, postRequestedFor(urlEqualTo(CHAT))
                .withRequestBody(matchingJsonPath("$.model", equalTo(model)))
                .withHeader("Authorization", equalTo("Bearer test-mistral-key"))
                .withoutHeader("X-Internal-Api-Key")
                .withoutHeader("X-Team-Id")
                .withoutHeader("X-Complexity")
                .withoutHeader("Accept-Encoding")
                .withoutHeader("X-Forwarded-For"));
    }

    @Test
    void explicitModelWinsOverComplexity() {
        send("low", chat(LARGE, "Hello")).expectStatus().isOk();
        mistral.verify(postRequestedFor(anyUrl()).withRequestBody(matchingJsonPath("$.model", equalTo(LARGE))));
    }

    @Test
    void replacesAuthorizationHeaderOfTheClient() {
        client.post().uri(CHAT)
                .header("X-Team-Id", "team-test")
                .header("X-Internal-Api-Key", "test-key")
                .header("Authorization", "Bearer client-key")
                .contentType(MediaType.APPLICATION_JSON)
                .bodyValue(chat(SMALL, "Hello"))
                .exchange().expectStatus().isOk();
        mistral.verify(postRequestedFor(anyUrl()).withHeader("Authorization", equalTo("Bearer test-mistral-key")));
    }

    @Test
    void rejectsModelOutsideAllowlist() {
        send(null, chat("some-other-model", "Hello"))
                .expectStatus().isBadRequest()
                .expectBody().jsonPath("$.code").isEqualTo("model_not_allowed");
        assertNothingReachedMistral();
    }

    @Test
    void rejectsRequestsItCannotGovern() {
        send(null, chat(null, "Hello")).expectStatus().isBadRequest()
                .expectBody().jsonPath("$.code").isEqualTo("model_required");
        send("extreme", chat(null, "Hello")).expectStatus().isBadRequest()
                .expectBody().jsonPath("$.code").isEqualTo("invalid_complexity");
        send(null, "{not json").expectStatus().isBadRequest()
                .expectBody().jsonPath("$.code").isEqualTo("invalid_json");
        send(null, chat(SMALL, "x".repeat(70_000))).expectStatus().isEqualTo(413);
        client.post().uri(CHAT)
                .header("X-Team-Id", "team-test")
                .header("X-Internal-Api-Key", "test-key")
                .contentType(MediaType.TEXT_PLAIN)
                .bodyValue(chat("some-other-model", "Hello"))
                .exchange().expectStatus().isEqualTo(415);
        assertNothingReachedMistral();
    }

    // Personal data

    @Test
    void masksEmailBeforeItLeaves() {
        send(null, chat(SMALL, "Write to jane.doe+work@mail.example.com, or call +33 6 12 34 56 78."))
                .expectStatus().isOk();
        mistral.verify(postRequestedFor(anyUrl()).withRequestBody(matchingJsonPath("$.messages[0].content",
                equalTo("Write to [EMAIL_REDACTED], or call [PHONE_REDACTED]."))));
    }

    @Test
    void masksTextPartsAndLeavesOtherNumbersAlone() {
        String kept = "Order 4815162342 of 2026-12-28, 1 250 000 tokens, 192.168.10.12";
        send(null, """
                {"model": "%s", "messages": [{"role": "user", "content": [
                  {"type": "text", "text": "%s"},
                  {"type": "text", "text": "(555) 123-4567 or 0612345678 or +1 (555) 123-4567"}]}]}
                """.formatted(SMALL, kept)).expectStatus().isOk();
        mistral.verify(postRequestedFor(anyUrl())
                .withRequestBody(matchingJsonPath("$.messages[0].content[0].text", equalTo(kept)))
                .withRequestBody(matchingJsonPath("$.messages[0].content[1].text",
                        equalTo("[PHONE_REDACTED] or [PHONE_REDACTED] or [PHONE_REDACTED]"))));
    }

    @Test
    void neverLogsPromptsNorKeys(CapturedOutput output) {
        client.post().uri(CHAT)
                .header("X-Request-Id", "trace-me")
                .header("X-Team-Id", "team-test")
                .header("X-Internal-Api-Key", "test-key")
                .contentType(MediaType.APPLICATION_JSON)
                .bodyValue(chat(SMALL, "a very private question"))
                .exchange()
                .expectStatus().isOk()
                .expectHeader().valueEquals("X-Request-Id", "trace-me");

        await().atMost(Duration.ofSeconds(5)).untilAsserted(() -> assertThat(output.getOut().lines())
                .anyMatch(line -> line.contains("request completed") && line.contains("\"requestId\":\"trace-me\"")));
        assertThat(output.getAll()).doesNotContain("private question", "test-key", "test-mistral-key");
    }

    @Test
    void keepsHeadersOfTheUpstreamToItself(CapturedOutput output) {
        mistral.stubFor(post(CHAT).willReturn(okJson(completion(1, 1))
                .withHeader("Set-Cookie", "__cf_bm=secret; Domain=mistral.ai")
                .withHeader("mistral-correlation-id", "correlation-1")
                .withHeader("x-kong-request-id", "kong-1")
                .withHeader("x-ratelimit-limit-tokens-minute", "2000000")
                .withHeader("X-RateLimit-Remaining", "1999")
                .withHeader("Server", "cloudflare")
                .withHeader("Cache-Control", "no-store")));

        HttpHeaders headers = send("low", chat(null, "Hello")).expectStatus().isOk()
                .expectBody().returnResult().getResponseHeaders();

        assertThat(headers.headerNames()).map(String::toLowerCase).containsExactlyInAnyOrder(
                "content-type", "transfer-encoding", "cache-control", "x-request-id", "x-ratelimit-remaining");
        assertThat(headers.get("X-RateLimit-Remaining")).hasSize(1).doesNotContain("1999");
        await().atMost(Duration.ofSeconds(5)).untilAsserted(() -> assertThat(output.getOut())
                .contains("\"upstreamId\":\"correlation-1\""));
    }

    // Quotas

    @Test
    void enforcesRequestsPerMinute() {
        for (int remaining = 4; remaining >= 0; remaining--) {
            send("team-alpha", "alpha-secret-key", "low", chat(null, "Hello"))
                    .expectStatus().isOk()
                    .expectHeader().valueEquals("X-RateLimit-Remaining", String.valueOf(remaining));
        }
        send("team-alpha", "alpha-secret-key", "low", chat(null, "Hello"))
                .expectStatus().isEqualTo(429)
                .expectHeader().valueEquals("X-RateLimit-Remaining", "0")
                .expectHeader().value(HttpHeaders.RETRY_AFTER,
                        seconds -> assertThat(Integer.parseInt(seconds)).isBetween(1, 12))
                .expectBody().jsonPath("$.code").isEqualTo("requests_per_minute_exceeded");

        mistral.verify(5, postRequestedFor(urlEqualTo(CHAT)));
        assertThat(count("ai_gateway_requests_total", "team-alpha", "none", "status", "429")).isEqualTo(1);
    }

    @Test
    void chargesTokensToTheTokensPerMinuteQuota() {
        mistral.stubFor(post(CHAT).willReturn(okJson(completion(50, 250))));
        send("team-tokens", "tokens-key", null, chat(SMALL, "Hello")).expectStatus().isOk();

        // 300 tokens spent out of 100: the bucket is 200 below zero, and refills by 100 per minute.
        await().atMost(Duration.ofSeconds(5)).untilAsserted(() ->
                send("team-tokens", "tokens-key", null, chat(SMALL, "Hello"))
                        .expectStatus().isEqualTo(429)
                        .expectHeader().value(HttpHeaders.RETRY_AFTER,
                                seconds -> assertThat(Integer.parseInt(seconds)).isBetween(100, 121))
                        .expectBody().jsonPath("$.code").isEqualTo("tokens_per_minute_exceeded"));
    }

    // Metrics

    @Test
    void countsTokensAndCostOfJsonResponse() {
        double prompt = count("ai_gateway_tokens_prompt_total", "team-test", LARGE);
        double completion = count("ai_gateway_tokens_completion_total", "team-test", LARGE);
        double cost = count("ai_gateway_estimated_cost_usd_total", "team-test", LARGE);
        double requests = count("ai_gateway_requests_total", "team-test", LARGE, "status", "200");

        send("high", chat(null, "Hello")).expectStatus().isOk().expectBody().json(completion(12, 34));

        await().atMost(Duration.ofSeconds(5)).untilAsserted(() -> {
            assertThat(count("ai_gateway_tokens_prompt_total", "team-test", LARGE) - prompt).isEqualTo(12);
            assertThat(count("ai_gateway_tokens_completion_total", "team-test", LARGE) - completion).isEqualTo(34);
            assertThat(count("ai_gateway_estimated_cost_usd_total", "team-test", LARGE) - cost)
                    .isCloseTo((12 * 0.70 + 34 * 2.10) / 1_000_000, within(1e-12));
            assertThat(count("ai_gateway_requests_total", "team-test", LARGE, "status", "200") - requests).isEqualTo(1);
        });
    }

    @Test
    void countsTokensOfEventStreamSplitAnywhere() {
        String model = "mistral-5-flash";
        String stream = """
                data: {"choices":[{"index":0,"delta":{"content":"Déjà"},"finish_reason":null}],"usage":null}

                data: {"choices":[{"index":0,"delta":{"content":" vu"},"finish_reason":"stop"}],"usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}}

                data: [DONE]

                """;
        // 20 chunks of equal size: they cut through events, and through the usage object.
        mistral.stubFor(post(CHAT).willReturn(aResponse()
                .withHeader("Content-Type", "text/event-stream; charset=utf-8")
                .withBody(stream)
                .withChunkedDribbleDelay(20, 400)));

        byte[] received = send(null, chat(model, "Hello"))
                .expectStatus().isOk()
                .expectHeader().contentTypeCompatibleWith(MediaType.TEXT_EVENT_STREAM)
                .expectBody(byte[].class).returnResult().getResponseBody();

        assertThat(received).asString(StandardCharsets.UTF_8).isEqualTo(stream);
        await().atMost(Duration.ofSeconds(5)).untilAsserted(() -> {
            assertThat(count("ai_gateway_tokens_prompt_total", "team-test", model)).isEqualTo(7);
            assertThat(count("ai_gateway_tokens_completion_total", "team-test", model)).isEqualTo(3);
        });
    }

    @Test
    void exposesMetricsToPrometheus() {
        send("low", chat(null, "Hello")).expectStatus().isOk();
        await().atMost(Duration.ofSeconds(5)).untilAsserted(() ->
                client.mutate().codecs(codecs -> codecs.defaultCodecs().maxInMemorySize(1024 * 1024)).build()
                        .get().uri("/actuator/prometheus").exchange()
                        .expectStatus().isOk()
                        .expectBody(String.class)
                        .value(body -> assertThat(body).contains(
                                "ai_gateway_requests_total{",
                                "ai_gateway_tokens_prompt_total{",
                                "ai_gateway_tokens_completion_total{",
                                "ai_gateway_estimated_cost_usd_total{",
                                "ai_gateway_request_duration_seconds_count{")));
    }

    // Failures of the upstream

    @Test
    void waitsForSlowModel() {
        // Slower than the one-second default of Resilience4j's time limiter
        mistral.stubFor(post(CHAT).willReturn(okJson(completion(1, 1)).withFixedDelay(1_300)));
        send("low", chat(null, "Hello")).expectStatus().isOk();
    }

    @Test
    void translatesUpstreamFailures() {
        mistral.stubFor(post(CHAT).willReturn(aResponse().withStatus(500).withBody("internal details")));
        send("low", chat(null, "Hello")).expectStatus().isEqualTo(502)
                .expectBody().jsonPath("$.code").isEqualTo("upstream_error");

        mistral.stubFor(post(CHAT).willReturn(okJson(completion(1, 1)).withFixedDelay(3_000)));
        send("low", chat(null, "Hello")).expectStatus().isEqualTo(504)
                .expectBody().jsonPath("$.code").isEqualTo("upstream_timeout");

        circuitBreakers.circuitBreaker(RoutesConfig.CIRCUIT_BREAKER).transitionToOpenState();
        send("low", chat(null, "Hello")).expectStatus().isEqualTo(503)
                .expectBody().jsonPath("$.code").isEqualTo("upstream_unavailable");
    }

    @Test
    void passesUpstreamRateLimitThrough() {
        mistral.stubFor(post(CHAT).willReturn(aResponse().withStatus(429).withHeader("Retry-After", "7")));
        send("low", chat(null, "Hello")).expectStatus().isEqualTo(429)
                .expectHeader().valueEquals(HttpHeaders.RETRY_AFTER, "7");
    }

    // Exposed endpoints

    @ParameterizedTest
    @CsvSource({"GET, /v1/files", "GET, /v1/models", "DELETE, /v1/files/some-file", "GET, /v1/chat/completions/../files"})
    void exposesNothingButChatCompletions(String method, String path) {
        client.method(HttpMethod.valueOf(method)).uri(path)
                .header("X-Team-Id", "team-test")
                .header("X-Internal-Api-Key", "test-key")
                .exchange()
                .expectStatus().isNotFound();
        mistral.verify(0, anyRequestedFor(anyUrl()));
    }

    /** Matters if the path is widened: the teams share one account. */
    @Test
    void neverForwardsDelete() {
        client.delete().uri(CHAT)
                .header("X-Team-Id", "team-test")
                .header("X-Internal-Api-Key", "test-key")
                .exchange()
                .expectStatus().isEqualTo(405)
                .expectBody().jsonPath("$.code").isEqualTo("method_not_allowed");
        mistral.verify(0, anyRequestedFor(anyUrl()));
    }

    // Helpers

    private WebTestClient.ResponseSpec send(String complexity, String body) {
        return send("team-test", "test-key", complexity, body);
    }

    private WebTestClient.ResponseSpec send(String team, String key, String complexity, String body) {
        return client.post().uri(CHAT)
                .header("X-Team-Id", team)
                .header("X-Internal-Api-Key", key)
                .headers(headers -> {
                    if (complexity != null) {
                        headers.set("X-Complexity", complexity);
                    }
                })
                .contentType(MediaType.APPLICATION_JSON)
                .bodyValue(body)
                .exchange();
    }

    private static String chat(String model, String content) {
        String modelField = model == null ? "" : "\"model\": \"" + model + "\", ";
        return "{" + modelField + "\"messages\": [{\"role\": \"user\", \"content\": \"" + content + "\"}]}";
    }

    private static String completion(int promptTokens, int completionTokens) {
        return """
                {"id": "cmpl-1", "object": "chat.completion",
                 "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hi"}, "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": %d, "completion_tokens": %d, "total_tokens": %d}}
                """.formatted(promptTokens, completionTokens, promptTokens + completionTokens);
    }

    private double count(String name, String team, String model, String... moreTags) {
        Counter counter = meters.find(name).tags("team", team, "model", model).tags(moreTags).counter();
        return counter == null ? 0 : counter.count();
    }

    private static void assertNothingReachedMistral() {
        mistral.verify(0, postRequestedFor(anyUrl()));
    }
}
