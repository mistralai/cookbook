package com.example.aigateway.filter;

import com.example.aigateway.config.GatewayProperties;
import io.micrometer.core.instrument.MeterRegistry;
import io.micrometer.core.instrument.Timer;
import java.nio.ByteBuffer;
import java.util.List;
import org.reactivestreams.Publisher;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.cloud.gateway.filter.GatewayFilterChain;
import org.springframework.cloud.gateway.filter.GlobalFilter;
import org.springframework.core.Ordered;
import org.springframework.core.io.buffer.DataBuffer;
import org.springframework.http.HttpMethod;
import org.springframework.http.HttpStatusCode;
import org.springframework.http.MediaType;
import org.springframework.http.server.reactive.ServerHttpResponse;
import org.springframework.http.server.reactive.ServerHttpResponseDecorator;
import org.springframework.stereotype.Component;
import org.springframework.web.server.ServerWebExchange;
import reactor.core.publisher.Flux;
import reactor.core.publisher.Mono;
import reactor.core.publisher.SignalType;
import tools.jackson.databind.json.JsonMapper;

/**
 * Position 6: reads the token usage of the response, feeds the metrics and charges the tokens-per-minute quota.
 *
 * <p>The response is observed, never modified nor held back: each buffer goes to the client as soon as it arrives.
 */
@Component
public class TokenUsageMetricsFilter implements GlobalFilter, Ordered {

    static final String REQUESTS = "ai_gateway_requests_total";
    static final String DURATION = "ai_gateway_request_duration_seconds";
    static final String PROMPT_TOKENS = "ai_gateway_tokens_prompt_total";
    static final String COMPLETION_TOKENS = "ai_gateway_tokens_completion_total";
    static final String COST = "ai_gateway_estimated_cost_usd_total";
    static final String USAGE_MISSING = "ai_gateway_usage_missing_total";

    private static final Logger log = LoggerFactory.getLogger(TokenUsageMetricsFilter.class);

    private final GatewayProperties properties;
    private final TeamQuotas quotas;
    private final MeterRegistry meters;
    private final JsonMapper json;

    TokenUsageMetricsFilter(
            GatewayProperties properties, TeamQuotas quotas, MeterRegistry meters, JsonMapper json) {
        this.properties = properties;
        this.quotas = quotas;
        this.meters = meters;
        this.json = json;

        startCountersAtZero();
    }

    /** Prometheus cannot see the first increase of a counter that did not exist before, such as the first 429. */
    private void startCountersAtZero() {
        meters.counter(REQUESTS, "team", "unknown", "model", "none", "status", "401");
        for (String team : properties.teams().keySet()) {
            meters.counter(REQUESTS, "team", team, "model", "none", "status", "429");
            for (String model : properties.allowedModels()) {
                meters.counter(REQUESTS, "team", team, "model", model, "status", "200");
                for (String counter : List.of(PROMPT_TOKENS, COMPLETION_TOKENS, COST, USAGE_MISSING)) {
                    meters.counter(counter, "team", team, "model", model);
                }
            }
        }
    }

    @Override
    public Mono<Void> filter(ServerWebExchange exchange, GatewayFilterChain chain) {
        Timer.Sample timer = Timer.start(meters);
        ObservedResponse response = new ObservedResponse(exchange.getResponse());
        // doFinally also runs when the client disconnects in the middle of a stream.
        return chain.filter(exchange.mutate().response(response).build())
                .doFinally(signal -> record(exchange, response, timer, signal));
    }

    private void record(ServerWebExchange exchange, ObservedResponse response, Timer.Sample timer, SignalType signal) {
        String team = GatewayExchange.team(exchange);
        String model = GatewayExchange.model(exchange);
        int status = status(response.getStatusCode(), signal);

        meters.counter(REQUESTS, "team", team, "model", model, "status", String.valueOf(status)).increment();
        long nanos = timer.stop(Timer.builder(DURATION).tags("team", team, "model", model)
                .publishPercentileHistogram().register(meters));

        UsageReader.Usage usage = response.reader == null ? null : response.reader.finish();
        if (usage != null) {
            charge(team, model, usage);
        } else if (status < 300 && exchange.getRequest().getMethod() == HttpMethod.POST) {
            // Tokens were probably billed but cannot be counted, for example after a disconnection.
            meters.counter(USAGE_MISSING, "team", team, "model", model).increment();
        }

        log.atInfo()
                .addKeyValue("team", team)
                .addKeyValue("model", model)
                .addKeyValue("status", status)
                .addKeyValue("durationMs", nanos / 1_000_000)
                .addKeyValue("totalTokens", usage == null ? 0 : usage.totalTokens())
                .addKeyValue("upstreamId", GatewayExchange.upstreamId(exchange))
                .log("request completed");
    }

    private void charge(String team, String model, UsageReader.Usage usage) {
        meters.counter(PROMPT_TOKENS, "team", team, "model", model).increment(usage.promptTokens());
        meters.counter(COMPLETION_TOKENS, "team", team, "model", model).increment(usage.completionTokens());
        GatewayProperties.Pricing pricing = properties.pricing().get(model);
        if (pricing != null) {
            meters.counter(COST, "team", team, "model", model)
                    .increment(pricing.cost(usage.promptTokens(), usage.completionTokens()));
        }
        if (usage.totalTokens() > 0) {
            // The client already has its response: nothing waits for this call, which only reports its failure.
            quotas.chargeTokens(team, usage.totalTokens()).contextCapture().subscribe(done -> {}, error ->
                    log.atError().addKeyValue("team", team).addKeyValue("totalTokens", usage.totalTokens())
                            .addKeyValue("cause", error.getClass().getSimpleName())
                            .log("tokens not charged to the quota"));
        }
    }

    private static int status(HttpStatusCode status, SignalType signal) {
        if (status != null) {
            return status.value();
        }
        return switch (signal) {
            case CANCEL -> 499; // The client left before any response, in the convention of nginx
            case ON_ERROR -> 500;
            default -> 200;
        };
    }

    @Override
    public int getOrder() {
        return GatewayExchange.TOKEN_USAGE_METRICS_ORDER;
    }

    private final class ObservedResponse extends ServerHttpResponseDecorator {

        private volatile UsageReader reader;

        ObservedResponse(ServerHttpResponse delegate) {
            super(delegate);
        }

        /** Called for complete responses. */
        @Override
        public Mono<Void> writeWith(Publisher<? extends DataBuffer> body) {
            return super.writeWith(observe(body));
        }

        /** Called for event streams, where every buffer is flushed on its own. */
        @Override
        public Mono<Void> writeAndFlushWith(Publisher<? extends Publisher<? extends DataBuffer>> body) {
            return super.writeAndFlushWith(Flux.from(body).map(this::observe));
        }

        private Flux<DataBuffer> observe(Publisher<? extends DataBuffer> body) {
            if (reader == null) {
                MediaType type = getHeaders().getContentType();
                boolean eventStream = type != null && type.isCompatibleWith(MediaType.TEXT_EVENT_STREAM);
                boolean document = type != null && type.isCompatibleWith(MediaType.APPLICATION_JSON);
                if (!eventStream && !document) {
                    return Flux.from(body);
                }
                reader = new UsageReader(json, eventStream);
            }
            UsageReader target = reader;
            return Flux.<DataBuffer>from(body).doOnNext(buffer -> {
                // Copies the bytes without moving the read position: the client still gets all of them.
                ByteBuffer copy = ByteBuffer.allocate(buffer.readableByteCount());
                buffer.toByteBuffer(copy);
                target.accept(copy.array());
            });
        }
    }
}
