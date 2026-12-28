package com.example.aigateway.filter;

import static org.assertj.core.api.Assertions.assertThat;

import com.example.aigateway.config.GatewayProperties;
import com.example.aigateway.config.GatewayProperties.Quotas;
import io.github.bucket4j.ConsumptionProbe;
import io.github.bucket4j.EstimationProbe;
import io.micrometer.core.instrument.simple.SimpleMeterRegistry;
import java.net.URI;
import java.util.concurrent.atomic.AtomicBoolean;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.springframework.mock.http.server.reactive.MockServerHttpRequest;
import org.springframework.mock.web.server.MockServerWebExchange;
import reactor.core.publisher.Mono;
import tools.jackson.databind.json.JsonMapper;

class RateLimitFilterTests {

    @ParameterizedTest
    @CsvSource({"false, 503, false", "true, , true"})
    void appliesThePolicyWhenTheStoreIsDown(boolean allowWhenUnavailable, Integer status, boolean forwarded) {
        GatewayProperties properties = new GatewayProperties(null,
                new Quotas(Quotas.Store.REDIS, URI.create("redis://localhost"), allowWhenUnavailable),
                null, null, null, null, null);
        RateLimitFilter filter = new RateLimitFilter(properties, new BrokenQuotas(),
                new ErrorResponses(new JsonMapper(), new SimpleMeterRegistry()));
        MockServerWebExchange exchange = MockServerWebExchange.from(MockServerHttpRequest.post("/v1/chat/completions"));
        AtomicBoolean reached = new AtomicBoolean();

        filter.filter(exchange, next -> Mono.fromRunnable(() -> reached.set(true))).block();

        assertThat(reached.get()).isEqualTo(forwarded);
        assertThat(exchange.getResponse().getStatusCode() == null
                ? null : exchange.getResponse().getStatusCode().value()).isEqualTo(status);
    }

    private static final class BrokenQuotas implements TeamQuotas {

        @Override
        public Mono<EstimationProbe> checkTokens(String team) {
            return Mono.error(new IllegalStateException("store down"));
        }

        @Override
        public Mono<ConsumptionProbe> takeRequest(String team) {
            return Mono.error(new IllegalStateException("store down"));
        }

        @Override
        public Mono<Void> chargeTokens(String team, long tokens) {
            return Mono.error(new IllegalStateException("store down"));
        }
    }
}
