package com.example.aigateway.filter;

import com.example.aigateway.config.GatewayProperties;
import java.util.concurrent.TimeUnit;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.cloud.gateway.filter.GatewayFilterChain;
import org.springframework.cloud.gateway.filter.GlobalFilter;
import org.springframework.core.Ordered;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Component;
import org.springframework.web.server.ServerWebExchange;
import reactor.core.publisher.Mono;

/** Position 3: enforces the requests-per-minute and tokens-per-minute quotas of the team. */
@Component
public class RateLimitFilter implements GlobalFilter, Ordered {

    static final String REMAINING_HEADER = "X-RateLimit-Remaining";

    private static final Logger log = LoggerFactory.getLogger(RateLimitFilter.class);

    private final GatewayProperties properties;
    private final TeamQuotas quotas;
    private final ErrorResponses errors;

    RateLimitFilter(GatewayProperties properties, TeamQuotas quotas, ErrorResponses errors) {
        this.properties = properties;
        this.quotas = quotas;
        this.errors = errors;
    }

    @Override
    public Mono<Void> filter(ServerWebExchange exchange, GatewayFilterChain chain) {
        // Errors are handled before the rest of the chain runs: only those of the quota store count here.
        return decide(GatewayExchange.team(exchange))
                .onErrorResume(e -> Mono.just(storeUnavailable(e)))
                .flatMap(decision -> switch (decision) {
                    case Accepted accepted -> {
                        if (accepted.remaining() != null) {
                            remaining(exchange, accepted.remaining());
                        }
                        yield chain.filter(exchange);
                    }
                    case QuotaExceeded exceeded -> tooManyRequests(exchange, exceeded);
                    case StoreUnavailable unavailable -> errors.reject(exchange, HttpStatus.SERVICE_UNAVAILABLE,
                            "quota_store_unavailable", "The quotas cannot be checked. Retry later.");
                });
    }

    private Mono<Decision> decide(String team) {
        // The cost in tokens is only known after the response. Here, only check that some budget is left, and do it
        // first: a request refused for its tokens must not use up a request slot.
        return quotas.checkTokens(team).flatMap(tokens -> {
            if (!tokens.canBeConsumed()) {
                return Mono.just(new QuotaExceeded(tokens.getNanosToWaitForRefill(),
                        "tokens_per_minute_exceeded", "The tokens-per-minute quota of this team is exhausted."));
            }
            return quotas.takeRequest(team).map(request -> request.isConsumed()
                    ? new Accepted(request.getRemainingTokens())
                    : new QuotaExceeded(request.getNanosToWaitForRefill(),
                            "requests_per_minute_exceeded", "The requests-per-minute quota of this team is exhausted."));
        });
    }

    private Decision storeUnavailable(Throwable error) {
        boolean allow = properties.quotas().allowWhenUnavailable();
        log.atError().addKeyValue("cause", error.getClass().getSimpleName()).addKeyValue("allowed", allow)
                .log("quota store unavailable");
        return allow ? new Accepted(null) : new StoreUnavailable();
    }

    private Mono<Void> tooManyRequests(ServerWebExchange exchange, QuotaExceeded exceeded) {
        // Round up: a client that comes back one second too early gets a second 429.
        long seconds = Math.max(1, TimeUnit.NANOSECONDS.toSeconds(exceeded.nanosToWait() + 999_999_999));
        exchange.getResponse().getHeaders().set(HttpHeaders.RETRY_AFTER, String.valueOf(seconds));
        remaining(exchange, 0);
        return errors.reject(exchange, HttpStatus.TOO_MANY_REQUESTS, exceeded.code(), exceeded.message());
    }

    /** Set at commit time, so that it replaces a header of the same name sent by the upstream. */
    private static void remaining(ServerWebExchange exchange, long requests) {
        exchange.getResponse().beforeCommit(() -> {
            exchange.getResponse().getHeaders().set(REMAINING_HEADER, String.valueOf(requests));
            return Mono.empty();
        });
    }

    @Override
    public int getOrder() {
        return GatewayExchange.RATE_LIMIT_ORDER;
    }

    private sealed interface Decision {}

    /** @param remaining the request slots left, or null if unknown */
    private record Accepted(Long remaining) implements Decision {}

    private record QuotaExceeded(long nanosToWait, String code, String message) implements Decision {}

    private record StoreUnavailable() implements Decision {}
}
