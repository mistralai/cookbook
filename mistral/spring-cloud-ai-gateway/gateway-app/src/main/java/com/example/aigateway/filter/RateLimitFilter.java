package com.example.aigateway.filter;

import io.github.bucket4j.ConsumptionProbe;
import io.github.bucket4j.EstimationProbe;
import java.util.concurrent.TimeUnit;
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

    private final TeamQuotas quotas;
    private final ErrorResponses errors;

    RateLimitFilter(TeamQuotas quotas, ErrorResponses errors) {
        this.quotas = quotas;
        this.errors = errors;
    }

    @Override
    public Mono<Void> filter(ServerWebExchange exchange, GatewayFilterChain chain) {
        TeamQuotas.Quota quota = quotas.of(GatewayExchange.team(exchange));

        // The cost in tokens is only known after the response. Here, only check that some budget is left, and do it
        // first: a request refused for its tokens must not use up a request slot.
        EstimationProbe tokens = quota.tokens().estimateAbilityToConsume(1);
        if (!tokens.canBeConsumed()) {
            return tooManyRequests(exchange, quota.requests().getAvailableTokens(), tokens.getNanosToWaitForRefill(),
                    "tokens_per_minute_exceeded", "The tokens-per-minute quota of this team is exhausted.");
        }
        ConsumptionProbe request = quota.requests().tryConsumeAndReturnRemaining(1);
        if (!request.isConsumed()) {
            return tooManyRequests(exchange, 0, request.getNanosToWaitForRefill(),
                    "requests_per_minute_exceeded", "The requests-per-minute quota of this team is exhausted.");
        }
        remaining(exchange, request.getRemainingTokens());
        return chain.filter(exchange);
    }

    private Mono<Void> tooManyRequests(
            ServerWebExchange exchange, long remaining, long nanosToWait, String code, String message) {
        // Round up: a client that comes back one second too early gets a second 429.
        long seconds = Math.max(1, TimeUnit.NANOSECONDS.toSeconds(nanosToWait + 999_999_999));
        exchange.getResponse().getHeaders().set(HttpHeaders.RETRY_AFTER, String.valueOf(seconds));
        remaining(exchange, remaining);
        return errors.reject(exchange, HttpStatus.TOO_MANY_REQUESTS, code, message);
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
}
