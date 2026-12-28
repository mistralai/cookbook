package com.example.aigateway.filter;

import com.example.aigateway.config.GatewayProperties;
import io.github.bucket4j.Bandwidth;
import io.github.bucket4j.ConsumptionProbe;
import io.github.bucket4j.EstimationProbe;
import java.time.Duration;
import reactor.core.publisher.Mono;

/**
 * Two buckets per team, one for the requests and one for the tokens: RateLimitFilter checks them,
 * TokenUsageMetricsFilter charges the tokens. The property {@code ai-gateway.quotas.store} chooses where they live.
 */
interface TeamQuotas {

    /** Tells if some token budget is left, without using any. */
    Mono<EstimationProbe> checkTokens(String team);

    /** Uses one request slot, if there is one. */
    Mono<ConsumptionProbe> takeRequest(String team);

    /** The tokens are already spent, so the bucket may go below zero. The team then waits for it to recover. */
    Mono<Void> chargeTokens(String team, long tokens);

    static Bandwidth requestLimit(GatewayProperties.Team team) {
        return perMinute(team.requestsPerMinute());
    }

    static Bandwidth tokenLimit(GatewayProperties.Team team) {
        return perMinute(team.tokensPerMinute());
    }

    /** Refills continuously: with 5 per minute, one slot comes back every 12 seconds. */
    private static Bandwidth perMinute(long capacity) {
        return Bandwidth.builder().capacity(capacity).refillGreedy(capacity, Duration.ofMinutes(1)).build();
    }
}
