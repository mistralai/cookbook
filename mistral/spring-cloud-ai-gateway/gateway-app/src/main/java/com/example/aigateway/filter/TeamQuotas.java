package com.example.aigateway.filter;

import com.example.aigateway.config.GatewayProperties;
import io.github.bucket4j.Bucket;
import java.time.Duration;
import java.util.Map;
import java.util.stream.Collectors;
import org.springframework.stereotype.Component;

/** Two in-memory buckets per team: RateLimitFilter checks them, TokenUsageMetricsFilter charges the tokens. */
@Component
class TeamQuotas {

    record Quota(Bucket requests, Bucket tokens) {}

    private final Map<String, Quota> quotas;

    TeamQuotas(GatewayProperties properties) {
        this.quotas = properties.teams().entrySet().stream().collect(Collectors.toUnmodifiableMap(
                Map.Entry::getKey,
                team -> new Quota(
                        perMinute(team.getValue().requestsPerMinute()),
                        perMinute(team.getValue().tokensPerMinute()))));
    }

    Quota of(String team) {
        return quotas.get(team);
    }

    /** Refills continuously: with 5 per minute, one slot comes back every 12 seconds. */
    private static Bucket perMinute(long capacity) {
        return Bucket.builder()
                .addLimit(limit -> limit.capacity(capacity).refillGreedy(capacity, Duration.ofMinutes(1)))
                .build();
    }
}
