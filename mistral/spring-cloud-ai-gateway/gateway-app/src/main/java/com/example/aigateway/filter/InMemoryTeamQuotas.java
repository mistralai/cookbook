package com.example.aigateway.filter;

import com.example.aigateway.config.GatewayProperties;
import io.github.bucket4j.Bucket;
import io.github.bucket4j.ConsumptionProbe;
import io.github.bucket4j.EstimationProbe;
import java.util.Map;
import java.util.stream.Collectors;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.stereotype.Component;
import reactor.core.publisher.Mono;

/** For a single instance. A restart resets the quotas. */
@Component
@ConditionalOnProperty(name = "ai-gateway.quotas.store", havingValue = "memory")
class InMemoryTeamQuotas implements TeamQuotas {

    private record Buckets(Bucket requests, Bucket tokens) {}

    private final Map<String, Buckets> buckets;

    InMemoryTeamQuotas(GatewayProperties properties) {
        this.buckets = properties.teams().entrySet().stream().collect(Collectors.toUnmodifiableMap(
                Map.Entry::getKey,
                team -> new Buckets(
                        Bucket.builder().addLimit(TeamQuotas.requestLimit(team.getValue())).build(),
                        Bucket.builder().addLimit(TeamQuotas.tokenLimit(team.getValue())).build())));
    }

    @Override
    public Mono<EstimationProbe> checkTokens(String team) {
        return Mono.fromSupplier(() -> buckets.get(team).tokens().estimateAbilityToConsume(1));
    }

    @Override
    public Mono<ConsumptionProbe> takeRequest(String team) {
        return Mono.fromSupplier(() -> buckets.get(team).requests().tryConsumeAndReturnRemaining(1));
    }

    @Override
    public Mono<Void> chargeTokens(String team, long tokens) {
        return Mono.fromRunnable(() -> buckets.get(team).tokens().consumeIgnoringRateLimits(tokens));
    }
}
