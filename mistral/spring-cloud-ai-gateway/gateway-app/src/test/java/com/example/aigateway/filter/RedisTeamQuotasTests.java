package com.example.aigateway.filter;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.example.aigateway.config.GatewayProperties;
import com.example.aigateway.config.GatewayProperties.Quotas;
import com.example.aigateway.config.GatewayProperties.Team;
import io.github.bucket4j.ConsumptionProbe;
import io.github.bucket4j.EstimationProbe;
import java.net.URI;
import java.time.Duration;
import java.util.Map;
import java.util.concurrent.TimeUnit;
import org.junit.jupiter.api.Test;
import org.testcontainers.containers.GenericContainer;
import org.testcontainers.junit.jupiter.Container;
import org.testcontainers.junit.jupiter.Testcontainers;
import reactor.core.publisher.Flux;

/** Runs against a real Redis, in a container. Skipped when Docker is not running. */
@Testcontainers(disabledWithoutDocker = true)
class RedisTeamQuotasTests {

    private static final Duration WAIT = Duration.ofSeconds(10);

    /** One container per test, since one of them stops it. */
    @Container
    private final GenericContainer<?> redis = new GenericContainer<>("redis:8.12.2-alpine").withExposedPorts(6379);

    @Test
    void twoInstancesShareTheRequestQuota() {
        RedisTeamQuotas first = instance(20, 1000);
        RedisTeamQuotas second = instance(20, 1000);
        try {
            // 100 requests at once, spread over two instances, for 20 slots
            Long accepted = Flux.range(0, 100)
                    .flatMap(i -> (i % 2 == 0 ? first : second).takeRequest("team"), 100)
                    .filter(ConsumptionProbe::isConsumed)
                    .count().block(WAIT);
            // One slot comes back every 3 seconds, so a slow machine can see a few more.
            assertThat(accepted).isBetween(20L, 23L);
        } finally {
            first.destroy();
            second.destroy();
        }
    }

    @Test
    void tokensChargedByOneInstanceBlockTheOtherEvenAfterRestart() {
        RedisTeamQuotas first = instance(20, 100);
        first.chargeTokens("team", 300).block(WAIT);
        first.destroy();

        RedisTeamQuotas second = instance(20, 100);
        try {
            EstimationProbe probe = second.checkTokens("team").block(WAIT);
            assertThat(probe.canBeConsumed()).isFalse();
            // 200 tokens below zero, at 100 per minute
            assertThat(TimeUnit.NANOSECONDS.toSeconds(probe.getNanosToWaitForRefill())).isBetween(100L, 121L);
        } finally {
            second.destroy();
        }
    }

    @Test
    void failsFastWhenRedisStops() {
        RedisTeamQuotas quotas = instance(20, 100);
        try {
            quotas.takeRequest("team").block(WAIT);
            redis.stop();
            assertThatThrownBy(() -> quotas.takeRequest("team").block(Duration.ofSeconds(3)))
                    .isNotInstanceOf(IllegalStateException.class); // what block() throws when it waits for too long
        } finally {
            quotas.destroy();
        }
    }

    private RedisTeamQuotas instance(long requestsPerMinute, long tokensPerMinute) {
        URI url = URI.create("redis://" + redis.getHost() + ":" + redis.getMappedPort(6379));
        return new RedisTeamQuotas(new GatewayProperties(
                null,
                new Quotas(Quotas.Store.REDIS, url, false),
                Map.of("team", new Team("key", requestsPerMinute, tokensPerMinute, true)),
                null, null, null, null));
    }
}
