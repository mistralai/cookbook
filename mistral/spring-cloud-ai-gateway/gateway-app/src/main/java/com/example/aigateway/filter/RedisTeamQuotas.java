package com.example.aigateway.filter;

import com.example.aigateway.config.GatewayProperties;
import io.github.bucket4j.Bandwidth;
import io.github.bucket4j.BucketConfiguration;
import io.github.bucket4j.ConsumptionProbe;
import io.github.bucket4j.EstimationProbe;
import io.github.bucket4j.distributed.AsyncBucketProxy;
import io.github.bucket4j.distributed.ExpirationAfterWriteStrategy;
import io.github.bucket4j.distributed.proxy.AsyncProxyManager;
import io.github.bucket4j.redis.lettuce.Bucket4jLettuce;
import io.lettuce.core.ClientOptions;
import io.lettuce.core.RedisClient;
import io.lettuce.core.TimeoutOptions;
import io.lettuce.core.codec.ByteArrayCodec;
import io.lettuce.core.codec.RedisCodec;
import io.lettuce.core.codec.StringCodec;
import java.time.Duration;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.function.Supplier;
import java.util.stream.Collectors;
import org.springframework.beans.factory.DisposableBean;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.stereotype.Component;
import reactor.core.publisher.Mono;
import reactor.core.scheduler.Schedulers;

/**
 * Shared by all the instances. Bucket4j updates each bucket with a compare-and-swap, so two instances cannot both
 * take the last slot. Every call is asynchronous: a blocking one would stall one of Netty's few threads.
 */
@Component
@ConditionalOnProperty(name = "ai-gateway.quotas.store", havingValue = "redis")
class RedisTeamQuotas implements TeamQuotas, DisposableBean {

    /** Redis answers in about a millisecond. Past this delay, it is considered down. */
    private static final Duration TIMEOUT = Duration.ofSeconds(1);

    private record Buckets(AsyncBucketProxy requests, AsyncBucketProxy tokens) {}

    private final RedisClient client;
    private final Map<String, Buckets> buckets;

    /** Connects right away: a wrong URL stops the startup. */
    RedisTeamQuotas(GatewayProperties properties) {
        client = RedisClient.create(properties.quotas().redisUrl().toString());
        client.setOptions(ClientOptions.builder()
                // By default, Lettuce keeps the commands until Redis is back, and the requests would pile up.
                .disconnectedBehavior(ClientOptions.DisconnectedBehavior.REJECT_COMMANDS)
                .timeoutOptions(TimeoutOptions.enabled(TIMEOUT))
                .build());
        AsyncProxyManager<String> manager = Bucket4jLettuce
                .casBasedBuilder(client.connect(RedisCodec.of(StringCodec.UTF8, ByteArrayCodec.INSTANCE)))
                .requestTimeout(TIMEOUT)
                // A full bucket is the same as no bucket: Redis forgets the teams that no longer call.
                .expirationAfterWrite(
                        ExpirationAfterWriteStrategy.basedOnTimeForRefillingBucketUpToMax(Duration.ofMinutes(1)))
                .build()
                .asAsync();
        this.buckets = properties.teams().entrySet().stream().collect(Collectors.toUnmodifiableMap(
                Map.Entry::getKey,
                team -> new Buckets(
                        bucket(manager, team.getKey(), "requests", TeamQuotas.requestLimit(team.getValue())),
                        bucket(manager, team.getKey(), "tokens", TeamQuotas.tokenLimit(team.getValue())))));
    }

    /** The limit is part of the key: Redis stores it with the bucket, and would ignore a new value until it expires. */
    private static AsyncBucketProxy bucket(
            AsyncProxyManager<String> manager, String team, String kind, Bandwidth limit) {
        String key = "ai-gateway:quota:" + team + ":" + kind + ":" + limit.getCapacity();
        BucketConfiguration configuration = BucketConfiguration.builder().addLimit(limit).build();
        return manager.getProxy(key, () -> CompletableFuture.completedFuture(configuration));
    }

    @Override
    public Mono<EstimationProbe> checkTokens(String team) {
        return call(() -> buckets.get(team).tokens().estimateAbilityToConsume(1));
    }

    @Override
    public Mono<ConsumptionProbe> takeRequest(String team) {
        return call(() -> buckets.get(team).requests().tryConsumeAndReturnRemaining(1));
    }

    @Override
    public Mono<Void> chargeTokens(String team, long tokens) {
        return call(() -> buckets.get(team).tokens().consumeIgnoringRateLimits(tokens)).then();
    }

    /** The rest of the request leaves the thread of the Redis connection, which all the requests share. */
    private static <T> Mono<T> call(Supplier<CompletableFuture<T>> command) {
        return Mono.fromFuture(command).publishOn(Schedulers.parallel());
    }

    @Override
    public void destroy() {
        client.shutdown();
    }
}
