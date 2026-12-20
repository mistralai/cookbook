---
name: spring-boot-4-migration
description: Rules to migrate a Maven application from Spring Boot 3.x to Spring Boot 4.2 (Spring Framework 7.1). Covers versions, starters, modules, packages, configuration properties, Jackson 3, Spring Security 7, Hibernate 7, caching, and tests. Load it before you change a pom.xml, a Spring configuration file, a Spring annotation, a security rule, a JPA entity or query, a cache, or a Spring test.
---

# Spring Boot 3.x to 4.2 migration

Apply a rule only when the project uses what the rule covers.

## Target versions

| Component | Version |
|---|---|
| Spring Boot | 4.2.1 |
| Java | 25 (Spring Boot 4 requires 17 or later) |
| Maven | 3.9 or later |

Spring Boot 4.2.1 manages Spring Framework 7.1, Spring Security 7.2, Jackson 3.1, JUnit 6, Mockito 5, Hibernate ORM 7.4, and Tomcat 11.0. It's based on Jakarta EE 11 and Servlet 6.1.

## Before the migration

- Start from the latest 3.5.x release, with passing tests.
- Fix the deprecation warnings. Spring Boot 4 removes what 3.x deprecated.

## Dependencies

- Pin the Spring Boot version exactly. Don't use `LATEST`, `RELEASE`, a version range, or a snapshot.
- Don't give a version to a dependency that Spring Boot manages. Remove the old version overrides, such as `<jackson.version>`, unless a comment explains why they exist.
- Pin every dependency that Spring Boot doesn't manage to an exact version that supports Spring Boot 4. For Spring Cloud and springdoc, check the project's compatibility table. Ask the user when you can't confirm a version.
- Spring Boot 4 no longer manages Spring Retry and REST Assured. Pin them, or replace Spring Retry with the retry support in Spring Framework 7.
- Replace `hibernate-jpamodelgen` with `hibernate-processor`.
- Testcontainers 2 renames its modules: `postgresql` becomes `testcontainers-postgresql`, and the others follow the same pattern.

## Starters

Spring Boot 4 splits its large jars into one module per technology. The names follow a pattern:

- module: `spring-boot-<technology>`
- root package: `org.springframework.boot.<technology>`
- starter: `spring-boot-starter-<technology>`
- test starter: `spring-boot-starter-<technology>-test`

| Spring Boot 3 | Spring Boot 4 |
|---|---|
| `spring-boot-starter-web` | `spring-boot-starter-webmvc` |
| `spring-boot-starter-web-services` | `spring-boot-starter-webservices` |
| `spring-boot-starter-aop` | `spring-boot-starter-aspectj`, only if the code uses AspectJ annotations |
| `spring-boot-starter-oauth2-client` | `spring-boot-starter-security-oauth2-client` |
| `spring-boot-starter-oauth2-resource-server` | `spring-boot-starter-security-oauth2-resource-server` |
| `spring-boot-starter-oauth2-authorization-server` | `spring-boot-starter-security-oauth2-authorization-server` |
| `spring-security-saml2-service-provider` | `spring-boot-starter-security-saml2` |
| `spring-boot-starter-amqp` with RabbitMQ | `spring-boot-starter-rabbitmq` (since 4.2) |
| `spring-boot-starter-batch` with a database | `spring-boot-starter-batch-jdbc` |
| `spring-context-support` or a cache library alone, such as `caffeine` | `spring-boot-starter-cache`, which replaces `spring-context-support`, and the cache library |
| `flyway-core` or `liquibase-core` alone | `spring-boot-starter-flyway` or `spring-boot-starter-liquibase` |
| `spring-boot-starter-tomcat` for a WAR file | `spring-boot-starter-tomcat-runtime` |
| `spring-boot-starter-test` | the test starter of each technology under test, such as `spring-boot-starter-webmvc-test` |
| `spring-security-test` | `spring-boot-starter-security-test` |

Each test starter brings `spring-boot-starter-test`, so don't declare both.

Undertow isn't supported. Use Tomcat or Jetty, and tell the user, because it changes the server.

On a large application, you can start with `spring-boot-starter-classic` and `spring-boot-starter-test-classic`, which bring every module. Remove them before the end of the migration.

## Packages and annotations

| Spring Boot 3 | Spring Boot 4 |
|---|---|
| `org.springframework.boot.autoconfigure.domain.EntityScan` | `org.springframework.boot.persistence.autoconfigure.EntityScan` |
| `org.springframework.boot.env.EnvironmentPostProcessor` | `org.springframework.boot.EnvironmentPostProcessor` |
| `org.springframework.boot.BootstrapRegistry` | `org.springframework.boot.bootstrap.BootstrapRegistry` |
| `org.springframework.lang.Nullable` | `org.jspecify.annotations.Nullable` |
| `javax.annotation.*`, `javax.inject.*` | `jakarta.annotation.*`, `jakarta.inject.*` |
| `RestTemplate`, `RestTemplateBuilder` | `RestClient`, `RestClient.Builder` |

`RestTemplate` still works in 4.2, where it's deprecated. Replacing it can change error handling, so report it instead of replacing it when no test covers the call.

`HttpHeaders` no longer implements `MultiValueMap`. Replace `containsKey` with `containsHeader`, and use the methods of `HttpHeaders` itself.

## Jackson 3

- `com.fasterxml.jackson.databind` and `com.fasterxml.jackson.core` become `tools.jackson.databind` and `tools.jackson.core`.
- `com.fasterxml.jackson.annotation` doesn't change. Keep the imports of `@JsonProperty`, `@JsonIgnore`, and the other annotations.
- Spring Boot configures a `JsonMapper` bean. Replace a custom `ObjectMapper` bean with a `JsonMapper` bean, built with `JsonMapper.builder()`.
- `Jackson2ObjectMapperBuilderCustomizer` becomes `JsonMapperBuilderCustomizer`.
- `@JsonComponent` becomes `@JacksonComponent`, and `@JsonMixin` becomes `@JacksonMixin`.
- `JsonProcessingException` becomes `JacksonException`, which is unchecked. Remove the `catch` blocks only if the behavior stays the same.
- Some defaults change. When a test shows a different JSON output, set the matching property explicitly, or `spring.jackson.use-jackson2-defaults: true`, and report it.

## Error responses

`ProblemDetail` responses lose two JSON fields, and the compiler doesn't report it:

- `instance` is no longer set to the request path.
- `type` is no longer written when it has its default value, `about:blank`.

Report this change. If the clients read these fields, set them in the exception handler with `setInstance` and `setType`.

## Spring Security 7

Spring Boot 3.5 uses Spring Security 6.5, and Spring Boot 4.2 uses 7.2. Never relax a security rule to make the code compile or a test pass. Each URL keeps the same access rule, in the same order.

### Removed APIs

The compiler finds these:

| Spring Security 6 | Spring Security 7 |
|---|---|
| `http.csrf().disable().and()`, and the other chains with `and()` | one lambda for each feature, such as `http.csrf(csrf -> csrf.disable())` |
| `authorizeRequests` | `authorizeHttpRequests` |
| `HttpSecurity.apply` | `HttpSecurity.with` |
| `AntPathRequestMatcher`, `MvcRequestMatcher` | `requestMatchers("/path/**")`, or `PathPatternRequestMatcher.withDefaults().matcher("/path/**")` outside the DSL |
| `shouldFilterAllDispatcherTypes(false)` | `dispatcherTypeMatchers(…).permitAll()`, for the dispatcher types that the application lets through |
| `AuthorizationManager.check` | `AuthorizationManager.authorize` |
| `PortResolver` | no replacement: remove it |
| `SimpDestMessageMatcher` | `PathPatternMessageMatcher` |
| ApacheDS as the embedded LDAP server | UnboundID |
| OAuth 2.0 password grant | no direct replacement: ask the user |
| OpenSAML 4 | OpenSAML 5 |

- `AccessDecisionManager` and `AccessDecisionVoter` move to the `spring-security-access` module. Add it to keep them for now, and report that they're deprecated.
- `requiresChannel` is deprecated. Use `redirectToHttps`.

### Changed behavior

The compiler doesn't find these. Search the code for each one, and list the matches in the final report:

- A URL pattern must start with `/`. Otherwise, the application fails at startup. With `AntPathRequestMatcher`, such a pattern never matched, so ask the user which rule they want.
- `**` is allowed only at the start or the end of a pattern. `/a/**/edit` fails at startup. Use `RegexRequestMatcher`, and test it.
- If the Spring MVC servlet has a path prefix, add the prefix to the rules with `PathPatternRequestMatcher.withDefaults().basePath("/mvc")`.
- The redirect to the login page is relative: `Location: /login` instead of `http://localhost/login`.
- `NimbusJwtDecoder` no longer checks the `typ` header itself. The validators from `JwtValidators.createDefault…` check it. If the code builds its own list of validators, add `JwtTypeValidator.jwt()`.
- Opaque token introspection now encodes the client ID and the secret. Remove the encoding from the code or the configuration.
- If security objects are stored as JSON, such as in a session, replace `SecurityJackson2Modules` with `SecurityJacksonModules`.

### Security tests

Replace `spring-security-test` with `spring-boot-starter-security-test`. With the old dependency alone, the tests compile, but:

- `@WithMockUser` has no effect with `MockMvc`.
- `@WebMvcTest` doesn't apply the security filters. A request without a user gets a 200 response instead of 401.

## Hibernate 7

Spring Boot 3.5 uses Hibernate ORM 6.6, and Spring Boot 4.2 uses 7.4, with Jakarta Persistence 3.2.

### Removed APIs

The compiler finds these:

| Hibernate 6 | Hibernate 7 |
|---|---|
| `@Where`, `@WhereJoinTable` | `@SQLRestriction`, `@SQLJoinTableRestriction` |
| `@OrderBy` from `org.hibernate.annotations` | `@SQLOrder`, or `@OrderBy` from JPA |
| `@Table`, `@Index`, `@ForeignKey` from `org.hibernate.annotations` | the JPA annotations with the same names |
| `Session.save` | `Session.persist` |
| `Session.update` | `Session.merge` |
| `Session.saveOrUpdate` | `persist` for a new entity, `merge` for a detached one |
| `Session.delete` | `Session.remove` |
| `Session.load` | `Session.getReference` |
| `CascadeType.SAVE_UPDATE`, `CascadeType.DELETE` from Hibernate | `PERSIST` and `MERGE`, `REMOVE` |
| `@LazyCollection`, `@LazyToOne`, `@Proxy`, `@SelectBeforeUpdate` | no direct replacement: ask the user |

- `merge` returns the managed instance and leaves its argument detached. Use the returned instance in the code that follows.
- `save` returns the identifier, and `persist` returns nothing. Read the identifier from the entity.
- `org.springframework.boot.autoconfigure.orm.jpa.HibernatePropertiesCustomizer` moves to `org.springframework.boot.hibernate.autoconfigure`.

### Changed behavior

The compiler doesn't find these. Search the code for each one, and list the matches in the final report:

- Refreshing or locking a detached entity throws `IllegalArgumentException`.
- `persist` or a flush fails with `EntityExistsException` when a `PERSIST` or `ALL` cascade reaches a detached entity. Merge that entity first.
- Native queries return `java.time` types instead of `java.sql` types. `hibernate.query.native.prefer_jdbc_datetime_types=true` restores the old types.
- An update or delete query on an immutable entity throws an exception.
- `getSingleResult` always throws when the query returns several rows, even when they're duplicates.
- Annotations in the wrong place, such as on a getter when `@Id` is on a field, are errors. They were ignored before.
- A converter on an `@Id`, `@Version`, or `@Enumerated` attribute is an error.
- On MySQL, `hibernate.max_fetch_depth` no longer defaults to 2.
- Some default column types change, such as arrays on MySQL and SQL Server. Compare the schema before you deploy, and never run `ddl-auto=update` on a shared database to fix a difference.

## Caching

### Spring Cache

- `@EnableCaching` needs `spring-boot-starter-cache`. Without it, the code compiles, but the application fails at startup because no `CacheManager` bean exists.
- `@Cacheable`, `@CachePut`, `@CacheEvict`, and the `spring.cache.*` properties for Caffeine, Redis, and JCache keep their names.
- `@WebMvcTest` no longer configures a cache. If the application class has `@EnableCaching`, the test fails at startup because no `CacheManager` bean exists. Move `@EnableCaching` to its own `@Configuration` class, which `@WebMvcTest` doesn't load. If a web test needs the cache, add `@AutoConfigureCache` and `spring-boot-starter-cache-test` instead.
- `CacheManagerCustomizer`, `JCacheManagerCustomizer`, and `RedisCacheManagerBuilderCustomizer` move from `org.springframework.boot.autoconfigure.cache` to `org.springframework.boot.cache.autoconfigure`.

### Redis cache

- `GenericJackson2JsonRedisSerializer` becomes `GenericJacksonJsonRedisSerializer`, and `Jackson2JsonRedisSerializer` becomes `JacksonJsonRedisSerializer`.
- `RedisSerializer.json()` now uses Jackson 3, and its JSON can differ from the values already in Redis. The new generic serializer also writes no type information by default.
- Never assume that the new version can read the old entries. Ask the user to choose: keep `GenericJackson2JsonRedisSerializer` for now, change `spring.cache.redis.key-prefix` to start with empty caches, or clear the caches during the deployment.
- With Lettuce, cache writes, evictions, and clears can finish after the method returns. If the code or a test reads Redis right after, build the `RedisCacheWriter` with `immediateWrites()`.

### Hibernate second-level cache

- Keep `hibernate-jcache` without a version, and the JCache provider that the project uses. `@Cache`, `@Cacheable`, and `hibernate.cache.*` keep their names.
- `@Cache(include = …)` becomes `@Cache(includeLazy = …)`.
- `StatelessSession` now uses the second-level cache. For bulk jobs, call `setCacheMode(CacheMode.IGNORE)` to keep the old behavior.

## Configuration properties

| Spring Boot 3 | Spring Boot 4 |
|---|---|
| `spring.jackson.serialization.write-dates-as-timestamps` | `spring.jackson.datatype.datetime.write-dates-as-timestamps` |
| `spring.jackson.read.*`, `spring.jackson.write.*` | `spring.jackson.json.read.*`, `spring.jackson.json.write.*` |
| `spring.jackson.parser.*` | `spring.jackson.json.read.*`, when an equivalent exists |
| `spring.data.mongodb.uri`, `.host`, `.port`, `.database`, and the other connection properties | `spring.mongodb.*` |
| `spring.session.redis.*` | `spring.session.data.redis.*` |
| `spring.dao.exceptiontranslation.enabled` | `spring.persistence.exceptiontranslation.enabled` |
| `server.forward-headers-strategy` | `server.request.header.forwarded.strategy` (since 4.2; `native` becomes `web-server`) |
| `server.tomcat.use-relative-redirects` | `server.tomcat.servlet.use-relative-redirects` (since 4.2; now `true` by default) |

A wrong property doesn't fail the compilation. It fails at startup, or has no effect. To find the others, add `spring-boot-properties-migrator` with the `runtime` scope, start the application, read the report in the log, then remove the dependency.

The liveness and readiness probes are now enabled by default.

## Tests

| Spring Boot 3 | Spring Boot 4 |
|---|---|
| `org.springframework.boot.test.mock.mockito.MockBean` | `org.springframework.test.context.bean.override.mockito.MockitoBean` |
| `org.springframework.boot.test.mock.mockito.SpyBean` | `org.springframework.test.context.bean.override.mockito.MockitoSpyBean` |
| `o.s.b.test.autoconfigure.web.servlet.WebMvcTest` | `o.s.b.webmvc.test.autoconfigure.WebMvcTest` |
| `o.s.b.test.autoconfigure.web.servlet.AutoConfigureMockMvc` | `o.s.b.webmvc.test.autoconfigure.AutoConfigureMockMvc` |
| `o.s.b.test.autoconfigure.web.reactive.WebFluxTest` | `o.s.b.webflux.test.autoconfigure.WebFluxTest` |
| `o.s.b.test.autoconfigure.web.client.RestClientTest` | `o.s.b.restclient.test.autoconfigure.RestClientTest` |
| `o.s.b.test.autoconfigure.orm.jpa.DataJpaTest` | `o.s.b.data.jpa.test.autoconfigure.DataJpaTest` |
| `o.s.b.test.autoconfigure.jdbc.AutoConfigureTestDatabase` | `o.s.b.jdbc.test.autoconfigure.AutoConfigureTestDatabase` |
| `o.s.b.test.web.client.TestRestTemplate` | `o.s.b.resttestclient.TestRestTemplate` (deprecated; prefer `RestTestClient`) |

`o.s.b` stands for `org.springframework.boot`.

- `@MockitoBean` and `@MockitoSpyBean` don't work in `@Configuration` classes. Declare shared mocks on the test class, with `@MockitoBean(types = …)`.
- `@MockitoSpyBean` needs an existing bean to wrap.
- `@SpringBootTest` no longer configures `MockMvc`. Add `@AutoConfigureMockMvc`.
- `@SpringBootTest` no longer provides `TestRestTemplate`. Add `@AutoConfigureTestRestTemplate` and the `spring-boot-resttestclient` and `spring-boot-restclient` dependencies.
- For `@Mock` and `@Captor` fields, add `@ExtendWith(MockitoExtension.class)`.

## Sources

- [Spring Boot 4.0 migration guide](https://github.com/spring-projects/spring-boot/wiki/Spring-Boot-4.0-Migration-Guide)
- [Spring Boot 4.1 release notes](https://github.com/spring-projects/spring-boot/wiki/Spring-Boot-4.1-Release-Notes)
- [Spring Boot 4.2 release notes](https://github.com/spring-projects/spring-boot/wiki/Spring-Boot-4.2-Release-Notes)
- [Spring Framework 7.0 release notes](https://github.com/spring-projects/spring-framework/wiki/Spring-Framework-7.0-Release-Notes)
- [Spring Framework 7.1 release notes](https://github.com/spring-projects/spring-framework/wiki/Spring-Framework-7.1-Release-Notes)
- [Spring Security 7 migration guide](https://docs.spring.io/spring-security/reference/migration/index.html), and [its preparation steps in 6.5](https://docs.spring.io/spring-security/reference/6.5/migration-7/index.html)
- [Hibernate ORM 7.0 migration guide](https://docs.hibernate.org/orm/7.0/migration-guide/), and the guides for [7.1](https://docs.hibernate.org/orm/7.1/migration-guide/), [7.2](https://docs.hibernate.org/orm/7.2/migration-guide/), [7.3](https://docs.hibernate.org/orm/7.3/migration-guide/), and [7.4](https://docs.hibernate.org/orm/7.4/migration-guide/)
- [Spring Data Redis migration guide](https://docs.spring.io/spring-data/redis/reference/upgrading.html)
