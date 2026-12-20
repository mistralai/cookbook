# Migrate a Spring Boot 3 application to Spring Boot 4 and Java 25 with Mistral Vibe

Give a coding agent the migration rules as skills, and let a Maven hook check each of its edits, to move an application from Spring Boot 3.5 and Java 21 to Spring Boot 4.2 and Java 25.

*Bertrand Peyredieu, [@Bertpey](https://github.com/Bertpey), Independent*

You run the migration on a small application in this folder, then review the result as a Git diff. You can reuse the same agent, skills, and hook on your own Maven project.

## Why combine skills with a hook

A prompt such as "migrate this project to Spring Boot 4" relies on two things that can go wrong:

- **What the model knows.** Spring Boot 4 renamed starters, moved packages, and changed configuration properties. A model can mix up versions, or suggest a class that no longer exists.
- **What the model says it did.** An agent can skip the build, or report success when the code doesn't compile.

This cookbook handles each one separately:

| Part | Role | Runs when |
|---|---|---|
| Agent | Sets the order of the phases and the limits, such as "keep the business logic" | The whole session |
| Skills | Give the exact versions, names, and refactoring rules | The agent loads them when a phase needs them |
| Hook | Runs Maven and returns the errors to the agent | After each edit, and at the end of the agent's turn |

The skills are still instructions: they make a correct edit more likely, but don't guarantee it. The hook isn't an instruction. Vibe runs it whatever the model decides, and its result comes from the compiler and the tests. The agent then corrects its own edit from a real error message:

```mermaid
flowchart LR
    agent["java-migrator agent"] -- "loads" --> skills["Skills: migration rules"]
    agent -- "edits .java or pom.xml" --> compile["Hook: mvn test-compile"]
    compile -- "errors" --> agent
    agent -- "ends its turn" --> test["Hook: mvn test"]
    test -- "failures" --> agent
    test -- "tests pass" --> review["You review the diff"]
```

The hook checks only what the compiler and the tests cover. A behavior without a test can still change, so you review the diff at the end.

## Prerequisites

To complete this cookbook, you will need:

- macOS, Linux, or Windows, with Git, `curl`, and [`jq`](https://jqlang.org/). On Windows, install [Git for Windows](https://gitforwindows.org/), which includes `curl` and Git Bash.
- JDK 25, with `JAVA_HOME` set to it. It also builds the Java 21 version of the application.
- Maven 3.9 or later
- The Mistral Vibe CLI, installed in the next step. This cookbook was written for version 3.2.7.
- A Mistral account to create an API key

## Environment setup

The commands are the same on every system. On Windows, run them in Git Bash, in a [Windows Terminal](https://learn.microsoft.com/windows/terminal/) tab. PowerShell doesn't accept all of them. Vibe also runs the hook in Git Bash. Vibe supports Windows, but macOS and Linux are its [primary platforms](https://docs.mistral.ai/vibe/code/cli).

### Install

Install the Vibe CLI with [uv](https://docs.astral.sh/uv/), or follow the [Vibe CLI documentation](https://docs.mistral.ai/vibe/code/cli) for the other methods:

```bash
uv tool install --python 3.14 mistral-vibe==3.2.7
```

Clone the cookbook repository and go to this cookbook's folder. Run every command of this cookbook from this folder, because Vibe reads the `.vibe` folder of the directory where it starts:

```bash
git clone https://github.com/mistralai/cookbook.git
cd cookbook/mistral/springboot4-java25-modernization
```

On Windows, you can install `jq` with `winget install jqlang.jq`. Open a new terminal afterward.

Check the versions. Maven prints the JDK that it uses, which must be version 25:

```bash
vibe --version
jq --version
mvn --version
```

### Required environment variables

To complete this cookbook, you'll need a Mistral API key. In [Studio](https://console.mistral.ai), navigate to the [API keys section](https://console.mistral.ai/home?profile_dialog=api-keys) and create a new API key.

Create a `.env` at the root of your project, the `springboot4-java25-modernization` folder, and add your Mistral API key:

```
MISTRAL_API_KEY=your-mistral-api-key
```

On Windows, save the file with LF line endings. With CRLF, the key ends with an invisible character, and the API calls can fail.

The cookbook's `.gitignore` keeps `.env` out of Git. Vibe reads the key from the environment, so load the file in the terminal where you start Vibe:

```bash
set -a; source .env; set +a
```

If you already signed in to Vibe with `vibe --setup`, skip this section for the interactive mode. The programmatic mode needs `MISTRAL_API_KEY`.

## The project files

The folder holds the Vibe configuration, in `.vibe/`, and the application to migrate:

```text
springboot4-java25-modernization/
├── .vibe/
│   ├── agents/
│   │   └── java-migrator.toml            Declares the agent to Vibe
│   ├── hooks/
│   │   └── verify-maven.sh               Runs Maven and filters the errors
│   ├── hooks.toml                        Declares when the hook runs
│   ├── prompts/
│   │   └── java-migrator.md              The agent's prompt: rules and phases
│   └── skills/
│       ├── java-25-modernization/
│       │   └── SKILL.md                  Java 21 to 25 rules
│       └── spring-boot-4-migration/
│           └── SKILL.md                  Spring Boot 3 to 4 rules
└── sample-app/                           The Spring Boot 3.5 / Java 21 application to migrate
```

Vibe loads an agent from a `.toml` file, its prompt from `.vibe/prompts/`, and a skill from a folder that contains a `SKILL.md`.

### The agent

[`java-migrator.md`](.vibe/prompts/java-migrator.md) replaces Vibe's default system prompt, so it also holds its own safety rules, such as never pushing code. It sets five phases, and the agent finishes one before it starts the next:

| Phase | Content |
|---|---|
| 0. Baseline | Run the tests before any change, and stop if they fail |
| 1. `pom.xml` | Spring Boot version, Java version, starters |
| 2. Configuration and annotations | Renamed properties, moved or removed classes |
| 3. Java 25 code | Refactoring, only where it makes the code simpler |
| 4. Tests | Imports, annotations, and test setup, but never the assertions |

The agent doesn't set a model, so it runs on the one that you use in Vibe. In version 3.2.7, the default is Mistral Large 4. To always use the same model, add its alias to `java-migrator.toml`:

```toml
active_model = "mistral-large-4-0"
```

### The skills

- [`spring-boot-4-migration`](.vibe/skills/spring-boot-4-migration/SKILL.md) lists the target versions, and the old and new names of the starters, packages, properties, and test annotations. It also covers Spring Security 7, Hibernate 7, caching, and error responses.
- [`java-25-modernization`](.vibe/skills/java-25-modernization/SKILL.md) lists the refactoring rules, what to leave alone, and the preview features that the agent must not use.

### The hook

[`hooks.toml`](.vibe/hooks.toml) runs the same script at two points:

| Event | Maven goal | Effect of a failure |
|---|---|---|
| `post_tool`, after the `edit` and `write_file` tools | `mvn -q test-compile` | Vibe adds the errors to the result of the edit |
| `post_agent`, when `java-migrator` ends its turn | `mvn -q test` | Vibe refuses the answer and sends the errors to the agent |

Compiling takes a few seconds, so it runs after each edit of a `.java` file or a `pom.xml`. The tests run at the end, because they also find the errors that the compiler can't see, such as a configuration property that no longer exists. Vibe allows three retries per turn at that point, then accepts the answer. Always run the tests yourself before you merge.

[`verify-maven.sh`](.vibe/hooks/verify-maven.sh) does the following:

1. It reads the JSON payload that Vibe sends on the standard input, and ignores the files outside `sample-app/` and the other file types.
2. It deletes the compiled classes. Without this, Maven can skip the compilation when only the `pom.xml` changed, and hide the errors that the new version causes.
3. It runs Maven. When the build passes, it prints nothing.
4. When the build fails, it keeps the error lines, removes the duplicates and the generic help, and returns at most 40 lines as JSON.

## Run the migration

Check the application and the hook first, so that any later failure comes from the migration.

### Step 1: Check the starting point

The sample application starts from Spring Boot 3.5.16 on purpose. Some of its libraries, such as Tomcat and Jackson, have known vulnerabilities that the migration removes, so run this version only on your computer.

The sample application has two small APIs. `/api/parcels` splits a list of items into parcels of at most three items. `/api/carriers` stores carriers in an in-memory H2 database with Hibernate, and caches their names with Caffeine. Run its tests:

```bash
(cd sample-app && mvn test)
```

The output ends with `Tests run: 4, Failures: 0, Errors: 0, Skipped: 0` and `BUILD SUCCESS`.

### Step 2: Test the hook without the agent

Send the hook the payload that Vibe sends after an edit. The build passes, so the hook prints nothing:

```bash
echo '{"hook_event_name": "post_tool", "tool_status": "success", "cwd": "'"$PWD"'", "tool_input": {"file_path": "sample-app/pom.xml"}}' \
  | ./.vibe/hooks/verify-maven.sh
```

Now change only the version of Spring Boot, and send the same payload:

```bash
sed -i.bak 's/3\.5\.16/4.2.1/' sample-app/pom.xml && rm sample-app/pom.xml.bak
echo '{"hook_event_name": "post_tool", "tool_status": "success", "cwd": "'"$PWD"'", "tool_input": {"file_path": "sample-app/pom.xml"}}' \
  | ./.vibe/hooks/verify-maven.sh | jq -r '.hook_specific_output.additional_context'
```

The hook prints what the agent would read after this edit. This excerpt leaves out the last lines:

```text
mvn -q test-compile failed in sample-app/. Fix these errors before you continue:
[ERROR] COMPILATION ERROR :
[ERROR] src/main/java/com/example/parcels/Carrier.java:[7,33] cannot find symbol
[ERROR] src/main/java/com/example/parcels/Carrier.java:[11,2] cannot find symbol
[ERROR] src/main/java/com/example/parcels/CarrierService.java:[22,44] cannot find symbol
```

Restore the file before you start the agent:

```bash
git restore sample-app/pom.xml
```

### Step 3: Start the agent

Start Vibe with the `java-migrator` agent. Review the files in `.vibe/` first: Vibe asks whether you trust the folder, and loads them only if you accept.

```bash
vibe --agent java-migrator --approval-policy accept-edits
```

If Vibe answers `Agent 'java-migrator' not found`, you started it from another folder, such as `sample-app`. Go back to the folder that contains `.vibe`, and accept to trust it.

With the `accept-edits` policy, the agent edits files without asking, and asks before it runs a shell command such as `mvn test`.

Run `/hooks` and `/skills` to check that Vibe loaded both hooks and both skills. Then send this request:

```text
Migrate sample-app to Spring Boot 4 and Java 25. Follow your phases in order.
```

While the agent works, a `Maven check failed` line shows each time the hook returns errors. Expect some after phase 1: the code still uses Hibernate 6 APIs, which the agent changes in phase 2, and the tests still use the Spring Boot 3 packages, which it changes in phase 4.

To run without interaction, for example in a container, use the programmatic mode. `--auto-approve` lets the agent run any command without asking, so use it only in an isolated environment:

```bash
vibe --trust --agent java-migrator --auto-approve --max-turns 60 \
  --prompt "Migrate sample-app to Spring Boot 4 and Java 25. Follow your phases in order."
```

### Step 4: Check the result

Review the changes, then run the tests from a clean build:

```bash
git diff sample-app
(cd sample-app && mvn clean test)
```

Start the migrated application:

```bash
(cd sample-app && mvn spring-boot:run)
```

In a second terminal, call the API:

```bash
curl -s 'localhost:8080/api/parcels?items=book,lamp,mug,pen&shipDate=2026-03-02'
```

The response is the same as before the migration:

```json
[{"number":1,"items":["book","lamp","mug"],"shipDate":"2026-03-02"},{"number":2,"items":["pen"],"shipDate":"2026-03-02"}]
```

Register a carrier, then read it twice. The second answer comes from the cache:

```bash
curl -s -X POST 'localhost:8080/api/carriers/fast?name=Fast%20Parcel'
curl -s localhost:8080/api/carriers/fast
curl -s localhost:8080/api/carriers/fast
```

Both reads return the same JSON:

```json
{"name":"Fast Parcel"}
```

To start again from the Spring Boot 3.5 version, run `git restore sample-app`.

## Before / After

These diffs show a migration that follows the skills and passes the tests. The agent's output can differ from one run to the next, mainly in the Java refactoring.

### `pom.xml`

The versions change, and the starters get their Spring Boot 4 names. The cache gets its own starter, and the test starter now depends on the technology under test:

```diff
     <parent>
         <groupId>org.springframework.boot</groupId>
         <artifactId>spring-boot-starter-parent</artifactId>
-        <version>3.5.16</version>
+        <version>4.2.1</version>
         <relativePath/>
     </parent>

     <properties>
-        <java.version>21</java.version>
+        <java.version>25</java.version>
     </properties>

         <dependency>
             <groupId>org.springframework.boot</groupId>
-            <artifactId>spring-boot-starter-web</artifactId>
+            <artifactId>spring-boot-starter-webmvc</artifactId>
         </dependency>

         <dependency>
-            <groupId>org.springframework</groupId>
-            <artifactId>spring-context-support</artifactId>
+            <groupId>org.springframework.boot</groupId>
+            <artifactId>spring-boot-starter-cache</artifactId>
         </dependency>

         <dependency>
             <groupId>org.springframework.boot</groupId>
-            <artifactId>spring-boot-starter-test</artifactId>
+            <artifactId>spring-boot-starter-webmvc-test</artifactId>
             <scope>test</scope>
         </dependency>
```

### `application.yml`

Jackson 3 moves the date settings. The old property compiles, but the application doesn't start with it, so only the test hook finds it:

```diff
   jackson:
-    serialization:
-      # Dates are ISO-8601 strings in the API, such as "2026-03-02".
-      write-dates-as-timestamps: false
+    datatype:
+      datetime:
+        # Dates are ISO-8601 strings in the API, such as "2026-03-02".
+        write-dates-as-timestamps: false
```

### `Carrier.java` and `CarrierService.java`

Hibernate 7 removes `@Where` and `Session.save`:

```diff
 @Entity
-@Where(clause = "active = true")
+@SQLRestriction("active = true")
 public class Carrier {
```

```diff
     @Transactional
     public void register(String code, String name) {
-        entityManager.unwrap(Session.class).save(new Carrier(code, name));
+        entityManager.unwrap(Session.class).persist(new Carrier(code, name));
     }
```

### `ParcelsApplication.java`

`@WebMvcTest` no longer configures a cache, so `@EnableCaching` moves from the application class to its own configuration class, which this kind of test doesn't load:

```diff
 @SpringBootApplication
-@EnableCaching
 public class ParcelsApplication {
```

The new class is `CacheConfiguration.java`:

```java
@Configuration
@EnableCaching
class CacheConfiguration {}
```

### `ParcelService.java`

A stream gatherer replaces the index arithmetic, and `_` marks the exception that the code doesn't read:

```diff
     public List<Parcel> pack(List<String> items, String shipDate) {
         LocalDate date = parseDate(shipDate);
-        List<Parcel> parcels = new ArrayList<>();
-        for (int start = 0; start < items.size(); start += MAX_ITEMS_PER_PARCEL) {
-            int end = Math.min(start + MAX_ITEMS_PER_PARCEL, items.size());
-            List<String> batch = List.copyOf(items.subList(start, end));
-            parcels.add(new Parcel(parcels.size() + 1, batch, date));
-        }
-        return List.copyOf(parcels);
+        List<List<String>> batches = items.stream()
+                .gather(Gatherers.windowFixed(MAX_ITEMS_PER_PARCEL))
+                .toList();
+        return IntStream.range(0, batches.size())
+                .mapToObj(index -> new Parcel(index + 1, batches.get(index), date))
+                .toList();
     }

     private static LocalDate parseDate(String value) {
         try {
             return LocalDate.parse(value);
-        } catch (DateTimeParseException e) {
+        } catch (DateTimeParseException _) {
             throw new IllegalArgumentException("Invalid shipping date: " + value);
         }
     }
```

### `ParcelControllerTest.java`

The imports and the annotation change. The assertions don't. `CarrierControllerTest.java` needs only a new import for `@AutoConfigureMockMvc`:

```diff
-import org.springframework.boot.test.autoconfigure.web.servlet.WebMvcTest;
-import org.springframework.boot.test.mock.mockito.SpyBean;
+import org.springframework.boot.webmvc.test.autoconfigure.WebMvcTest;
+import org.springframework.test.context.bean.override.mockito.MockitoSpyBean;

-    @SpyBean
+    @MockitoSpyBean
     private ParcelService parcelService;
```

## Hibernate and caching

Hibernate and caching need more care than the rest, because the compiler finds only part of their changes. The sample application shows the first three rows of this table, and the [`spring-boot-4-migration`](.vibe/skills/spring-boot-4-migration/SKILL.md) skill covers the others for your own project:

| Change | Found by |
|---|---|
| Hibernate 7 removes `@Where`, `Session.save`, and other APIs | The compiler |
| `@EnableCaching` needs `spring-boot-starter-cache` | A test that starts the application |
| `@WebMvcTest` no longer configures a cache | The `@WebMvcTest` tests |
| Hibernate 7 rejects some mappings that Hibernate 6 ignored | A test that starts the application with its entities |
| Native queries return `java.time` types, and refreshing a detached entity fails | A test that runs the query or the operation |
| JSON values already in Redis can be unreadable after the move to Jackson 3 | No test that starts with an empty cache |

### Hibernate 7

Spring Boot 4.2 moves from Hibernate 6.6 to 7.4. The compiler reports the removed APIs, such as `@Where`. The behavior changes need a test or a review, and the skill tells the agent to list them in its final report.

Before you deploy, compare your database schema with the one that Hibernate 7 expects, because some default column types change.

### Spring Cache

In Spring Boot 3, `spring-context-support` and a cache library such as Caffeine were enough. In Spring Boot 4, the cache configuration is in its own module, which `spring-boot-starter-cache` brings.

Without it, the code compiles, but the application stops at startup:

```text
A component required a bean of type 'org.springframework.cache.CacheManager' that could not be found.
```

### Caches that outlive a deployment

An in-memory cache starts empty after each deployment. A Redis cache keeps the values that the previous version wrote. If it stores them as JSON, Jackson 3 can write and read them differently. Choose one of these options before you deploy:

- Keep the Jackson 2 serializer, `GenericJackson2JsonRedisSerializer`, until the old values expire. It's deprecated.
- Change `spring.cache.redis.key-prefix`, so that the new version starts with empty caches.
- Clear the caches during the deployment.

During a rolling deployment, both versions share Redis. Only the first two options keep them from reading each other's incompatible values.

### Hibernate second-level cache

The `hibernate-jcache` module and its properties keep their names. One default changes: `StatelessSession` now uses the second-level cache. If your bulk jobs use it, call `setCacheMode(CacheMode.IGNORE)` to keep the old behavior.

## Spring Security

Spring Boot 4.2 moves from Spring Security 6.5 to 7.2. The sample application has no security, so this section and the [`spring-boot-4-migration`](.vibe/skills/spring-boot-4-migration/SKILL.md) skill are for your own project.

| Change | Found by |
|---|---|
| `and()`, `authorizeRequests`, `AntPathRequestMatcher`, and `MvcRequestMatcher` are removed | The compiler |
| A URL pattern must start with `/`, and can contain `**` only at its start or end | A test that starts the application |
| `@WithMockUser` needs `spring-boot-starter-security-test` | The tests that use it with `MockMvc` |
| `@WebMvcTest` applies no security without that same starter | Only a test that expects a 401 or 403 response |
| The redirect to the login page is relative | A test that checks the `Location` header |

### Rewrite the configuration

Each feature now takes a lambda, and the access rules stay the same:

```diff
-http.authorizeRequests()
-        .requestMatchers(new AntPathRequestMatcher("/public/**")).permitAll()
-        .anyRequest().authenticated()
-    .and().formLogin().loginPage("/login")
-    .and().csrf().disable();
+http.authorizeHttpRequests(authorize -> authorize
+        .requestMatchers("/public/**").permitAll()
+        .anyRequest().authenticated())
+    .formLogin(form -> form.loginPage("/login"))
+    .csrf(csrf -> csrf.disable());
```

Review every security rule in the diff yourself. A rule that is too open compiles, and fails no test unless one checks that access is denied.

### Test that access is denied

Before the migration, add tests that expect a 401 or 403 response: one without a user, and one with a user who lacks the role. With `spring-security-test` alone, `@WebMvcTest` accepts requests that it should reject, so tests that expect a 200 response can pass without any security.

## Error responses

On Spring Boot 4.2, the `ProblemDetail` errors of the sample application lose two JSON fields, and no test reports it:

```diff
 {
   "detail": "Unknown carrier: old-post",
-  "instance": "/api/carriers/old-post",
   "status": 404,
-  "title": "Not Found",
-  "type": "about:blank"
+  "title": "Not Found"
 }
```

Spring Framework 7.1 [no longer sets `instance`](https://github.com/spring-projects/spring-framework/wiki/Spring-Framework-7.1-Release-Notes), and `type` is no longer written when it has its default value. If your clients read these fields, set them in the exception handler:

```java
problem.setInstance(URI.create(request.getRequestURI()));
problem.setType(URI.create("about:blank"));
```

## Use it on your own project

1. Copy the `.vibe` folder to the root of your repository. If some of your team uses Windows, also copy `.gitattributes`, which keeps the line endings that Git Bash needs.
2. In `.vibe/hooks.toml`, add `PROJECT_DIR=.` before `VERIFY_GOAL` in both commands if your `pom.xml` is at the root of the repository. Otherwise, give the path of your Maven project.
3. Replace `sample-app/` in `java-migrator.md` with the same path.
4. Add your own rules to the skills, such as your internal libraries and their versions that support Spring Boot 4.
5. Upgrade to the latest Spring Boot 3.5 release first, and check that the tests pass. The agent stops if they don't.
6. If you use JPA or a cache, add a test that starts the application, saves and reads an entity, and calls a cached method twice. The hook can then find more of the changes in [Hibernate and caching](#hibernate-and-caching).
7. If you use Spring Security, add the tests from [Test that access is denied](#test-that-access-is-denied).

On a large project, raise the `timeout` of the hooks, and migrate one Maven module at a time.

## Summary

This cookbook migrated a Spring Boot 3.5 / Java 21 application to Spring Boot 4.2 / Java 25 with an agent whose edits Maven checks.

**What you built:**

- An agent that migrates in phases and keeps the business logic
- Two skills that hold the migration rules, which you can review and version with your code
- A hook that compiles after each edit, and runs the tests before the agent finishes

**Mistral features used:**

- Custom agents, skills, and hooks in the Mistral Vibe CLI

To write your own checks, see the [hooks documentation](https://docs.mistral.ai/vibe/code/cli/hooks).
