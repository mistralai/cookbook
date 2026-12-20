---
name: java-25-modernization
description: Rules to modernize Java 21 code to idiomatic Java 25 without preview features and without changing behavior. Covers unnamed variables, stream gatherers, pattern matching, flexible constructors, scoped values, and the JDK changes that affect a build. Load it before you refactor Java code for Java 25.
---

# Java 21 to 25 modernization

## Principles

- Keep the behavior: results, ordering, exceptions and their messages, null handling, and mutability of the returned collections.
- Refactor only when the new code is shorter or clearer. If it isn't, keep the old code.
- Don't change public signatures, record components, or anything that the JSON output depends on.
- Use final features only. Don't add `--enable-preview` or `--add-modules jdk.incubator.vector`.

## Build

- Set `<java.version>25</java.version>`. With the Spring Boot parent POM, this sets the compiler's `release` option.
- Since JDK 23, `javac` no longer runs the annotation processors that it finds on the class path. If the project uses Lombok, MapStruct, or another processor, declare it in the Maven Compiler Plugin's `annotationProcessorPaths`.
- The Security Manager is permanently disabled since JDK 24. Report any use of it to the user.

## Rules

### Name unused variables `_` (Java 22)

Use `_` for a caught exception, a lambda parameter, a pattern variable, or a loop variable that the code never reads:

```java
// Before
try {
    return Integer.parseInt(value);
} catch (NumberFormatException e) {
    return 0;
}

// After
try {
    return Integer.parseInt(value);
} catch (NumberFormatException _) {
    return 0;
}
```

Don't add the exception as a cause while you do this. It changes the behavior.

### Use stream gatherers for batches and windows (Java 24)

Replace index arithmetic with `Gatherers.windowFixed`, `windowSliding`, `fold`, or `scan`:

```java
// Before
List<List<String>> batches = new ArrayList<>();
for (int start = 0; start < items.size(); start += 10) {
    batches.add(List.copyOf(items.subList(start, Math.min(start + 10, items.size()))));
}

// After
List<List<String>> batches = items.stream()
        .gather(Gatherers.windowFixed(10))
        .toList();
```

`List.copyOf` rejects null elements, and `windowFixed` accepts them. Check that the source has none. Keep a simple loop as it is when no gatherer fits.

Don't change a counter or a collection from inside a stream operation, such as an `AtomicInteger` in `map`. To number the results, collect the batches first, then use `IntStream.range` over their indexes.

### Use pattern matching (Java 21)

- Replace a chain of `instanceof` tests with a `switch` on patterns.
- Use record patterns to read components: `case Circle(double radius) -> …`.
- On a sealed type, cover each case and leave out `default`, so that the compiler reports a missing case.

### Use sequenced collections (Java 21)

Replace `list.get(0)` and `list.get(list.size() - 1)` with `getFirst()` and `getLast()`. On an empty list, they throw `NoSuchElementException` instead of `IndexOutOfBoundsException`: check that no code catches the old one.

### Validate before `super(…)` or `this(…)` (Java 25)

A constructor can run statements before it calls `super(…)` or `this(…)`, as long as they don't use the instance. Use this to replace static helper methods that only check or prepare arguments.

### Replace `ThreadLocal` with `ScopedValue` only on request (Java 25)

`ScopedValue` fits immutable data that a caller shares with the code it calls. It changes how the data flows, so propose it, and don't apply it on your own.

## What to leave alone

- `synchronized` blocks: since JDK 24, they no longer pin virtual threads, so don't rewrite them with `ReentrantLock`.
- Explicit imports: don't replace them with `import module java.base;` in application code.
- The `main` method and the class of a Spring Boot application: compact source files are for small programs.
- `var`: don't add it or remove it.

## Forbidden: preview and incubator features in JDK 25

| Feature | JEP |
|---|---|
| Structured concurrency (`StructuredTaskScope`) | 505 |
| Stable values (`StableValue`) | 502 |
| Primitive types in patterns, `instanceof`, and `switch` | 507 |
| PEM encodings of cryptographic objects | 470 |
| Vector API | 508 |

String templates (`STR."…"`) were removed in JDK 23. Don't use them.

## Sources

- [JDK 25 features](https://openjdk.org/projects/jdk/25/)
- [JEPs integrated between JDK 21 and JDK 25](https://openjdk.org/projects/jdk/25/jeps-since-jdk-21)
