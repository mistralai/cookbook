package com.example.aigateway.filter;

import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import tools.jackson.core.JacksonException;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;

/**
 * Finds the "usage" object in a copy of the response bytes, as they pass by.
 *
 * <p>Network chunks do not follow the boundaries of SSE events, nor of UTF-8 characters, so a stream is split into
 * lines at the byte level. Only the current line is kept in memory. A JSON response is kept up to a limit.
 */
class UsageReader {

    record Usage(long promptTokens, long completionTokens, long totalTokens) {}

    private static final int MAX_BUFFERED_BYTES = 4 * 1024 * 1024;

    private final JsonMapper json;
    private final boolean eventStream;
    private final ByteArrayOutputStream pending = new ByteArrayOutputStream();
    private boolean overflow;
    private Usage usage;

    UsageReader(JsonMapper json, boolean eventStream) {
        this.json = json;
        this.eventStream = eventStream;
    }

    void accept(byte[] chunk) {
        if (!eventStream) {
            append(chunk, 0, chunk.length);
            return;
        }
        int start = 0;
        for (int i = 0; i < chunk.length; i++) {
            if (chunk[i] == '\n') {
                append(chunk, start, i - start);
                endLine();
                start = i + 1;
            }
        }
        append(chunk, start, chunk.length - start);
    }

    /** The usage, or null when the response had none. To call once the response is over. */
    Usage finish() {
        if (eventStream) {
            endLine();
        } else if (!overflow) {
            parse(pending.toByteArray());
        }
        return usage;
    }

    private void append(byte[] bytes, int offset, int length) {
        if (overflow || pending.size() + length > MAX_BUFFERED_BYTES) {
            overflow = true;
            pending.reset();
            return;
        }
        pending.write(bytes, offset, length);
    }

    private void endLine() {
        String line = pending.toString(StandardCharsets.UTF_8);
        pending.reset();
        overflow = false;
        // Most events carry a null usage or none: look for the word before paying for a parse.
        if (line.startsWith("data:") && line.contains("\"usage\"")) {
            parse(line.substring("data:".length()).getBytes(StandardCharsets.UTF_8));
        }
    }

    private void parse(byte[] document) {
        try {
            JsonNode found = json.readTree(document).path("usage");
            if (found.isObject()) {
                long prompt = found.path("prompt_tokens").asLong(0);
                long completion = found.path("completion_tokens").asLong(0);
                usage = new Usage(prompt, completion, found.path("total_tokens").asLong(prompt + completion));
            }
        } catch (JacksonException e) {
            // Not a JSON document: there is no usage to read, and the client receives the response untouched.
        }
    }
}
