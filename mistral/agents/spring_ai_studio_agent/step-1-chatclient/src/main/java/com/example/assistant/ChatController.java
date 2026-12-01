package com.example.assistant;

import java.util.UUID;

import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

/** The API the front-end calls. Its contract stays the same through every step of the migration. */
@RestController
@RequestMapping("/api")
public class ChatController {

    public record ChatRequest(String conversationId, String message) {}

    public record ChatResponse(String conversationId, String answer) {}

    private final Assistant assistant;

    public ChatController(Assistant assistant) {
        this.assistant = assistant;
    }

    @PostMapping("/chat")
    public ChatResponse chat(@RequestBody ChatRequest request) {
        String conversationId = request.conversationId() != null
                ? request.conversationId()
                : UUID.randomUUID().toString();
        return new ChatResponse(conversationId, assistant.reply(conversationId, request.message()));
    }
}
