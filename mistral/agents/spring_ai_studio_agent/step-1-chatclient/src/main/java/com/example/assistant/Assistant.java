package com.example.assistant;

/** The conversational agent, as the rest of the backend sees it: one answer per user message. */
public interface Assistant {

    String reply(String conversationId, String message);
}
