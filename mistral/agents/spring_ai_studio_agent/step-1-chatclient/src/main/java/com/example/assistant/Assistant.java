package com.example.assistant;

/** The conversational agent, as the rest of the back-end sees it: one answer per user message. */
public interface Assistant {

    String reply(String conversationId, String message);
}
