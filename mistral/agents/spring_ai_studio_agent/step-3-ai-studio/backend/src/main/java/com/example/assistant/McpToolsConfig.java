package com.example.assistant;

import org.springframework.ai.tool.ToolCallbackProvider;
import org.springframework.ai.tool.method.MethodToolCallbackProvider;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.web.servlet.FilterRegistrationBean;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

@Configuration
public class McpToolsConfig {

    /** The MCP server starter publishes every ToolCallbackProvider bean as MCP tools. */
    @Bean
    ToolCallbackProvider documentTools(DocumentService documents) {
        return MethodToolCallbackProvider.builder().toolObjects(documents).build();
    }

    /** Requires the bearer token on /mcp only; the front-end's /api routes keep the application's own security. */
    @Bean
    FilterRegistrationBean<BearerTokenFilter> mcpTokenFilter(@Value("${assistant.mcp.token}") String token) {
        var registration = new FilterRegistrationBean<>(new BearerTokenFilter(token));
        registration.addUrlPatterns("/mcp", "/mcp/*");
        return registration;
    }
}
